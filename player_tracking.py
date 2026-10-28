"""Find and follow a chosen player across badminton video frames.

MediaPipe's Pose detector returns at most one person per run, so
`find_player_candidates` scans each sampled frame three times - one run per
overlapping horizontal strip - to surface up to two players for the user to
choose from. `PlayerCropTracker` then keeps pose estimation on the chosen
player: at each segment's start it re-finds them by OSNet person
re-identification first (embedding similarity to the picked snapshot -
identity from the person, which survives court-end swaps between sets even
in identical kits), falling back through shirt-color similarity and body
proportions to a positional guess; within a segment it follows them with a
moving crop window. When they cannot be confirmed it pauses locally, then
re-scans the whole frame but adopts only candidates the chosen player's
appearance confirms - pausing, never switching, when identity is unclear.
"""

import math

import cv2
import mediapipe as mp
import numpy as np

from reid import get_reidentifier

# Same-person bar for clustering sampled candidates into persons (cosine
# similarity of OSNet embeddings, single-link).
PERSON_REID_SIMILARITY = 0.45

# Torso landmarks a believable "standing player" detection should show.
_CORE_LANDMARKS = (
    mp.solutions.pose.PoseLandmark.NOSE,
    mp.solutions.pose.PoseLandmark.LEFT_SHOULDER,
    mp.solutions.pose.PoseLandmark.RIGHT_SHOULDER,
    mp.solutions.pose.PoseLandmark.LEFT_HIP,
    mp.solutions.pose.PoseLandmark.RIGHT_HIP,
)


def _appearance_similarity(descriptor_a, descriptor_b):
  """Histogram intersection of two appearance descriptors (0..1)."""
  if not descriptor_a or not descriptor_b:
    return 0.0
  return float(
      np.minimum(np.array(descriptor_a), np.array(descriptor_b)).sum()
  )


def _proportion_descriptor(landmarks):
  """Depth-invariant body-shape ratios from pose landmarks.

  Ratios of shoulder width, hip width, and head height to torso height stay
  comparable when the player moves nearer or farther from the camera —
  which is exactly what happens when players swap court ends between sets.
  Returns None when the torso is too small to measure reliably.
  """
  if not landmarks or not landmarks.landmark:
    return None
  points = landmarks.landmark
  try:
    def point(index):
      return (points[index].x, points[index].y)
    nose = point(0)
    left_shoulder, right_shoulder = point(11), point(12)
    left_hip, right_hip = point(23), point(24)
  except IndexError:
    return None
  shoulder_width = math.hypot(
      left_shoulder[0] - right_shoulder[0],
      left_shoulder[1] - right_shoulder[1],
  )
  hip_width = math.hypot(
      left_hip[0] - right_hip[0], left_hip[1] - right_hip[1],
  )
  shoulder_mid = (
      (left_shoulder[0] + right_shoulder[0]) / 2,
      (left_shoulder[1] + right_shoulder[1]) / 2,
  )
  hip_mid = (
      (left_hip[0] + right_hip[0]) / 2,
      (left_hip[1] + right_hip[1]) / 2,
  )
  torso_height = math.hypot(
      shoulder_mid[0] - hip_mid[0], shoulder_mid[1] - hip_mid[1]
  )
  head_height = math.hypot(
      nose[0] - shoulder_mid[0], nose[1] - shoulder_mid[1]
  )
  if torso_height < 0.03:
    return None
  return [
      shoulder_width / torso_height,
      hip_width / torso_height,
      head_height / torso_height,
  ]


def _proportion_similarity(descriptor_a, descriptor_b):
  """Similarity (0..1) of two proportion descriptors by ratio distance.

  Measured on real footage: the same player across frames scores about 0.76
  (ratio distance ~0.08) and two different players about 0.2 (~0.26), so
  the scaling separates identity from noise."""
  if not descriptor_a or not descriptor_b:
    return 0.0
  distance = math.sqrt(sum(
      (a - b) ** 2 for a, b in zip(descriptor_a, descriptor_b)
  ))
  return max(0.0, 1.0 - 3.0 * distance)


def _appearance_descriptor(patch_rgb):
  """Shirt-color descriptor of an RGB patch: a 16x4 hue/saturation
  histogram, normalized to sum 1 so histogram intersection is comparable
  across patches of different sizes. Returns None for degenerate patches."""
  if patch_rgb is None or patch_rgb.size < 24:
    return None
  hsv = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2HSV)
  histogram = cv2.calcHist(
      [hsv], [0, 1], None, [16, 4], [0, 180, 0, 256]
  )
  total = float(histogram.sum())
  if total <= 0:
    return None
  return [float(value) / total for value in histogram.flatten()]


def _shift_to_frame(landmarks, origin_x, origin_y, crop_w, crop_h, frame_w, frame_h):
  """Rewrite crop-relative landmark coordinates as full-frame normalized ones."""
  for point in landmarks.landmark:
    point.x = (origin_x + point.x * crop_w) / frame_w
    point.y = (origin_y + point.y * crop_h) / frame_h
    # z is a relative depth estimate; leave it untouched.


def _pose_score(landmarks):
  """Average visibility of the core torso landmarks (0 when unreadable)."""
  values = [
      landmarks.landmark[landmark.value].visibility
      for landmark in _CORE_LANDMARKS
  ]
  return float(np.mean(values)) if values else 0.0


def _bbox_of_landmarks(landmarks, frame_w, frame_h):
  """Pixel bbox [x, y, w, h] around the visible core skeleton points."""
  points = [
      (landmarks.landmark[landmark.value], landmark)
      for landmark in _CORE_LANDMARKS
      if landmarks.landmark[landmark.value].visibility > 0.4
  ]
  if len(points) < 3:
    return None
  xs = [point.x * frame_w for point, _ in points]
  ys = [point.y * frame_h for point, _ in points]
  x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
  # Landmarks legitimately project off-frame (a player half out of the
  # picture), but a negative or beyond-frame box is not a usable region:
  # clamp it, so every consumer (crop, portrait, seed) gets real pixels —
  # measured on the real match, an unclamped x=-13 box produced an empty
  # crop that crashed the picker's serve scan.
  x1, y1 = max(0.0, x1), max(0.0, y1)
  x2, y2 = min(float(frame_w), x2), min(float(frame_h), y2)
  if x2 - x1 < 4 or y2 - y1 < 8:
    return None
  return [int(x1), int(y1), int(x2 - x1), int(y2 - y1)]


def _box_iou(box_a, box_b):
  """Intersection-over-union of two [x, y, w, h] pixel boxes."""
  ax1, ay1 = box_a[0], box_a[1]
  ax2, ay2 = ax1 + box_a[2], ay1 + box_a[3]
  bx1, by1 = box_b[0], box_b[1]
  bx2, by2 = bx1 + box_b[2], by1 + box_b[3]
  inter_w, inter_h = max(0, min(ax2, bx2) - max(ax1, bx1)), max(
      0, min(ay2, by2) - max(ay1, by1)
  )
  inter = inter_w * inter_h
  union = box_a[2] * box_a[3] + box_b[2] * box_b[3] - inter
  return inter / union if union > 0 else 0.0


def scan_frame_for_players(frame, pose, min_box_ratio=0.08):
  """Detect up to two players in one frame using overlapping pose runs.

  The frame is scanned as three overlapping horizontal strips, which finds one
  player per run: this covers both camera geometries - players on opposite
  sides of the frame, and both players stacked in the same side (near/far).

  Returns a list of candidates with full-frame landmark coordinates:
  [{"landmarks": PoseLandmarkList, "bbox": [x, y, w, h], "score": float}, ...]
  """
  frame_h, frame_w = frame.shape[:2]
  sixth_w = frame_w // 6
  strips = (
      (0, 2 * sixth_w),
      (sixth_w, frame_w - sixth_w),
      (4 * sixth_w, frame_w),
  )
  found = []
  for origin_x, end_x in strips:
    crop = frame[:, origin_x:end_x]
    results = pose.process(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    if not results.pose_landmarks:
      continue
    landmarks = results.pose_landmarks
    crop_h, crop_w = crop.shape[:2]
    _shift_to_frame(
        landmarks, origin_x, 0, crop_w, crop_h, frame_w, frame_h
    )
    score = _pose_score(landmarks)
    bbox = _bbox_of_landmarks(landmarks, frame_w, frame_h)
    if score < 0.5 or bbox is None or bbox[3] < min_box_ratio * frame_h:
      continue
    found.append({"landmarks": landmarks, "bbox": bbox, "score": score})

  # The same player is often seen by two neighbouring strips; keep the
  # best-scoring detection of each distinct person.
  deduped = []
  for candidate in sorted(found, key=lambda item: -item["score"]):
    if all(
        _box_iou(candidate["bbox"], other["bbox"]) < 0.35
        for other in deduped
    ):
      deduped.append(candidate)
  return deduped


def _cluster_candidates_into_persons(candidates, frame_w, frame_h):
  """Group sampled-frame candidates into persons, by person identity.

  Clustering keys, strongest first:
  1. **OSNet person embeddings** (``PERSON_REID_SIMILARITY``, single-link):
     apparent size and feet position are *camera* cues — the same player
     walking toward the camera doubles in size and moves their feet down
     the frame, which a depth-signature cluster wrongly splits into a
     second person (measured on the real match: the near end-of-video
     closeup was offered as a different player from the same person's far
     snapshots). The embedding is a person signature and survives all of
     that; same-player pairs measured 0.47–0.95 across that footage.
  2. **Depth signature** (re-ID unavailable): apparent sizes close (height
     ratio ≤ 2.2) AND feet at a similar depth (bottom-y within 0.25 of the
     frame) — the old heuristic, kept only as the no-weights fallback.
  Singles has at most two persons on court, so an over-split is folded into
  the nearest surviving cluster.
  """
  reidentifier = get_reidentifier()

  # Single-link agglomerative over a small set (≤ max_samples candidates):
  # a candidate joins a cluster when ANY member's embedding matches (cosine
  # ≥ PERSON_REID_SIMILARITY). Comparing against only a cluster's first
  # member left genuine same-person links unmerged (measured: a candidate
  # scoring 0.36 against the anchor but 0.54 against another member).
  clusters = []
  for candidate in candidates:
    candidate_embedding = candidate.get("embedding")
    best_cluster = None
    best_similarity = 0.0
    if reidentifier is not None and candidate_embedding is not None:
      for cluster in clusters:
        similarity = max(
            (
                reidentifier.similarity(
                    candidate_embedding, member.get("embedding")
                )
                or 0.0
            )
            for member in cluster["candidates"]
        )
        if similarity > best_similarity:
          best_similarity = similarity
          best_cluster = cluster
      if best_cluster is not None and best_similarity >= PERSON_REID_SIMILARITY:
        best_cluster["candidates"].append(candidate)
        continue
    if reidentifier is None:
      # Depth-signature fallback (re-ID unavailable): same person iff
      # apparent sizes are close AND feet sit at a similar depth.
      x, y, w, h = candidate["bbox"]
      height, bottom = h / frame_h, (y + h) / frame_h
      for cluster in clusters:
        ratio = (
            max(height, cluster["height"])
            / max(min(height, cluster["height"]), 1e-6)
        )
        if ratio <= 2.2 and abs(bottom - cluster["bottom"]) <= 0.25:
          cluster["candidates"].append(candidate)
          break
      else:
        clusters.append({
            "height": height,
            "bottom": bottom,
            "candidates": [candidate],
        })
      continue
    x, y, w, h = candidate["bbox"]
    clusters.append({
        "height": h / frame_h,
        "bottom": (y + h) / frame_h,
        "candidates": [candidate],
    })

  if len(clusters) > 2:
    # Fold the over-split clusters into the nearest survivor (singles).
    clusters.sort(key=lambda cluster: -len(cluster["candidates"]))
    survivors = clusters[:2]
    for cluster in clusters[2:]:
      x, y, w, h = cluster["candidates"][0]["bbox"]
      bottom = (y + h) / frame_h
      nearest = min(
          survivors,
          key=lambda other: abs(other["bottom"] - bottom),
      )
      nearest["candidates"].extend(cluster["candidates"])
    clusters = survivors
  return clusters


_PORTRAIT_CONTEXT = 0.25  # bbox fraction added per side for picker portraits
_PORTRAIT_MIN_WIDTH = 420  # upscale small portraits so distant players show


def _padded_crop_rgb(frame, bbox, context=_PORTRAIT_CONTEXT):
  """The bbox crop plus surrounding context, clamped into the frame.

  The pose bbox is tight around the landmarks, so a portrait cut at the bbox
  clips limbs and racket at the edges (the student's report) — context is
  added per side for display only; descriptors and embeddings stay on the
  tight crop, where they were calibrated.
  """
  x, y, w, h = bbox
  frame_h, frame_w = frame.shape[:2]
  pad_x, pad_y = int(w * context), int(h * context)
  x0, y0 = max(0, x - pad_x), max(0, y - pad_y)
  x1, y1 = min(frame_w, x + w + pad_x), min(frame_h, y + h + pad_y)
  return cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)


def _person_record(label, best, frame_w, frame_h):
  """Build one picker person record from a sampled candidate.

  ``best`` carries the tight ``crop_rgb`` (descriptors/embeddings), a
  context-padded ``pad_crop_rgb`` (the portrait), the bbox, landmarks, pose
  score, and source frame number.
  """
  x, y, w, h = best["bbox"]
  # Draw in RGB: green for A, orange for B.
  color = (80, 200, 90) if label == "A" else (240, 150, 60)
  portrait = cv2.cvtColor(best["pad_crop_rgb"], cv2.COLOR_RGB2BGR)
  upscale = min(3.0, _PORTRAIT_MIN_WIDTH / max(portrait.shape[1], 1))
  if upscale > 1.0:
    portrait = cv2.resize(
        portrait, None, fx=upscale, fy=upscale,
        interpolation=cv2.INTER_CUBIC,
    )
  portrait_h, portrait_w = portrait.shape[:2]
  cv2.rectangle(
      portrait, (2, 2), (portrait_w - 3, portrait_h - 3), color, 6,
  )
  cv2.putText(
      portrait, label, (12, 46),
      cv2.FONT_HERSHEY_SIMPLEX, 1.3, color, 4,
  )
  return {
      "label": label,
      "frame_number": best["frame_number"],
      "image_rgb": cv2.cvtColor(portrait, cv2.COLOR_BGR2RGB),
      "bbox": [x, y, w, h],
      "bbox_norm": [x / frame_w, y / frame_h, w / frame_w, h / frame_h],
      "score": round(best["score"], 3),
      # Shirt-color descriptor for appearance re-identification at
      # bootstrap (survives court-end swaps; position does not).
      "appearance": _appearance_descriptor(best["crop_rgb"]),
      # Body-shape ratios for the identical-kit fallback: depth-
      # invariant, so they survive the near/far change of an end swap.
      "proportions": _proportion_descriptor(best.get("landmarks")),
      # OSNet person embedding: identity from the person, not the shirt —
      # the strongest re-identification cue after a court-end swap.
      "embedding": best.get("embedding"),
  }


def find_player_candidates(video_path, max_samples=14):
  """Sample a video and return one clearest snapshot per detected person.

  Frames are sampled across the whole video (for a short practice clip that
  is simply its opening). Some camera framings never show both players in
  one frame (near/far singles footage), so the picker cannot come from a
  single snapshot: candidates from ALL sampled frames are clustered into
  persons (see ``_cluster_candidates_into_persons``), and each person gets
  their own clearest snapshot (largest box, then pose score — bigger crops
  make both the picker picture and the OSNet seed embedding usable).
  Returns None when no believable player is found; otherwise:
  {
    "persons": [
      {
        "label": "A",
        "frame_number": int,
        "image_rgb": np.ndarray,   # that person's snapshot frame, box drawn
        "bbox": [x, y, w, h], "bbox_norm": [x, y, w, h],
        "score": float,
        "appearance": ..., "proportions": ..., "embedding": ...,
      },
      ...
    ],
  }
  with persons ordered left to right by mean center-x and labelled A, B, ...
  """
  capture = cv2.VideoCapture(video_path)
  if not capture.isOpened():
    capture.release()
    return None
  fps = capture.get(cv2.CAP_PROP_FPS) or 30
  total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
  width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
  height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
  if total_frames <= 0 or width <= 0 or height <= 0:
    capture.release()
    return None

  sample_frames = sorted(
      set(
          int(round(offset))
          for offset in np.linspace(0, total_frames - 1, max_samples)
      )
  )
  pose = mp.solutions.pose.Pose(
      static_image_mode=True,
      model_complexity=1,
      min_detection_confidence=0.5,
  )
  # First pass: collect every candidate across all sampled frames — a
  # person may only ever be visible alone (no frame shows both players).
  # Each candidate carries its OSNet embedding: the person clustering below
  # runs on it (depth signatures — apparent size, feet position — are camera
  # cues and split the same player near vs far). All crops of the scan are
  # embedded in ONE batched forward pass (embed_crops) — per-crop model
  # calls are ~10-20x the cost at scan scale.
  reidentifier = get_reidentifier()
  all_candidates = []
  try:
    for frame_number in sample_frames:
      capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
      read_ok, frame = capture.read()
      if not read_ok:
        continue
      for candidate in scan_frame_for_players(frame, pose):
        x, y, w, h = candidate["bbox"]
        candidate["frame_number"] = frame_number
        candidate["crop_rgb"] = cv2.cvtColor(
            frame[y:y + h, x:x + w], cv2.COLOR_BGR2RGB
        )
        candidate["pad_crop_rgb"] = _padded_crop_rgb(frame, candidate["bbox"])
        all_candidates.append(candidate)
  finally:
    pose.close()

  if not all_candidates:
    capture.release()
    return None

  if reidentifier is not None:
    embeddings = reidentifier.embed_crops(
        [candidate["crop_rgb"] for candidate in all_candidates]
    )
    for candidate, embedding in zip(all_candidates, embeddings):
      candidate["embedding"] = embedding

  clusters = _cluster_candidates_into_persons(all_candidates, width, height)
  # Left-to-right by mean center-x keeps the label order stable.
  def mean_center_x(cluster):
    return sum(
        c["bbox"][0] + c["bbox"][2] / 2 for c in cluster["candidates"]
    ) / len(cluster["candidates"])

  clusters.sort(key=mean_center_x)

  persons = []
  for index, cluster in enumerate(clusters):
    # Each person's snapshot: their clearest crop (largest box, then pose
    # score) — best for both the picker picture and the OSNet seed.
    best = max(
        cluster["candidates"],
        key=lambda c: (c["bbox"][3], c["score"]),
    )
    label = chr(ord("A") + index)
    record = _person_record(label, best, width, height)
    # Every cluster member's embedding, so a later serve-moment scan can
    # tell a genuinely new person from this one even when their best
    # snapshot is a closeup (closeup-vs-far same-person pairs measured as
    # low as 0.42 against a single snapshot, 0.6+ against some member).
    record["member_embeddings"] = [
        c["embedding"]
        for c in cluster["candidates"]
        if c.get("embedding") is not None
    ]
    persons.append(record)
  capture.release()
  return {"persons": persons}


def extend_scan_with_serve_moments(video_path, scan, rallies,
                                    max_moments=10,
                                    probe_offsets=(2, 15, 30, 45, 60)):
  """Rebuild the picker with BOTH players, from a both-players serve frame.

  Singles: both players stand ready at a serve, so a rally's opening window
  is where the opponent — pose-undetectable across the picker's evenly
  spaced grid for the rest of the match (measured on the real match: every
  grid frame surfaced exactly one figure) — surfaces beside the picked
  player. A frame with **two simultaneous candidates** is by construction
  two different people: that is the ground truth the person clustering
  cannot supply from distant, moments-apart single-figure crops (single-link
  embedding similarity chained both real players into one cluster there,
  which is why the picker offered one image while a second player waited in
  the serve windows).

  Rally starts are known only after a first analysis (the extraction's
  segmentation already paid for them), so this runs once per (scan, rally
  set) then: around each of up to ``max_moments`` rally starts, frames are
  read sequentially (one seek per rally; `grab()` between probes) and
  strip-scanned; the two crops of the best two-figure frame are embedded in
  ONE batched pass. Labels: the candidate matching the existing person's
  member embeddings better keeps "A" (relative only — labels are cosmetic,
  the portraits are the ground truth). Returns a scan whose ``persons`` are
  the two records from that frame, or the given scan unchanged when no
  two-figure frame exists (then the picker honestly says one player was
  detectable).
  """
  persons = list((scan or {}).get("persons") or [])
  if len(persons) >= 2 or not rallies:
    return scan
  reidentifier = get_reidentifier()
  if reidentifier is None:
    return scan
  known_members = [
      member
      for person in persons
      for member in (
          [person.get("embedding")]
          + [m for m in (person.get("member_embeddings") or []) if m is not None]
      )
      if member is not None
  ]

  capture = cv2.VideoCapture(video_path)
  if not capture.isOpened():
    capture.release()
    return scan
  width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
  height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
  pose = _shared_scan_pose()

  def clipped_to_edge(bbox):
    """A candidate touching the frame border is a partial figure, not a pick."""
    x, y, w, h = bbox
    margin_x, margin_y = width // 50, height // 50
    return (
        x <= margin_x
        or y <= margin_y
        or x + w >= width - margin_x
        or y + h >= height - margin_y
    )

  ordered = sorted(rallies, key=lambda rally: rally.get("start_frame") or 0)
  picks = ordered if len(ordered) <= max_moments else [
      ordered[offset]
      for offset in np.linspace(
          0, len(ordered) - 1, num=max_moments, dtype=int
      )
  ]

  two_figure_frames = []
  try:
    for rally in picks:
      start = int(rally.get("start_frame") or 0)
      capture.set(cv2.CAP_PROP_POS_FRAMES, start)
      advanced = 0
      for offset in probe_offsets:
        while advanced < offset:
          if not capture.grab():
            break
          advanced += 1
        read_ok, frame = capture.retrieve()
        if not read_ok:
          break
        clean = []
        for candidate in scan_frame_for_players(frame, pose):
          if clipped_to_edge(candidate["bbox"]):
            continue
          x, y, w, h = candidate["bbox"]
          candidate["frame_number"] = start + offset
          candidate["crop_rgb"] = cv2.cvtColor(
              frame[y:y + h, x:x + w], cv2.COLOR_BGR2RGB
          )
          candidate["pad_crop_rgb"] = _padded_crop_rgb(
              frame, candidate["bbox"]
          )
          clean.append(candidate)
        if len(clean) >= 2:
          two_figure_frames.append((start + offset, clean))
  finally:
    capture.release()

  if not two_figure_frames:
    return scan

  # The best two-figure frame: both detections confident, both figures
  # large enough to identify in a portrait.
  _, candidates = max(
      two_figure_frames,
      key=lambda item: (
          min(c["score"] for c in item[1]),
          min(c["bbox"][3] for c in item[1]),
      ),
  )
  two = sorted(candidates, key=lambda c: -c["score"])[:2]
  embeddings = reidentifier.embed_crops(
      [candidate["crop_rgb"] for candidate in two]
  )
  for candidate, embedding in zip(two, embeddings):
    candidate["embedding"] = embedding

  def known_similarity(embedding):
    if embedding is None or not known_members:
      return 0.0
    return max(
        (reidentifier.similarity(embedding, member) or 0.0)
        for member in known_members
    )

  pair = sorted(
      zip(two, embeddings),
      key=lambda item: (
          -known_similarity(item[1]),
          item[0]["bbox"][0] + item[0]["bbox"][2] / 2,
      ),
  )
  records = []
  for index, (candidate, embedding) in enumerate(pair):
    label = chr(ord("A") + index)
    record = _person_record(label, candidate, width, height)
    record["member_embeddings"] = (
        [embedding] if embedding is not None else []
    )
    records.append(record)
  return {**scan, "persons": records}


_SCAN_POSE = None


def _shared_scan_pose():
  """A stateless (static-image) Pose instance for full-frame strip scans.

  Strip scans (`_pick_near`, `_bootstrap`, `_reacquire_verified`) feed the
  detector several large, jumping crops in one frame. The tracking pose is
  in video mode: its temporal smoothing expects a stable scene, so those
  jumps pollute its state and degrade the very next windowed detection —
  measured on the sample clip, scans through the tracking pose turned
  single-frame misses into multi-frame loss cascades. The picker scan
  already uses a static-image instance for the same reason; scans share one
  lazily created instance of it here.
  """
  global _SCAN_POSE
  if _SCAN_POSE is None:
    _SCAN_POSE = mp.solutions.pose.Pose(
        static_image_mode=True,
        model_complexity=1,
        min_detection_confidence=0.5,
    )
  return _SCAN_POSE

