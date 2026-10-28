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
# similarity of OSNet embeddings, single-link). Measured on real match
# footage: same-player pairs (including the same player near vs far from
# the camera) 0.47–0.95; below ~0.45 the pairs were different scenes or
# unresolvable crops.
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


class PlayerCropTracker:
  """Keep pose estimation locked on the ONE chosen player.

  Locked tracking runs the pose detector on moving crop windows around the
  player's last known position (a tight window first, then a wider one), so
  the detector sees mostly that player instead of whoever is most prominent
  in the full frame. A detection is adopted only when it passes all gates —
  centre within a drift limit of the predicted position, plausible apparent
  size, and a believable minimum height — anything else is treated as LOST,
  not adopted, because at those offsets the detector has usually locked onto
  another figure, and slow adoption of degrading detections walks the box
  onto someone else. While lost, reacquisition is first attempted near the
  last known position (brief occlusions); after a few failed frames it
  switches to identity-verified full-frame reacquisition — a strip scan that
  adopts a candidate only when the chosen player's appearance (shirt color,
  or separating body proportions when kits tie) confirms it — so a long
  occlusion or a fast run to another corner costs a few skipped frames
  instead of the rest of the rally. It still never adopts a figure the
  appearance evidence does not confirm, so it never switches to another
  person mid-rally.

  A fresh instance is created once per SET (match analysis groups rallies
  into sets, and players only switch court ends between sets): its
  bootstrap re-identifies the chosen player by shirt color — the "detect
  after they switch sides" moment. `relock` is then used at each rally start
  inside the set, continuity first (the carried position is the strongest
  prior) with appearance re-identification as fallback. In match mode
  (`absent_ok=False`) the chosen player is guaranteed on court at rally
  starts, so identification never skips a rally: when no candidate matches
  the shirt closely enough, the best color match is adopted anyway.
  """

  # Window sizes to try, in multiples of the tracked box.
  WINDOW_GROWS = (1.6, 3.0)
  # Adoption gates: detection centre within this fraction of the box size of
  # the predicted position, and box height within this ratio of the tracked
  # player's (apparent size changes slowly with a static camera). The ratio
  # is deliberately narrow: a candidate of very different apparent size —
  # typically the other player, nearer or farther from the camera — must be
  # rejected rather than adopted, or the analysis would switch players.
  # ``frame_stride`` scales the drift budget: strided analysis compares
  # positions across more real time, so per-step motion scales with the
  # stride while the gate stays per-frame-equivalent.
  DRIFT_FACTOR = 0.75
  SIZE_RATIO = (0.5, 1.8)
  MIN_POSE_SCORE = 0.4
  MIN_WINDOW_PIXELS = 96
  # A believable core-landmark box (nose..hips) is at least this tall; far
  # smaller detections are noise or partial figures, and adopting them lets
  # the tracker drift-decay onto whatever is near the last position.
  MIN_TRACK_HEIGHT = 0.08
  # Reacquisition: candidates this close (in box sizes) to the last known
  # position may be adopted, but only while the loss is brief — after
  # MAX_LOST_ATTEMPTS consecutive failed frames the chosen player is
  # declared gone from that spot and reacquisition widens from position to
  # identity (see _reacquire_verified) rather than stopping: measured on the
  # sample match, the old stop-after-3 behavior wrote off whole rallies even
  # though a full-frame scan still found the chosen player in ~60% of the
  # skipped frames (they had simply run out of the search window). Each
  # verified adoption re-anchors the box on evidence, so the old
  # island-hopping risk is bounded by the identity gate, not by giving up.
  REACQUIRE_FACTOR = 1.5
  MAX_LOST_ATTEMPTS = 3
  # After the blind window, the identity-verified full-frame scan runs every
  # REACQUIRE_SCAN_EVERY-th lost frame: the strip scan costs ~3 pose runs on
  # large crops, so scanning every lost frame would roughly triple the cost
  # of loss, while a one-frame delay in recovery is negligible coverage.
  REACQUIRE_SCAN_EVERY = 2
  # Mid-rally adoption by body proportions alone (identical kits) must clear
  # this absolute bar before it is trusted (measured on real footage: the
  # same player scores ~0.76, a different player ~0.2 — the bar sits at the
  # edge of the same-player distribution; below it, staying lost is honest).
  MIN_REACQUIRE_PROPORTION = 0.55
  # Bootstrap (finding the chosen player at a set's start) matches
  # candidates by shirt-color histogram similarity to the picked player's
  # snapshot patch: when players swap court ends between sets, the opponent
  # stands in the picked position, so position alone cannot identify the
  # chosen player — appearance can. Depth (apparent size) also changes
  # legitimately at a swap, so the bootstrap size gate is much wider than
  # the tracking gate. IDENTICAL KITS are the known weakness: when two
  # candidates match the shirt equally well, identification falls back
  # through body proportions (depth-invariant shape ratios, measured to
  # separate real players by about 3x their frame-to-frame noise) and
  # finally the positional prior — and the fallback actually used is
  # recorded as the set's ``identity_note`` ("shirt color",
  # "body proportions", "position guess") so the telemetry and UI can say
  # honestly when identity after a side switch was a guess. In match mode
  # (``absent_ok=False``) the chosen player is guaranteed on court at a
  # rally start, so identification never skips a rally: a weak match
  # adopts the best-scoring candidate anyway (the color ordering is the
  # best evidence available); in practice mode the player is declared
  # absent rather than adopting whoever happens to be on court.
  BOOTSTRAP_DISTANCE = 0.4
  BOOTSTRAP_SIZE_RATIO = (0.3, 3.5)
  MIN_BOOTSTRAP_SIMILARITY = 0.35
  APPEARANCE_AMBIGUITY_MARGIN = 0.08
  # Minimum appearance similarity required to adopt a candidate during
  # brief reacquisition (within a rally) — prevents locking onto the
  # opponent when the chosen player is off-camera. Measured: cross-player
  # shirt similarity ≤ 0.25, same-player ≥ 0.6.
  MIN_REACQUIRE_SIMILARITY = 0.35
  # How far the best and second-best proportion scores must differ before
  # body shape is trusted to break a shirt-color tie (measured on real
  # footage: same player ~0.76 vs different players ~0.2 similarity).
  PROPORTION_SEPARATION = 0.25
  # OSNet person re-identification: the strongest identity rung when both
  # players wear the same kit. A candidate is adopted by the re-ID model
  # only when its embedding similarity to the picked player's snapshot
  # clears the bar AND beats the runner-up by the margin (an ambiguous
  # near-tie defers to the shirt/proportions/position chain, which records
  # its own honest note). Calibrated on real match footage: same-player
  # pairs ~0.6-0.8, cross-player pairs ~0.2-0.45.
  MIN_REID_SIMILARITY = 0.55
  REID_AMBIGUITY_MARGIN = 0.05
  # A best candidate this far below the adopt bar is confidently NOT the
  # picked player. Adopting the best shirt match anyway would hand the
  # telemetry (and the annotated video) to the opponent after a side
  # switch — exactly the failure this rung exists to prevent — so the
  # tracker stays unlocked and the frames are skipped honestly, as
  # practice mode does on absence. Measured on real match footage with a
  # clean seed crop: cross-player pairs <= 0.29, same-player pairs >= 0.61,
  # so the reject bar sits clear of both.
  REID_REJECT_SIMILARITY = 0.40

  def __init__(
      self,
      pose,
      seed_bbox_norm,
      seed_appearance=None,
      seed_proportions=None,
      absent_ok=True,
      frame_stride=1,
      seed_embedding=None,
  ):
    x, y, w, h = seed_bbox_norm
    self.pose = pose
    self.box = [x, y, x + w, y + h]  # normalized corners
    self.seed_center = (x + w / 2, y + h / 2)
    self.seed_height = max(h, 0.02)
    # The believable-person floor is seed-relative, never above the absolute
    # default: a fixed 8%-of-frame floor permanently rejects a legitimately
    # small (far-camera) player and every lunge-compressed pose beneath it,
    # and each rejection feeds the lost streak. Half the picked height is
    # still far below any standing pose of this player, so noise and partial
    # figures stay rejected.
    self.min_track_height = min(self.MIN_TRACK_HEIGHT, 0.5 * self.seed_height)
    self.seed_appearance = seed_appearance or None
    self.seed_proportions = seed_proportions or None
    # OSNet person embedding of the picked player's snapshot crop: identity
    # from the person (gait, build, posture), not the shirt — the first rung
    # tried at every bootstrap, ahead of the shirt-color fallback chain.
    self.seed_embedding = (
        seed_embedding if seed_embedding is not None else None
    )
    # In match mode (``absent_ok=False``) the chosen player is guaranteed to
    # be on court at a rally start, so identification never gives up on
    # them; in practice mode a declared absence is honest.
    self.absent_ok = absent_ok
    # Strided analysis compares positions across more real time, so the
    # per-step drift budget scales with the stride (see DRIFT_FACTOR).
    self.drift_factor = self.DRIFT_FACTOR * max(1, int(frame_stride))
    self.locked = False
    self.lost = 0
    # How the chosen player was identified at the set's start:
    # "re-identification model" (OSNet), "shirt color", "body
    # proportions", or "position guess" (identical kits), or "not
    # found". Honest, surfaced to the user rather than hidden.
    self.identity_note = None

  def track(self, frame):
    """Return the chosen player's full-frame landmarks, or None when absent.

    None means the chosen player could not be confirmed in this frame —
    the caller should skip the frame rather than analyze someone else.
    """
    if not self.locked:
      return self._bootstrap(frame)
    landmarks = self._search_window(frame)
    if landmarks is not None:
      self.lost = 0
      return landmarks
    self.lost += 1
    # Brief occlusion: try to re-find the chosen player near where they
    # were lost. Beyond that window, switch to identity-verified full-frame
    # reacquisition: a sustained loss used to stop the tracker for the rest
    # of the rally, writing off long stretches in which the player stayed
    # plainly visible elsewhere on court. The verified scan still never
    # adopts a figure the appearance evidence does not confirm, so it
    # cannot island-hop onto the other player.
    if self.lost <= self.MAX_LOST_ATTEMPTS:
      return self._reacquire(frame)
    return self._reacquire_verified(frame)

  def relock(self, frame):
    """Re-find the chosen player at a rally start, continuity first.

    Called at the first frame of each rally inside a set (where court ends
    do not change): plain windowed tracking is tried first — the carried
    position is the strongest prior — and only when that fails does the
    tracker re-identify by appearance. Within a set this keeps identity on
    continuity, paying the color-matching risk only where it is needed.

    If windowed tracking finds a candidate, verify it's actually the
    chosen player using appearance before adopting — prevents locking
    onto the opponent who happens to be in the expected position.
    """
    if not self.locked:
      return self._bootstrap(frame)
    landmarks = self._search_window(frame)
    if landmarks is not None:
      # Verify this is the chosen player using appearance
      if self.seed_appearance:
        x1, y1, x2, y2 = self.box
        frame_h, frame_w = frame.shape[:2]
        x = int(x1 * frame_w)
        y = int(y1 * frame_h)
        w = int((x2 - x1) * frame_w)
        h = int((y2 - y1) * frame_h)
        if w > 0 and h > 0:
          descriptor = _appearance_descriptor(
              frame[max(0, y):min(frame.shape[0], y + h), max(0, x):min(frame.shape[1], x + w)]
          )
          similarity = (
              _appearance_similarity(descriptor, self.seed_appearance)
              if descriptor
              else 0.0
          )
          if similarity < self.MIN_REACQUIRE_SIMILARITY:
            # Window found someone, but it's not our player — treat as lost
            landmarks = None
      if landmarks is not None:
        self.lost = 0
        return landmarks
    return self._bootstrap(frame, position_center=self._center())

  def _center(self):
    x1, y1, x2, y2 = self.box
    return (x1 + x2) / 2, (y1 + y2) / 2

  def _height(self):
    return max(self.box[3] - self.box[1], 0.02)

  def _adopt(self, bbox, frame_w, frame_h, landmarks):
    x, y, w, h = bbox
    # Clamp into the frame: landmarks of a partially visible player can
    # project outside it, and an off-frame box would point every windowed
    # search — and the relock prior — outside the court forever.
    x, y = max(0.0, x), max(0.0, y)
    w = max(1, min(w, frame_w - x))
    h = max(1, min(h, frame_h - y))
    self.box = [
        x / frame_w, y / frame_h,
        (x + w) / frame_w, (y + h) / frame_h,
    ]
    self.locked = True
    self.lost = 0
    return landmarks

  def _search_window(self, frame):
    """Detect in windows around the last position; adopt only plausible hits."""
    frame_h, frame_w = frame.shape[:2]
    cx, cy = self._center()
    box_w = max(self.box[2] - self.box[0], 0.03)
    box_h = self._height()
    low, high = self.SIZE_RATIO
    for grow in self.WINDOW_GROWS:
      window_w, window_h = box_w * grow, box_h * grow
      px = int(max(0, min(frame_w - 8, (cx - window_w / 2) * frame_w)))
      py = int(max(0, min(frame_h - 8, (cy - window_h / 2) * frame_h)))
      pw = int(max(
          self.MIN_WINDOW_PIXELS, min(frame_w - px, window_w * frame_w)
      ))
      ph = int(max(
          self.MIN_WINDOW_PIXELS, min(frame_h - py, window_h * frame_h)
      ))
      crop = frame[py:py + ph, px:px + pw]
      results = self.pose.process(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
      if not results.pose_landmarks:
        continue
      landmarks = results.pose_landmarks
      crop_h, crop_w = crop.shape[:2]
      _shift_to_frame(landmarks, px, py, crop_w, crop_h, frame_w, frame_h)
      if _pose_score(landmarks) < self.MIN_POSE_SCORE:
        continue
      bbox = _bbox_of_landmarks(landmarks, frame_w, frame_h)
      if bbox is None:
        continue
      x, y, w, h = bbox
      # Below the believable-person floor the detection is noise; adopting it
      # would let the box shrink-step its way onto another subject. The
      # floor is seed-relative (see __init__), so lunges and far-camera
      # players are not rejected as noise.
      if h / frame_h < self.min_track_height:
        continue
      found_cx, found_cy = (x + w / 2) / frame_w, (y + h / 2) / frame_h
      # Beyond this drift the window has likely locked onto the other
      # player: drop the frame instead of switching players.
      if (
          abs(found_cx - cx) > self.drift_factor * box_w
          or abs(found_cy - cy) > self.drift_factor * box_h
      ):
        continue
      if not (low <= (h / frame_h) / box_h <= high):
        continue
      # Verify this is actually the chosen player using appearance
      # before adopting. If appearance check fails, don't adopt.
      if self.seed_appearance:
        descriptor = _appearance_descriptor(
            self._patch_rgb(frame, bbox)
        )
        similarity = (
            _appearance_similarity(descriptor, self.seed_appearance)
            if descriptor
            else 0.0
        )
        if similarity < self.MIN_REACQUIRE_SIMILARITY:
          continue
      return self._adopt(bbox, frame_w, frame_h, landmarks)
    return None

  def _pick_near(self, frame, center, max_distance, height_ref):
    """Strip-scan and return the plausible candidate nearest a position."""
    frame_h, frame_w = frame.shape[:2]
    low, high = self.SIZE_RATIO
    best = None
    for candidate in scan_frame_for_players(
        frame, _shared_scan_pose(), min_box_ratio=self.min_track_height
    ):
      x, y, w, h = candidate["bbox"]
      candidate_cx = (x + w / 2) / frame_w
      candidate_cy = (y + h / 2) / frame_h
      distance = math.hypot(candidate_cx - center[0], candidate_cy - center[1])
      if distance > max_distance:
        continue
      if not (low <= (h / frame_h) / height_ref <= high):
        continue
      if best is None or distance < best[0]:
        best = (distance, candidate)
    return best[1] if best else None

  def _patch_rgb(self, frame, bbox):
    """Crop a pixel bbox out of a BGR frame as a small RGB patch."""
    frame_h, frame_w = frame.shape[:2]
    x, y, w, h = bbox
    x0, y0 = max(0, int(x)), max(0, int(y))
    x1 = min(frame_w, int(x + w))
    y1 = min(frame_h, int(y + h))
    if x1 - x0 < 4 or y1 - y0 < 8:
      return None
    return cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)

  def _distance_to_seed(self, candidate, frame_w, frame_h, center=None):
    """Normalized centre distance from a candidate bbox to a position prior."""
    x, y, w, h = candidate["bbox"]
    cx, cy = (x + w / 2) / frame_w, (y + h / 2) / frame_h
    reference = center or self.seed_center
    return math.hypot(cx - reference[0], cy - reference[1])

  def _bootstrap(self, frame, position_center=None):
    """Find the chosen player at a set's start; lock onto them.

    Identity is decided by a fallback chain, strongest first: OSNet person
    re-identification (embedding similarity to the picked snapshot —
    identity from the person, which separates even identically-dressed
    players), then shirt color, then body proportions (depth-invariant),
    then the positional prior. ``position_center`` overrides the prior
    (rally starts inside a set use the carried position, which beats the
    stale picked one). The step that actually resolved identity is
    recorded in ``identity_note`` so ambiguous guesses are never silent.

    The OSNet pass runs ONLY where identity is established from scratch —
    ``position_center is None``: the set-boundary bootstrap (players swap
    court ends between sets, so continuity means nothing there) and the
    unlocked retry at a later rally start after a set start that found
    nobody. The locked rally-start fallback (``position_center`` given,
    windowed continuity failed) skips it: court ends do not change inside
    a set, so the carried position is sound evidence and the shirt chain
    is enough — the frequent within-set path never pays the embedding
    cost (~0.1 s per candidate on CPU), which would otherwise run at
    most rally starts. Mid-rally reacquisition never embeds either
    (shirt + proportions only).
    """
    frame_h, frame_w = frame.shape[:2]
    prior = position_center or self.seed_center
    record_note = position_center is None
    reidentifier = get_reidentifier()
    use_reid = (
        position_center is None
        and reidentifier is not None
        and self.seed_embedding is not None
    )
    if use_reid or self.seed_appearance:
      low, high = self.BOOTSTRAP_SIZE_RATIO
      candidates = [
          candidate
          for candidate in scan_frame_for_players(
              frame, _shared_scan_pose()
          )
          if low <= (candidate["bbox"][3] / frame_h) / self.seed_height <= high
      ]
      if not candidates:
        if record_note:
          self.identity_note = "not found"
        return None

      # OSNet re-identification, the strongest rung: the candidate whose
      # person embedding matches the picked player's snapshot wins outright
      # — this is the step that survives identical kits and court-end
      # swaps. An ambiguous near-tie or a sub-bar score defers to the
      # shirt-color chain below, which records its own honest note.
      if use_reid:
        reid_scored = []
        for candidate in candidates:
          embedding = reidentifier.embed_crop(
              self._patch_rgb(frame, candidate["bbox"])
          )
          similarity = reidentifier.similarity(self.seed_embedding, embedding)
          reid_scored.append((
              similarity if similarity is not None else 0.0,
              candidate,
          ))
        reid_scored.sort(key=lambda item: -item[0])
        best_reid_similarity, best_reid = reid_scored[0]
        runner_up_margin = (
            best_reid_similarity - reid_scored[1][0]
            if len(reid_scored) > 1
            else self.REID_AMBIGUITY_MARGIN + 1.0
        )
        # At set boundaries (from-scratch bootstrap, position_center is None),
        # the positional prior is WRONG (points to opponent after side swap).
        # ONLY trust re-ID here. If ambiguous or sub-bar, return None and
        # retry next frame rather than falling back to shirt+position which
        # will reliably pick the opponent.
        from_scratch = position_center is None
        if (
            best_reid_similarity >= self.MIN_REID_SIMILARITY
            and runner_up_margin > self.REID_AMBIGUITY_MARGIN
        ):
          if record_note:
            self.identity_note = "re-identification model"
          return self._adopt(
              best_reid["bbox"], frame_w, frame_h, best_reid["landmarks"]
          )
        if best_reid_similarity < self.REID_REJECT_SIMILARITY or from_scratch:
          # Confidently not the picked player, OR from-scratch bootstrap
          # where positional prior is unreliable (set boundary side swap).
          # Analyzing the opponent anyway is the silent wrong-player failure;
          # skipping is honest. The next bootstrap retries.
          if record_note:
            self.identity_note = "not found"
          return None

      scored = []
      for candidate in candidates:
        descriptor = _appearance_descriptor(
            self._patch_rgb(frame, candidate["bbox"])
        )
        similarity = (
            _appearance_similarity(descriptor, self.seed_appearance)
            if descriptor
            else 0.0
        )
        scored.append((
            similarity,
            self._distance_to_seed(candidate, frame_w, frame_h, prior),
            candidate,
        ))
      scored.sort(key=lambda item: (-item[0], item[1]))
      best_similarity, _, best = scored[0]

      resolved = "shirt color"
      if (
          len(scored) > 1
          and best_similarity - scored[1][0] <= self.APPEARANCE_AMBIGUITY_MARGIN
      ):
        # Identical (or near-identical) kits: shirt color cannot tell the
        # players apart. Try body proportions — depth-invariant shape
        # ratios that survive the end swap.
        resolved = None
        if self.seed_proportions:
          proportion_scored = []
          for _, _, candidate in scored:
            descriptor = _proportion_descriptor(candidate.get("landmarks"))
            similarity = (
                _proportion_similarity(descriptor, self.seed_proportions)
                if descriptor
                else 0.0
            )
            proportion_scored.append((similarity, candidate))
          proportion_scored.sort(key=lambda item: (-item[0],))
          if (
              len(proportion_scored) > 1
              and proportion_scored[0][0] - proportion_scored[1][0]
              > self.PROPORTION_SEPARATION
          ):
            # Build differs enough to trust: adopt the shape match.
            best = proportion_scored[0][1]
            resolved = "body proportions"
        if resolved is None:
          # Same kit and similar build: fall back to the positional prior
          # and say so — after a side switch this points at the opponent,
          # so the note must not stay silent.
          best = min(scored, key=lambda item: item[1])[2]
          resolved = "position guess"
      if best_similarity < self.MIN_BOOTSTRAP_SIMILARITY and self.absent_ok:
        # Practice: nobody on court resembles the chosen player closely
        # enough, so declare them absent rather than adopting someone else.
        if record_note:
          self.identity_note = "not found"
        return None
      if record_note:
        self.identity_note = resolved
      return self._adopt(best["bbox"], frame_w, frame_h, best["landmarks"])

    candidate = self._pick_near(
        frame, prior, self.BOOTSTRAP_DISTANCE, self.seed_height
    )
    if candidate is None and not self.absent_ok:
      # No appearance and nothing near the prior: in match mode fall back
      # to the nearest plausible candidate rather than skipping the rally.
      candidate = self._pick_near(
          frame, prior, float("inf"), self.seed_height
      )
    if candidate is None:
      if record_note:
        self.identity_note = "not found"
      return None
    if record_note:
      self.identity_note = "shirt color" if self.seed_appearance else "position guess"
    return self._adopt(
        candidate["bbox"], frame_w, frame_h, candidate["landmarks"]
    )

  def _reacquire(self, frame):
    """Re-find the chosen player near where they were lost; never switch.

    If the chosen player has left the camera view entirely, this should
    return None so the frame is skipped rather than locking onto the
    opponent who happens to be in the expected area.
    """
    frame_h, frame_w = frame.shape[:2]
    box_w = max(self.box[2] - self.box[0], 0.03)
    reach = self.REACQUIRE_FACTOR * max(box_w, self._height())
    candidate = self._pick_near(frame, self._center(), reach, self._height())
    if candidate is None:
      return None
    # Verify this is actually the chosen player using appearance
    # before adopting. If appearance check fails, don't adopt anyone.
    if self.seed_appearance:
      descriptor = _appearance_descriptor(
          self._patch_rgb(frame, candidate["bbox"])
      )
      similarity = (
          _appearance_similarity(descriptor, self.seed_appearance)
          if descriptor
          else 0.0
      )
      if similarity < self.MIN_REACQUIRE_SIMILARITY:
        return None
    return self._adopt(
        candidate["bbox"], frame_w, frame_h, candidate["landmarks"]
    )

  def _reacquire_verified(self, frame):
    """Re-find the chosen player anywhere on court, by identity, while lost.

    Runs when the brief blind reacquisition window has passed (see
    MAX_LOST_ATTEMPTS): without it, a sustained occlusion — or a fast run to
    another corner, or a box that had drift-walked off-frame — wrote off the
    rest of the rally even though the player stayed plainly visible in most
    of the skipped frames. Adoption is identity-gated so it cannot
    island-hop: shirt color must clearly match the picked snapshot and not
    be ambiguous with another candidate; when kits tie, body proportions
    (depth-invariant build ratios) must separate the best match from the
    rest by more than their frame-to-frame noise. Anything weaker keeps the
    tracker lost — skipping frames is honest, switching players is not.
    """
    if self.lost % self.REACQUIRE_SCAN_EVERY:
      return None
    frame_h, frame_w = frame.shape[:2]
    low, high = self.BOOTSTRAP_SIZE_RATIO
    candidates = [
        candidate
        for candidate in scan_frame_for_players(
            frame, _shared_scan_pose(), min_box_ratio=self.min_track_height
        )
        if low <= (candidate["bbox"][3] / frame_h) / self.seed_height <= high
    ]
    if not candidates:
      return None
    scored = []
    for candidate in candidates:
      descriptor = _appearance_descriptor(
          self._patch_rgb(frame, candidate["bbox"])
      )
      similarity = (
          _appearance_similarity(descriptor, self.seed_appearance)
          if descriptor
          else 0.0
      )
      scored.append((similarity, candidate))
    scored.sort(key=lambda item: -item[0])
    best_similarity, best = scored[0]
    second_similarity = scored[1][0] if len(scored) > 1 else 0.0
    if (
        best_similarity >= self.MIN_BOOTSTRAP_SIMILARITY
        and best_similarity - second_similarity
        > self.APPEARANCE_AMBIGUITY_MARGIN
    ):
      # One candidate clearly wears the chosen player's kit: adopt.
      return self._adopt(best["bbox"], frame_w, frame_h, best["landmarks"])
    # Kits too close to call (identical kits, or lighting-weakened color):
    # body proportions must separate the best from the rest, or stay lost.
    if self.seed_proportions:
      proportion_scored = []
      for _, candidate in scored:
        descriptor = _proportion_descriptor(candidate.get("landmarks"))
        similarity = (
            _proportion_similarity(descriptor, self.seed_proportions)
            if descriptor
            else 0.0
        )
        proportion_scored.append((similarity, candidate))
      proportion_scored.sort(key=lambda item: -item[0])
      second = (
          proportion_scored[1][0] if len(proportion_scored) > 1 else 0.0
      )
      if (
          proportion_scored[0][0] >= self.MIN_REACQUIRE_PROPORTION
          and proportion_scored[0][0] - second > self.PROPORTION_SEPARATION
      ):
        return self._adopt(
            proportion_scored[0][1]["bbox"],
            frame_w,
            frame_h,
            proportion_scored[0][1]["landmarks"],
        )
    # Best candidate doesn't clearly match chosen player's appearance
    # (similarity < 0.35). This happens when the chosen player is off-court
    # and only the opponent is visible. Stay lost rather than switching.
    return None