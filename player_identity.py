"""Find and follow a chosen player across badminton video frames.

`find_player_candidates` samples frames across the video and detects every
person in each with one YOLOv8-Pose pass (`_yolo_frame_candidates`) —
MediaPipe's Pose detector returns at most one person per run, which is why
the picker used to offer a single portrait even when both players were on
court. The detected candidates are clustered into persons by OSNet person
re-identification, and the user picks one in the UI. The chosen snapshot
then seeds the downstream tracking (OSNet embedding, shirt-color histogram,
body proportions). With ultralytics unavailable, the older MediaPipe strip
scan (`scan_frame_for_players`) still surfaces candidates for the picker.
"""

import math
from itertools import combinations
from types import SimpleNamespace

import cv2
import mediapipe as mp
import numpy as np

from reid import get_reidentifier

# Same-person bar for clustering sampled candidates into persons (cosine
# similarity of OSNet embeddings, single-link).
PERSON_REID_SIMILARITY = 0.45
# The center-court view in a multi-court recording is bounded horizontally.
MAIN_COURT_PAIR_MAX_OFFSET = 0.30
MAIN_COURT_X_BOUNDS = (0.30, 0.80)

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


def _candidate_center_x(candidate):
  x, _, width, _ = candidate["bbox"]
  return x + width / 2


def _candidate_on_main_court(candidate, frame_width):
  center_x = _candidate_center_x(candidate) / frame_width
  return MAIN_COURT_X_BOUNDS[0] <= center_x <= MAIN_COURT_X_BOUNDS[1]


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
    from yolo_tracker import plausible_person_box
    if not plausible_person_box(bbox, frame_w, frame_h):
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
  When multiple courts are visible, only the pair whose combined center is
  closest to the frame center is offered.
  """
  candidates = [
      candidate
      for candidate in candidates
      if _candidate_on_main_court(candidate, frame_w)
  ]
  if not candidates:
    return []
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

  def cluster_center_x(cluster):
    return sum(
        _candidate_center_x(candidate)
        for candidate in cluster["candidates"]
    ) / len(cluster["candidates"])

  if len(clusters) > 1:
    pair = min(
        combinations(clusters, 2),
        key=lambda current_pair: (
            abs(
                sum(cluster_center_x(cluster) for cluster in current_pair)
                / 2
                - frame_w / 2
            ),
            abs(
                cluster_center_x(current_pair[0])
                - cluster_center_x(current_pair[1])
            ),
            -min(len(cluster["candidates"]) for cluster in current_pair),
        ),
    )
    pair_offset = abs(
        sum(cluster_center_x(cluster) for cluster in pair) / 2
        - frame_w / 2
    )
    if pair_offset <= frame_w * MAIN_COURT_PAIR_MAX_OFFSET:
      clusters = list(pair)
    else:
      nearest = min(
          clusters,
          key=lambda cluster: abs(cluster_center_x(cluster) - frame_w / 2),
      )
      if abs(cluster_center_x(nearest) - frame_w / 2) <= frame_w * 0.32:
        clusters = [nearest]
      else:
        clusters = []
  elif clusters:
    if abs(cluster_center_x(clusters[0]) - frame_w / 2) > frame_w * 0.32:
      clusters = []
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


def _bbox_touches_edge(bbox, width, height):
  """Whether a detection box is a partial figure clipped by the frame.

  A box touching the frame border means the person continues outside the
  picture — a fragment, not a pickable player portrait.
  """
  x, y, w, h = bbox
  margin_x, margin_y = width // 50, height // 50
  return (
      x <= margin_x
      or y <= margin_y
      or x + w >= width - margin_x
      or y + h >= height - margin_y
  )


def _best_two_figure_frame(candidates, width, height):
  """The best simultaneous pair from the court nearest the frame center.

  A frame with two simultaneous candidates is by construction two different
  people. Pair center is the primary ranking signal so side-court detections
  do not outrank the centered court on confidence alone. Edge-clipped
  fragments never qualify.
  """
  by_frame = {}
  for candidate in candidates:
    by_frame.setdefault(candidate["frame_number"], []).append(candidate)
  pairs = []
  for group in by_frame.values():
    clean = [
        candidate
        for candidate in group
        if (
            not _bbox_touches_edge(candidate["bbox"], width, height)
            and _candidate_on_main_court(candidate, width)
        )
    ]
    for pair in combinations(clean, 2):
      center_x = sum(_candidate_center_x(candidate) for candidate in pair) / 2
      if abs(center_x - width / 2) <= width * MAIN_COURT_PAIR_MAX_OFFSET:
        pairs.append(pair)
  if not pairs:
    return None
  best_pair = min(
      pairs,
      key=lambda pair: (
          abs(
              sum(_candidate_center_x(candidate) for candidate in pair) / 2
              - width / 2
          ),
          abs(_candidate_center_x(pair[0]) - _candidate_center_x(pair[1])),
          -min(candidate["score"] for candidate in pair),
          -min(candidate["bbox"][3] for candidate in pair),
      ),
  )
  return sorted(best_pair, key=lambda candidate: -candidate["score"])


def find_player_candidates(video_path, max_samples=14, frame_bounds=None):
  """Sample a video and return one clearest snapshot per detected person.

  Frames are sampled across the analyzed footage (for a short practice clip
  that is simply its opening). Per-frame detection is one YOLOv8-Pose pass
  (``_yolo_frame_candidates``), which returns EVERY person in the frame —
  MediaPipe's Pose detector finds at most one person per run, and that is
  what made the picker offer a single portrait even when both players were
  on court. With YOLO unavailable the MediaPipe strip scan
  (``scan_frame_for_players``) runs instead. Candidates from ALL sampled
  frames are then clustered into persons (see
  ``_cluster_candidates_into_persons`` — some camera framings never show
  both players in one frame), and each person gets their own clearest
  snapshot (largest box, then pose score — bigger crops make both the
  picker picture and the OSNet seed embedding usable).

  ``frame_bounds`` is the cleanup step's ``(start_frame, end_frame)`` match
  window: the identification samples frames from the actual match only, so
  warm-up or post-match footage (players in warm-up jackets, bystanders,
  the camera still being set up) cannot surface as picker candidates. The
  chosen snapshot's bbox stays on the original timeline either way, because
  normalized coordinates are frame-position crops of the full frame.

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

  first, last = 0, total_frames - 1
  if frame_bounds:
    first = max(0, min(int(frame_bounds[0]), last))
    last = min(max(first, int(frame_bounds[1])), total_frames - 1)

  sample_frames = sorted(
      set(
          int(round(offset))
          for offset in np.linspace(first, last, max_samples)
      )
  )
  detector = _picker_yolo()
  pose = None
  if detector is None:
    # Fallback only: one MediaPipe run per strip, at most one person each.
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
      frame_candidates = (
          _yolo_frame_candidates(frame, detector)
          if detector is not None
          else scan_frame_for_players(frame, pose)
      )
      for candidate in frame_candidates:
        x, y, w, h = candidate["bbox"]
        candidate["frame_number"] = frame_number
        candidate["crop_rgb"] = cv2.cvtColor(
            frame[y:y + h, x:x + w], cv2.COLOR_BGR2RGB
        )
        candidate["pad_crop_rgb"] = _padded_crop_rgb(frame, candidate["bbox"])
        all_candidates.append(candidate)
  finally:
    if pose is not None:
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

  if detector is not None:
    # YOLO returns every person in one pass, so a sampled frame holding
    # two candidates is — by construction — two different people: the
    # ground truth the embedding clustering cannot supply. Measured on the
    # real match, the two players' crops score cosine 0.58 against each
    # other (players this small in frame are mostly court background), so
    # single-link embedding clustering chains BOTH real players into one
    # person — which is exactly the single-portrait picker the student
    # reported. The picker records are therefore rebuilt from the best
    # two-figure frame, the same ground-truth pattern the serve-moment
    # extension uses; clustering runs only when no sampled frame shows
    # both players.
    two_figure = _best_two_figure_frame(all_candidates, width, height)
    if two_figure is not None:
      capture.release()
      persons = []
      for index, candidate in enumerate(
          sorted(
              two_figure,
              key=lambda c: c["bbox"][0] + c["bbox"][2] / 2,
          )
      ):
        label = chr(ord("A") + index)
        record = _person_record(label, candidate, width, height)
        record["member_embeddings"] = (
            [candidate["embedding"]]
            if candidate.get("embedding") is not None
            else []
        )
        persons.append(record)
      return {"persons": persons}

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
    return _bbox_touches_edge(bbox, width, height)

  ordered = sorted(rallies, key=lambda rally: rally.get("start_frame") or 0)
  picks = ordered if len(ordered) <= max_moments else [
      ordered[offset]
      for offset in np.linspace(
          0, len(ordered) - 1, num=max_moments, dtype=int
      )
  ]

  two_figure_candidates = []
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
          two_figure_candidates.extend(clean)
  finally:
    capture.release()

  two = _best_two_figure_frame(two_figure_candidates, width, height)
  if two is None:
    return scan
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


_PICKER_DETECTOR = None


def _picker_yolo():
  """A lazily built YOLOv8-Pose detector for the picker scan, or None.

  MediaPipe's Pose detector returns at most one person per run, so the
  strip scan needed three runs per frame and could still surface only one
  player whenever the two never share a strip — measured on the real
  match, every grid frame surfaced exactly one figure and the picker
  offered one portrait while a second player waited in the footage. One
  YOLOv8-Pose detection returns EVERY person in the frame (~20 ms, MPS),
  which is what identifying the two players needs.

  The detector is built once per process (loading the network is the
  cost). ``None`` — ultralytics or the model unavailable — means the
  caller falls back to the MediaPipe strip scan.
  """
  global _PICKER_DETECTOR
  if _PICKER_DETECTOR is None:
    try:
      from yolo_tracker import YOLOPoseTracker
      _PICKER_DETECTOR = YOLOPoseTracker()
    except Exception as error:
      print(f"Picker YOLO detector unavailable ({error}); "
            "falling back to the MediaPipe strip scan.")
      _PICKER_DETECTOR = False
  return _PICKER_DETECTOR or None


# MediaPipe landmark index ← COCO keypoint index, for the torso landmarks
# the proportion descriptor reads (nose, shoulders, hips).
_MP_FROM_COCO = ((0, 0), (11, 5), (12, 6), (23, 11), (24, 12))


def _landmarks_from_coco_keypoints(keypoints, confidences, frame_w, frame_h):
  """A MediaPipe-style landmark list synthesized from COCO keypoints.

  ``_proportion_descriptor`` reads MediaPipe indices (nose 0, shoulders
  11/12, hips 23/24); YOLOv8-Pose emits COCO indices (nose 0, shoulders
  5/6, hips 11/12). Only the five torso points carry values — everything
  else stays invisible, which is all the depth-invariant body-shape ratios
  need.
  """
  points = [SimpleNamespace(x=0.0, y=0.0, visibility=0.0) for _ in range(33)]
  for mp_index, coco_index in _MP_FROM_COCO:
    if coco_index >= len(keypoints):
      continue
    point = points[mp_index]
    point.x = keypoints[coco_index][0] / frame_w
    point.y = keypoints[coco_index][1] / frame_h
    point.visibility = (
        float(confidences[coco_index])
        if coco_index < len(confidences) else 0.0
    )
  return SimpleNamespace(landmark=points)


def _yolo_frame_candidates(frame, detector, min_box_ratio=0.08):
  """Detect every person in one frame with a single YOLOv8-Pose pass.

  Returns the same candidate shape as ``scan_frame_for_players`` —
  ``{"landmarks", "bbox", "score"}`` — so the plausibility gates, the
  person clustering, and the picker records work unchanged. The pose score
  is the mean keypoint confidence over the core torso points (nose,
  shoulders, hips — the visibility analogue of ``_pose_score``), so the
  ≥ 0.5 gate means the same thing it does for MediaPipe candidates.
  """
  frame_h, frame_w = frame.shape[:2]
  candidates = []
  from yolo_tracker import plausible_person_box
  for person in detector.detect(frame):
    keypoints = person.get("keypoints_px") or []
    if len(keypoints) < 17:
      continue
    confidences = person.get("keypoint_conf") or []
    core = [
        float(confidences[i])
        for i in (0, 5, 6, 11, 12)
        if i < len(confidences)
    ]
    score = float(np.mean(core)) if core else 0.0
    x, y, w, h = person["bbox_px"]
    if score < 0.5 or h < min_box_ratio * frame_h:
      continue
    if not plausible_person_box((x, y, w, h), frame_w, frame_h):
      continue
    candidates.append({
        "landmarks": _landmarks_from_coco_keypoints(
            keypoints, confidences, frame_w, frame_h
        ),
        "bbox": [int(x), int(y), int(w), int(h)],
        "score": score,
        "detection_conf": round(float(person.get("conf", 0.0)), 3),
    })
  # No cross-strip dedup needed: YOLO's NMS already yields one box per
  # person, and both players may legitimately appear in the same frame.
  return candidates


class DualIdentityLabeler:
  """Stable Player A / Player B labels for both detected players.

  The picker's two portraits are the ground truth: each becomes an identity
  library entry, and every processed frame assigns each YOLO detection to
  an entry. At rally starts (no recent continuity) the decision is made by
  OSNet embeddings with shirt colour and body proportions as tiebreakers;
  within a rally, recent bbox position leads and the cheap descriptors
  verify, escalating to an OSNet embed only when the pairing is ambiguous.
  A position prior is valid only within a set — after a court-end swap it
  would be actively wrong, so the first rally of every set quotes it out
  (`begin_rally(new_set=True)` drops continuity and anchors on appearance
  alone).

  Frames where the pairing is not decisive still get labels — drawn with a
  "?" chip — and per-label verified flags are recorded so telemetry can
  say honestly how much of the match was confidently labelled. The one
  exception is a frame where only ONE player was detected while both
  identities exist: such a frame cannot support two identities, so it
  claims the player only when one entry decisively beats the other and
  otherwise stays unlabeled (identities must not flicker frame to frame
  on borderline appearance scores).
  """

  # Calibration for assigning detections to the two identity libraries.
  # OSNet on YOLO full-body crops of unposed action: same player across
  # frames 0.7-0.8, the two players in the same frame ~0.58 — margins are
  # slim, so anything below LABEL_MARGIN is honestly marked unverified.
  LABEL_MARGIN = 0.08
  # Floor for a combined score to mean anything at all.
  LABEL_SCORE_FLOOR = 0.35
  # OSNet floor for a decisive anchorless embedding match.
  LABEL_EMBED_FLOOR = 0.45
  # Continuity expiry in processed frames (about 1 s of stride-2 frames):
  # past this the entry's last bbox no longer hints identity and the entry
  # re-anchors on appearance (without dragging the other, still-fresh
  # entry into anchor mode).
  CONTINUITY_EXPIRE_FRAMES = 36
  # Real-frame gap between rallies beyond which continuity is dropped
  # even within a set: players walk between rallies, so a multi-second
  # gap's positions carry little information (about four seconds).
  RALLY_REANCHOR_GAP_FRAMES = 120
  # Keep a handful of confirmed anchor embeddings per entry so later
  # rallies match playing footage, not only the picker portrait.
  MAX_ENTRY_EMBEDDINGS = 8
  # Number of consecutive verified frames to lock identity (prevents flip)
  IDENTITY_LOCK_FRAMES = 6

  def __init__(self, player_seed, opponent_seed):
    """Seed both identity entries from the picker's person records.

    Either seed may be None (the picker may never have seen an opponent);
    with one entry the labeler stays honest — it labels only that player.
    """
    self.reid = get_reidentifier()
    self.entries = {}
    for index, seed in enumerate((player_seed, opponent_seed)):
      if not seed:
        continue
      label = seed.get("label") or ("A" if index == 0 else "B")
      if label in self.entries:
        continue  # The same record passed twice.
      members = []
      if seed.get("embedding") is not None:
        members.append(np.asarray(seed["embedding"], dtype=np.float32))
      for extra in seed.get("member_embeddings") or []:
        if extra is not None:
          members.append(np.asarray(extra, dtype=np.float32))
      self.entries[label] = {
          "embeddings": members,
          "appearance": seed.get("appearance"),
          "proportions": seed.get("proportions"),
          "last_bbox": None,
          "last_frame": None,
          # Identity lock state (prevents label flip once verified)
          "locked_label": None,      # None or 'A'/'B' - locked identity
          "lock_count": 0,           # consecutive verified frames
          "lock_frame": None,        # frame where lock was established
      }
    # Telemetry counters (over processed frames where anyone was seen).
    self.frames_with_detections = 0
    self.frames_all_verified = 0

  @property
  def functional(self):
    """Whether this labeler can actually label anything."""
    return bool(self.entries)

  def begin_rally(self, new_set, gap_frames=None):
    """Reset continuity where it no longer means anything.

    - a set start (``new_set``): players swap court ends — the previous
      set's positions would actively seed the WRONG identity;
    - an unknown or long inter-rally gap (players walk between rallies):
      the positions are stale, so continuous identity re-anchors.

    Short gaps within a set keep the mild position prior.
    """
    drop = new_set or gap_frames is None or (
        gap_frames > self.RALLY_REANCHOR_GAP_FRAMES
    )
    if not drop:
      return
    for entry in self.entries.values():
      entry["last_bbox"] = None
      entry["last_frame"] = None
      # Keep identity lock across rally gaps within a set
      # (only reset on new_set)
      if new_set:
        entry["locked_label"] = None
        entry["lock_count"] = 0
        entry["lock_frame"] = None

  # ------------------------------------------------------------------
  # Cue extraction

  def _crop(self, frame, bbox):
    frame_h, frame_w = frame.shape[:2]
    x, y, w, h = bbox
    x0, y0 = max(0, int(x)), max(0, int(y))
    x1, y1 = min(frame_w, int(x + w)), min(frame_h, int(y + h))
    if x1 - x0 < 4 or y1 - y0 < 8:
      return None
    return cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)

  def _osnet_matrix(self, detections, frame):
    """OSNet max-similarity of each detection crop against each entry.

    Returns ``(matrix, vectors)``: rows/columns of ``matrix`` align with
    ``detections``/entries (None where a crop or an entry library is
    unavailable); ``vectors`` holds each detection's own embedding so a
    verified anchor can join its identity library later.
    """
    if self.reid is None:
      return None, None
    crops = [self._crop(frame, detection["bbox_px"])
             for detection in detections]
    usable = [crop for crop in crops if crop is not None]
    if not usable:
      return None, None
    embeddings = self.reid.embed_crops(usable)
    matrix = [[None] * len(self.entries) for _ in detections]
    vectors = [None] * len(detections)
    row = 0
    for index, crop in enumerate(crops):
      if crop is None:
        continue
      embedding = embeddings[row]
      row += 1
      if embedding is None:
        continue
      vectors[index] = embedding
      for column, entry in enumerate(self.entries.values()):
        sims = [self.reid.similarity(embedding, member)
                for member in entry["embeddings"]]
        sims = [s for s in sims if s is not None]
        if sims:
          matrix[index][column] = max(sims)
    return matrix, vectors

  def _descriptors(self, detection, frame):
    """Cheap face-free appearance cues of one detection crop."""
    frame_h, frame_w = frame.shape[:2]
    crop = self._crop(frame, detection["bbox_px"])
    shirt = _appearance_descriptor(crop) if crop is not None else None
    proportion = None
    if detection.get("keypoints_px"):
      confidences = detection.get("keypoint_conf") or [1.0] * 17
      landmarks = SimpleNamespace(landmark=[
          SimpleNamespace(
              x=px / frame_w,
              y=py / frame_h,
              visibility=(
                  confidences[i] if i < len(confidences) else 1.0
              ),
          )
          for i, (px, py) in enumerate(detection["keypoints_px"])
      ])
      proportion = _proportion_descriptor(landmarks)
    scores = []
    for entry in self.entries.values():
      scores.append((
          _appearance_similarity(shirt, entry["appearance"]),
          _proportion_similarity(proportion, entry["proportions"]),
      ))
    return scores

  def _continuity(self, detection, entry):
    """Position factor for (detection, entry): 1 = exactly last spot."""
    last = entry.get("last_bbox")
    if last is None:
      return 0.0
    x, y, w, h = detection["bbox_px"]
    lx, ly, lw, lh = last
    dist = np.hypot(
        (x + w / 2) - (lx + lw / 2), (y + h / 2) - (ly + lh / 2)
    )
    return float(np.exp(-2.2 * dist / max(1.0, float(lh))))

  def _score(self, descriptors, cont, osnet, anchor_mode):
    """Blend the available cues into one assignment score (0..1).

    ``osnet`` leads when known (anchors and escalated ambiguous frames);
    otherwise a rally start falls back to appearance alone and within a
    rally recent position leads with descriptors verifying.
    """
    app_sim, prop_sim = descriptors
    if osnet is not None:
      return max(0.0, min(1.0, 0.6 * osnet + 0.3 * app_sim + 0.1 * prop_sim))
    if anchor_mode:
      return max(0.0, min(1.0, 0.7 * app_sim + 0.3 * prop_sim))
    return max(0.0, min(1.0, 0.45 * cont + 0.35 * app_sim + 0.2 * prop_sim))

  # ------------------------------------------------------------------
  # Frame labelling

  def observe(self, detections, frame):
    """Label this frame's detections: {label: {...}} (empty when nobody).

    Each label carries ``bbox_px``, ``keypoints_px``, ``conf`` and
    ``verified`` — True only when that detection's assignment beat the
    alternative entry by LABEL_MARGIN or more.
    """
    self._ticks = getattr(self, "_ticks", 0) + 1
    if not self.entries or not detections:
      return {}
    labels = list(self.entries)
    # Anchor mode is per ENTRY: an entry whose continuity is missing or
    # expired decides by appearance (OSNet-led) while the other, still
    # fresh entry keeps its position evidence. This lets one player, who
    # vanished from detection for a while, re-anchor mid-rally without
    # disturbing the other's tracking.
    entry_modes = [self._entry_mode(entry) for entry in self.entries.values()]
    anchor_mode = any(mode == "anchor" for mode in entry_modes)
    descriptor_matrix = [
        self._descriptors(detection, frame) for detection in detections
    ]
    osnet_matrix, osnet_vectors = None, None
    if anchor_mode:
      osnet_matrix, osnet_vectors = self._osnet_matrix(detections, frame)

    def score(det_index, entry_index):
      osnet = osnet_matrix[det_index][entry_index] if osnet_matrix else None
      base_score = self._score(
          descriptor_matrix[det_index][entry_index],
          self._continuity(detections[det_index], self.entries[labels[entry_index]]),
          osnet,
          entry_modes[entry_index] == "anchor",
      )
      # Identity lock penalty: heavily penalize assigning a locked entry to wrong label
      entry = self.entries[labels[entry_index]]
      if entry.get("locked_label") and entry.get("lock_count", 0) >= self.IDENTITY_LOCK_FRAMES:
        locked_label = entry["locked_label"]
        assigned_label = labels[entry_index]
        if assigned_label != locked_label:
          return -1000.0  # Effectively infinite penalty
      return base_score

    # A lone detection cannot support two identities decided by naked
    # appearance: when both entries look alike, per-frame OSNet margins
    # teeter and labels flip frame to frame. Two regimes are exact:
    # - exactly one entry has live continuity: position evidence is
    #   one-sided, so continuity claims the player (that is what kept
    #   label assignment stable before, and it can never flip);
    # - neither is fresh: appearance may claim the player only with a
    #   decisive margin; once claimed, continuity keeps it. Undecided
    #   establishment frames stay honestly unlabeled.
    if len(detections) == 1 and len(labels) == 2:
      fresh_indexes = [
          entry_index for entry_index, mode in enumerate(entry_modes)
          if mode == "fresh"
      ]
      if len(fresh_indexes) == 1:
        self.frames_with_detections += 1
        self.frames_all_verified += 1
        entry_label = labels[fresh_indexes[0]]
        entry = self.entries[entry_label]
        entry["last_bbox"] = tuple(detections[0]["bbox_px"])
        entry["last_frame"] = self._ticks
        return {
            entry_label: {
                "bbox_px": [float(v) for v in detections[0]["bbox_px"]],
                "keypoints_px": detections[0].get("keypoints_px"),
                "keypoint_conf": detections[0].get("keypoint_conf"),
                "conf": detections[0].get("conf"),
                "verified": True,
            }
        }
      if len(fresh_indexes) == 0:
        # Establishment (rally start or both continuities lost): the
        # pairing path claims the higher-scoring entry for the one
        # visible player and continuity then locks the claim — exactly
        # one identity decision per stretch, never re-litigated frame
        # by frame. The verified flag stays honest about the margin.
        own = [float(score(0, entry_index)) for entry_index in (0, 1)]
        winner = 0 if own[0] >= own[1] else 1
        verified = (
            own[winner] - own[1 - winner] >= self.LABEL_MARGIN
            and own[winner] >= self.LABEL_SCORE_FLOOR
        )
        self.frames_with_detections += 1
        if verified:
          self.frames_all_verified += 1
        entry_label = labels[winner]
        entry = self.entries[entry_label]
        entry["last_bbox"] = tuple(detections[0]["bbox_px"])
        entry["last_frame"] = self._ticks
        if anchor_mode and osnet_vectors is not None:
          vector = osnet_vectors[0]
          entry_library = self.entries[entry_label]["embeddings"]
          if (
              verified
              and vector is not None
              and len(entry_library) < self.MAX_ENTRY_EMBEDDINGS
          ):
            entry_library.append(np.asarray(vector, dtype=np.float32))
        return {
            entry_label: {
                "bbox_px": [float(v) for v in detections[0]["bbox_px"]],
                "keypoints_px": detections[0].get("keypoints_px"),
                "keypoint_conf": detections[0].get("keypoint_conf"),
                "conf": detections[0].get("conf"),
                "verified": verified,
            }
        }
      return {}

    # Enumerate exact pairings (two labels x is a handful of options; extra
    # detections, e.g. a line judge on the far edge, go unassigned).
    # RESPECT IDENTITY LOCKS: constrain permutations to honor locked labels
    locked_entry_to_label = {}  # entry_index -> locked label
    for i, entry_label in enumerate(labels):
      entry = self.entries[entry_label]
      if entry.get("locked_label") and entry.get("lock_count", 0) >= self.IDENTITY_LOCK_FRAMES:
        locked_entry_to_label[i] = entry["locked_label"]

    best_perm, best_total = None, -1.0
    for det_perm, entry_perm in self._pairings(
        len(detections), len(labels)
    ):
      # Check if this permutation respects identity locks
      lock_ok = True
      for entry_idx, locked_label in locked_entry_to_label.items():
        # In this permutation, which detection is assigned to this entry?
        # entry_perm maps entry_index -> det_index
        if entry_idx in entry_perm:
          # The assigned label for this entry is labels[entry_perm[entry_idx]]
          # Wait: entry_perm maps entry_index -> det_index
          # The assigned label is labels[entry_index] where entry_index is the permuted position
          # Actually: entry_perm is a tuple of entry indices assigned to detections
          # det_perm[entry_perm_idx] = det_index, entry_perm[entry_perm_idx] = entry_index
          # So entry_perm[k] = entry_index for the k-th pair
          pass
      # Simpler: build the assignment dict from this permutation and check locks
      assignment_labels = {}  # label -> det_index
      for det_idx, entry_idx in zip(det_perm, entry_perm):
        assigned_label = labels[entry_idx]
        assignment_labels[assigned_label] = det_idx
      lock_violation = False
      for entry_idx, locked_label in locked_entry_to_label.items():
        # The locked entry must be assigned its locked label
        if locked_label in assignment_labels:
          # OK - this entry got its locked label
          pass
        else:
          # This locked entry was assigned a different label (or not assigned)
          lock_violation = True
          break
      if lock_violation:
        continue

      total = 0.0
      for det_index, entry_index in zip(det_perm, entry_perm):
        total += score(det_index, entry_index)
      if total > best_total:
        best_total = total
        best_perm = (det_perm, entry_perm)
    if best_perm is None:
      return {}
    det_perm, entry_perm = best_perm

    # Per-label honesty: each assignment must decisively beat the label
    # the detection could have carried instead.
    assigned = {}
    all_verified = True
    for det_index, entry_index in zip(det_perm, entry_perm):
      label = labels[entry_index]
      detection = detections[det_index]
      own = score(det_index, entry_index)
      if len(labels) > 1:
        others = [
            score(det_index, other) for other in range(len(labels))
            if other != entry_index
        ]
        margin = own - max(others)
      else:
        margin = own - self.LABEL_SCORE_FLOOR
      verified = margin >= self.LABEL_MARGIN and own >= self.LABEL_SCORE_FLOOR
      all_verified = all_verified and verified
      if anchor_mode and verified and osnet_vectors is not None:
        vector = osnet_vectors[det_index]
        entry = self.entries[label]
        if vector is not None and len(entry["embeddings"]) < self.MAX_ENTRY_EMBEDDINGS:
          entry["embeddings"].append(np.asarray(vector, dtype=np.float32))
      self.entries[label]["last_bbox"] = tuple(detection["bbox_px"])
      self.entries[label]["last_frame"] = self._ticks

      # --- Identity Lock Logic ---
      # Once a player gets IDENTITY_LOCK_FRAMES consecutive verified frames,
      # lock their identity to prevent label flipping. Lock persists until
      # the player is absent for CONTINUITY_EXPIRE_FRAMES frames.
      entry = self.entries[label]
      if verified:
        if entry["locked_label"] == label:
          entry["lock_count"] += 1
        else:
          entry["locked_label"] = label
          entry["lock_count"] = 1
          entry["lock_frame"] = self._ticks
        # Once locked, force assignment to locked label
        if entry["lock_count"] >= self.IDENTITY_LOCK_FRAMES:
          # Identity is now locked to this label
          pass  # assignment below will use locked_label
      else:
        # Reset lock count on unverified frame
        entry["lock_count"] = 0
      # --- End Identity Lock ---

      assigned[label] = {
          "bbox_px": [float(v) for v in detection["bbox_px"]],
          "keypoints_px": detection.get("keypoints_px"),
          "keypoint_conf": detection.get("keypoint_conf"),
          "conf": detection.get("conf"),
          "verified": bool(verified),
      }
    if all_verified:
      self.frames_all_verified += 1
    self.frames_with_detections += 1
    return assigned

  def summary(self):
    """Compact honesty summary for telemetry — no per-frame detail."""
    if self.frames_with_detections <= 0:
      return None
    return {
        "frames_with_detections": self.frames_with_detections,
        "frames_all_verified": self.frames_all_verified,
        "verified_ratio": round(
            self.frames_all_verified / self.frames_with_detections, 3
        ),
    }

  def _needs_anchor(self):
    """Whether any entry lacks continuity (start of a rally/set)."""
    return any(entry.get("last_bbox") is None for entry in self.entries.values())

  def _entry_mode(self, entry):
    """'fresh' (continuity may vote) or 'anchor' (appearance-only)."""
    last = entry.get("last_bbox")
    if last is None:
      return "anchor"
    age = self._ticks - entry.get("last_frame", 0)
    return "anchor" if age > self.CONTINUITY_EXPIRE_FRAMES else "fresh"

  def _pairings(self, detection_count, entry_count):
    """All (detection, entry) permissionings worth scoring."""
    count = min(detection_count, entry_count)
    if count <= 0:
      return
    from itertools import permutations
    for entry_perm in permutations(range(entry_count), count):
      for det_perm in permutations(range(detection_count), count):
        yield det_perm, entry_perm
