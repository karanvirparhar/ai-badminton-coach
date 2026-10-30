"""Find match rallies and combine pose and shuttle data into match reports."""

import cv2
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from statistics import mean

import numpy as np

from biomechanics import calculate_angle, calculate_torsion
from court_homography import CourtHomography, build_homography_for_video, project_ankles_to_court
from court_tracker import CourtSpaceTracker
from player_tracking import DualIdentityLabeler
from shuttle_tracking import compact_summary, contact_metrics


def segment_match_rallies(
    video_path, motion_threshold=1.5, min_rally_duration_sec=2.0, stride=1,
    frame_bounds=None,
):
  """Scans a full match video and segments it into individual active rally chunks

  based on frame-to-frame pixel motion changes.

  ``stride`` skips frames with cheap `cap.grab()` calls, decoding only every
  stride-th frame for the diff. It defaults to **1** and should stay there:
  the motion score grows with the interval between compared frames, so any
  stride > 1 shifts the metric's scale — measured on the sample match, a
  stride of 3 pushed slow between-rally walking above the "active"
  threshold (quiet p95 ≈ 2.35 vs active p95 ≈ 1.91 score distributions),
  fragmenting 33 real rallies into 64 bogus ones. The parameter remains
  for experimentation; the safe segmentation speedup is none, because the
  decode is the cost and the diff needs adjacent frames.

  ``frame_bounds`` is an optional ``(start_frame, end_frame)``: the motion
  scan seeks straight to the start and stops at the end, so it decodes
  only the student's chosen window — trimming the recording's head or
  tail cuts the scan's decode one-for-one. Rally indices stay on the
  original video timeline (downstream decodes rally indices as stored).
  """
  cap = cv2.VideoCapture(video_path)
  if not cap.isOpened():
    cap.release()
    return []

  fps = cap.get(cv2.CAP_PROP_FPS)
  fps = fps if fps > 0 else 30
  # Seek straight into the window and stop at its end. Indices stay
  # absolute (the original timeline): every later stage decodes rally
  # indices as stored.
  total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
  first_frame = 0
  last_frame = max(0, total_frames - 1)
  if frame_bounds:
    first_frame = max(0, min(int(frame_bounds[0]), last_frame))
    last_frame = min(max(first_frame, int(frame_bounds[1])), last_frame)
  stride = max(1, int(stride))
  rallies = []
  in_rally = False
  rally_start_frame = 0
  quiet_samples = 0
  gap_tolerance_sec = 1.5
  # Same 1.5 s pause tolerance, counted in decoded samples.
  gap_tolerance_samples = max(1, round(fps * gap_tolerance_sec / stride))

  try:
    # Seek alignment, measured on this build (OpenCV/FFmpeg mp4 demuxer):
    # after set(POS_FRAMES, n) the NEXT grab lands on frame n+1. So to
    # lay the first comparison on the window's first frame — diffing
    # first_frame against first_frame - 1, exactly as the full-video
    # scan does — ask the seek for first_frame - 2: the initial read
    # returns first_frame - 1, and the loop's first retrieval delivers
    # first_frame under its own label. Asking for first_frame itself
    # shifted every stored rally index a frame off the real one.
    if first_frame >= 2:
      cap.set(cv2.CAP_PROP_POS_FRAMES, first_frame - 2)
    ret, prev_frame = cap.read()
    if not ret:
      return []

    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    prev_gray = cv2.resize(prev_gray, (320, 180))
    # The loop labels each grab's frame: with the tuned seek the first
    # delivered frame is first_frame itself (first_frame - 1 went into
    # prev above), so the index starts one behind the label. For an
    # unbounded window (first_frame == 0) prev IS frame 0 and diffs
    # start at sample 1, as before.
    frame_idx = first_frame - 1 if first_frame >= 1 else 0
    last_decoded = frame_idx

    print("Scanning match video for rally boundaries...")
    while cap.isOpened():
      # grab() advances without the full decode; only every stride-th
      # frame pays for one.
      ret = cap.grab()
      if not ret:
        break
      frame_idx += 1
      if frame_idx > last_frame:
        break
      if frame_idx % stride:
        continue
      ret, frame = cap.retrieve()
      if not ret:
        break
      last_decoded = frame_idx

      gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
      gray = cv2.resize(gray, (320, 180))
      # Large average pixel changes suggest play; a quiet gap marks a rally break.
      motion_score = cv2.absdiff(gray, prev_gray).mean()
      prev_gray = gray

      if motion_score > motion_threshold:
        if not in_rally:
          in_rally = True
          rally_start_frame = frame_idx
        quiet_samples = 0
      elif in_rally:
        quiet_samples += 1
        if quiet_samples > gap_tolerance_samples:
          rally_end_frame = frame_idx - quiet_samples * stride
          rally_duration = (rally_end_frame - rally_start_frame) / fps
          if rally_duration >= min_rally_duration_sec:
            rallies.append({
                "rally_id": len(rallies) + 1,
                "start_frame": rally_start_frame,
                "end_frame": rally_end_frame,
                "duration_sec": round(rally_duration, 2),
            })
          in_rally = False

    if in_rally:
      # End on the last decoded sample (e.g. the window's last frame when
      # the scan is bounded and play runs to the boundary).
      rally_duration = (last_decoded - rally_start_frame) / fps
      if rally_duration >= min_rally_duration_sec:
        rallies.append({
            "rally_id": len(rallies) + 1,
            "start_frame": rally_start_frame,
            "end_frame": last_decoded,
            "duration_sec": round(rally_duration, 2),
        })
  finally:
    cap.release()

  return rallies


def group_rallies_into_sets(rallies, fps, set_break_gap_sec=60.0):
  """Annotate rallies with ``set_id`` values, using long quiet gaps as breaks.

  Players retrieve the shuttle and serve again within seconds between
  rallies, but rest for about two minutes between sets — and switch court
  ends at that break. A quiet gap longer than ``set_break_gap_sec`` seconds
  is therefore treated as a set boundary: rallies after it belong to a new
  set. Rallies are annotated in place and the sets are returned as a list of
  ``{"set_id", "rallies", "start_frame", "end_frame"}`` dicts.
  """
  set_id = 1
  previous_end = None
  for rally in rallies:
    if previous_end is not None:
      gap_sec = (rally["start_frame"] - previous_end) / fps
      if gap_sec >= set_break_gap_sec:
        set_id += 1
    rally["set_id"] = set_id
    previous_end = max(previous_end or 0, rally["end_frame"])

  sets = []
  current = None
  for rally in rallies:
    if current is None or rally["set_id"] != current["set_id"]:
      current = {
          "set_id": rally["set_id"],
          "rallies": [],
          "start_frame": rally["start_frame"],
          "end_frame": rally["end_frame"],
      }
      sets.append(current)
    current["rallies"].append(rally)
    current["end_frame"] = max(current["end_frame"], rally["end_frame"])
  return sets


def _concatenate_annotated_rallies(annotated_segments, video_width, video_height, fps):
  """Concatenate per-rally annotated videos into a single output."""
  if not annotated_segments:
    return None

  scale = min(1.0, 640 / max(video_width, video_height))
  output_size = (int(video_width * scale), int(video_height * scale))
  output_fps = max(1, round(fps / 5))

  output_file = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
  output_path = output_file.name
  output_file.close()

  writer = cv2.VideoWriter(
      output_path,
      cv2.VideoWriter_fourcc(*"avc1"),
      output_fps,
      output_size,
  )
  if not writer.isOpened():
    os.unlink(output_path)
    raise RuntimeError("Could not create concatenated annotated video.")

  try:
    for seg_path, segment in annotated_segments:
      cap = cv2.VideoCapture(seg_path)
      if not cap.isOpened():
        continue
      while True:
        read_ok, frame = cap.read()
        if not read_ok:
          break
        if scale < 1.0:
          frame = cv2.resize(frame, output_size, interpolation=cv2.INTER_AREA)
        writer.write(frame)
      cap.release()
      try:
        os.unlink(seg_path)
      except Exception:
        pass
  finally:
    writer.release()

  return output_path



# Per-player label colors for the annotated video (BGR, fixed across the
# whole match — the picker called the players A and B, the video keeps
# saying exactly that). A is warm amber, B is cool blue.
_LABEL_COLORS = {
    "A": (0, 190, 255),
    "B": (255, 170, 0),
}
_LABEL_FALLBACK_COLOR = (200, 200, 200)
# COCO-17 keypoint connections for drawing the chosen player's skeleton
# (face chain skipped: useful on a badminton court it is not).
_COCO_SKELETON = (
    (5, 6), (0, 5), (0, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
)
_MIN_SKELETON_CONF = 0.3


def _put_chip(frame, x, y, text, color, verified, font_scale, height_pad=6):
  """Draw one filled label chip with its top-left at (x, y), clamped in."""
  size, baseline = cv2.getTextSize(
      text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
  )
  frame_h, frame_w = frame.shape[:2]
  pad_x = max(4, int(font_scale * 6))
  box_w = size[0] + 2 * pad_x
  box_h = size[1] + baseline + height_pad
  x = max(0, min(int(x), frame_w - box_w))
  y = max(size[1] + baseline + 4, min(int(y), frame_h - 2))
  fill = tuple(int(c) for c in color) if verified else (110, 110, 110)
  cv2.rectangle(frame, (x, y - box_h), (x + box_w, y), fill, -1)
  cv2.putText(
      frame, text, (x + pad_x, y - baseline - height_pad // 2),
      cv2.FONT_HERSHEY_SIMPLEX, font_scale, (15, 15, 15), 1, cv2.LINE_AA,
  )


def _draw_labeled_players(frame, labels, scale=1.0, font_scale=0.5):
  """Draw identity labels for both players: box + chip per label.

  ``labels`` is the DualIdentityLabeler map ({label: {...}}), possibly
  {} when nobody was detected — then nothing is drawn (an honest gap
  beats a stale label). Unverified labels draw a gray chip with "?".
  """
  for label, entry in (labels or {}).items():
    x, y, w, h = entry["bbox_px"]
    xa, ya = int(x * scale), int(y * scale)
    xb, yb = int((x + w) * scale), int((y + h) * scale)
    color = _LABEL_COLORS.get(label, _LABEL_FALLBACK_COLOR)
    cv2.rectangle(frame, (xa, ya), (xb, yb), color, 2)
    text = f"Player {label}" if label.isalpha() else str(label)
    _put_chip(frame, xa, max(0, ya - 4), text, color,
              entry.get("verified", False), font_scale)


def _draw_skeleton(frame, keypoints, confidences, color, scale=1.0):
  """Draw the chosen player's skeleton from YOLO COCO keypoints."""
  if not keypoints:
    return
  points = []
  for index, (px, py) in enumerate(keypoints[:17]):
    conf = (
        float(confidences[index]) if confidences and index < len(confidences)
        else 1.0
    )
    points.append((float(px) * scale, float(py) * scale, conf))
  for a, b in _COCO_SKELETON:
    if a >= len(points) or b >= len(points):
      continue
    if points[a][2] < _MIN_SKELETON_CONF or points[b][2] < _MIN_SKELETON_CONF:
      continue
    cv2.line(
        frame, (int(points[a][0]), int(points[a][1])),
        (int(points[b][0]), int(points[b][1])),
        color, 2, cv2.LINE_AA,
    )
  for px, py, conf in points:
    if conf < _MIN_SKELETON_CONF:
      continue
    cv2.circle(frame, (int(px), int(py)), 3, color, -1, cv2.LINE_AA)


def _process_set(
    video_path,
    set_rallies,
    fps,
    video_width,
    video_height,
    homography,
    yolo_model_path="yolov8n-pose.pt",
    frame_stride=1,
    player_bbox=None,
    player_appearance=None,
    player_proportions=None,
    player_embedding=None,
    labeler=None,
):
  """Process all rallies in one set sequentially with CourtSpaceTracker.

  Returns (segments, all_frame_data, identity_frames) where:
  - segments: list of per-rally report dicts
  - all_frame_data: list of per-rally frame_data lists (parallel to segments)
  - identity_frames: {rally_id: recorded label arrays} for the annotation
    worker ({} when no ``labeler`` was supplied)

  ``frame_stride`` skips pose detection on intervening frames (default **1**).
  Stride > 1 speeds up extraction but reduces temporal resolution — impact
  timing and angle estimates can shift. Use only when speed matters more than
  per-frame precision.

  ``labeler`` is the shared DualIdentityLabeler (one per match). Every
  processed frame's YOLO detections are handed to it and its Player A /
  Player B labels are RECORDED — no drawing, no extra decode, no extra
  YOLO: recording reuses state this frame already has. The annotation job
  renders the recorded map later. The first rally of a set resets the
  labeler's position prior (players swap court ends between sets — the
  prior would actively mislabel); later rallies in the set keep the mild
  short-gap prior.
  """
  tracker = CourtSpaceTracker(
      yolo_model_path=yolo_model_path,
      seed_bbox_norm=player_bbox,
      seed_appearance=player_appearance,
      seed_proportions=player_proportions,
      seed_embedding=player_embedding,
  )

  segments = []
  all_frame_data = []
  identity_frames = {}

  # Open one capture for this set; seek to each rally's start frame.
  cap = cv2.VideoCapture(video_path)
  if not cap.isOpened():
    cap.release()
    return segments, all_frame_data, identity_frames

  try:
    for rally_number, rally in enumerate(set_rallies):
      start_frame = max(0, int(rally["start_frame"]))
      end_frame = min(
          int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - 1, int(rally["end_frame"])
      )
      if start_frame > end_frame:
        continue
      if labeler is not None:
        # Drop position continuity across a set boundary (players swap
        # ends) and across gaps long enough that positions stopped
        # meaning anything; short same-set gaps keep the mild prior.
        gap_frames = None if rally_number == 0 else (
            rally["start_frame"] - set_rallies[rally_number - 1]["end_frame"]
        )
        labeler.begin_rally(new_set=rally_number == 0, gap_frames=gap_frames)

      cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
      segment_frame_data = []
      tracked_frames = 0
      seen_frames = 0
      labeled_frames = 0
      verified_frames = 0
      # Identity labels recorded per processed frame (see the record format
      # in `_identity_record`); rows become numpy arrays at rally end.
      identity_rows = []

      for frame_index in range(start_frame, end_frame + 1):
        if (frame_index - start_frame) % frame_stride != 0:
          # Cheap advance: skip decode for non-stride frames.
          if not cap.grab():
            break
          continue
        read_ok, frame = cap.read()
        if not read_ok:
          break
        seen_frames += 1

        state = tracker.update(frame, homography, labeler=labeler)
        tracks = state["chosen"]
        labels = state.get("labels") or {}

        if not tracks:
          identity_rows.append(
              (frame_index, labels, None, None)
          )
          continue

        # Use the first (primary) tracked player
        player = tracks[0]
        court_pos = player["court_pos"]
        keypoints_px = player["keypoints_px"]
        kpt_confs = player["keypoint_conf"]
        elbow_value = None

        # Compute pose metrics from keypoints (same as PoseAnalyzer)
        if keypoints_px and len(keypoints_px) >= 17:
          # Map YOLOv8-Pose keypoints to metric calculation
          nose = keypoints_px[0]
          right_shoulder = keypoints_px[6]
          right_elbow = keypoints_px[8]
          right_wrist = keypoints_px[10]
          left_shoulder = keypoints_px[5]
          left_hip = keypoints_px[11]
          right_hip = keypoints_px[12]
          right_knee = keypoints_px[14]
          right_ankle = keypoints_px[16]

          try:
            wrist_y = right_wrist[1]
            elbow_angle = calculate_angle(right_shoulder, right_elbow, right_wrist)
            torsion_angle = calculate_torsion(left_hip, right_hip, left_shoulder, right_shoulder)
            lunge_knee_angle = calculate_angle(right_hip, right_knee, right_ankle)
            contact_height_diff = nose[1] - right_wrist[1]

            tracked_frames += 1
            elbow_value = elbow_angle
            segment_frame_data.append({
                "frame_idx": frame_index,
                "wrist_y": wrist_y,
                "elbow_angle": elbow_angle,
                "torsion_angle": torsion_angle,
                "lunge_knee_angle": lunge_knee_angle,
                "contact_height_diff": contact_height_diff,
                "court_x": court_pos[0] if court_pos else None,
                "court_y": court_pos[1] if court_pos else None,
            })
          except (IndexError, TypeError):
            pass

        identity_rows.append(
            (frame_index, labels, player["bbox_px"], elbow_value)
        )
        if labels:
          labeled_frames += 1
          if all(entry.get("verified") for entry in labels.values()):
            verified_frames += 1

      if labeler is not None:
        identity_frames[rally.get("rally_id")] = _identity_record(
            rally, identity_rows
        )

      # Build segment report. With the labeler recording identity for this
      # rally, a report is emitted even when the chosen player's metrics
      # never landed (honest zeros/helpers tolerate None): segments stay
      # aligned with the rally list — zip(rallies, segments) downstream
      # would otherwise shift every later rally onto the wrong segment.
      if segment_frame_data or labeled_frames:
        if segment_frame_data:
          impact_data = min(segment_frame_data, key=lambda m: m["wrist_y"])
          impact_frame = impact_data["frame_idx"]
          impact_elbow = round(impact_data["elbow_angle"], 1)
          impact_wrist = round(impact_data["wrist_y"], 3)
          impact_nose = round(
              impact_data["wrist_y"] + impact_data["contact_height_diff"], 3
          )
        else:
          impact_frame, impact_elbow, impact_wrist, impact_nose = None, None, None, None
        segment_report = {
            "segment_id": rally.get("rally_id", rally.get("segment_id", len(segments) + 1)),
            "start_frame": start_frame,
            "end_frame": end_frame,
            "duration_sec": round((end_frame - start_frame + 1) / fps, 2),
            "frames_analyzed": len(segment_frame_data),
            "frames_tracked": tracked_frames,
            "frames_seen": seen_frames,
            "coverage_ratio": round(tracked_frames / seen_frames, 3) if seen_frames else 0.0,
            "avg_elbow_angle": round(float(np.mean([d["elbow_angle"] for d in segment_frame_data])), 1) if segment_frame_data else 0.0,
            "avg_torsion_angle": round(float(np.mean([d["torsion_angle"] for d in segment_frame_data])), 1) if segment_frame_data else 0.0,
            "avg_lunge_knee_angle": round(float(np.mean([d["lunge_knee_angle"] for d in segment_frame_data])), 1) if segment_frame_data else 0.0,
            "impact_frame": impact_frame,
            "impact_elbow_angle": impact_elbow,
            "impact_wrist_y_normalized": impact_wrist,
            "impact_nose_y_normalized": impact_nose,
            "rally_id": rally.get("rally_id"),
            "set_id": rally.get("set_id"),
        }
        if labeler is not None and seen_frames:
          # How much of the rally carried identity labels, and how much of
          # that was confidently verified rather than a "?" guess.
          segment_report["labels_seen_ratio"] = round(labeled_frames / seen_frames, 3)
          segment_report["labels_verified_ratio"] = round(verified_frames / seen_frames, 3)
        segments.append(segment_report)
        all_frame_data.append(segment_frame_data)

  finally:
    cap.release()
    tracker.reset()

  return segments, all_frame_data, identity_frames


_LABEL_SLOT = {"A": 0, "B": 1}


def _identity_record(rally, rows):
  """One rally's recorded identity state as compact numpy arrays.

  ``rows`` carried (frame_index, labels_map, chosen_bbox, elbow) tuples for
  every processed frame. The record holds, per processed frame:

  - ``frame_idx``        int32  [N]            (original timeline)
  - ``label_bbox``       f32    [N,2,4]        A then B; -1 when absent
  - ``label_verified``   bool   [N,2]
  - ``keypoints``        f32    [N,2,17,2]     NaN when absent
  - ``keypoint_conf``    f32    [N,2,17]
  - ``chosen_bbox``      f32    [N,4]          NaN when untracked
  - ``elbow``            f32    [N]            NaN when no metric

  About half a kilobyte per processed frame (~3 MB for a full match) —
  small enough for the session record, and it never reaches the LLM
  prompt.
  """
  count = len(rows)
  record = {"rally_id": rally.get("rally_id")}
  record["frame_idx"] = np.array(
      [row[0] for row in rows], dtype=np.int32
  )
  label_bbox = np.full((count, 2, 4), -1.0, dtype=np.float32)
  label_verified = np.zeros((count, 2), dtype=bool)
  keypoints = np.full((count, 2, 17, 2), np.nan, dtype=np.float32)
  keypoint_conf = np.full((count, 2, 17), np.nan, dtype=np.float32)
  chosen_bbox = np.full((count, 4), np.nan, dtype=np.float32)
  elbow = np.full(count, np.nan, dtype=np.float32)
  for row_number, (_, labels, bbox, angle) in enumerate(rows):
    for label, slot in _LABEL_SLOT.items():
      entry = labels.get(label)
      if entry is None:
        continue
      label_bbox[row_number, slot] = entry["bbox_px"]
      label_verified[row_number, slot] = bool(entry.get("verified"))
      kpts = entry.get("keypoints_px")
      if kpts:
        keypoints[row_number, slot] = [kpt[:2] for kpt in kpts[:17]]
        confs = entry.get("keypoint_conf")
        keypoint_conf[row_number, slot] = (
            [float(c) for c in confs[:17]] if confs else 1.0
        )
    if bbox is not None:
      chosen_bbox[row_number] = bbox
    if angle is not None:
      elbow[row_number] = angle
  record["label_bbox"] = label_bbox
  record["label_verified"] = label_verified
  record["keypoints"] = keypoints
  record["keypoint_conf"] = keypoint_conf
  record["chosen_bbox"] = chosen_bbox
  record["elbow"] = elbow
  return record


def _nearest_identity_row(frame_indices, frame_index, max_back):
  """Row index of the last processed frame ≤ ``frame_index`` (or None)."""
  if len(frame_indices) == 0:
    return None
  position = int(np.searchsorted(frame_indices, frame_index, side="right")) - 1
  if position < 0:
    return None
  if frame_index - int(frame_indices[position]) > max_back:
    return None
  return position


def _label_for_box(bbox, labels):
  """Which labeled player's box best overlaps ``bbox`` (the chosen one)."""
  best_label, best_iou = None, 0.0
  x, y, w, h = bbox
  for label, entry in (labels or {}).items():
    bx, by, bw, bh = entry["bbox_px"]
    ix = max(0, min(x + w, bx + bw) - max(x, bx))
    iy = max(0, min(y + h, by + bh) - max(y, by))
    intersection = ix * iy
    union = w * h + bw * bh - intersection
    iou = intersection / union if union > 0 else 0.0
    if iou > best_iou:
      best_iou, best_label = iou, label
  return best_label


def annotate_match_video(
    video_path,
    rallies,
    identity_frames,
    label_carry_frames=8,
    skeleton_carry_frames=2,
):
  """Render the annotated video from the recorded identity map.

  This is the match-mode annotation job: decode each rally's own frames
  (dead time between rallies is skipped by construction), draw the
  recorded Player A / Player B boxes and chips at the ~fps/5 write
  cadence, the chosen player's skeleton, and its elbow angle — all from
  the extraction pass's records, with no second inference pass. The
  recorded rows were stride frames, so a written frame between two of
  them draws the nearest row's state if it is fresh enough (label carry:
  ~2 write steps; skeleton/angle: 2 frames); stale rows draw nothing —
  an unlabeled stretch beats a wrong label.

  Returns the concatenated output path, or None when nothing rendered.
  """
  cap = cv2.VideoCapture(video_path)
  if not cap.isOpened():
    cap.release()
    return None
  fps = cap.get(cv2.CAP_PROP_FPS) or 30
  video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
  video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
  total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
  scale = min(1.0, 640 / max(video_width, video_height))
  output_size = (int(video_width * scale), int(video_height * scale))
  output_step = max(1, round(fps / 5))

  annotated_segments = []
  try:
    for rally in rallies:
      rally_id = rally.get("rally_id")
      record = identity_frames.get(rally_id) if identity_frames else None
      start_frame = max(0, int(rally["start_frame"]))
      end_frame = min(total_frames - 1, int(rally["end_frame"]))
      if start_frame > end_frame:
        continue
      output_file = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
      rally_path = output_file.name
      output_file.close()
      writer = cv2.VideoWriter(
          rally_path,
          cv2.VideoWriter_fourcc(*"avc1"),
          fps / output_step,
          output_size,
      )
      try:
        frame_indices = (
            record["frame_idx"] if record else np.empty(0, dtype=np.int32)
        )
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        for frame_index in range(start_frame, end_frame + 1):
          if frame_index % output_step != 0:
            if not cap.grab():
              break
            continue
          read_ok, frame = cap.read()
          if not read_ok:
            break
          # Resize to the output canvas BEFORE drawing: the identity
          # primitives take recorded coordinates and scale them
          # themselves, so drawing after the resize keeps box lines,
          # skeleton strokes, and chip text at full output-resolution
          # thickness instead of sub-pixel (draw-then-resize shrank
          # every overlay into the frame's top-left corner).
          if scale < 1.0:
            frame = cv2.resize(
                frame, output_size, interpolation=cv2.INTER_AREA
            )
          if record is not None:
            row = _nearest_identity_row(
                frame_indices, frame_index, label_carry_frames
            )
            if row is not None:
              _draw_identity_row(
                  frame, record, row, scale,
                  skeleton_carry_frames=skeleton_carry_frames,
                  horizon=frame_index - int(frame_indices[row]),
              )
          writer.write(frame)
      finally:
        writer.release()
      annotated_segments.append((
          rally_path,
          {"rally_id": rally_id, "start_frame": start_frame},
      ))
  finally:
    cap.release()

  if not annotated_segments:
    return None
  return _concatenate_annotated_rallies(
      annotated_segments, video_width, video_height, fps
  )


def _identity_row_labels(record, row):
  """The {label: entry} drawing map for one recorded row."""
  labels = {}
  for label, slot in _LABEL_SLOT.items():
    bbox = record["label_bbox"][row, slot]
    if bbox[0] < 0:
      continue
    kpts = record["keypoints"][row, slot]
    confs = record["keypoint_conf"][row, slot]
    labels[label] = {
        "bbox_px": [float(v) for v in bbox],
        "verified": bool(record["label_verified"][row, slot]),
        "keypoints_px": (
            [(float(k[0]), float(k[1])) for k in kpts]
            if not np.all(np.isnan(kpts)) else None
        ),
        "keypoint_conf": (
            [float(c) for c in confs]
            if not np.all(np.isnan(confs)) else None
        ),
    }
  return labels


def _draw_identity_row(frame, record, row, scale, skeleton_carry_frames,
                       horizon):
  """Draw one recorded row's labels (and aged overlays) onto ``frame``.

  ``horizon`` is the written frame's distance back to the recorded row:
  it gates which overlays count as fresh. Skeleton and angle go stale
  fast (they describe a moving body), labels carry a beat longer.
  """
  labels = _identity_row_labels(record, row)
  if not labels:
    return
  _draw_labeled_players(frame, labels, scale=scale)
  chosen_bbox = record["chosen_bbox"][row]
  if np.any(np.isnan(chosen_bbox)):
    return
  chosen_label = _label_for_box(chosen_bbox, labels)
  if chosen_label is None:
    return
  color = _LABEL_COLORS.get(chosen_label, _LABEL_FALLBACK_COLOR)
  fresh = horizon <= skeleton_carry_frames
  if fresh:
    chosen_slot = _LABEL_SLOT[chosen_label]
    kpts = record["keypoints"][row, chosen_slot]
    if not np.all(np.isnan(kpts)):
      confs = record["keypoint_conf"][row, chosen_slot]
      conf_list = (
          None if np.all(np.isnan(confs)) else [float(c) for c in confs]
      )
      keypoint_list = [
          (float(k[0]), float(k[1])) for k in kpts
          if not np.isnan(k[0]) and not np.isnan(k[1])
      ]
      _draw_skeleton(frame, keypoint_list, conf_list, color, scale=scale)
    angle = record["elbow"][row]
    if not np.isnan(angle):
      x, y = float(chosen_bbox[0]), float(chosen_bbox[1])
      _put_chip(
          frame, x * scale, (y + 22) * scale, f"elbow {float(angle):.0f}",
          (255, 255, 255), True, 0.45,
      )


def process_full_match(
    video_path,
    detected_rallies=None,
    shuttle_tracker=None,
    player_bbox=None,
    player_appearance=None,
    player_proportions=None,
    player_embedding=None,
    yolo_model_path="yolov8n-pose.pt",
    max_set_workers=3,
    frame_stride=1,
    frame_bounds=None,
    player_record=None,
    opponent_record=None,
):
  """Analyze each rally and return telemetry, ranges, and identity records.

  Returns ``(match_telemetry, annotated_video_path, rallies, player_frames)``
  where ``annotated_video_path`` is always None — the video is rendered
  separately (``annotate_match_video``) from the recorded identity map in
  ``player_frames``, so annotation costs this pass nothing beyond
  recording state it already computed.

  Rallies are grouped into sets and processed in parallel across sets
  (each set gets its own CourtSpaceTracker with YOLOv8-Pose + ByteTrack).
  Tracking happens in court space via CourtHomography, so court-end swaps
  between sets require no re-identification or mirroring logic.

  ``player_record``/``opponent_record`` are the picker's two person
  snapshots (Player A / Player B). They seed a single DualIdentityLabeler
  that runs across ALL sets — this is what keeps both players' labels
  consistent through court-end swaps. Linear chronological play matters
  here: with both records present the sets run SEQUENTIALLY (identity
  state flows set → set; parallel sets would anchor late sets before
  earlier ones finish). Without them the parallel path is unchanged.

  ``frame_stride`` skips pose detection on intervening frames (default **1**).
  Stride > 1 speeds up extraction but reduces temporal resolution — impact
  timing and angle estimates can shift.

  ``frame_bounds`` is the ``(start_frame, end_frame)`` match window from the
  boundary step: the rallies passed in were segmented inside it and are
  already clipped to it, and it bounds the court-homography probes and
  the shuttle tracker's background estimation so no stage samples
  warm-up or post-match frames. Frame indices stay on the original timeline.
  """
  rallies = detected_rallies or segment_match_rallies(video_path)
  if not rallies:
    print("No valid rallies detected.")
    return None

  cap = cv2.VideoCapture(video_path)
  fps = cap.get(cv2.CAP_PROP_FPS) or 30
  total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
  video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
  video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
  cap.release()

  # The picker's chosen-player record carries the seeds the chosen-player
  # tracker wants; the loose parameters remain as the fallback for
  # callers that only have the picked bbox. (Numpy embeddings never go
  # through `or` — its truthiness is ambiguous.)
  if player_record:
    player_bbox = (
        player_record["bbox_norm"] if player_record.get("bbox_norm") is not None
        else player_bbox
    )
    player_appearance = (
        player_record["appearance"] if player_record.get("appearance") is not None
        else player_appearance
    )
    player_proportions = (
        player_record["proportions"] if player_record.get("proportions") is not None
        else player_proportions
    )
    player_embedding = (
        player_record["embedding"] if player_record.get("embedding") is not None
        else player_embedding
    )

  # One labeler for the whole match: its identity libraries start from the
  # picker's two snapshots and gain confirmed-anchor embeddings as play
  # goes on, so labels persist across rallies, sets, and side swaps.
  labeler = None
  if player_record or opponent_record:
    labeler = DualIdentityLabeler(player_record, opponent_record)

  # Sets are detected from rally gaps; court-space tracking is invariant to
  # side swaps so no mirroring or re-identification is needed at boundaries.
  sets = group_rallies_into_sets(rallies, fps)

  # Build court homography once per video, probing only inside the match
  # window — warm-up frames (players off court, camera still moving) make
  # poor corner probes.
  homography = build_homography_for_video(video_path, frame_bounds=frame_bounds)

  def _process_set_wrapper(set_data):
    set_idx, set_info = set_data
    return _process_set(
        video_path,
        set_info["rallies"],
        fps,
        video_width,
        video_height,
        homography,
        yolo_model_path=yolo_model_path,
        frame_stride=frame_stride,
        player_bbox=player_bbox,
        player_appearance=player_appearance,
        player_proportions=player_proportions,
        player_embedding=player_embedding,
        labeler=labeler,
    )

  with ThreadPoolExecutor(max_workers=max_set_workers) as pool:
    # Submit set processing tasks — in parallel only when there is no
    # shared match-wide identity state (see the sequential path below).
    set_futures = {}
    if labeler is None:
      set_futures = {pool.submit(_process_set_wrapper, (i, s)): i
                     for i, s in enumerate(sets)}
    # Also submit shuttle tracking concurrently (runs on GPU/MPS); its
    # result is consumed below — it is not re-tracked after the sets finish.
    shuttle_future = (
        pool.submit(
            shuttle_tracker.track,
            video_path,
            segments=rallies,
            frame_bounds=frame_bounds,
        )
        if shuttle_tracker is not None and shuttle_tracker.available
        else None
    )
    if labeler is None:
      set_results = [None] * len(sets)
      for future in as_completed(set_futures):
        i = set_futures[future]
        try:
          set_results[i] = future.result()
        except Exception as e:
          print(f"Set {i} processing failed: {e}")
          set_results[i] = ([], [], {})
    else:
      # Sets run in original order: labeler state (identity libraries,
      # continuity) is chronological. Parallel sets would race on the
      # shared libraries and anchor late sets before early ones finish.
      set_results = []
      for i, s in enumerate(sets):
        try:
          set_results.append(_process_set_wrapper((i, s)))
        except Exception as e:
          print(f"Set {i} processing failed: {e}")
          set_results.append(([], [], {}))

    # Get shuttle result
    shuttle_result = shuttle_future.result() if shuttle_future else None
  rally_segment_map = {}
  player_frames = {}
  for seg_list, frame_data_list, identity_map in set_results:
    for segment_report, frame_data in zip(seg_list, frame_data_list):
      rally_id = segment_report.get("rally_id")
      rally_segment_map[rally_id] = {
          "segment": segment_report,
          "frame_data": frame_data,
      }
    player_frames.update(identity_map)

  # Order segments by rally_id (which follows original rally order)
  ordered_rally_ids = [r["rally_id"] for r in rallies]
  segments = []
  all_frame_data = []
  for rally_id in ordered_rally_ids:
    if rally_id in rally_segment_map:
      segments.append(rally_segment_map[rally_id]["segment"])
      all_frame_data.append(rally_segment_map[rally_id]["frame_data"])

  # Build pose_telemetry
  pose_telemetry = {
      "clip_metadata": {
          "fps": fps,
          "total_frames": total_frames,
          "duration_sec": round(total_frames / fps, 2),
      },
      "segments": segments,
  }
  tracked = sum(s.get("frames_tracked", 0) for s in segments)
  seen = sum(s.get("frames_seen", 0) for s in segments)
  pose_telemetry["player_tracking"] = {
      "frames_tracked": tracked,
      "frames_seen": seen,
      "coverage_ratio": round(tracked / seen, 3) if seen else 0.0,
  }

  annotated_video_path = None  # Rendered separately by annotate_match_video.

  # Shuttle tracking ran concurrently with the sets above; its result feeds
  # the per-rally joins and the match-wide summary here.
  shuttle_by_rally = {}
  positions_by_rally = {}
  if shuttle_result:
    for range_report in shuttle_result.get("ranges", []):
        rally_id = range_report.get("rally_id")
        if rally_id is not None:
          shuttle_by_rally[rally_id] = compact_summary(range_report)
          all_shuttle_frames = range_report.get("frames", [])
          positions_by_rally[rally_id] = all_shuttle_frames

  # Build rally reports
  match_rally_reports = []
  all_elbow_angles = []
  for rally_idx, (rally, segment) in enumerate(zip(rallies, segments)):
    avg_rally_elbow = segment["avg_elbow_angle"]
    if avg_rally_elbow > 0:
      all_elbow_angles.append(avg_rally_elbow)

    report = {
        "rally_id": rally["rally_id"],
        "set_id": rally.get("set_id"),
        "start_frame": rally["start_frame"],
        "end_frame": rally["end_frame"],
        "impact_frame": segment["impact_frame"],
        "duration_sec": segment["duration_sec"],
        "avg_elbow_angle": avg_rally_elbow,
        "avg_torsion_angle": segment["avg_torsion_angle"],
        "avg_lunge_knee_angle": segment["avg_lunge_knee_angle"],
        "frames_analyzed": segment["frames_analyzed"],
        "status": (
            "Optimal" if avg_rally_elbow >= 155 else "Flaw: Bent arm detected"
        ),
    }
    if rally["rally_id"] in shuttle_by_rally:
      report["shuttle_metrics"] = shuttle_by_rally[rally["rally_id"]]
    # Per-rally dual-identity honesty, straight from the segment report:
    # how much of the rally carried Player A / Player B labels and how
    # much of that was confidently verified (vs "?" chips).
    if segment.get("labels_seen_ratio") is not None:
      report["labels_seen_ratio"] = segment["labels_seen_ratio"]
      report["labels_verified_ratio"] = segment["labels_verified_ratio"]
    # Join shuttle positions with pose-estimated impact.
    rally_positions = positions_by_rally.get(rally["rally_id"])
    if rally_positions and segment["impact_frame"] is not None:
      frame_data = all_frame_data[rally_idx] if rally_idx < len(all_frame_data) else []
      tracked_frame_indices = {fd["frame_idx"] for fd in frame_data}
      rally_positions = [fp for fp in rally_positions if fp.get("frame_idx") in tracked_frame_indices]
      joined = contact_metrics(
          rally_positions,
          segment["impact_frame"],
          fps,
          video_width,
          video_height,
          nose_y=segment.get("impact_nose_y_normalized"),
          wrist_y=segment.get("impact_wrist_y_normalized"),
      )
      if joined is not None:
        report["contact_metrics"] = joined
    match_rally_reports.append(report)

  shuttle_summaries = list(shuttle_by_rally.values())
  shuttle_summary = None
  if shuttle_summaries:
    shot_counts = [
        summary.get("estimated_shots", 0) for summary in shuttle_summaries
    ]
    visibility_ratios = [
        summary.get("visibility_ratio", 0.0) for summary in shuttle_summaries
    ]
    mean_speeds = [
        summary.get("mean_speed_frame_widths_per_sec", 0.0) for summary in shuttle_summaries
    ]
    shuttle_summary = {
        "rallies_with_shuttle_tracking": len(shuttle_summaries),
        "total_estimated_shots": int(sum(shot_counts)),
        "mean_visibility_ratio": round(mean(visibility_ratios), 3),
        "overall_mean_shuttle_speed_frame_widths_per_sec": (
            round(mean(mean_speeds), 3) if mean_speeds else 0.0
        ),
    }

    ordered = sorted(
        (r for r in match_rally_reports if "contact_metrics" in r),
        key=lambda r: r["rally_id"],
    )

    def _side_mean(rally_reports, key):
      values = [
          r["contact_metrics"].get(key) for r in rally_reports
      ]
      values = [v for v in values if v is not None]
      return round(mean(values), 3) if values else None

    early = ordered[:3]
    late = ordered[-3:] if len(ordered) > 3 else []
    early_speed = _side_mean(early, "outgoing_speed_frame_widths_per_sec")
    late_speed = _side_mean(late, "outgoing_speed_frame_widths_per_sec")
    if early_speed is not None and late_speed is not None:
      shuttle_summary["outgoing_speed_early_rallies"] = early_speed
      shuttle_summary["outgoing_speed_late_rallies"] = late_speed
      if late_speed < early_speed * 0.9:
        trend = "declining (possible fatigue)"
      elif late_speed > early_speed * 1.1:
        trend = "increasing"
      else:
        trend = "stable"
      shuttle_summary["outgoing_speed_trend"] = trend
    early_height = _side_mean(early, "shuttle_height_vs_head")
    late_height = _side_mean(late, "shuttle_height_vs_head")
    if early_height is not None and late_height is not None:
      shuttle_summary["contact_height_vs_head_early_mean"] = early_height
      shuttle_summary["contact_height_vs_head_late_mean"] = late_height

  match_telemetry = {
      "match_metadata": {
          "total_duration_min": round((total_frames / fps) / 60, 2),
          "total_rallies_analyzed": len(rallies),
          "total_sets_detected": len(sets),
          # The cleanup step's match window, on the original timeline: the
          # coach sees which part of the recording was actually analyzed.
          "analyzed_start_sec": round(
              (frame_bounds[0] if frame_bounds else 0) / fps, 1
          ),
          "analyzed_end_sec": round(
              (frame_bounds[1] if frame_bounds else total_frames - 1) / fps,
              1,
          ),
      },
      "macro_statistics": {
          "overall_avg_elbow_angle": (
              round(mean(all_elbow_angles), 1) if all_elbow_angles else 0.0
          ),
          "fatigue_indicator": (
              "Form degradation observed in late rallies"
              if len(all_elbow_angles) > 5
              and mean(all_elbow_angles[-3:])
              < mean(all_elbow_angles[:3])
              else "Stable form throughout match"
          ),
      },
      "clip_metadata": pose_telemetry["clip_metadata"],
      "rally_breakdown": match_rally_reports,
  }
  tracked = sum(r["frames_analyzed"] for r in match_rally_reports)
  rally_frames = sum(
      r["end_frame"] - r["start_frame"] + 1 for r in match_rally_reports
  )
  match_telemetry["player_tracking"] = {
      "frames_tracked": tracked,
      "frames_seen": rally_frames,
      "coverage_ratio": (
          round(tracked / rally_frames, 3) if rally_frames else 0.0
      ),
  }
  if shuttle_summary is not None:
    match_telemetry["shuttle_summary"] = shuttle_summary
  if labeler is not None:
    # Compact honesty summary of the dual-identity labelling: how much of
    # the match carried confidently verified A/B labels. No per-frame
    # detail here — the frame map rides on the extraction record only.
    summary = labeler.summary()
    if summary is not None:
      match_telemetry["dual_tracking"] = summary

  return match_telemetry, annotated_video_path, rallies, player_frames
