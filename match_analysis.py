"""Segment match rallies and render the annotated match video.

``segment_match_rallies`` finds actual-play rallies by frame motion (used
by the player scan's serve-moment fallback; the stage pipeline segments
its own rallies in Stage 4). ``annotate_match_video`` renders the
annotated video from the recorded identity map — both the app's
annotation job and ``pipeline.render_match_annotation`` build on it.
"""

import cv2
import os
import tempfile

import numpy as np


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
    # Map internal labels to semantic ones for display
    if label == "A":
        text = "Player"
    elif label == "B":
        text = "Opponent"
    else:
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


_LABEL_SLOT = {"A": 0, "B": 1}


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
    prioritized_frames=None,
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

  ``prioritized_frames`` (Stage 4.5's selection) replaces the write
  cadence: only the listed frames are read and written, so the reel
  carries the coaching-relevant moments (shuttle contact, shuttle
  drops, near-side play) instead of every cadence frame of every rally.
  Rallies the filter empties are skipped entirely.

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
  filter_set = (
      {int(frame_index) for frame_index in prioritized_frames}
      if prioritized_frames
      else None
  )

  annotated_segments = []
  try:
    for rally in rallies:
      rally_id = rally.get("rally_id")
      record = identity_frames.get(rally_id) if identity_frames else None
      start_frame = max(0, int(rally["start_frame"]))
      end_frame = min(total_frames - 1, int(rally["end_frame"]))
      if start_frame > end_frame:
        continue
      if filter_set is not None and not any(
          start_frame <= frame_index <= end_frame
          for frame_index in filter_set
      ):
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
      written = 0
      try:
        frame_indices = (
            record["frame_idx"] if record else np.empty(0, dtype=np.int32)
        )
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        for frame_index in range(start_frame, end_frame + 1):
          if filter_set is not None and frame_index not in filter_set:
            if not cap.grab():
              break
            continue
          if filter_set is None and frame_index % output_step != 0:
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
          written += 1
      finally:
        writer.release()
      if written > 0:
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


