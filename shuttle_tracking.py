"""Shuttlecock tracking with the TrackNetV3 TrackNet stage.

Runs the vendored TrackNet network (``tracknet_model.py``) over windows of
consecutive frames to locate the shuttle in each frame, then derives
rally-level shuttle telemetry (visibility, estimated shots, speeds) for the
coaching prompts.

The InpaintNet rectification stage of TrackNetV3 is intentionally deferred;
see DESIGN.md.
"""

import math
import os
import queue
import threading

import cv2
import numpy as np

try:
  import torch
except ImportError:  # Optional dependency: pose analysis works without it.
  torch = None

from tracknet_model import build_tracknet

# Model input geometry (fixed by the upstream training setup).
INPUT_WIDTH = 512
INPUT_HEIGHT = 288

# Frame budget for shuttle tracking. Prioritized ranges (first 3, last 3,
# then longest) each receive a contiguous span of frames, in this order,
# until the budget runs out.
DEFAULT_MAX_TRACKED_FRAMES = 2400

# Frames sampled (across the video) to estimate the static background.
# 150 samples are plenty for a static-camera median; the scan is also
# capped (24x this count) so very long matches never pay a full decode.
DEFAULT_MEDIAN_SAMPLE_FRAMES = 150


class ShuttleTracker:
  """Tracks the shuttle across selected frame ranges with TrackNet.

  Holds real state (device, checkpoint path, lazily loaded network), so a
  class is warranted; the helpers below it are pure functions.
  """

  def __init__(
      self,
      checkpoint_path="models/TrackNet_best.pt",
      device=None,
      batch_size=16,
      max_tracked_frames=DEFAULT_MAX_TRACKED_FRAMES,
  ):
    self.checkpoint_path = checkpoint_path
    self.device = device or _default_device()
    self.batch_size = max(1, batch_size)
    self.max_tracked_frames = max_tracked_frames
    self._model = None
    self._seq_len = None
    self._bg_mode = None
    self._background_cache = {}

  @property
  def available(self):
    """Whether the checkpoint can be used (torch present, file exists)."""
    return torch is not None and os.path.isfile(self.checkpoint_path)

  def _load(self):
    """Load the checkpoint once; it describes its own architecture."""
    if torch is None:
      raise RuntimeError(
          "PyTorch is required for shuttle tracking. Install torch and retry."
      )
    if not os.path.isfile(self.checkpoint_path):
      raise FileNotFoundError(
          f"TrackNet checkpoint not found: {self.checkpoint_path}"
      )

    checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
    params = checkpoint.get("param_dict", {})
    if "seq_len" not in params or "bg_mode" not in params:
      raise ValueError(
          "TrackNet checkpoint is missing param_dict entries (seq_len, "
          "bg_mode); it may not be an upstream TrackNetV3 checkpoint."
      )
    self._seq_len = int(params["seq_len"])
    self._bg_mode = params["bg_mode"]
    model = build_tracknet(self._seq_len, self._bg_mode)
    model.load_state_dict(checkpoint["model"])
    model.to(self.device)
    model.eval()
    self._model = model
    return model

  def track(self, video_path, segments=None, frame_bounds=None):
    """Track the shuttle over prioritized frame ranges of ``video_path``.

    Args:
      video_path (str): Path to the source video.
      segments (List[Dict] | None): Ranges with "start_frame"/"end_frame"
        (and optional "rally_id"). None tracks the whole video as one range.
      frame_bounds (tuple | None): The cleanup step's ``(start_frame,
        end_frame)`` match window. It bounds only the static-background
        estimate (the sampled median then describes the court during play,
        not warm-up or post-match footage); the tracked ranges come from
        ``segments`` and are already clipped to the window by the caller.

    Returns:
      (Dict | None): {"ranges": [{"rally_id", "start_frame", "end_frame",
      "frames_analyzed", "frames": [{"frame_idx", "x", "y",
      "visibility"}]}]} in chronological order, or None if the video cannot
      be opened or no frames could be analyzed.
    """
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
      capture.release()
      return None

    fps = capture.get(cv2.CAP_PROP_FPS)
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.release()
    if fps <= 0 or total_frames <= 0 or width <= 0 or height <= 0:
      return None

    ranges = _budget_ranges(
        segments or [{"start_frame": 0, "end_frame": total_frames - 1}],
        total_frames,
        self.max_tracked_frames,
    )
    if not ranges:
      return None

    model = self._load() if self._model is None else self._model
    scale_x = width / INPUT_WIDTH
    scale_y = height / INPUT_HEIGHT

    # One static-background estimate per video, shared by every tracked
    # range; a per-range estimate would dominate the analysis time.
    background = self._video_background(video_path, frame_bounds)
    if self._bg_mode == "concat" and background is None:
      return None

    range_reports = []
    for rally in ranges:
      start_frame = max(0, int(rally["start_frame"]))
      end_frame = min(int(rally["end_frame"]), total_frames - 1)
      if start_frame > end_frame:
        continue

      frames = self._track_range(
          video_path, model, start_frame, end_frame, scale_x, scale_y,
          background,
      )
      if not frames:
        continue
      summary = summarize_shuttle(frames, fps, width)
      range_reports.append({
          "rally_id": rally.get("rally_id"),
          "start_frame": start_frame,
          "end_frame": end_frame,
          **summary,
          "frames": frames,
      })

    if not range_reports:
      return None
    return {"ranges": range_reports}

  def _video_background(self, video_path, frame_bounds=None):
    """Static-background estimate for a video, computed once per tracker.

    Cached by path, modification time, and match window so re-analyzing the
    same video, tracking several of its rallies, or adjusting the cleanup
    boundaries each estimates the background at most once.
    """
    if self._bg_mode != "concat":
      return None
    bounds = (
        (int(frame_bounds[0]), int(frame_bounds[1]))
        if frame_bounds
        else None
    )
    try:
      key = (os.path.abspath(video_path), os.path.getmtime(video_path), bounds)
    except OSError:
      key = (video_path, None, bounds)
    if key not in self._background_cache:
      self._background_cache[key] = _median_background(
          video_path, frame_bounds=bounds
      )
    return self._background_cache[key]

  def _track_range(
      self, video_path, model, start_frame, end_frame, scale_x, scale_y,
      background,
  ):
    """Track one contiguous range with non-overlapping sliding windows.

    The range decodes in a producer thread (seeked once, then sequential
    reads), each frame preprocessed straight to the model-input geometry —
    nothing holds full-resolution frames anymore, so a long rally costs
    tens of megabytes instead of gigabytes — and window batches are queued
    for inference. The decode pass (ffmpeg calls release the GIL) overlaps
    the MPS inference on the consumer side instead of bounding the whole
    range first. Uses the shared static-background estimate the checkpoint
    expects (``concat`` mode). The range is padded at the tail with its
    last frame so every window is a full-length sequence, mirroring
    upstream padding.
    """
    seq_len = self._seq_len
    total_range = end_frame - start_frame + 1
    if total_range <= 0:
      return []
    window_count = (total_range + seq_len - 1) // seq_len

    window_queue = queue.Queue(maxsize=self.batch_size)
    decode_dead = threading.Event()

    def _produce():
      """Sequentially decode + preprocess, enqueue (index, window)."""
      capture = None
      try:
        capture = cv2.VideoCapture(video_path)
        if not capture.isOpened():
          decode_dead.set()
          return
        capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        last_rgb = None
        decoded_any = False
        reads_done = 0
        truncating = False
        for window_index in range(window_count):
          window = []
          real_in_window = 0
          while len(window) < seq_len:
            if reads_done < total_range:
              read_ok, frame = capture.read()
              reads_done += 1
              if read_ok:
                rgb = cv2.cvtColor(
                    cv2.resize(frame, (INPUT_WIDTH, INPUT_HEIGHT)),
                    cv2.COLOR_BGR2RGB,
                )
                last_rgb = rgb
                decoded_any = True
                real_in_window += 1
              else:
                # Corrupt/truncated footage: like the old whole-range pass,
                # pad everything from the last decoded frame and stop
                # reading.
                truncating = True
            window.append(last_rgb)
          if not decoded_any:
            decode_dead.set()
            return
          if truncating and real_in_window == 0:
            # The old whole-range pass truncates the sequence first, so a
            # window whose every frame is padding never existed there.
            decode_dead.set()
            return
          window_queue.put((window_index, window))
          if truncating:
            break
      finally:
        if capture is not None:
          capture.release()
        window_queue.put(None)

    producer = threading.Thread(
        target=_produce, daemon=True, name="coach-shuttle-decode"
    )
    producer.start()

    frames_out = []

    def _infer(windows):
      tensors = []
      for window in windows:
        channels = [
            np.moveaxis(frame, -1, 0).astype(np.float32) for frame in window
        ]
        if background is not None:
          channels.insert(0, background.astype(np.float32))
        stacked = np.concatenate(channels, axis=0) / 255.0
        tensors.append(torch.from_numpy(stacked).unsqueeze(0).float())
      batch = torch.cat(tensors, dim=0).to(self.device)
      heatmaps = model(batch).cpu().numpy()  # (B, seq_len, 288, 512)
      for window_index, window in enumerate(windows):
        base = start_frame + window_index * seq_len
        for f in range(heatmaps.shape[1]):
          frame_index = base + f
          if frame_index > end_frame:
            break
          x, y, visibility = _decode_heatmap(
              heatmaps[window_index, f], scale_x, scale_y
          )
          frames_out.append({
              "frame_idx": frame_index,
              "x": x,
              "y": y,
              "visibility": visibility,
          })

    with torch.no_grad():
      batch_windows = []
      while True:
        item = window_queue.get()
        if item is None:
          break
        _, window = item
        batch_windows.append(window)
        if len(batch_windows) >= self.batch_size:
          _infer(batch_windows)
          batch_windows = []
      if batch_windows:
        _infer(batch_windows)
    producer.join()
    if decode_dead.is_set() and not frames_out:
      return []
    return frames_out


def _default_device():
  """Pick the best inference backend (CUDA, then Apple MPS, then CPU)."""
  if torch is None:
    return None
  if torch.cuda.is_available():
    return torch.device("cuda")
  if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
    return torch.device("mps")
  return torch.device("cpu")


def _budget_ranges(segments, total_frames, max_tracked_frames):
  """Pick contiguous tracked ranges within ``max_tracked_frames``.

  Priority matches the Ollama frame sampler: the first three segments
  (fresh form), the last three (fatigued form), then the longest remaining.
  Ranges consume the budget in that order and are truncated to contiguous
  prefixes, which preserves the consecutive-frame windows TrackNet needs.
  """
  cleaned = []
  for segment in segments:
    start = max(0, int(segment.get("start_frame", 0)))
    end = min(int(segment.get("end_frame", total_frames - 1)), total_frames - 1)
    if start <= end:
      cleaned.append((segment, start, end))
  if not cleaned:
    return []

  count = len(cleaned)
  order = list(range(min(3, count)))
  order.extend(range(max(min(3, count), count - 3), count))
  rest = sorted(
      (i for i in range(count) if i not in set(order)),
      key=lambda i: cleaned[i][2] - cleaned[i][1],
      reverse=True,
  )
  order.extend(rest)

  chosen = []
  budget = max_tracked_frames
  for index in order:
    segment, start, end = cleaned[index]
    span = min(end - start + 1, budget)
    if span <= 0:
      continue
    chosen.append({
        "rally_id": segment.get("rally_id"),
        "start_frame": start,
        "end_frame": start + span - 1,
    })
    budget -= span
    if budget <= 0:
      break
  return chosen


def _median_background(
    video_path,
    sample_frames=DEFAULT_MEDIAN_SAMPLE_FRAMES,
    frame_bounds=None,
):
  """Estimate the static background (RGB, input geometry) from sampled frames.

  Streams through the video once with grab()/retrieve() instead of seeking:
  each mp4 seek costs ~0.2 s (keyframe re-decode), which made a 300-sample
  estimate cost tens of seconds. One sequential decode pass, retrieving only
  at sampled positions, is dramatically cheaper, and the scan is capped at
  ``sample_frames * 24`` frames so very long matches never pay a full-video
  decode. Frames are resized to the model input geometry before the median,
  bounding memory (the model consumes the median at this resolution anyway).

  ``frame_bounds`` is the cleanup step's ``(start_frame, end_frame)`` match
  window: sampling stays inside it, so the median describes the court during
  play rather than warm-up or post-match footage. None samples from the
  start of the video as before.
  """
  capture = cv2.VideoCapture(video_path)
  if not capture.isOpened():
    capture.release()
    return None
  total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
  if total <= 0:
    capture.release()
    return None

  first, last = 0, total - 1
  if frame_bounds:
    first = max(0, min(int(frame_bounds[0]), last))
    last = min(max(first, int(frame_bounds[1])), total - 1)

  scan_frames = min(last - first + 1, sample_frames * 24)
  stride = max(1, scan_frames // sample_frames)
  wanted = set(range(0, scan_frames, stride))

  samples = []
  frame_index = 0  # offset within the window
  capture.set(cv2.CAP_PROP_POS_FRAMES, first)
  while frame_index < scan_frames:
    if not capture.grab():
      break
    if frame_index in wanted:
      read_ok, frame = capture.retrieve()
      if read_ok:
        samples.append(
            cv2.resize(frame, (INPUT_WIDTH, INPUT_HEIGHT))
        )
    frame_index += 1
  capture.release()
  if not samples:
    return None

  median = np.median(np.array(samples), axis=0)[..., ::-1]  # BGR -> RGB
  return np.moveaxis(median.astype(np.uint8), -1, 0)  # (3, H, W)


def _window_to_tensor(window, background):
  """Pack consecutive BGR frames into one model input (1, C, 288, 512).

  Follows upstream preprocessing: RGB channels, resized to the input
  geometry, the estimated background prepended for ``concat`` checkpoints,
  normalized to [0, 1].
  """
  processed = []
  if background is not None:
    processed.append(background.astype(np.float32))

  for frame in window:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (INPUT_WIDTH, INPUT_HEIGHT))
    processed.append(np.moveaxis(rgb, -1, 0).astype(np.float32))

  stacked = np.concatenate(processed, axis=0) / 255.0
  return torch.from_numpy(stacked).unsqueeze(0).float()


def _decode_heatmap(heatmap, scale_x, scale_y):
  """Decode one heatmap into original-video shuttle coordinates.

  Thresholds at 0.5 (as upstream) and takes the largest responsive blob's
  bounding-box center. Returns (x, y, visibility); (None, None, 0) when no
  blob responds.
  """
  binary = (heatmap > 0.5).astype(np.uint8)
  if not binary.any():
    return None, None, 0

  contours, _ = cv2.findContours(
      binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
  )
  if not contours:
    return None, None, 0

  largest = max(contours, key=cv2.contourArea)
  x, y, w, h = cv2.boundingRect(largest)
  if w == 0 or h == 0:
    return None, None, 0

  center_x = (x + w / 2) * scale_x
  center_y = (y + h / 2) * scale_y
  return int(center_x), int(center_y), 1


def compact_summary(range_report):
  """Strip raw per-frame positions from a range report, keeping metrics.

  Whole-clip practice ranges carry no rally id; dropping the null keeps
  the coaching prompts free of meaningless keys.
  """
  summary = {k: v for k, v in range_report.items() if k != "frames"}
  if summary.get("rally_id") is None:
    summary.pop("rally_id", None)
  return summary


def _window_speed(visible, lo_frame, hi_frame, fps, video_width):
  """Mean shuttle speed within [lo_frame, hi_frame], frame widths per second.

  ``visible`` must be visible positions sorted by frame index. Returns None
  when no consecutive pair falls inside the window.
  """
  speeds = []
  for previous, current in zip(visible, visible[1:]):
    if not (lo_frame <= previous["frame_idx"] and current["frame_idx"] <= hi_frame):
      continue
    dt = current["frame_idx"] - previous["frame_idx"]
    if dt <= 0:
      continue
    distance = math.hypot(
        (current["x"] - previous["x"]) / video_width,
        (current["y"] - previous["y"]) / video_width,
    )
    speeds.append(distance * fps / dt)
  if not speeds:
    return None
  return round(float(np.mean(speeds)), 3)


def contact_metrics(
    positions,
    impact_frame,
    fps,
    video_width,
    video_height,
    nose_y=None,
    wrist_y=None,
):
  """Join shuttle positions with the pose-estimated impact moment.

  Both pipelines share the frame index, so this anchors shuttle telemetry
  to the estimated contact instead of leaving it as whole-range averages:

  - ``shuttle_seen_at_impact``: a visible position within ~0.15 s of the
    estimated impact (the swing often occludes the shuttle exactly there,
    so a near-impact position with its offset is accepted).
  - ``direction_reversal_confirms_impact``: the shuttle's horizontal
    direction (last two visible positions before vs first two after the
    impact) flips around it, independently corroborating the pose estimate.
  - ``shuttle_height_vs_head`` / ``shuttle_height_vs_wrist``: normalized
    heights at the near-impact position (positive = shuttle above the
    landmark), the same sign convention as the pose
    ``contact_height_relative_to_head``.
  - ``incoming_``/``outgoing_speed_frame_widths_per_sec``: shuttle speed
    in a ~0.3 s window before/after impact; outgoing speed is a pixel-space
    proxy for power transfer at contact. Valid for within-video comparison.
  - ``contact_quality`` / ``evidence_quality``: honest labels for prompt use.

  Returns None when the impact frame or shuttle positions are unavailable;
  individual fields are None when their evidence is missing.
  """
  if impact_frame is None or not positions:
    return None

  visible = sorted(
      (p for p in positions if p["visibility"]),
      key=lambda p: p["frame_idx"],
  )
  if not visible:
    return None

  impact_frame = int(impact_frame)
  fps = max(float(fps), 1.0)

  # Near-impact position: the swing occludes the shuttle at contact, so
  # accept the nearest visible position within a ~0.15 s window.
  near_tolerance = max(2, round(0.15 * fps))
  near = min(
      visible,
      key=lambda p: abs(p["frame_idx"] - impact_frame),
  )
  offset = near["frame_idx"] - impact_frame
  seen_at_impact = abs(offset) <= near_tolerance

  # Direction reversal: compare the horizontal slope entering the impact
  # (last two visible positions before it) with the slope leaving it.
  before = [p for p in visible if p["frame_idx"] < impact_frame]
  after = [p for p in visible if p["frame_idx"] > impact_frame]
  min_slope = 0.5  # px per frame; ignore jitter
  slope_in = slope_out = None
  if len(before) >= 2:
    dt = before[-1]["frame_idx"] - before[-2]["frame_idx"]
    if dt > 0:
      slope_in = (before[-1]["x"] - before[-2]["x"]) / dt
  if len(after) >= 2:
    dt = after[1]["frame_idx"] - after[0]["frame_idx"]
    if dt > 0:
      slope_out = (after[1]["x"] - after[0]["x"]) / dt
  reversal = (
      slope_in is not None
      and slope_out is not None
      and abs(slope_in) >= min_slope
      and abs(slope_out) >= min_slope
      and slope_in * slope_out < 0
  )

  shuttle_y = None
  if seen_at_impact:
    shuttle_y = near["y"] / video_height

  heights = {}
  if shuttle_y is not None and nose_y is not None:
    heights["shuttle_height_vs_head"] = round(nose_y - shuttle_y, 3)
  if shuttle_y is not None and wrist_y is not None:
    heights["shuttle_height_vs_wrist"] = round(wrist_y - shuttle_y, 3)

  contact_quality = None
  vs_head = heights.get("shuttle_height_vs_head")
  vs_wrist = heights.get("shuttle_height_vs_wrist")
  if vs_head is not None and vs_head > 0:
    contact_quality = "high contact (shuttle above head)"
  elif vs_wrist is not None and vs_wrist > 0:
    contact_quality = "mid contact (between wrist and head)"
  elif vs_wrist is not None:
    contact_quality = "low contact (at or below wrist level)"

  if reversal and seen_at_impact:
    evidence = "pose and shuttle agree on impact"
  elif reversal:
    evidence = "direction reversal around impact (positions sparse)"
  elif seen_at_impact:
    evidence = "impact moment uncertain (no reversal observed)"
  else:
    evidence = "shuttle not tracked near impact"

  speed_window = max(1, round(0.3 * fps))
  return {
      "impact_frame": impact_frame,
      "shuttle_seen_at_impact": seen_at_impact,
      "shuttle_impact_offset_frames": offset if seen_at_impact else None,
      "direction_reversal_confirms_impact": reversal,
      **heights,
      "contact_quality": contact_quality,
      "incoming_speed_frame_widths_per_sec": _window_speed(
          visible, impact_frame - speed_window, impact_frame, fps, video_width
      ),
      "outgoing_speed_frame_widths_per_sec": _window_speed(
          visible, impact_frame, impact_frame + speed_window, fps, video_width
      ),
      "evidence_quality": evidence,
  }


def estimate_shots(positions, fps, video_width):
  """Count likely shots from tracked positions.

  Walking the visible positions in frame order, a shot is estimated when
  either the shuttle reverses horizontal direction at real speed (it
  crossed sides), or the shuttle goes unseen for at least ``min_gap``
  frames after visible motion (it left the frame after a shot). Both are
  heuristics: counts are approximate.
  """
  min_gap = max(1, round(0.3 * fps))
  min_speed = 0.02 * video_width  # fraction-of-frame-width per frame

  shots = 0
  last = None  # (frame_idx, x, dx_per_frame or None) of last visible position
  for position in sorted(positions, key=lambda p: p["frame_idx"]):
    if not position["visibility"]:
      continue
    if last is None:
      last = (position["frame_idx"], position["x"], None)
      continue

    dt = position["frame_idx"] - last[0]
    if dt <= 0:
      continue
    dx = (position["x"] - last[1]) / dt

    if last[2] not in (None, 0) and dt >= min_gap:
      # Unseen gap after motion: the shuttle most likely left the frame
      # on a shot in between.
      shots += 1
    elif (
        last[2] is not None
        and abs(dx) >= min_speed
        and dx * last[2] < 0
    ):
      # Direction reversal while visible: the shuttle was struck back.
      shots += 1
    last = (position["frame_idx"], position["x"], dx)
  return shots


def summarize_shuttle(positions, fps, video_width):
  """Aggregate per-range shuttle positions into coaching telemetry."""
  visible = [p for p in positions if p["visibility"]]
  total = len(positions)
  summary = {
      "frames_analyzed": total,
      "visibility_ratio": round(len(visible) / total, 3) if total else 0.0,
      "estimated_shots": estimate_shots(positions, fps, video_width),
      "mean_speed_frame_widths_per_sec": 0.0,
      "peak_speed_frame_widths_per_sec": 0.0,
  }
  if len(visible) < 2:
    return summary

  speeds = []
  for previous, current in zip(visible, visible[1:]):
    dt = current["frame_idx"] - previous["frame_idx"]
    if dt <= 0:
      continue
    distance = math.hypot(
        (current["x"] - previous["x"]) / video_width,
        (current["y"] - previous["y"]) / video_width,
    )
    speeds.append(distance * fps / dt)  # frame widths per second

  if speeds:
    summary["mean_speed_frame_widths_per_sec"] = round(float(np.mean(speeds)), 3)
    summary["peak_speed_frame_widths_per_sec"] = round(float(np.max(speeds)), 3)
  return summary