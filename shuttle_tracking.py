"""Shuttlecock tracking with the TrackNetV3 TrackNet stage.

Runs the vendored TrackNet network (``tracknet_model.py``) over windows of
consecutive frames to locate the shuttle in each frame, then derives
rally-level shuttle telemetry (visibility, estimated shots, speeds) for the
coaching prompts.

The InpaintNet rectification stage of TrackNetV3 is intentionally deferred for
future work.
"""

import math
import os
import queue
import sys
import threading
from dataclasses import dataclass
from typing import Optional, List

import cv2
import numpy as np
import time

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

# Handheld footage pans: the framing can change completely after a few
# seconds, and the static-background channel TrackNetV3 expects goes stale
# (heatmap visibility collapses for the rest of the video — measured: only
# the first ~4 s of a 17-min handheld match produced visible detections).
# The per-range consumer therefore refreshes the background every
# DEFAULT_BG_REFRESH_FRAMES frames by taking a median over samples it
# already decoded (no extra decode pass). 0 disables the refresh.
DEFAULT_BG_REFRESH_FRAMES = 1200  # Increased from 600 for better performance
# Sample roughly this many input-geometry frames per refresh window.
DEFAULT_BG_REFRESH_SAMPLES = 100

# Use FP16 half precision for faster inference on MPS/CUDA
USE_HALF_PRECISION = True

# Process-level checkpoint cache. Each UI "Analyze" click builds a fresh
# ShuttleTracker; re-loading the weights + re-allocating the MPS device
# copy every run cost ~10-15 s of the interaction budget. Keyed by
# (checkpoint, device) — the model object is shared read-only across
# sequential runs, and every inference is serialized by the pipeline's
# MPS lock anyway.
_GLOBAL_TRACKNET_CACHE: dict = {}
_MODEL_CACHE_LOCK = threading.Lock()


def preload_tracknet(
    checkpoint_path: Optional[str] = None,
    device=None,
) -> float:
    """Warm the process-global TrackNet cache so a job never stalls on it.

    Loads the checkpoint once for (checkpoint, device) — later runs in the
    same process hit ``_GLOBAL_TRACKNET_CACHE`` for free. Callers that want
    to hide the cold-load cost should run this on a thread while the
    pipeline still does CPU-only stages; the upload touches the shared
    Metal device, so it must be serialized against other MPS users (this
    helper acquires the pipeline's MPS lock itself).

    Returns the wall seconds spent loading (0.0 when torch is missing or
    the cache was already warm with this key).
    """
    if torch is None:
        return 0.0
    tracker = ShuttleTracker(checkpoint_path=checkpoint_path, device=device)
    if not tracker.available:
        return 0.0
    cache_key = (os.path.abspath(tracker.checkpoint_path), str(tracker.device))
    with _MODEL_CACHE_LOCK:
        warm = _GLOBAL_TRACKNET_CACHE.get(cache_key) is not None
    if warm:
        return 0.0
    from pipeline import MPS_INFERENCE_LOCK
    started = time.time()
    with MPS_INFERENCE_LOCK:
        tracker._load()
    return time.time() - started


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
      homography=None,  # CourtHomography for background alignment
  ):
    self.checkpoint_path = checkpoint_path
    self.device = device or _default_device()
    self.batch_size = max(1, batch_size)
    self.max_tracked_frames = max_tracked_frames
    self._model = None
    self._seq_len = None
    self._bg_mode = None
    self._background_cache = {}
    self.homography = homography  # For background alignment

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

    cache_key = (os.path.abspath(self.checkpoint_path), str(self.device))
    with _MODEL_CACHE_LOCK:
      cached = _GLOBAL_TRACKNET_CACHE.get(cache_key)
    if cached is not None:
      self._seq_len, self._bg_mode, self._model = cached
      return self._model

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
    # Use half precision for faster inference on MPS/CUDA
    if USE_HALF_PRECISION and self.device.type != "cpu":
      model.half()
    model.eval()
    self._model = model
    with _MODEL_CACHE_LOCK:
      _GLOBAL_TRACKNET_CACHE[cache_key] = (
          self._seq_len, self._bg_mode, model,
      )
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
    print(f"[SHUTTLE track] Starting track for {video_path}", flush=True)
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

    print(f"[SHUTTLE track] Video: {width}x{height} @ {fps}fps, {total_frames} frames", flush=True)

    # Play-span segments are the caller's dead-time exclusions (already
    # window-clipped) — they win over frame_bounds, which only bounds the
    # static-background estimate. Overriding segments with the window
    # (previous behavior) collapsed the shuttle budget to one giant
    # opening prefix and discarded the fair fresh/fatigued coverage.
    if frame_bounds is not None:
      bound_start = max(0, int(frame_bounds[0]))
      bound_end = min(int(frame_bounds[1]), total_frames - 1)
      if segments:
        clipped = []
        for segment in segments:
          start = max(0, int(segment.get("start_frame", 0)))
          end = min(int(segment.get("end_frame", 0)), total_frames - 1)
          if frame_bounds is not None:
            start = max(start, bound_start)
            end = min(end, bound_end)
          if start <= end:
            clipped.append({
                "rally_id": segment.get("rally_id"),
                "start_frame": start,
                "end_frame": end,
            })
        segments = clipped
      elif bound_start < bound_end:
        segments = [{"start_frame": bound_start, "end_frame": bound_end}]
        print(f"[SHUTTLE track] Using frame_bounds: start={bound_start}, end={bound_end}", flush=True)
    
    ranges = _budget_ranges(
        segments or [{"start_frame": 0, "end_frame": total_frames - 1}],
        total_frames,
        self.max_tracked_frames,
    )
    if not ranges:
      return None

    print(f"[SHUTTLE track] Budget ranges: {ranges}", flush=True)

    model = self._load() if self._model is None else self._model
    scale_x = width / INPUT_WIDTH
    scale_y = height / INPUT_HEIGHT

    # One static-background estimate per video, shared by every tracked
    # range; a per-range estimate would dominate the analysis time.
    print(f"[SHUTTLE track] Computing background...", flush=True)
    background = self._video_background(video_path, frame_bounds)
    if self._bg_mode == "concat" and background is None:
      return None
    print(f"[SHUTTLE track] Background ready", flush=True)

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
          video_path, frame_bounds=bounds, homography=self.homography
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
    expects (``concat`` mode); for handheld footage the consumer
    periodically re-estimates it from frames it already decoded (see
    DEFAULT_BG_REFRESH_FRAMES), so panned recordings re-adapt mid-range.
    The range is padded at the tail with its last frame so every window is
    a full-length sequence, mirroring upstream padding.
    """
    print(f"[SHUTTLE _track_range] start_frame={start_frame}, end_frame={end_frame}", flush=True)
    seq_len = self._seq_len
    total_range = end_frame - start_frame + 1
    if total_range <= 0:
      return []
    window_count = (total_range + seq_len - 1) // seq_len
    print(f"[SHUTTLE _track_range] window_count={window_count}, seq_len={seq_len}", flush=True)

    window_queue = queue.Queue(maxsize=self.batch_size)
    decode_dead = threading.Event()

    homography = self.homography  # Pass homography for background alignment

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
      except Exception as e:
        print(f"[SHUTTLE producer error] {e}")
        import traceback
        traceback.print_exc()
        decode_dead.set()
      finally:
        if capture is not None:
          capture.release()
        window_queue.put(None)

    producer = threading.Thread(
        target=_produce, daemon=True, name="coach-shuttle-decode"
    )
    producer.start()

    # Adaptive-background state (concat mode only): refreshed periodically
    # from frames the consumer already decoded.
    bg_sample_stride = max(
        1,
        (DEFAULT_BG_REFRESH_FRAMES // max(1, DEFAULT_BG_REFRESH_SAMPLES))
        // max(1, seq_len),
    )
    bg_refresh_frames = max(0, DEFAULT_BG_REFRESH_FRAMES)
    bg_refresh_debug = os.environ.get("SHUTTLE_BG_DEBUG") == "1"
    bg_state = [background]
    bg_samples: list = []  # Store (frame, frame_idx) tuples for alignment
    frames_since_refresh = 0
    windows_seen = 0
    frames_out = []

    def _refresh_background():
      """Median of the sampled recent frames -> new background channel.

      If homography is available, warp frames to a common court reference
      before computing the median, so panning camera doesn't blur the background.
      """
      if len(bg_samples) < 30:
        return
      # Skip homography warping for performance - use raw frames
      stack = np.stack([f for f, _ in bg_samples]).astype(np.float32)
      median = np.median(stack, axis=0)  # (H, W, 3)
      bg_state[0] = np.moveaxis(median, -1, 0)  # (3, H, W) as upstream

    def _infer(window_indices, windows, frames_out):
      tensors = []
      for window in windows:
        channels = [
            np.moveaxis(frame, -1, 0).astype(np.float32) for frame in window
        ]
        if bg_state[0] is not None:
          channels.insert(0, bg_state[0].astype(np.float32))
        stacked = np.concatenate(channels, axis=0) / 255.0
        tensors.append(torch.from_numpy(stacked).unsqueeze(0).float())
      batch = torch.cat(tensors, dim=0).to(self.device)
      # Use half precision model - convert input to half if model is half
      if USE_HALF_PRECISION and self.device.type != "cpu":
        batch = batch.half()
      heatmaps = model(batch).cpu().numpy()  # (B, seq_len, 288, 512)
      for batch_idx, window_index in enumerate(window_indices):
        base = start_frame + window_index * seq_len
        for f in range(heatmaps.shape[1]):
          frame_index = base + f
          if frame_index > end_frame:
            break
          x, y, visibility = _decode_heatmap(
              heatmaps[batch_idx, f], scale_x, scale_y
          )
          frames_out.append({
              "frame_idx": frame_index,
              "x": x,
              "y": y,
              "visibility": visibility,
          })

    with torch.no_grad():
      batch_windows = []
      batch_indices = []
      windows_processed = 0
      while True:
        item = window_queue.get()
        if item is None:
          # Producer finished - process any remaining windows
          if batch_windows:
            _infer(batch_indices, batch_windows, frames_out)
          break
        window_idx, window = item
        batch_windows.append(window)
        batch_indices.append(window_idx)
        if (
            bg_refresh_frames
            and bg_state[0] is not None
            and windows_seen % bg_sample_stride == 0
            and len(bg_samples) < DEFAULT_BG_REFRESH_SAMPLES
        ):
          # Store frame along with its frame index for homography alignment
          frame_idx = start_frame + windows_seen * seq_len
          bg_samples.append((window[0], frame_idx))
        windows_seen += 1
        windows_processed += 1
        frames_since_refresh += seq_len
        if (
            bg_refresh_frames
            and bg_state[0] is not None
            and frames_since_refresh >= bg_refresh_frames
        ):
          _refresh_background()
          frames_since_refresh = 0
          bg_samples = []
        if len(batch_windows) >= self.batch_size:
          _infer(batch_indices, batch_windows, frames_out)
          batch_windows = []
          batch_indices = []
      if batch_windows:
        _infer(batch_indices, batch_windows, frames_out)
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

  Coverage matters more than depth: the first three segments (fresh
  form), the last three (fatigued form), and then the longest remaining
  each get a contiguous prefix, which preserves the consecutive-frame
  windows TrackNet needs. The priority crowd splits the budget fairly —
  a cap then funds the opening AND the closing rallies instead of one
  giant prefix from the match's first span — and any share a short
  segment cannot use funds the longest rest greedily.
  """
  MIN_REST_SPAN = 240  # ~8 s of play: worth a TrackNet warm-up + windows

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

  budget = max_tracked_frames
  if budget <= 0:
    # Uncapped: track every segment in full (the offline flow passes the
    # whole match window; TrackNet throughput makes that affordable).
    budget = sum(end - start + 1 for _, start, end in cleaned)

  priority = order[: min(6, count)]
  share = max(1, budget // len(priority))

  chosen = []
  for index in priority:
    segment, start, end = cleaned[index]
    span = min(end - start + 1, share)
    if span <= 0:
      continue
    chosen.append({
        "rally_id": segment.get("rally_id"),
        "start_frame": start,
        "end_frame": start + span - 1,
    })
    budget -= span

  # Unused shares and the remaining budget fund the longest rest.
  for index in order[len(priority):]:
    if budget < MIN_REST_SPAN:
      break
    segment, start, end = cleaned[index]
    span = min(end - start + 1, budget)
    if span < MIN_REST_SPAN:
      continue
    chosen.append({
        "rally_id": segment.get("rally_id"),
        "start_frame": start,
        "end_frame": start + span - 1,
    })
    budget -= span

  chosen.sort(key=lambda r: r["start_frame"])
  return chosen


def _median_background(
    video_path,
    sample_frames=DEFAULT_MEDIAN_SAMPLE_FRAMES,
    frame_bounds=None,
    homography=None,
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

  If ``homography`` is provided, frames are warped to a canonical court view
  before computing the median, so camera panning doesn't blur the background.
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
        resized = cv2.resize(frame, (INPUT_WIDTH, INPUT_HEIGHT))
        # Warp to canonical court view if homography available
        if homography is not None and getattr(homography, "available", False):
          try:
            resized = homography.warp_to_canonical(resized)
          except Exception:
            pass  # Fall back to raw frame
        samples.append(resized)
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


def _window_speed(visible, lo_frame, hi_frame, fps, video_width):
  """Mean shuttle speed within [lo_frame, hi_frame], frame widths per second.

  ``visible`` must be visible positions sorted by frame index. Returns None
  when no consecutive pair falls inside the window.
  """
  if not visible:
    return None
  in_window = [p for p in visible if lo_frame <= p[0] <= hi_frame]
  if len(in_window) < 2:
    return None
  speeds = []
  for (f1, x1, y1), (f2, x2, y2) in zip(in_window, in_window[1:]):
    dt = (f2 - f1) / fps
    if dt <= 0:
      continue
    dist_px = math.hypot(x2 - x1, y2 - y1)
    speeds.append(dist_px / dt)
  return sum(speeds) / len(speeds) if speeds else None


def summarize_shuttle(frames, fps, video_width):
  """Compute per-range shuttle metrics from frame detections."""
  visible = [(f["frame_idx"], f["x"], f["y"])
             for f in frames if f["x"] is not None and f["y"] is not None]
  visible.sort(key=lambda p: p[0])
  frames_analyzed = len(frames)
  detection_rate = len(visible) / frames_analyzed if frames_analyzed else 0.0
  total_speed_px_s = _window_speed(visible, 0, 10**9, fps, video_width)
  speed_m_s = total_speed_px_s * (13.4 / video_width) if total_speed_px_s else None
  return {
      "frames_analyzed": frames_analyzed,
      "detection_rate": round(detection_rate, 3),
      "total_speed_px_s": round(total_speed_px_s, 1) if total_speed_px_s else None,
      "speed_m_s": round(speed_m_s, 2) if speed_m_s else None,
  }


# ---------------------------------------------------------------------------
# Court-plane shuttle blob detector (TrackNet-free fast path)
# ---------------------------------------------------------------------------


@dataclass
class CourtPlaneShuttleConfig:
  """Configuration for the canonical-plane shuttle blob detector."""

  max_workers: int = 4              # Parallel decode chunks (>= 1)
  # Blob gates in the canonical plane (512x288, court fills the plane).
  blob_area_min_px2: float = 3.0
  blob_area_max_px2: float = 320.0
  blob_brightness_min: float = 110.0   # Mean gray of a candidate blob
  diff_pixel_delta: float = 22.0       # absdiff threshold for "changed"
  # Velocity gate (canonical px): acceptance radius around the prediction.
  gate_radius_base_px: float = 8.0
  gate_slack_px: float = 10.0
  # A per-frame median filter over this many court-plane positions.
  median_window: int = 3


class _ShuttleChunkWorker(threading.Thread):
  """Decode one chunk of the play spans and blob-detect the shuttle.

  Each worker owns its VideoCapture and homography (corner-anchored at its
  chunk start, LK-updated per frame with a teleport guard). Frames outside
  the play spans are grabbed over (decode only), frames inside are analyzed
  at full temporal density.
  """

  def __init__(self, video_path, spans, base_homography, config, queue_out):
    super().__init__(daemon=True)
    self.video_path = video_path
    self.spans = [(int(a), int(b)) for a, b in spans]
    self.base_homography = base_homography
    self.config = config
    self.queue_out = queue_out
    self.frames: list = []  # {"frame_idx", "x", "y", "visibility", ...}
    self._current_homography = None
    self.fps = 30.0

  def run(self):
    try:
      self._run()
    except Exception as exc:  # diagnostic path, never breaks the parallel run
      print(
          "[SHUTTLE court-plane] WARNING chunk "
          f"{self.spans[0][0]}-{self.spans[-1][1]} failed: {exc}",
          flush=True,
      )
    finally:
      self.queue_out.put((self.spans[0][0], self.spans[-1][1]))

  def _run(self):
    from court_homography import build_local_homography

    cfg = self.config
    cap = cv2.VideoCapture(self.video_path)
    if not cap.isOpened():
      return
    self.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    first_start = self.spans[0][0]
    cap.set(cv2.CAP_PROP_POS_FRAMES, first_start)

    homography = None
    prev_gray = None
    last_court: Optional[tuple] = None
    last_vel = np.zeros(2, dtype=np.float64)

    span_iter = list(self.spans)
    span_idx = 0
    end_of_chunk = self.spans[-1][1]
    raw_points: list = []  # (frame_idx, court_x, court_y, visibility)

    frame_idx = first_start
    while frame_idx <= end_of_chunk and span_idx < len(span_iter):
      if frame_idx < span_iter[span_idx][0]:
        # Dead frame between spans inside this chunk: grab only.
        if not cap.grab():
          break
        frame_idx += 1
        continue
      ret = cap.grab()
      if not ret:
        break
      if frame_idx > span_iter[span_idx][1]:
        span_idx += 1
        continue

      ret, frame = cap.retrieve()
      if not ret:
        frame_idx += 1
        continue

      # Homography: corner-anchor once; LK-update every analyzed frame so
      # the canonical warp stays honest through camera pans. update_homography
      # keeps its own last-valid-H fallback on failed updates.
      if homography is None:
        local = build_local_homography(frame)
        if local is not None:
          homography = local
        elif self.base_homography is not None and getattr(
            self.base_homography, "available", False
        ):
          homography = _clone_homography(self.base_homography)
      if homography is not None:
        homography.update_homography(frame)

      warp = (
          homography.warp_to_canonical(frame)
          if homography is not None and homography.available else None
      )
      if warp is None:
        frame_idx += 1
        continue
      gray = cv2.cvtColor(warp, cv2.COLOR_BGR2GRAY)

      if prev_gray is not None:
        detection = self._detect_with_gate(
            gray, prev_gray, last_court, last_vel
        )
        if detection is not None:
          court_xy, visibility = detection
          raw_points.append((frame_idx, court_xy[0], court_xy[1], visibility))
          last_court = court_xy
      prev_gray = gray
      frame_idx += 1

    cap.release()
    self._current_homography = homography
    self._finalize(raw_points)

  def _finalize(self, raw_points):
    """Median-filter court positions, then convert to pixel coordinates."""
    if not raw_points:
      return
    court_points = raw_points
    if self.config.median_window > 1 and len(court_points) >= self.config.median_window:
      court_points = _median_filter_points(court_points, self.config.median_window)
    for frame_idx, court_x, court_y, visibility in court_points:
      px = self._court_to_pixel(court_x, court_y)
      self.frames.append({
          "frame_idx": int(frame_idx),
          "x": round(float(px[0]), 1),
          "y": round(float(px[1]), 1),
          "court_x": round(float(court_x), 3),
          "court_y": round(float(court_y), 3),
          "visibility": round(float(visibility), 3),
      })

  def _court_to_pixel(self, court_x, court_y):
    """Court metres -> full-resolution pixels; neutral fallback when absent."""
    if self._current_homography is not None and self._current_homography.available:
      point = self._current_homography.court_to_pixel(court_x, court_y)
      if point is not None:
        return point
    # Rough central-court fallback keeps the frame filter in Stage 4 happy.
    return (court_x / 13.4 * 1920.0, court_y / 6.1 * 1080.0)

  def _detect_with_gate(self, gray, prev_gray, last_court, last_vel):
    """Blob candidates from the consecutive-frame diff, velocity-gated.

    Returns ((court_x, court_y), visibility) or None.
    """
    cfg = self.config
    frame_step = 1.0 / float(self.fps) if self.fps > 0 else 0.0335

    diff = cv2.absdiff(gray, prev_gray)
    changed = (diff > cfg.diff_pixel_delta).astype(np.uint8) * 255
    changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    num, labels, stats, _ = cv2.connectedComponentsWithStats(
        changed, connectivity=8
    )

    candidates = []
    for i in range(1, num):
      area = float(stats[i, cv2.CC_STAT_AREA])
      if area < cfg.blob_area_min_px2 or area > cfg.blob_area_max_px2:
        continue
      cx = stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] / 2.0
      cy = stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] / 2.0
      mask = labels == i
      mean_gray = float(gray[mask].mean())
      if mean_gray < cfg.blob_brightness_min:
        continue
      court_x = cx / 512.0 * 13.4
      court_y = cy / 288.0 * 6.1
      candidates.append((court_x, court_y, mean_gray))

    if not candidates:
      return None

    pixels_per_metre = 512.0 / 13.4
    if last_court is None:
      scored = sorted(candidates, key=lambda c: -c[2])
      court_x, court_y, vis = scored[0]
      return ((court_x, court_y), 0.6)

    predicted = (
        last_court[0] + last_vel[0] * frame_step,
        last_court[1] + last_vel[1] * frame_step,
    )
    speed_px = float(np.hypot(last_vel[0], last_vel[1])) * pixels_per_metre
    radius = (
        cfg.gate_radius_base_px / pixels_per_metre
        + speed_px * 1.7 * frame_step
        + cfg.gate_slack_px / pixels_per_metre
    )
    best = None
    best_dist = None
    best_vel = None
    for court_x, court_y, vis in candidates:
      dist = math.hypot(court_x - predicted[0], court_y - predicted[1])
      if dist > radius:
        continue
      if best_dist is None or dist < best_dist:
        best_dist = dist
        best = ((court_x, court_y), float(np.clip(vis / 255.0, 0.4, 1.0)))
        step_speed = dist / max(frame_step, 1e-3)
        blend = 0.3
        new_vel = np.array([
            0.7 * last_vel[0] + blend * (court_x - last_court[0]) / frame_step,
            0.7 * last_vel[1] + blend * (court_y - last_court[1]) / frame_step,
        ], dtype=np.float64)
        # Cap the velocity memory at plausibility (~10 m/s court-plane).
        norm = float(np.hypot(new_vel[0], new_vel[1]))
        cap_speed = 10.0 / pixels_per_metre
        if norm > cap_speed:
          new_vel *= cap_speed / norm
        best_vel = new_vel
    if best is not None and best_vel is not None:
      last_vel[:] = best_vel
    return best


def _clone_homography(base):
  """Static copy of CourtHomography for one worker thread."""
  from court_homography import CourtHomography

  clone = CourtHomography()
  clone.H = None if base.H is None else base.H.copy()
  clone.H_inv = None if base.H_inv is None else base.H_inv.copy()
  clone.available = bool(base.available)
  return clone


def _median_filter_points(points, window):
  """Median-filter court-plane points over a short window.

  ``points`` is a list of (frame_idx, court_x, court_y, visibility); the
  filter smooths isolated gate swaps without moving trajectories.
  """
  if window <= 1 or len(points) < window:
    return points
  xs = [p[1] for p in points]
  ys = [p[2] for p in points]
  half = window // 2
  out = []
  for i, point in enumerate(points):
    lo = max(0, i - half)
    hi = min(len(points), i + half + 1)
    out.append((
        point[0],
        float(np.median(xs[lo:hi])),
        float(np.median(ys[lo:hi])),
        point[3],
    ))
  return out


class CourtPlaneShuttleDetector:
  """Blob-based shuttle detector inside the canonical court plane.

  Replaces the TrackNet inference path with plain OpenCV operations on the
  homography-warped canonical view: consecutive-frame differences expose the
  shuttle as a small bright blob, gated by temporal continuity. Distributes
  the decode over parallel chunk workers like the play-span mask pass.
  """

  def __init__(self, config=None, homography=None):
    self.config = config or CourtPlaneShuttleConfig()
    self.homography = homography

  def track(self, video_path, segments=None, frame_bounds=None):
    """Track the shuttle over the play spans of ``video_path``.

    Args:
      video_path: Path to the source video.
      segments: Optional list of {"start_frame", "end_frame"} dicts (rally
        spans). None means the whole video.
      frame_bounds: Optional (start, end) window; bounds everything.

    Returns:
      {"ranges": [{"rally_id", "start_frame", "end_frame", ...summary,
      "frames": [{"frame_idx", "x", "y", "visibility"}]}]} — the same shape
      ShuttleTracker.track returns; x/y are full-resolution pixel coords
      derived from court coordinates via court_to_pixel.
    """
    print("[SHUTTLE court-plane] Starting blob-detector track", flush=True)
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
      capture.release()
      return None
    fps = capture.get(cv2.CAP_PROP_FPS)
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.release()
    if fps <= 0 or total_frames <= 0:
      return None

    spans = []
    if frame_bounds is not None:
      spans.append((int(frame_bounds[0]), min(int(frame_bounds[1]), total_frames - 1)))
    elif segments:
      for seg in segments:
        spans.append((int(seg["start_frame"]), int(seg["end_frame"])))
    else:
      spans.append((0, total_frames - 1))
    spans = [(max(0, a), min(b, total_frames - 1)) for a, b in spans if a <= b]
    if not spans:
      return None

    # Chunked decode: K workers over equal ranges of the window.
    whole_start = spans[0][0]
    whole_end = spans[-1][1]
    window = whole_end - whole_start + 1
    workers_n = max(1, min(self.config.max_workers, window // 2000 or 1))
    chunk_len = window // workers_n
    done_queue: "queue.Queue" = queue.Queue()
    threads: list = []
    offset = whole_start
    for i in range(workers_n):
      chunk_start = whole_start + i * chunk_len
      chunk_end = whole_end if i == workers_n - 1 else chunk_start + chunk_len - 1
      chunk_spans = [
          (max(a, chunk_start), min(b, chunk_end)) for a, b in spans
          if a <= chunk_end and b >= chunk_start
      ]
      if not chunk_spans:
        continue
      threads.append(
          _ShuttleChunkWorker(
              video_path, chunk_spans, self.homography, self.config, done_queue
          )
      )
      offset = chunk_end + 1

    for thread in threads:
      thread.start()
    for _ in threads:
      done_queue.get()

    # Assemble per-range reports (rally spans map to their frames).
    frames_all = []
    for thread in threads:
      frames_all.extend(thread.frames)
    frames_all.sort(key=lambda f: f["frame_idx"])

    # Convert court-plane coords to full-res pixel coords per worker camera
    # state — the readers already stored pixel coords via court_to_pixel
    # while their homography was current.
    range_reports = []
    for chunk in threads:
      if not chunk.frames:
        continue
      start_frame = max(a for a, _ in chunk.spans)
      end_frame = min(b for _, b in chunk.spans)
      summary = summarize_shuttle(chunk.frames, fps, width)
      range_reports.append({
          "rally_id": None,
          "start_frame": start_frame,
          "end_frame": end_frame,
          **summary,
          "frames": chunk.frames,
      })
    if not range_reports:
      return None
    return {"ranges": range_reports}