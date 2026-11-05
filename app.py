"""Run the badminton coaching app and connect its analysis steps.

This file handles video selection, session detection, pose and shuttle analysis,
coach feedback, and links for opening local video files in a media player.
"""

import json
import os
import secrets
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import streamlit as st

from coach import CoachConsultation
from match_analysis import (
    annotate_match_video,
    segment_match_rallies,
)
from player_identity import extend_scan_with_serve_moments, find_player_candidates
from pose_analysis import PoseAnalyzer
from shuttle_tracking import ShuttleTracker, compact_summary, contact_metrics
from video_cleanup import clip_rallies_to_window, format_clock


def choose_local_video():
  if sys.platform == "darwin":
    result = subprocess.run(
        [
            "osascript",
            "-e",
            'POSIX path of (choose file with prompt "Choose a badminton video")',
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode:
      if "-128" in result.stderr or "User canceled" in result.stderr:
        return ""
      raise RuntimeError(result.stderr.strip() or "Could not open the file chooser.")
    return result.stdout.strip()

  picker_script = """import tkinter as tk
from tkinter import filedialog

root = tk.Tk()
root.withdraw()
root.attributes("-topmost", True)
root.update()
selected_path = filedialog.askopenfilename(
    title="Choose a badminton video",
    filetypes=[("Video files", "*.mp4 *.mov *.avi")],
    parent=root,
)
print(selected_path)
root.destroy()
"""
  result = subprocess.run(
      [sys.executable, "-c", picker_script],
      capture_output=True,
      text=True,
  )
  if result.returncode:
    raise RuntimeError(result.stderr.strip() or "Could not open the file chooser.")
  return result.stdout.strip()


def detect_video_mode(video_path):
  # Use file metadata for the quick guess; the full rally scan waits for Analyze.
  capture = cv2.VideoCapture(video_path)
  if not capture.isOpened():
    capture.release()
    raise ValueError("Could not open the selected video file.")

  fps = capture.get(cv2.CAP_PROP_FPS) or 30
  total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
  capture.release()
  duration_sec = total_frames / fps if total_frames > 0 else 0
  return {
      "mode": "Full Match" if duration_sec >= 180 else "Practice / Drill",
      "duration_sec": duration_sec,
      "fps": fps,
      "total_frames": total_frames,
  }


def classify_video(video_path):
  stat = Path(video_path).stat()
  signature = (str(Path(video_path).resolve()), stat.st_size, stat.st_mtime_ns)
  if st.session_state.get("_classification_signature") != signature:
    with st.spinner("Reviewing your video..."):
      st.session_state["_video_classification"] = detect_video_mode(video_path)
    st.session_state["_classification_signature"] = signature
  return st.session_state["_video_classification"]


def open_video_in_player(video_path):
  if sys.platform == "darwin":
    subprocess.Popen(["open", video_path])
  elif sys.platform == "win32":
    os.startfile(video_path)
  else:
    subprocess.Popen(["xdg-open", video_path])


def video_signature(video_path):
  """Identity of a video file: resolved path, size, and modification time."""
  stat = Path(video_path).stat()
  return (str(Path(video_path).resolve()), stat.st_size, stat.st_mtime_ns)


def get_player_scan(video_path, frame_bounds=None):
  """Scan the analyzed footage for player choices, cached per video + window.

  ``frame_bounds`` is the cleanup step's match window: the identification
  samples frames from the actual match only. It is part of the cache key,
  so adjusting the boundaries re-scans; and because new portraits mean the
  old "Player A" choice may point at a different person, the picker's radio
  resets when the window changes instead of silently re-pointing.
  """
  signature = video_signature(video_path) + (frame_bounds,)
  cached = st.session_state.get("_player_scan")
  if (
      st.session_state.get("_player_scan_signature") == signature
      # A scan cached by an older code version (single-snapshot layout)
      # misses "persons" and must not be reused.
      and isinstance(cached, dict)
      and "persons" in cached
  ):
    return cached
  previous = st.session_state.get("_player_scan_signature")
  if previous is not None and previous != signature:
    # The portraits are about to change; a kept radio choice could silently
    # select a different person under the same "Player A" label.
    st.session_state.pop(
        f"_player_choice_{Path(video_path).stat().st_mtime_ns}", None
    )
  with st.spinner(
      "Looking for the players in your match footage..."
      if frame_bounds
      else "Looking for the players in your video..."
  ):
    scan = find_player_candidates(video_path, frame_bounds=frame_bounds)
  st.session_state["_player_scan"] = scan
  st.session_state["_player_scan_signature"] = signature
  return scan


@st.cache_data(show_spinner=False)
def match_window_preview(path, mtime_ns, frame_idx):
  """Decode one frame for the boundary previews.

  A seeked single-frame read costs a few tens of milliseconds, and the
  cache keeps every handle move at exactly that cost — the boundary UI
  regenerates the pictures on each rerun as the handles move. Keyed by
  the file's mtime so an updated recording invalidates the old frames.
  """
  capture = cv2.VideoCapture(path)
  try:
    capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
    ok, frame = capture.read()
    if not ok or frame is None:
      return None
    height, width = frame.shape[:2]
    frame = cv2.resize(frame, (720, max(1, int(height * 720 / max(width, 1)))))
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
  finally:
    capture.release()


def render_match_window_control(video_path, fps, total_frames):
  """Pick where the match starts and ends, confirmed against frame previews.

  The motion scan cannot honestly separate warm-up from a match (short
  bursts of practice look exactly like rally cadence), so there is no
  auto-trim to trust: the student drags both boundaries and checks the
  pictures, which update as the handles move. The handles start on the
  full recording — the confirmed window then keys the background read
  (rallies inside it) and bounds every later stage. Returns the window
  dict to analyze, or None when the student chose the full video.
  """
  if total_frames <= 0:
    return None  # A degenerate header; mode detection falls back to clips.
  duration_sec = total_frames / fps

  st.caption(
      "Drag both handles to where the match starts and ends, and check the "
      "two pictures: the rally read, the player identification, and every "
      "later stage process exactly this range. The handles start on the "
      "full recording — trim the warm-up and the post-match footage, and "
      "the read only decodes what remains. Timestamps stay on the original "
      "video timeline."
  )

  mtime_key = Path(video_path).stat().st_mtime_ns
  full_video = st.checkbox(
      "Analyze the full video instead (skip trimming)",
      key=f"_window_full_{mtime_key}",
  )
  if full_video:
    return None

  max_sec = max(0, int(duration_sec))
  # Seed the handles on the full recording once; afterwards Streamlit
  # keeps the student's own values in session state across reruns.
  range_key = f"_window_range_{mtime_key}"
  if range_key not in st.session_state:
    st.session_state[range_key] = (0, max_sec)
  start_sec, end_sec = st.slider(
      "Match footage",
      min_value=0,
      max_value=max_sec,
      step=1,
      format="%d s",
      key=range_key,
  )
  start_frame = min(int(start_sec * fps), total_frames - 1)
  end_frame = min(int(end_sec * fps), total_frames - 1)

  def boundary_picture(label_name, frame_idx):
    picture = match_window_preview(str(video_path), mtime_key, frame_idx)
    label = f"{label_name} {format_clock(frame_idx / fps)}"
    if picture is None:
      st.caption(label + " — frame preview unavailable.")
    else:
      st.image(picture, caption=label, width="stretch")

  boundary_start, boundary_end = st.columns(2, gap="small")
  with boundary_start:
    boundary_picture("Match starts at", start_frame)
  with boundary_end:
    boundary_picture("Match ends at", end_frame)
  st.caption(
      f"Skipping about {int(start_frame / fps)} s of leading footage and "
      f"{int((total_frames - 1 - end_frame) / fps)} s of trailing footage."
  )

  return {
      "start_frame": start_frame,
      "end_frame": end_frame,
      "confidence": "manual",
      "cadence_rallies": 0,
      "trimmed_start_sec": round(start_frame / fps, 1),
      "trimmed_end_sec": round((total_frames - 1 - end_frame) / fps, 1),
  }


def _picker_portrait(person, canvas_w=220, canvas_h=295):
  """One shared canvas for the picker pictures.

  Each person's snapshot is a bbox crop with context padding, so crops
  carry arbitrary aspect ratios — and st.image scales height by the
  aspect, which made the pictures unequal sizes. Letterbox each crop
  onto the same canvas: the whole person stays visible without
  distorting the crop, and every portrait renders the same size.
  """
  portrait = person["image_rgb"]
  height, width = portrait.shape[:2]
  scale = min(canvas_w / width, canvas_h / height)
  resized = cv2.resize(
      portrait,
      (max(1, int(width * scale)), max(1, int(height * scale))),
  )
  portrait_h, portrait_w = resized.shape[:2]
  top = (canvas_h - portrait_h) // 2
  left = (canvas_w - portrait_w) // 2
  return cv2.copyMakeBorder(
      resized,
      top,
      canvas_h - portrait_h - top,
      left,
      canvas_w - portrait_w - left,
      cv2.BORDER_CONSTANT,
      value=40,
  )


def render_player_picker(video_path, scan):
  """Let the user pick which detected player to analyze before analysis.

  Renders the scan the flow just computed — the window read's result
  (Full Match: keyed by the confirmed window in the job store) or the
  inline practice scan (session-cached in `get_player_scan`), so every
  rerun (choice...) serves it instantly. This function must NOT call
  `get_player_scan` itself: it used to re-request the scan without the
  match window, a guaranteed cache miss, so the whole scan ran TWICE on
  every rerun and every picker interaction surfaced a second "looking
  for the players" spinner.

  Some camera framings never show both players in one frame, so each person
  gets their own clearest snapshot (computed in `find_player_candidates`)
  and the radio offers every person found. Returns (player_bbox,
  choice_label, picker_side): the chosen player's normalized bbox, a short
  label like "Player A" for display and caching, and the column rendered to
  the RIGHT of the picker pictures — the caller renders the open-video links
  and the annotated-video slot there.
  """
  st.subheader("Who should the coach watch?")
  # The picker pictures on the left; the player choice — and, rendered
  # later in the script, the open-video links — gather in a column to
  # their right, so the controls sit beside the picture they refer to
  # instead of stacked underneath it.
  picker_image_col, picker_side = st.columns([0.62, 0.38], gap="medium")
  persons = (scan or {}).get("persons") or []
  if not persons:
    with picker_image_col:
      st.caption(
          "We couldn't clearly separate the players in this video, so the "
          "coach will watch whoever is most visible in each frame."
      )
    return None, None, picker_side, None, None, None

  # Display as "Player A" / "Player B" for the picker UI
  # (internal labels are "A"/"B"; telemetry maps to "Player"/"Opponent")
  options = [f"Player {person['label']}" for person in persons]
  seeds = {}
  image_columns = list(picker_image_col.columns(len(persons)))
  for person, image_column in zip(persons, image_columns):
    label = person["label"]
    seeds[label] = person
    image_column.image(
        _picker_portrait(person),
        caption=f"Player {label}",
        width=220,
    )
  # A per-video widget key: loading a different video starts the picker
  # fresh instead of carrying the previous video's choice over.
  radio_key = f"_player_choice_{Path(video_path).stat().st_mtime_ns}"
  with picker_side:
    # A player choice is REQUIRED — analyzing with no chosen player makes no
    # sense (the coach would describe whoever is most visible in each frame),
    # so there is no "whole frame" fallback: the radio has no empty option.
    choice = st.radio(
        "Which player should I watch?", options, key=radio_key
    )
    if len(persons) == 1:
      # Honest about what the scan found (this footage surfaced exactly one
      # pose-detectable player across its sampled frames and serve moments):
      # a silently missing second choice reads like a bug, and inventing a
      # "Player B" from a fragmentary edge detection would track garbage.
      st.caption(
          "Only this one player was clearly detectable in the video. If "
          "this isn't you, this recording's other player cannot be "
          "tracked reliably — try a closer or wider camera angle next time."
      )
  if choice.startswith("Player "):
    label = choice.split(" ", 1)[1]
    person = seeds[label]
    return (
        person["bbox_norm"], choice, picker_side,
        person.get("appearance"),
        person.get("proportions"),
        person.get("embedding"),
    )
  return None, choice, picker_side, None, None, None


_shuttle_tracker_instance = None


def get_shuttle_tracker():
  """Return the app-wide shuttle tracker, or None if unavailable.

  The tracker (and its loaded network) is kept for the app lifetime, but
  availability is re-checked on every call so dropping the checkpoint into
  models/ takes effect without an app restart.
  """
  global _shuttle_tracker_instance
  if _shuttle_tracker_instance is None:
    _shuttle_tracker_instance = ShuttleTracker()
  return _shuttle_tracker_instance if _shuttle_tracker_instance.available else None


# ---------------------------------------------------------------------------
# Background jobs
#
# Every long phase (extraction, coach report, chat reply, video annotation)
# runs in a daemon thread instead of inside the script run. Streamlit honors
# any interaction that arrives while a script is running by cancelling that
# run at its next `st.foo()` yield point — during a minutes-long analysis
# that means a second click on the very same button (or a sidebar change, or
# a chat message) aborts the run mid-page, which is what leaves grayed ghost
# copies of the already-rendered widgets in the browser. With the heavy work
# off the script thread, a run lasts well under a second: interactions are
# cheap full reruns, nothing long can be cancelled, and a repeated click is
# a deliberate no-op (the running job continues instead of restarting).
#
# Workers never touch `st.*` or session state — Streamlit calls are not safe
# off the script thread. They report progress by writing plain fields into
# their job dict; a once-a-second polling fragment renders that state and
# triggers a full-app rerun on completion, where the script thread promotes
# the result into session state. The store lives in st.cache_resource
# because plain module globals are re-created on every script run.
# ---------------------------------------------------------------------------


class JobFailure(Exception):
  """A worker failure carrying a user-facing message and technical details."""

  def __init__(self, message, details=None):
    super().__init__(message)
    self.message = message
    self.details = message if details is None else details


@st.cache_resource
def _get_job_store():
  """Job dicts shared between the script thread and the worker threads."""
  return {
      "lock": threading.Lock(),
      "extraction": {},
      "report": {},
      "chat": {},
      "annotation": {},
      "prepare": {},
  }


def _start_job(section, job_key, worker, default_error_message, progress=""):
  """Start a background job unless one is already running for this key."""
  store = _get_job_store()
  with store["lock"]:
    existing = store[section].get(job_key)
    if existing is not None and existing["status"] == "running":
      return
    job = {
        "status": "running",
        "progress": progress,
        "text": [],
        "started": time.time(),
        "session": _get_session_marker(),
    }
    store[section][job_key] = job
  threading.Thread(
      target=_job_runner,
      args=(store, section, job_key, job, worker, default_error_message),
      daemon=True,
      name=f"coach-{section}",
  ).start()


def _job_runner(store, section, job_key, job, worker, default_error_message):
  """Run one background job; exceptions become the job's error state.

  Receives the store directly: worker threads have no Streamlit script
  context, so they never call `st.*` — not even the cached store lookup.
  """
  try:
    worker(job)
    with store["lock"]:
      if job["status"] == "running":
        job["status"] = "complete"
  except Exception as error:
    failure = (
        error if isinstance(error, JobFailure)
        else JobFailure(default_error_message, str(error))
    )
    with store["lock"]:
      job["status"] = "error"
      job["error_message"] = failure.message
      job["error_details"] = failure.details


def _job_state(section, job_key):
  """(status, job) for a job key, read under the store lock."""
  store = _get_job_store()
  with store["lock"]:
    job = store[section].get(job_key)
    return (job["status"] if job else None), job


def _get_session_marker():
  """A per-page-load id used to decide which jobs a page may promote.

  A page reload starts a new Streamlit session with empty session state,
  while the job store (a process-global cache) survives it. Finished jobs
  from an earlier page load must therefore never promote their results
  into a fresh page: the student has to click Analyze again for anything
  to show. Still-running jobs are different — their threads keep working
  regardless, so a reloaded page adopts them and receives the result when
  they finish.
  """
  marker = st.session_state.get("_session_marker")
  if not marker:
    marker = secrets.token_urlsafe(8)
    st.session_state["_session_marker"] = marker
  return marker


def _job_is_ours(job):
  """Whether this page load created the job; its result belongs to it."""
  return job.get("session") == _get_session_marker()


def _adopt_running_job(job):
  """Take ownership of a running job started by an earlier page load."""
  if job["status"] == "running" and job.get("session") != _get_session_marker():
    with _get_job_store()["lock"]:
      job["session"] = _get_session_marker()


def _consume_job(section, job_key):
  """Drop a finished job from the store once its result was promoted."""
  store = _get_job_store()
  with store["lock"]:
    store[section].pop(job_key, None)


@st.fragment(run_every=1)
def _status_job_fragment(section, job_key, idle_label, running_caption):
  """Live progress of a label-based background job.

  The main script renders this fragment only while the job is running, so
  the once-a-second polling stops as soon as the job is consumed. On
  completion it triggers a full-app rerun — from an idle script, i.e. the
  normal interaction path that cannot leave ghost widgets behind.
  """
  status, job = _job_state(section, job_key)
  if status is None:
    return
  if status != "running":
    st.rerun(scope="app")
    return
  elapsed = int(time.time() - job["started"])
  # Created standalone, without a `with` block: with-notation flips the
  # status to its completed checkmark the moment the block exits — which
  # here is the end of every one-second fragment run, so the box would
  # visibly alternate spinner/checkmark. Standalone it stays in the
  # running state it is re-rendered with each poll.
  status_box = st.status(
      job.get("progress") or idle_label, expanded=True, state="running"
  )
  status_box.caption(f"{running_caption} ({elapsed} s elapsed)")


@st.fragment(run_every=1)
def _report_status_fragment(job_key):
  """Live progress of the coach report generation job."""
  status, job = _job_state("report", job_key)
  if status is None:
    # Not started yet - show waiting state
    st.status("Your coach is thinking and will provide feedback here...", expanded=True, state="running")
    return
  if status == "running":
    elapsed = int(time.time() - job["started"])
    progress_msg = job.get("progress") or "Your coach is thinking and will provide feedback here..."
    status_box = st.status(progress_msg, expanded=True, state="running")
    status_box.caption(f"({elapsed} s elapsed)")
    # The report streams chunk by chunk into the job text while the model
    # writes it: showing the partial text here turns a minutes-long silent
    # timer into a report that visibly builds on screen (the worker's
    # streaming means the text arrives continuously; hiding it just makes
    # the student stare at a spinner).
    partial_text = "".join(job.get("text") or []).strip()
    if partial_text:
      st.markdown(partial_text)
  elif status == "error":
    st.status(job.get("error_message", "Report generation failed"), expanded=True, state="error")
  elif status == "complete":
    st.rerun(scope="app")
  elif status != "running":
    st.rerun(scope="app")


@st.fragment(run_every=1)
def _text_job_fragment(section, job_key, running_caption):
  """Live view of a streaming background job: the text written so far."""
  status, job = _job_state(section, job_key)
  if status is None:
    return
  if status != "running":
    st.rerun(scope="app")
    return
  text = "".join(job["text"])
  if text:
    st.markdown(text)
  st.caption(running_caption)


def _picker_hint(player_bbox):
  return (
      " You can also pick the other detected player, or 'Whole frame', "
      "in the player picker above."
      if player_bbox
      else ""
  )


_EXTRACT_ERROR = (
    "We couldn't finish extracting your video data. Check your video, "
    "then try again."
)
_PREPARE_ERROR = (
    "We couldn't read the match out of your video. Check the video, then "
    "try again."
)
_REPORT_ERROR = (
    "We couldn't finish the coaching report. Check your coaching "
    "connection, then try again."
)
_CHAT_ERROR = (
    "Your coach couldn't answer that. Check your coaching connection, "
    "then try again."
)
_ANNOTATION_ERROR = "We couldn't create the annotated video."


def _run_new_pipeline(video_path, player_record, opponent_record,
                      frame_bounds, progress=None):
  """Analyze the full match with the stage pipeline (Stages 1-4).

  The picker's chosen player seeds tracking label A, so the returned
  telemetry — rally rows, shuttle shot events, movement aggregates —
  describes that player. Keeps legacy fallback semantics: raises
  JobFailure when no rally activity was found, and returns the app job
  triple ``(telemetry, rallies, player_frames)`` where ``player_frames``
  is the per-rally identity map for the annotation pass (None when no
  identity evidence exists, e.g. tracking labelled no one).

  Runs the MLLM-optimized single-player coach config validated
  end-to-end on the full match (tests/test_single_player_mllm.py):
  strided low-res detection across 4 workers, no homography precompute
  (Stage 2 reuses frames it decodes anyway), and a shuttle budget whose
  fair shares fund the opening AND the closing rallies (TrackNet runs
  under the shared MPS lock; whatever the budget leaves falls back to
  pose-based stroke evidence).
  """
  from pipeline import perform_match_analysis, PipelineConfig, ShuttleConfig
  from coach_telemetry import build_coach_telemetry

  config = PipelineConfig(
      player_stride=15,
      player_target_imgsz=320,
      player_max_workers=4,
      player_batch_size=16,
      homography_precompute=False,
      play_span_stride=16,
      shuttle_config=ShuttleConfig(max_tracked_frames=2000),
  )
  stage4 = perform_match_analysis(
      video_path,
      frame_bounds=frame_bounds,
      player_seed=player_record,
      opponent_seed=opponent_record,
      shuttle_tracker=get_shuttle_tracker(),
      config=config,
      progress=progress,
  )
  pack = build_coach_telemetry(
      stage4,
      video_path=video_path,
      frame_bounds=frame_bounds,
      player_record=player_record,
      opponent_record=opponent_record,
  )
  if pack is None:
    raise JobFailure(
        "We couldn't find clear playing activity. Try a video with the "
        "court and players in view." + _picker_hint(
            (player_record or {}).get("bbox_norm")
        )
    )
  return pack


def _run_extraction_worker(job, video_path, mode, player_record,
                           opponent_record, frame_bounds=None):
  """Extract telemetry for one video in a background thread.

  Full Match mode runs the stage pipeline (``perform_match_analysis``):
  the picker's chosen player snapshot seeds the single-player coach
  tracking (near-side player, ReID-verified), and the pipeline
  re-segments rallies inside ``frame_bounds`` — the cleanup step's match
  window — itself. Without ``frame_bounds`` (practice mode, or the
  student's choice to skip trimming) the analysis covers the whole video.
  """
  chosen_player = player_record or {}
  player_bbox = chosen_player.get("bbox_norm")
  try:
    if mode == "Full Match":
      job["progress"] = "Looking at your movement and shot technique..."
      # The stage pipeline (pipeline.py, Stages 1-4) is the only match
      # engine: it runs the MLLM-optimized single-player coach config
      # (see _run_new_pipeline) — strided low-res detection over the play
      # spans, ReID-verified chosen player, and coach-facing Stage 4
      # tactical features. The picker's chosen player seeds label A, so
      # all rally rows describe that person; without a pick the near-side
      # player is auto-chosen. Progress strings surface in the app while
      # the stages run.
      try:
        match_pack = _run_new_pipeline(
            video_path, player_record, opponent_record, frame_bounds,
            progress=lambda text: job.__setitem__("progress", text),
        )
      except JobFailure:
        raise
      except Exception as pipeline_error:
        raise JobFailure(
            _EXTRACT_ERROR, str(pipeline_error)
        ) from pipeline_error
      telemetry, rallies, player_frames = match_pack
    else:
      player_frames = None
      job["progress"] = "Reviewing your movement and technique..."
      result = PoseAnalyzer().analyze(
          video_path,
          annotate=False,
      )
      if result is None:
        raise JobFailure(
            "We couldn't clearly see the player. Try a clip with the "
            "player visible from head to toe." + _picker_hint(player_bbox)
        )
      telemetry, _ = result
      rallies = []
      # Compute player tracking coverage from pose segment data
      segments = telemetry.get("segments", [])
      tracked = sum(s.get("frames_analyzed", 0) for s in segments)
      seen = sum(
          s.get("end_frame", 0) - s.get("start_frame", 0) + 1
          for s in segments
      )
      telemetry["player_tracking"] = {
          "frames_tracked": tracked,
          "frames_seen": seen,
          "coverage_ratio": round(tracked / seen, 3) if seen else 0.0,
      }
      shuttle_tracker = get_shuttle_tracker()
      if shuttle_tracker is not None:
        job["progress"] = "Tracking the shuttle in your clip..."
        shuttle_result = shuttle_tracker.track(video_path)
        if shuttle_result and shuttle_result.get("ranges"):
          telemetry["shuttle_metrics"] = compact_summary(
              shuttle_result["ranges"][0]
          )
          # Join shuttle positions with the pose-estimated impact:
          # contact height, reversal confirmation, and in/out speeds.
          capture = cv2.VideoCapture(video_path)
          video_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
          video_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
          capture.release()
          impact = telemetry.get("impact_metrics", {})
          tracked_frame_indices = {fd["frame_idx"] for fd in telemetry.get("frame_data", [])}
          all_shuttle_frames = shuttle_result["ranges"][0].get("frames", [])
          filtered_shuttle_frames = [fp for fp in all_shuttle_frames if fp.get("frame_idx") in tracked_frame_indices]
          joined = contact_metrics(
              filtered_shuttle_frames,
              impact.get("impact_frame"),
              telemetry["clip_metadata"]["fps"],
              video_width,
              video_height,
              nose_y=impact.get("nose_y_normalized"),
              wrist_y=impact.get("wrist_y_normalized"),
          )
          if joined is not None:
            telemetry["contact_metrics"] = joined
  except JobFailure:
    raise
  except Exception as error:
    raise JobFailure(_EXTRACT_ERROR, str(error)) from error
  job["telemetry"] = telemetry
  job["rallies"] = rallies
  job["player_frames"] = player_frames


def _segment_rallies_in_window(video_path, start_frame, end_frame):
  """Rally spans inside the confirmed window (dense motion decode; lazy).

  The stage pipeline segments rallies itself — play spans in Stage 1.5 and
  rally rows in Stage 4 — so the app no longer decodes the window a second
  time just to have rally boundaries. Only the paths the pipeline does not
  replace ask for this: the serve-moment fallback of the player scan and
  the legacy extraction engine. Bounded to the window, so the decode costs
  one-for-one with the trim.
  """
  capture = cv2.VideoCapture(video_path)
  fps = capture.get(cv2.CAP_PROP_FPS) or 30
  capture.release()
  rallies = segment_match_rallies(
      video_path, frame_bounds=(start_frame, end_frame)
  )
  return clip_rallies_to_window(rallies, start_frame, end_frame, fps)


def _run_window_read_worker(job, video_path, start_frame, end_frame):
  """Read the student's confirmed window, in a thread.

  What the page waits for is the player identification: a 14-frame YOLO
  sample plus one OSNet batch — seconds, not minutes. Rally segmentation
  is NOT part of the read anymore: it decoded every window frame (~52 s
  for a 17-minute match) to duplicate work the stage pipeline does again
  inside the extraction (play spans, Stage 4 rally rows). The rally spans
  are computed lazily only where they are consumed — the serve-moment
  fallback (scan found fewer than two figures) and the legacy extraction
  engine — via `_segment_rallies_in_window`.
  """
  try:
    capture = cv2.VideoCapture(video_path)
    fps = capture.get(cv2.CAP_PROP_FPS) or 30
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    scan = find_player_candidates(
        video_path, frame_bounds=(start_frame, end_frame)
    )
    rallies = []
    if scan and len(scan.get("persons") or []) < 2:
      # Rare fallback: the scan never found two figures (some camera
      # framings never show both players at once). Resolve the second
      # player from serve moments — the one step that needs rally spans,
      # so the dense motion decode pays its cost only here.
      rallies = _segment_rallies_in_window(video_path, start_frame, end_frame)
      if rallies:
        scan = extend_scan_with_serve_moments(video_path, scan, rallies)
  except Exception as error:
    raise JobFailure(_PREPARE_ERROR, str(error)) from error
  job["result"] = {
      "fps": fps,
      "total_frames": total_frames,
      "rallies": rallies,
      "scan": scan,
  }


def _ensure_window_read(video_path, window_frames):
  """Start (or adopt) the windowed match read; None while it is running.

  Keyed by the video's signature + the confirmed window: a completed read
  is deterministic for that range, so it doubles as a process-global
  cache — a page reload or a re-selection of the same file reuses it,
  boundary unchanged, instead of paying the tens of seconds again.
  Adjusting the handles commits a new window, which keys a fresh read. A
  running job is adopted across reloads (the daemon thread keeps working
  and this page receives the result). When complete, returns
  {"fps", "total_frames", "rallies", "scan"}.
  """
  read_key = video_signature(video_path) + (tuple(window_frames),)
  status, read_job = _job_state("prepare", read_key)
  if status == "running":
    _adopt_running_job(read_job)
  elif status == "error":
    st.error(read_job["error_message"])
    with st.expander("Technical details"):
      st.code(read_job["error_details"])
    if st.button("Try reading the match again", key="retry_prepare"):
      _consume_job("prepare", read_key)
      _start_job(
          "prepare",
          read_key,
          lambda job: _run_window_read_worker(
              job, video_path, *window_frames
          ),
          _PREPARE_ERROR,
          progress="Reading your match...",
      )
      _status_job_fragment(
          "prepare",
          read_key,
          "Reading your match...",
          "The scan runs in the background; the player picker appears "
          "here when it is ready.",
      )
    return None
  elif status == "complete":
    return read_job["result"]
  # No read yet for this window: start it now (the boundary step is the
  # trigger — the picker cannot render without the rallies and the scan).
  _start_job(
      "prepare",
      read_key,
      lambda job: _run_window_read_worker(job, video_path, *window_frames),
      _PREPARE_ERROR,
      progress="Reading your match...",
  )
  _status_job_fragment(
      "prepare",
      read_key,
      "Reading your match...",
      "The scan runs in the background; the player picker appears here "
      "when it is ready.",
  )
  return None


def _run_report_worker(job, backend, analysis_model, api_key, ollama_base_url,
                       mode, video_path, telemetry):
  """Generate the coach report in a background thread, chunk by chunk."""
  consultation = CoachConsultation(
      backend=backend,
      model_name=analysis_model,
      api_key=api_key or None,
      base_url=ollama_base_url,
  )
  try:
    if mode == "Full Match":
      stream = consultation.stream_match_feedback(video_path, telemetry)
    else:
      stream = consultation.stream_feedback(video_path, telemetry)
    for chunk in stream:
      job["text"].append(chunk)
  except Exception as error:
    raise JobFailure(_REPORT_ERROR, str(error)) from error
  if not "".join(job["text"]).strip():
    raise JobFailure(_REPORT_ERROR, "The coach returned an empty report.")


def _run_chat_worker(job, backend, analysis_model, api_key, ollama_base_url,
                     video_path, telemetry, chat_feedback, messages):
  """Answer one chat question in a background thread, chunk by chunk."""
  consultation = CoachConsultation(
      backend=backend,
      model_name=analysis_model,
      api_key=api_key or None,
      base_url=ollama_base_url,
  )
  try:
    for chunk in consultation.stream_chat_reply(
        video_path, telemetry, chat_feedback, messages
    ):
      job["text"].append(chunk)
  except Exception as error:
    raise JobFailure(_CHAT_ERROR, str(error)) from error
  if not "".join(job["text"]).strip():
    raise JobFailure(_CHAT_ERROR, "The coach returned an empty answer.")


def _run_annotation_worker(job, video_path, segments, player_bbox,
                           player_frames=None, prioritized_frames=None):
  """Write the annotated video in a background thread.

  Match mode renders from the extraction's recorded identity map — the
  same DualIdentityLabeler Player A / Player B labels the metrics belong
  to — with no second inference pass. When the extraction produced a
  prioritized frame set (Stage 4.5), only those coaching moments are
  rendered instead of every rally cadence frame. Practice mode (or a
  match where no identity was recorded, e.g. the picker found no
  players) keeps the original MediaPipe pass.
  """
  try:
    if player_frames:
      if isinstance(prioritized_frames, dict):
        prioritized_frames = prioritized_frames.get("frames") or None
      annotated_path = annotate_match_video(
          video_path, segments or [], player_frames,
          prioritized_frames=prioritized_frames,
      )
      if annotated_path is None:
        raise JobFailure(
            "We couldn't create an annotated video from this clip."
        )
      job["annotated_video_path"] = annotated_path
      return
    result = PoseAnalyzer().analyze(
        video_path,
        segments=segments,
        annotate=True,
    )
  except JobFailure:
    raise
  except Exception as error:
    raise JobFailure(_ANNOTATION_ERROR, str(error)) from error
  if result is None:
    raise JobFailure(
        "We couldn't create an annotated video from this clip."
    )
  _, annotated_path = result
  job["annotated_video_path"] = annotated_path


@st.cache_resource
def get_video_player_server():
  token = secrets.token_urlsafe(24)
  video_paths = {}
  paths_lock = threading.Lock()

  # A separate local request opens the player without rerunning Streamlit analysis.
  class PlayerRequestHandler(BaseHTTPRequestHandler):
    """Open a selected video in the computer's player through a local link."""

    def do_GET(self):
      endpoint = self.path.split("?", 1)[0]
      video_kind = next(
          (
              kind for kind in ("original", "annotated")
              if endpoint == f"/{token}/{kind}"
          ),
          None,
      )
      with paths_lock:
        video_path = video_paths.get(video_kind) if video_kind else None

      if not video_path or not Path(video_path).is_file():
        self.send_error(404)
        return

      try:
        open_video_in_player(video_path)
      except Exception:
        self.send_error(500)
        return

      self.send_response(200)
      self.send_header("Content-Type", "text/html; charset=utf-8")
      self.end_headers()
      self.wfile.write(b"<p>Opening video in your player.</p>")

    def log_message(self, format_string, *args):
      return

  server = ThreadingHTTPServer(("127.0.0.1", 0), PlayerRequestHandler)
  threading.Thread(target=server.serve_forever, daemon=True).start()
  return server, token, video_paths, paths_lock


st.set_page_config(page_title="ApexBadminton", page_icon="🏸", layout="wide")
st.title("🏸 ApexBadminton - AI Badminton Coach")
st.write("Choose a badminton video for AI Coach analysis.")


st.sidebar.header("Configuration")
backend = st.sidebar.radio(
  "Coaching model", ["Ollama", "Gemini"], key="backend"
)

api_key = ""
gemini_model = "gemini-3.8-flash"
ollama_base_url = "http://localhost:11434"
ollama_model = "gemma4:31b"

if backend == "Gemini":
  api_key = st.sidebar.text_input(
      "Gemini API key",
      type="password",
      help="Get your key from Google AI Studio",
      key="gemini_api_key",
  )
  gemini_model = st.sidebar.text_input(
      "Gemini model", value=gemini_model, key="gemini_model"
  )
  if not api_key:
    st.sidebar.warning("Enter a Gemini API key to use Gemini.")
else:
  ollama_base_url = st.sidebar.text_input(
      "Ollama URL", value=ollama_base_url, key="ollama_base_url"
  ).rstrip("/")
  ollama_model = st.sidebar.text_input(
      "Ollama model", value=ollama_model, key="ollama_model"
  )
  st.sidebar.caption(
      "Ollama receives a small set of sampled frames (dense near the "
      "estimated impact for practice clips; impact-anchored frames per "
      "activity window for matches, opening and closing windows first). "
      "Gemini receives the full clip for practice and a highlight reel of "
      "coaching moments for matches. "
      "The local model must be running with its model pulled."
  )

if get_shuttle_tracker() is not None:
  st.sidebar.caption(
      "Shuttle tracking is enabled: TrackNetV3 (TrackNet stage) locates "
      "the shuttle in prioritized coaching-moment frames, and its "
      "telemetry joins the coaching prompts."
  )

if st.button("Browse files", type="primary", key="browse_video"):
  try:
    selected_path = choose_local_video()
    if selected_path:
      selected_file = Path(selected_path).expanduser().resolve()
      if selected_file.suffix.lower() not in {".mp4", ".mov", ".avi"}:
        st.error("Choose an .mp4, .mov, or .avi video file.")
      else:
        st.session_state["selected_video_path"] = str(selected_file)
        st.session_state.pop("_classification_signature", None)
  except Exception as error:
    st.error(f"Could not open the local file chooser: {error}")

video_path = st.session_state.get("selected_video_path")
if video_path and not Path(video_path).is_file():
  st.error("The selected video file is no longer available.")
  video_path = None
  st.session_state.pop("selected_video_path", None)

if video_path is not None:
  # Open Video sits beside the selected video's name, so it works in every
  # state of the page. Its server registration happens first: a link
  # click never reruns the script, so the player path must already be
  # written when the link renders.
  player_server, player_token, player_paths, player_paths_lock = (
      get_video_player_server()
  )
  with player_paths_lock:
    player_paths["original"] = video_path
  selected_caption, open_video_col = st.columns(
      [0.72, 0.28], gap="small", vertical_alignment="center"
  )
  selected_caption.caption(f"Selected video: {Path(video_path).name}")
  open_video_col.link_button(
      "Open Video",
      f"http://127.0.0.1:{player_server.server_port}/{player_token}/original",
      width="stretch",
      type="primary",
  )
  classification = classify_video(video_path)

  # The boundary step is INSTANT (a header read): the student sets the
  # window first, and the match read then decodes exactly that range in a
  # background job — trimming the recording's head cuts the read's decode
  # one-for-one. The read carries the player identification (and rally
  # spans only for the rare serve-moment fallback of the picker). It is
  # keyed by the confirmed window in the process-global job store, so
  # unchanged boundaries reload for free.
  match_window = None
  if classification["mode"] == "Full Match":
    match_window = render_match_window_control(
        video_path, classification["fps"], classification["total_frames"]
    )
    scan_result = _ensure_window_read(
        video_path,
        (
            (match_window["start_frame"], match_window["end_frame"])
            if match_window is not None
            else (0, classification["total_frames"] - 1)
        ),
    )
    if scan_result is None:
      # Still reading (or failed — that UI rendered above). The Open Video
      # link already rendered beside the selected video's name with the
      # player path registered there, the boundary handles above stay
      # live, and the script stops before the picker and analysis flow,
      # which needs the result; the polling fragment triggers the rerun
      # that renders it the moment the read completes. A handle change
      # keys a fresh read for the new window.
      st.caption(
          "The player picker will appear here as soon as the read of your "
          "selected footage finishes. This page stays interactive — the "
          "boundary handles above stay adjustable while it runs."
      )
      st.stop()
    scan = scan_result["scan"]
  else:
    # Practice clips have no window step: the inline identification scan
    # (session-cached per video) serves the picker directly.
    scan = get_player_scan(video_path)

  # Pick the player to follow before any analysis starts; the choice is
  # remembered in session state and reset when a different video is loaded.
  # The fifth value is the picker's side column, right of the picker frame;
  # the sixth is the chosen player's OSNet person embedding.
  (
      player_bbox,
      player_choice,
      picker_side,
      player_appearance,
      player_proportions,
      player_embedding,
  ) = render_player_picker(video_path, scan)

  # Extraction (rallies, pose, shuttle) never touches the coaching backend,
  # so its cache key covers only the video, its detected mode, and the
  # picked player: extracted telemetry survives coaching-model changes. The
  # coach report is cached under a key that additionally pins the
  # backend/model.
  # BOTH picker records go to the extraction: the chosen one seeds the
  # chosen-player tracking, and both seed the dual-identity labeler whose
  # Player A / Player B recording keeps labels consistent across rallies
  # and court-end swaps for the annotated video.
  chosen_record = None
  opponent_record = None
  if player_choice and player_choice.startswith("Player "):
    picked_label = player_choice.split(" ", 1)[1]
    scan_persons = (scan or {}).get("persons") or []
    chosen_record = next(
        (p for p in scan_persons if p.get("label") == picked_label), None
    )
    opponent_record = next(
        (
            p for p in scan_persons
            if p.get("label") and p.get("label") != picked_label
        ),
        None,
    )
  extraction_key = (
      str(Path(video_path).resolve()),
      Path(video_path).stat().st_size,
      Path(video_path).stat().st_mtime_ns,
      classification["mode"],
      player_choice,
  )
  extraction_record = st.session_state.get("_extraction_record")
  if extraction_record and extraction_record.get("key") != extraction_key:
    extraction_record = None
  # Promote a finished extraction into the session record BEFORE anything
  # renders. On the rerun that first sees a completed job, the annotated
  # slot, the report area, and the player-server paths below all read this
  # record in the same pass — promoting further down the script left the
  # slot a beat stale ("Available after analysis." with no generate button
  # on exactly the rerun where the data became ready).
  extraction_job_status, extraction_job = _job_state(
      "extraction", extraction_key
  )
  if extraction_job_status == "running":
    # The job may have been started by an earlier page load (the student
    # reloaded mid-analysis); adopting it keeps the live progress visible
    # here and lands its result in this session when it finishes.
    _adopt_running_job(extraction_job)
  elif extraction_job_status == "complete" and _job_is_ours(extraction_job):
    # Promote exactly once, consuming the job as it promotes: later reruns
    # — and page reloads, which start a fresh session — must not resurrect
    # a finished analysis the student did not ask for on this page load. A
    # re-analysis produces a new job whose result replaces this record the
    # same way.
    with _get_job_store()["lock"]:
      extracted_telemetry = extraction_job["telemetry"]
      extracted_rallies = extraction_job["rallies"]
      _get_job_store()["extraction"].pop(extraction_key, None)
    st.session_state["_extraction_record"] = {
        "key": extraction_key,
        "telemetry": extracted_telemetry,
        "rallies": extracted_rallies,
        "player_frames": extraction_job.get("player_frames"),
        "annotated_video_path": None,
        "job_started": extraction_job["started"],
    }
    extraction_record = st.session_state.get("_extraction_record")

  # Promote a finished annotation the same way, BEFORE the player-server
  # paths below are written: on the rerun that first sees the completed
  # annotation, the "Open annotated video" link renders in this pass —
  # promoting it inside the slot instead left the server's recorded
  # annotated path unset for exactly that rerun, so every click on the
  # fresh link answered 404 (a link click never reruns the script to fix
  # it). The annotation must come from the CURRENT extraction's data: its
  # job belongs to this page load and started after this extraction did.
  annotation_job_status, annotation_job = _job_state(
      "annotation", extraction_key
  )
  if (
      annotation_job_status == "complete"
      and extraction_record is not None
      and _job_is_ours(annotation_job)
      and annotation_job["started"] > extraction_record["job_started"]
  ):
    with _get_job_store()["lock"]:
      extraction_record["annotated_video_path"] = annotation_job[
          "annotated_video_path"
      ]
      _get_job_store()["annotation"].pop(extraction_key, None)
    st.session_state["_extraction_record"] = extraction_record

  analysis_model = gemini_model if backend == "Gemini" else ollama_model
  feedback_key = extraction_key + (backend, analysis_model)
  feedback_record = st.session_state.get("_feedback_record")
  if feedback_record and feedback_record.get("key") != feedback_key:
    feedback_record = None

  player_server, player_token, player_paths, player_paths_lock = (
      get_video_player_server()
  )
  with player_paths_lock:
    player_paths["original"] = video_path
    player_paths["annotated"] = (
        extraction_record.get("annotated_video_path")
        if extraction_record
        else None
    )
  player_url = f"http://127.0.0.1:{player_server.server_port}/{player_token}"

  # The annotated-video slot stays in the picker's side column, right of
  # the picker frame — the original video's Open Video link moved up beside
  # the selected video's name. The slot renders AFTER the promotions and
  # the player-server paths write above, so on the rerun that promotes a
  # finished annotation the open link renders in the same pass with the
  # annotated path already in place (a link click never reruns the script
  # to repair it).
  with picker_side:
    annotation_status, annotation_job = _job_state(
        "annotation", extraction_key
    )
    if annotation_status == "error" and _job_is_ours(annotation_job):
      st.error(annotation_job["error_message"])
      with st.expander("Technical details"):
        st.code(annotation_job["error_details"])
      annotation_status = None
    annotated_path = (
        extraction_record.get("annotated_video_path")
        if extraction_record
        else None
    )
    # A single slot holds either the generate button or the open link, so
    # generation can swap one for the other in the same run; while the
    # annotation runs, a polling fragment takes the slot's place and
    # keeps the page interactive (nothing long-running in the script —
    # no ghost widgets from cancelled runs). Before any analysis the
    # button is rendered disabled instead of hidden, so the slot is the
    # same widget the student will click once the analysis completes.
    annotated_slot = st.empty()
    annotation_visible = (
        annotation_status == "running"
        and extraction_record is not None
        and _job_is_ours(annotation_job)
        and annotation_job["started"] > extraction_record["job_started"]
    )
    if annotation_visible:
      _status_job_fragment(
          "annotation",
          extraction_key,
          "Creating your annotated video...",
          "The annotated video is written in the background; the open "
          "link appears here when it is ready.",
      )
    elif annotated_path and Path(annotated_path).is_file():
      annotated_slot.link_button(
          "Open annotated video", f"{player_url}/annotated"
      )
      # Identity honesty: when much of the match was labelled with a "?"
      # rather than a confident Player A / Player B, say so next to the
      # video instead of letting the chips speak for themselves.
      dual = (extraction_record or {}).get("telemetry", {}).get(
          "dual_tracking"
      ) or {}
      if dual and dual.get("verified_ratio", 1.0) < 0.5:
        st.caption(
            "Player A / Player B labels were uncertain for much of this "
            f"match ({int(round(dual.get('verified_ratio', 0.0) * 100))}% "
            "verified) — watch for gray \"?\" chips in the video."
        )
    elif extraction_record:
      # Writing a second video takes minutes, so it runs in the
      # background and is started only when asked.
      if annotated_slot.button(
          "Generate annotated video", key="generate_annotation"
      ):
        # An annotation for the PREVIOUS extraction round may still be
        # occupying this key (running or finished); its result can never
        # be promoted onto the current record, so drop it and start
        # fresh instead of silently no-oping the click.
        if annotation_job is not None and not (
            annotation_job["status"] == "running"
            and _job_is_ours(annotation_job)
            and annotation_job["started"] > extraction_record["job_started"]
        ):
          _consume_job("annotation", extraction_key)
        segments = (
            extraction_record.get("rallies")
            if classification["mode"] == "Full Match"
            else None
        )
        recorded_frames = (
            extraction_record.get("player_frames") or None
        )
        prioritized_frames = (
            (extraction_record.get("telemetry") or {}).get(
                "prioritized_frames"
            )
            or None
        )
        _start_job(
            "annotation",
            extraction_key,
            lambda job: _run_annotation_worker(
                job, video_path, segments, player_bbox,
                player_frames=recorded_frames,
                prioritized_frames=prioritized_frames,
            ),
            _ANNOTATION_ERROR,
            progress="Creating your annotated video...",
        )
        # The click handler runs after this run read the slot's job state
        # at the top, so the just-started job is invisible to that read —
        # without re-rendering here, the progress fragment would first
        # appear only on the NEXT interaction and the click would look
        # like a no-op (and nothing would poll the job to a completion
        # rerun).
        annotation_status, annotation_job = _job_state(
            "annotation", extraction_key
        )
        if annotation_status == "running":
          annotated_slot.empty()
          _status_job_fragment(
              "annotation",
              extraction_key,
              "Creating your annotated video...",
              "The annotated video is written in the background; the "
              "open link appears here when it is ready.",
          )
    else:
      annotated_slot.button(
          "Generate annotated video",
          key="generate_annotation",
          disabled=True,
          help="Run Analyze Video first — generating becomes available "
          "once the analysis completes.",
      )

  # The analysis occupies the main column; the coach chat is a panel on the
  # right. Streamlit has no docked right panel — a column is the idiom.
  # Nested inside the column, st.chat_input renders inline under the panel
  # header (it is pinned to the bottom of the page only when called in the
  # main body of the app).
  analysis_column, chat_column = st.columns([0.62, 0.38], gap="large")

  with analysis_column:
    if st.button(
        "Analyze Video",
        type="secondary" if extraction_record else "primary",
        key="analyze_video",
    ):
      # Phase A: extract telemetry only, in a background thread. No LLM is
      # involved, so this works even with no coaching backend configured —
      # the coach report and the chat are separate, later steps. The run
      # itself ends in milliseconds: a synchronous minutes-long analysis
      # here would hold the script hostage, and Streamlit honors the next
      # interaction (even a second click on this very button) by cancelling
      # the run at its next yield point, which is what leaves grayed ghost
      # copies of the already-rendered widgets in the browser.
      # Fresh data also earns the coach report a fresh automatic attempt,
      # even if one failed earlier for this same video.
      st.session_state.pop("_feedback_attempted_key", None)
      _start_job(
          "extraction",
          extraction_key,
          lambda job: _run_extraction_worker(
              job, video_path, classification["mode"], chosen_record,
              opponent_record,
              frame_bounds=(
                  (match_window["start_frame"], match_window["end_frame"])
                  if match_window is not None
                  else None
              ),
          ),
          _EXTRACT_ERROR,
          progress="Reviewing your video...",
      )

    job_status, extraction_job = _job_state("extraction", extraction_key)
    if job_status == "running":
      # A once-a-second fragment shows live progress and triggers a full
      # rerun when the extraction finishes or fails; the main script stays
      # idle, so nothing user-visible can be cancelled mid-page.
      _status_job_fragment(
          "extraction",
          extraction_key,
          "Reviewing your video...",
          "The analysis runs in the background; results appear here when "
          "ready.",
      )
    elif job_status == "error" and _job_is_ours(extraction_job):
      st.error(extraction_job["error_message"])
      with st.expander("Technical details"):
        st.code(extraction_job["error_details"])
    # A completed job from this page load was already promoted above the
    # columns, so nothing renders here for it — the post-extraction UI
    # below picks it up in this same run. A finished job from an earlier
    # page load is deliberately ignored everywhere: a reloaded page shows
    # no old results until Analyze is clicked again.

    extraction_record = st.session_state.get("_extraction_record")
    extraction_valid = bool(
        extraction_record and extraction_record.get("key") == extraction_key
    )

    if extraction_valid:
      # No loud "Video data extracted" banner: the data being ready is
      # already visible (the coverage note below, the live chat panel, the
      # coach's feedback taking shape here), and the coach's own status
      # line is what the student is waiting for.
      telemetry = extraction_record["telemetry"]
      tracking_stats = telemetry.get("player_tracking")
      if (
          tracking_stats
          and player_choice
          and str(player_choice).startswith("Player ")
      ):
        set_identity = tracking_stats.get("set_identity") or {}
        guessed = [
            str(set_id)
            for set_id, note in set_identity.items()
            if note == "position guess"
        ]
        if guessed:
          swap_word = "side swap" if len(guessed) == 1 else "side swaps"
          st.warning(
              "Both players look alike (same-colored kit), so across the "
              f"{swap_word} the coach guessed which one was yours by "
              "position. Please double-check the annotated video, or "
              "re-pick the other player if the guess looks wrong."
          )

      llm_ready = (
          (backend == "Gemini" and api_key and gemini_model.strip())
          or (backend == "Ollama" and ollama_model.strip())
      )

      def start_report_job():
        # The report is generated in a background thread and streamed into
        # the page by a polling fragment; the run itself ends immediately,
        # so no interaction can cancel it mid-write.
        _start_job(
            "report",
            feedback_key,
            lambda job: _run_report_worker(
                job, backend, analysis_model, api_key, ollama_base_url,
                classification["mode"], video_path, telemetry,
            ),
            _REPORT_ERROR,
        )

      report_status, report_job = _job_state("report", feedback_key)
      if report_status == "running":
        # Adopt a report started by an earlier page load: it keeps
        # streaming here and promotes when it finishes.
        _adopt_running_job(report_job)
      elif report_status == "complete" and _job_is_ours(report_job):
        # Promote the finished report into the session record (a
        # script-thread write — session state is not safe from the worker)
        # and consume the job so no later rerun or page reload re-promotes
        # it.
        with _get_job_store()["lock"]:
          report_text = "".join(report_job["text"]).strip()
          _get_job_store()["report"].pop(feedback_key, None)
        st.session_state["_feedback_record"] = {
            "key": feedback_key,
            "feedback": report_text,
        }
        report_status = None
        # The local record above was read before this run started; re-read
        # it so the promoted report renders below instead of a retry
        # button.
        feedback_record = st.session_state.get("_feedback_record")

      report_missing = not (
          feedback_record and feedback_record.get("key") == feedback_key
      )
      attempted = (
          st.session_state.get("_feedback_attempted_key") == feedback_key
      )
      if report_missing:
        # The report starts automatically once extraction data exists — the
        # student asked for a coach, not for a second button — unless it was
        # already attempted for this data (no retry loops on every rerun) or
        # the coaching backend is not configured.
        if llm_ready and not attempted:
          st.session_state["_feedback_attempted_key"] = feedback_key
          start_report_job()
          report_status = "running"
        # Show report status fragment when LLM is ready
        _report_status_fragment(feedback_key)
        if report_status == "error":
          if report_status == "error":
            st.error(report_job["error_message"])
            with st.expander("Technical details"):
              st.code(report_job["error_details"])
          # Not auto-started (backend unconfigured or a failed attempt): an
          # explicit button retries on demand.
          if st.button(
              "Get Coach Feedback", type="primary", key="coach_feedback"
          ):
            if not llm_ready:
              if backend == "Gemini" and not api_key:
                st.error(
                    "Please enter your Gemini API key in the sidebar first."
                )
              elif backend == "Gemini" and not gemini_model.strip():
                st.error("Enter a Gemini model name in the sidebar.")
              else:
                st.error("Enter an Ollama model name in the sidebar.")
            else:
              st.session_state.pop("_feedback_attempted_key", None)
              start_report_job()

      feedback_record = st.session_state.get("_feedback_record")
      if feedback_record and feedback_record.get("key") == feedback_key:
        st.markdown("---")
        st.markdown(feedback_record["feedback"])

      with st.expander(
          "View Match Telemetry" if classification["mode"] == "Full Match"
          else "View Extracted JSON Telemetry"
      ):
        st.json(telemetry)
      if classification["mode"] == "Full Match":
        st.download_button(
            "Download Match Telemetry JSON",
            data=json.dumps(telemetry, indent=2),
            file_name="match_telemetry.json",
            mime="application/json",
            key="match_telemetry_download",
        )

  with chat_column:
    st.subheader("Coach chat")
    if not extraction_valid:
      st.caption(
          "Analyze the video first — your coach chat will appear here."
      )
    else:
      # Chat is keyed by the extraction (video + picked player), so it
      # starts fresh for a new video or player and survives coaching-model
      # changes; the report joins the context as soon as it exists.
      chat_state = st.session_state.get("_chat_state")
      if not chat_state or chat_state.get("key") != extraction_key:
        chat_state = {"key": extraction_key, "messages": []}
        st.session_state["_chat_state"] = chat_state
      # Promote a finished (or failed) answer BEFORE rendering the history,
      # so the completed exchange shows up in order in this same run. The
      # pending rendering below re-reads `pending_job_key` so it also
      # covers a question sent in this very run.
      pending_chat_key = chat_state.get("pending_job_key")
      chat_error_job = None
      if pending_chat_key:
        chat_status, chat_job = _job_state("chat", pending_chat_key)
        if chat_status is None:
          # The app restarted since the question was sent; the job is gone.
          chat_state["pending_job_key"] = None
        elif chat_status == "complete" and _job_is_ours(chat_job):
          # Promote the finished answer into the history and consume the
          # job so no later rerun or page reload re-promotes it.
          with _get_job_store()["lock"]:
            reply_text = "".join(chat_job["text"]).strip()
            _get_job_store()["chat"].pop(pending_chat_key, None)
          chat_state["messages"].append(
              {"role": "assistant", "content": reply_text}
          )
          chat_state["pending_job_key"] = None
        elif chat_status == "error" and _job_is_ours(chat_job):
          # Roll the question back so the student can retry cleanly.
          chat_state["messages"].pop()
          chat_state["pending_job_key"] = None
          chat_error_job = chat_job
          _consume_job("chat", pending_chat_key)
        elif chat_status != "running" and chat_job is not None:
          # A finished job from an earlier page load is not this page's
          # answer; drop it and unlock the input.
          chat_state["pending_job_key"] = None
          _consume_job("chat", pending_chat_key)
        # status "running": the answer still streams in via the fragment
        # below — pending stays set until it promotes above.
      st.caption(
          "Ask coach about your feedback or anything else in the match"
      )
      # Nested inside a column, st.chat_input renders inline right here —
      # it is pinned to the bottom of the page only when called in the
      # main body of the app.
      user_question = st.chat_input(
          "Ask your coach about this video...",
          key="coach_chat_input",
          disabled=bool(chat_state.get("pending_job_key")),
      )
      if user_question:
        if backend == "Gemini" and not api_key:
          st.error("Please enter your Gemini API key in the sidebar first.")
        elif backend == "Gemini" and not gemini_model.strip():
          st.error("Enter a Gemini model name in the sidebar.")
        elif backend == "Ollama" and not ollama_model.strip():
          st.error("Enter an Ollama model name in the sidebar.")
        elif chat_state.get("pending_job_key") is not None:
          # The input above is disabled while an answer streams; this guard
          # only covers the split second before that state renders.
          st.warning("One answer at a time — wait for the current answer.")
        else:
          chat_feedback = (
              feedback_record.get("feedback")
              if (
                  feedback_record
                  and feedback_record.get("key") == feedback_key
              )
              else None
          )
          chat_state["messages"].append(
              {"role": "user", "content": user_question}
          )
          # One pending answer at a time keeps replies in order with their
          # questions. The answer is generated in a background thread and
          # streamed into the page by the polling fragment; the run itself
          # ends immediately, so no interaction can cancel it mid-write.
          chat_job_key = feedback_key + ("chat", len(chat_state["messages"]))
          chat_state["pending_job_key"] = chat_job_key
          _start_job(
              "chat",
              chat_job_key,
              lambda job, messages=list(chat_state["messages"]): (
                  _run_chat_worker(
                      job, backend, analysis_model, api_key, ollama_base_url,
                      video_path, extraction_record["telemetry"],
                      chat_feedback, messages,
                  )
              ),
              _CHAT_ERROR,
          )
      for message in chat_state["messages"]:
        with st.chat_message(message["role"]):
          st.markdown(message["content"])
      if chat_error_job is not None:
        st.error(chat_error_job["error_message"])
        with st.expander("Technical details"):
          st.code(chat_error_job["error_details"])
      elif chat_state.get("pending_job_key") is not None:
        # The answer streams in via the polling fragment. This also covers
        # the turn sent in this run: the history above was drawn before
        # the input was handled, so the new question and its growing
        # answer render here; the next full rerun redraws everything from
        # the history. No st.rerun() here — aborting a run from inside
        # the column containers is what left ghost copies of the widgets
        # in the browser.
        with st.chat_message("assistant"):
          _text_job_fragment(
              "chat",
              chat_state["pending_job_key"],
              "The coach is thinking...",
          )