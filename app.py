import json
import os
import secrets
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import streamlit as st

from coach import CoachConsultation
from match_analysis import process_full_match
from pose_analysis import PoseAnalyzer
from shuttle_tracking import ShuttleTracker, compact_summary, contact_metrics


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


@st.cache_resource
def get_video_player_server():
  token = secrets.token_urlsafe(24)
  video_paths = {}
  paths_lock = threading.Lock()

  class PlayerRequestHandler(BaseHTTPRequestHandler):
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


st.set_page_config(page_title="AI Badminton Coach", page_icon="🏸", layout="wide")
st.title("🏸 Personal AI Badminton Coach")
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
  )
  gemini_model = st.sidebar.text_input("Gemini model", value=gemini_model)
  if not api_key:
    st.sidebar.warning("Enter a Gemini API key to use Gemini.")
else:
  ollama_base_url = st.sidebar.text_input(
      "Ollama URL", value=ollama_base_url
  ).rstrip("/")
  ollama_model = st.sidebar.text_input("Ollama model", value=ollama_model)
  st.sidebar.caption(
      "Ollama receives a small set of sampled frames (dense near the "
      "estimated impact for practice clips; impact-anchored frames per rally "
      "for matches, preferring early and late rallies). Gemini receives the "
      "full clip for practice and a rally-only highlight reel for matches. "
      "The local model must be running with its model pulled."
  )

if get_shuttle_tracker() is not None:
  st.sidebar.caption(
      "Shuttle tracking is enabled: TrackNetV3 (TrackNet stage) locates "
      "the shuttle in prioritized rally frames, and its telemetry joins "
      "the coaching prompts."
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
  st.caption(f"Selected video: {Path(video_path).name}")
  classification = classify_video(video_path)
  analysis_model = gemini_model if backend == "Gemini" else ollama_model
  analysis_key = (
      str(Path(video_path).resolve()),
      Path(video_path).stat().st_size,
      Path(video_path).stat().st_mtime_ns,
      classification["mode"],
      backend,
      analysis_model,
  )
  analysis_record = st.session_state.get("_analysis_record")
  if analysis_record and analysis_record.get("key") != analysis_key:
    analysis_record = None

  player_server, player_token, player_paths, player_paths_lock = (
      get_video_player_server()
  )
  with player_paths_lock:
    player_paths["original"] = video_path
    player_paths["annotated"] = (
        analysis_record.get("annotated_video_path") if analysis_record else None
    )
  player_url = f"http://127.0.0.1:{player_server.server_port}/{player_token}"

  original_column, annotated_column = st.columns(2)
  with original_column:
    st.link_button("Open original video", f"{player_url}/original")
  with annotated_column:
    annotated_path = (
        analysis_record.get("annotated_video_path") if analysis_record else None
    )
    if annotated_path and Path(annotated_path).is_file():
      st.link_button("Open annotated video", f"{player_url}/annotated")
    elif analysis_record:
      if st.button("Generate annotated video", key="generate_annotation"):
        try:
          segments = (
              analysis_record.get("rallies")
              if classification["mode"] == "Full Match"
              else None
          )
          with st.status("Creating your annotated video...", expanded=True):
            result = PoseAnalyzer().analyze(
                video_path, segments=segments, annotate=True
            )
          if result is None:
            st.error("We couldn't create an annotated video from this clip.")
          else:
            _, annotated_path = result
            analysis_record["annotated_video_path"] = annotated_path
            st.session_state["_analysis_record"] = analysis_record
            st.rerun()
        except Exception as error:
          st.error("We couldn't create the annotated video.")
          with st.expander("Technical details"):
            st.code(str(error))
    else:
      st.caption("Available after analysis.")

  if analysis_record:
    st.success("Analysis complete.")

  if st.button("Analyze Video", type="primary", key="analyze_video"):
    if backend == "Gemini" and not api_key:
      st.error("Please enter your Gemini API key in the sidebar first.")
    elif backend == "Gemini" and not gemini_model.strip():
      st.error("Enter a Gemini model name in the sidebar.")
    elif backend == "Ollama" and not ollama_model.strip():
      st.error("Enter an Ollama model name in the sidebar.")
    else:
      try:
        consultation = CoachConsultation(
            backend=backend,
            model_name=analysis_model,
            api_key=api_key or None,
            base_url=ollama_base_url,
        )
        with st.status("Reviewing your video...", expanded=True) as progress:
          if classification["mode"] == "Full Match":
            progress.update(
                label="Looking at your rallies and movement..."
            )
            match_result = process_full_match(
                video_path,
                pose_analyzer=PoseAnalyzer(),
                shuttle_tracker=get_shuttle_tracker(),
            )
            if match_result is None:
              progress.update(
                  label="We couldn't find clear rally activity.",
                  state="error",
                  expanded=False,
              )
              st.error(
                  "We couldn't find clear rally activity. Try a video with "
                  "the court and players in view."
              )
              st.stop()

            match_telemetry, rallies, _ = match_result
            telemetry = match_telemetry
            progress.update(label="Putting together your match feedback...")
            feedback = consultation.generate_match_feedback(
                video_path, match_telemetry
            )
          else:
            progress.update(label="Reviewing your movement and technique...")
            result = PoseAnalyzer().analyze(video_path, annotate=False)
            if result is None:
              progress.update(
                  label="We couldn't clearly see the player.",
                  state="error",
                  expanded=False,
              )
              st.error(
                  "We couldn't clearly see the player. Try a clip with the "
                  "player visible from head to toe."
              )
              st.stop()

            telemetry, _ = result
            rallies = []
            shuttle_tracker = get_shuttle_tracker()
            if shuttle_tracker is not None:
              progress.update(label="Tracking the shuttle in your clip...")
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
                joined = contact_metrics(
                    shuttle_result["ranges"][0].get("frames", []),
                    impact.get("impact_frame"),
                    telemetry["clip_metadata"]["fps"],
                    video_width,
                    video_height,
                    nose_y=impact.get("nose_y_normalized"),
                    wrist_y=impact.get("wrist_y_normalized"),
                )
                if joined is not None:
                  telemetry["contact_metrics"] = joined
            progress.update(label="Putting together your coaching feedback...")
            feedback = consultation.generate_feedback(video_path, telemetry)

          st.session_state["_analysis_record"] = {
              "key": analysis_key,
              "feedback": feedback,
              "telemetry": telemetry,
              "annotated_video_path": None,
              "rallies": rallies,
          }
          progress.update(label="Analysis complete.", state="complete", expanded=False)
        st.rerun()
      except Exception as error:
        st.error(
            "We couldn't finish the analysis. Check your video and coaching "
            "connection, then try again."
        )
        with st.expander("Technical details"):
          st.code(str(error))

  analysis_record = st.session_state.get("_analysis_record")
  if analysis_record and analysis_record.get("key") == analysis_key:
    st.markdown("---")
    st.markdown(analysis_record["feedback"])
    with st.expander(
        "View Match Telemetry" if classification["mode"] == "Full Match"
        else "View Extracted JSON Telemetry"
    ):
      st.json(analysis_record["telemetry"])
    if classification["mode"] == "Full Match":
      st.download_button(
          "Download Match Telemetry JSON",
          data=json.dumps(analysis_record["telemetry"], indent=2),
          file_name="match_telemetry.json",
          mime="application/json",
      )