import base64
import json
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import cv2
import numpy as np
from google import genai
from google.genai import types


class CoachConsultation:
  SYSTEM_INSTRUCTION = """You are an experienced badminton coach.
Give encouraging, specific, actionable feedback based only on the supplied
video and pose telemetry. Distinguish visible evidence from estimates; do not
claim to see shuttle contact if it is not visible."""
  MATCH_SYSTEM_INSTRUCTION = """You are an experienced badminton match coach.
Give encouraging, specific, actionable feedback based only on the supplied
match telemetry. Discuss fatigue and technical trends without claiming evidence
that is not present in the data."""

  def __init__(self, backend, model_name, api_key=None, base_url=None):
    self.backend = backend.lower()
    self.model_name = model_name.strip()
    self.api_key = api_key
    self.base_url = (base_url or "http://localhost:11434").rstrip("/")

  def generate_feedback(self, video_path, telemetry):
    if self.backend == "gemini":
      return self._consult_gemini(video_path, telemetry)
    if self.backend == "ollama":
      return self._consult_ollama(video_path, telemetry)
    raise ValueError(f"Unsupported coaching provider: {self.backend}")

  def generate_match_feedback(self, match_telemetry):
    prompt = self.build_match_prompt(match_telemetry)
    return self.generate_text_feedback(prompt, self.MATCH_SYSTEM_INSTRUCTION)

  def generate_text_feedback(self, prompt, system_instruction):
    if self.backend == "gemini":
      if not self.api_key:
        raise ValueError("A Gemini API key is required.")

      response = genai.Client(api_key=self.api_key).models.generate_content(
          model=self.model_name,
          contents=prompt,
          config=types.GenerateContentConfig(
              system_instruction=system_instruction
          ),
      )
      return response.text or ""

    if self.backend == "ollama":
      return self._request_ollama_chat([
          {"role": "system", "content": system_instruction},
          {"role": "user", "content": prompt},
      ])

    raise ValueError(f"Unsupported coaching provider: {self.backend}")

  @staticmethod
  def build_prompt(telemetry):
    return f"""Here is the pose telemetry extracted from the badminton swing:
{json.dumps(telemetry, indent=2)}

Analyze the supplied video and telemetry. Structure your response with these
sections:
1. **Performance Diagnosis:** Explain what went well and what could improve,
   referencing relevant telemetry values without treating estimates as exact.
2. **Why It Matters:** Explain the effect on power, steepness, or control.
3. **Actionable Mental Cue:** Give one concise physical cue.
4. **Recommended Drill:** Suggest a specific practice routine."""

  @staticmethod
  def build_match_prompt(match_telemetry):
    return f"""Here is the match telemetry, including per-rally measurements:
{json.dumps(match_telemetry, indent=2)}

Write a post-match tactical report with these sections:
1. **Executive Summary:** Summarize match duration, rally count, stamina, and
   consistency.
2. **The Fatigue Breakdown:** Analyze late-rally trends in elbow angle and rally
   duration, distinguishing measured trends from uncertainty.
3. **Tactical & Technical Leaks:** Identify specific technical patterns shown by
   the rally measurements. Do not infer tactics that the telemetry cannot show.
4. **The Training Prescription:** Give two concrete drills tied to the observed
   fatigue or form patterns."""

  def _consult_gemini(self, video_path, telemetry):
    if not self.api_key:
      raise ValueError("A Gemini API key is required.")

    client = genai.Client(api_key=self.api_key)
    video_file = client.files.upload(file=video_path)
    try:
      while video_file.state and video_file.state.name == "PROCESSING":
        time.sleep(2)
        video_file = client.files.get(name=video_file.name)

      if video_file.state and video_file.state.name != "ACTIVE":
        raise RuntimeError(
            f"Gemini video processing failed: {video_file.state.name}"
        )

      video_part = types.Part.from_uri(
          file_uri=video_file.uri,
          mime_type=video_file.mime_type or "video/mp4",
      )
      response = client.models.generate_content(
          model=self.model_name,
          contents=[video_part, self.build_prompt(telemetry)],
          config=types.GenerateContentConfig(
              system_instruction=self.SYSTEM_INSTRUCTION
          ),
      )
      return response.text or ""
    finally:
      if video_file.name:
        try:
          client.files.delete(name=video_file.name)
        except Exception:
          pass

  def _consult_ollama(self, video_path, telemetry):
    frames = self.sample_video_frames(video_path, telemetry)
    timestamps = ", ".join(str(frame["timestamp_sec"]) for frame in frames)
    prompt = (
        f"{self.build_prompt(telemetry)}\n\n"
        "The attached images are sampled from the video in chronological "
        f"order. Their timestamps in seconds are: {timestamps}. "
        "Sampling is denser near estimated impact. Use timestamps as context, "
        "not as proof of shuttle contact."
    )
    return self._request_ollama_chat([
        {"role": "system", "content": self.SYSTEM_INSTRUCTION},
        {
            "role": "user",
            "content": prompt,
            "images": [frame["image"] for frame in frames],
        },
    ])

  def _request_ollama_chat(self, messages):
    request_body = json.dumps({
        "model": self.model_name,
        "stream": False,
        "messages": messages,
    }).encode("utf-8")
    request = Request(
        f"{self.base_url}/api/chat",
        data=request_body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
      with urlopen(request, timeout=300) as response:
        result = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
      details = error.read().decode("utf-8", errors="replace")
      raise RuntimeError(f"Ollama returned HTTP {error.code}: {details}") from error
    except URLError as error:
      raise RuntimeError(
          f"Could not connect to Ollama at {self.base_url}. "
          "Start Ollama and try again."
      ) from error

    return result.get("message", {}).get("content", "")

  @staticmethod
  def sample_video_frames(
      video_path,
      telemetry=None,
      event_window_seconds=1.25,
      sample_fps=6,
      context_frames=4,
      max_dimension=896,
  ):
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
      capture.release()
      raise ValueError("Could not open the uploaded video for frame sampling.")

    fps = capture.get(cv2.CAP_PROP_FPS)
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or total_frames <= 0:
      capture.release()
      raise ValueError("Could not read the uploaded video's frame rate or length.")

    duration = (total_frames - 1) / fps
    impact_metrics = (telemetry or {}).get("impact_metrics", {})
    impact_time = impact_metrics.get("timestamp_sec")
    try:
      impact_time = float(impact_time)
    except (TypeError, ValueError):
      impact_time = None

    if impact_time is not None and 0 <= impact_time <= duration:
      start_time = max(0, impact_time - event_window_seconds)
      end_time = min(duration, impact_time + event_window_seconds)
      frame_step = max(1, round(fps / sample_fps))
      event_indices = set(range(
          round(start_time * fps), round(end_time * fps) + 1, frame_step
      ))
      event_indices.add(round(impact_time * fps))
      context_indices = np.linspace(
          0, total_frames - 1, num=min(context_frames, total_frames), dtype=int
      )
      frame_indices = sorted(set(event_indices).union(context_indices))
    else:
      frame_indices = np.linspace(
          0, total_frames - 1, num=min(12, total_frames), dtype=int
      )

    sampled_frames = []
    try:
      for frame_index in frame_indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        read_ok, frame = capture.read()
        if not read_ok:
          continue

        height, width = frame.shape[:2]
        scale = min(1.0, max_dimension / max(height, width))
        if scale < 1.0:
          frame = cv2.resize(
              frame,
              (int(width * scale), int(height * scale)),
              interpolation=cv2.INTER_AREA,
          )

        encoded, image_bytes = cv2.imencode(
            ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85]
        )
        if encoded:
          sampled_frames.append({
              "timestamp_sec": round(int(frame_index) / fps, 2),
              "image": base64.b64encode(image_bytes).decode("ascii"),
          })
    finally:
      capture.release()

    if not sampled_frames:
      raise ValueError("Could not sample any frames from the uploaded video.")
    return sampled_frames