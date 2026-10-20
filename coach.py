import base64
import json
import os
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import cv2
import numpy as np
from google import genai
from google.genai import types

# Sampling/encoding budget shared by the Ollama paths. Frames are downscaled to
# at most FRAME_MAX_DIMENSION on the long side and JPEG-compressed at
# FRAME_JPEG_QUALITY to keep multi-image requests small for local models.
FRAME_MAX_DIMENSION = 640
FRAME_JPEG_QUALITY = 72

# Rally-reel budget for Gemini match uploads. The reel drops dead time between
# rallies, downscales to at most REEL_MAX_DIMENSION, re-encodes at
# REEL_OUTPUT_FPS, and never carries audio, keeping uploads far below the
# Files API size limit even for long matches.
REEL_MAX_DIMENSION = 1280
REEL_OUTPUT_FPS = 15
REEL_MAX_DURATION_SEC = 600


class CoachConsultation:
  SYSTEM_INSTRUCTION = """You are an experienced badminton coach.
Give encouraging, specific, actionable feedback based only on the supplied
video and pose telemetry. Distinguish visible evidence from estimates; do not
claim to see shuttle contact if it is not visible."""
  MATCH_SYSTEM_INSTRUCTION = """You are an experienced badminton match coach.
Give encouraging, specific, actionable feedback based only on the supplied
match telemetry, including any shuttle tracking telemetry. Discuss fatigue
and technical trends without claiming evidence that is not present in the
data. Shuttle shot counts and speeds are estimates, not measurements."""

  def __init__(self, backend, model_name, api_key=None, base_url=None):
    self.backend = backend.lower()
    self.model_name = model_name.strip()
    self.api_key = api_key
    self.base_url = (base_url or "http://localhost:11434").rstrip("/")

  def generate_feedback(self, video_path, telemetry):
    prompt = self.build_prompt(telemetry)
    if self.backend == "gemini":
      return self._consult_gemini(
          video_path, prompt, self.SYSTEM_INSTRUCTION
      )
    if self.backend == "ollama":
      frames = self.sample_video_frames(video_path, telemetry)
      prompt += (
          "\n\nThe attached images are sampled from the video in "
          "chronological order. Their timestamps in seconds are: "
          f"{', '.join(str(frame['timestamp_sec']) for frame in frames)}. "
          "Sampling is denser near estimated impact. Use timestamps as "
          "context, not as proof of shuttle contact."
      )
      return self._request_ollama_chat([
          {"role": "system", "content": self.SYSTEM_INSTRUCTION},
          {
              "role": "user",
              "content": prompt,
              "images": [frame["image"] for frame in frames],
          },
      ])
    raise ValueError(f"Unsupported coaching provider: {self.backend}")

  def generate_match_feedback(self, video_path, match_telemetry):
    prompt = self.build_match_prompt(match_telemetry)
    if self.backend == "gemini":
      return self._consult_gemini(
          video_path,
          prompt,
          self.MATCH_SYSTEM_INSTRUCTION,
          rallies=match_telemetry.get("rally_breakdown"),
      )
    if self.backend == "ollama":
      frames = self.sample_match_frames(video_path, match_telemetry)
      frame_notes = ", ".join(
          (
              f"rally {frame['rally_id']} at {frame['timestamp_sec']}s"
              if frame["rally_id"] is not None
              else f"{frame['timestamp_sec']}s"
          )
          for frame in frames
      )
      prompt += (
          "\n\nThe attached images are frames sampled from the rallies in "
          f"match order. Their rallies and timestamps are: {frame_notes}. "
          "Each rally contributes frames around its estimated moment of peak "
          "effort (preparation, contact, follow-through) where available. "
          "Frames are sparse samples, not continuous footage; use them as "
          "visual context rather than as proof of shuttle contact or "
          "placement."
      )
      return self._request_ollama_chat([
          {"role": "system", "content": self.MATCH_SYSTEM_INSTRUCTION},
          {
              "role": "user",
              "content": prompt,
              "images": [frame["image"] for frame in frames],
          },
      ])
    raise ValueError(f"Unsupported coaching provider: {self.backend}")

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
4. **Recommended Drill:** Suggest a specific practice routine.

Where shuttle telemetry (visibility, estimated shot counts, shuttle speeds)
is attached, comment on contact quality and pace; treat all shot counts and
speeds as pixel-space estimates, and skip shuttle commentary when the
telemetry is absent. If ``contact_metrics`` is attached, it joins the shuttle
data to the estimated moment of contact: ``direction_reversal_confirms_impact``
says whether tracking independently corroborates the impact estimate;
``shuttle_height_vs_head``/``contact_quality`` describe the contact point
(positive height = contact above the landmark); ``outgoing_speed`` is a
pixel-space proxy for power transfer at contact, valid for within-video
comparison only. Weigh the feedback by ``evidence_quality``."""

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
   fatigue or form patterns.
5. **Shuttle & Rally Pace:** Where shuttle telemetry (per-rally visibility,
   estimated shot counts, shuttle speeds) is attached, use it to discuss rally
   pace and shot volume, and how they change through the match. Shot counts
   and speeds are pixel-space estimates from shuttle tracking, not
   measurements of real-world speed; say nothing about shuttle movement if
   the telemetry is absent. Per-rally ``contact_metrics`` join the shuttle
   to each rally's estimated impact (reversal confirmation, contact height,
   outgoing speed); ``shuttle_summary``'s early-vs-late outgoing-speed and
   contact-height trends are direct evidence for the fatigue analysis —
   prefer them over whole-match averages, and weigh them by
   ``evidence_quality``.

Where video or sampled frames are attached, use them as visual context and
describe only what is visible."""

  def _consult_gemini(self, video_path, prompt, system_instruction, rallies=None):
    """Send a prompt with video to Gemini.

    For match analysis (``rallies`` provided), the video is first condensed
    into a rally-only highlight reel so uploads stay well below the Files API
    size limit. If the reel cannot be built, the original video is sent as a
    fallback.
    """
    if not self.api_key:
      raise ValueError("A Gemini API key is required.")

    upload_path = video_path
    reel_path = None
    if rallies:
      reel_path = self.build_match_reel(video_path, rallies)
      if reel_path:
        upload_path = reel_path

    client = genai.Client(api_key=self.api_key)
    video_file = None
    try:
      video_file = client.files.upload(file=upload_path)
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
          contents=[video_part, prompt],
          config=types.GenerateContentConfig(
              system_instruction=system_instruction
          ),
      )
      return response.text or ""
    finally:
      if reel_path and os.path.exists(reel_path):
        os.unlink(reel_path)
      if video_file is not None and video_file.name:
        try:
          client.files.delete(name=video_file.name)
        except Exception:
          pass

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
  def _encode_frame(capture, frame_index, fps, max_dimension=FRAME_MAX_DIMENSION):
    """Seek to a frame, downscale it, and return an encoded JPEG record."""
    capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
    read_ok, frame = capture.read()
    if not read_ok:
      return None

    height, width = frame.shape[:2]
    scale = min(1.0, max_dimension / max(height, width))
    if scale < 1.0:
      frame = cv2.resize(
          frame,
          (int(width * scale), int(height * scale)),
          interpolation=cv2.INTER_AREA,
      )

    encoded, image_bytes = cv2.imencode(
        ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, FRAME_JPEG_QUALITY]
    )
    if not encoded:
      return None
    return {
        "timestamp_sec": round(int(frame_index) / fps, 2),
        "image": base64.b64encode(image_bytes).decode("ascii"),
    }

  @staticmethod
  def sample_video_frames(
      video_path,
      telemetry=None,
      event_window_seconds=1.25,
      sample_fps=6,
      context_frames=4,
      max_dimension=FRAME_MAX_DIMENSION,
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
        frame_record = CoachConsultation._encode_frame(
            capture, frame_index, fps, max_dimension
        )
        if frame_record is not None:
          sampled_frames.append(frame_record)
    finally:
      capture.release()

    if not sampled_frames:
      raise ValueError("Could not sample any frames from the uploaded video.")
    return sampled_frames

  @staticmethod
  def _prioritize_rallies(rallies):
    """Order rally tuples for frame sampling.

    The fresh-form rallies come first, then the late-match rallies (the two
    halves the fatigue analysis compares), then the longest remaining ones.
    ``rallies`` entries are ``(rally_dict, start_frame, end_frame)`` tuples.
    """
    count = len(rallies)
    head_count = min(3, count)
    indices = list(range(head_count))
    indices.extend(range(max(head_count, count - 3), count))
    rest = sorted(
        (index for index in range(count) if index not in set(indices)),
        key=lambda index: rallies[index][2] - rallies[index][1],
        reverse=True,
    )
    indices.extend(rest)
    return [rallies[index] for index in indices]

  @staticmethod
  def sample_match_frames(
      video_path,
      match_telemetry,
      prep_window_sec=0.3,
      follow_window_sec=0.2,
      max_frames=24,
      max_dimension=FRAME_MAX_DIMENSION,
  ):
    """Sample impact-anchored frames from each rally for the Ollama report.

    Every selected rally contributes its estimated impact frame plus the
    moments just before (preparation) and after (follow-through) it, so each
    image shows a coaching-relevant pose instead of an arbitrary instant.
    When the frame budget is tight, rallies are prioritized: first three,
    last three, then the longest remaining. Frames are returned in
    chronological order, labeled with their rally id.
    """
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
      capture.release()
      raise ValueError("Could not open the uploaded video for frame sampling.")

    fps = capture.get(cv2.CAP_PROP_FPS)
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or total_frames <= 0:
      capture.release()
      raise ValueError("Could not read the uploaded video's frame rate or length.")

    rallies = []
    for rally in match_telemetry.get("rally_breakdown", []):
      start_frame = max(0, int(rally.get("start_frame", 0)))
      end_frame = min(
          int(rally.get("end_frame", total_frames - 1)), total_frames - 1
      )
      if start_frame <= end_frame:
        rallies.append((rally, start_frame, end_frame))

    wanted = []
    if rallies:
      prep_offset = max(1, round(prep_window_sec * fps))
      follow_offset = max(1, round(follow_window_sec * fps))
      for rally, start_frame, end_frame in CoachConsultation._prioritize_rallies(
          rallies
      ):
        impact_frame = rally.get("impact_frame")
        if impact_frame is None or not (
            start_frame <= int(impact_frame) <= end_frame
        ):
          impact_frame = (start_frame + end_frame) // 2

        # Budget priority within a rally: impact first, then preparation and
        # follow-through, so a truncated group still shows the key moment.
        candidates = [
            int(impact_frame),
            max(start_frame, int(impact_frame) - prep_offset),
            min(end_frame, int(impact_frame) + follow_offset),
        ]
        seen = set()
        for frame_index in candidates:
          if len(wanted) >= max_frames:
            break
          if frame_index not in seen:
            seen.add(frame_index)
            wanted.append((rally.get("rally_id"), frame_index))
        if len(wanted) >= max_frames:
          break
    else:
      wanted = [
          (None, int(frame_index))
          for frame_index in np.linspace(
              0, total_frames - 1, num=min(12, total_frames), dtype=int
          )
      ]

    sampled_frames = []
    try:
      for rally_id, frame_index in sorted(wanted, key=lambda item: item[1]):
        frame_record = CoachConsultation._encode_frame(
            capture, frame_index, fps, max_dimension
        )
        if frame_record is not None:
          frame_record["rally_id"] = rally_id
          sampled_frames.append(frame_record)
    finally:
      capture.release()

    if not sampled_frames:
      raise ValueError("Could not sample any frames from the uploaded video.")
    return sampled_frames

  @staticmethod
  def build_match_reel(
      video_path,
      rallies,
      max_duration_sec=REEL_MAX_DURATION_SEC,
      output_fps=REEL_OUTPUT_FPS,
      max_dimension=REEL_MAX_DIMENSION,
  ):
    """Concatenate the rally segments into one compact clip for Gemini.

    The reel keeps only the detected rally intervals (dropping the dead time
    between them), downscales to at most ``max_dimension`` on the long side,
    and re-encodes at a reduced frame rate; OpenCV output never carries
    audio. If the rallies total more than ``max_duration_sec``, the
    fresh-form and late-match rallies are always kept and the remaining
    budget is spent on the longest rallies, since those carry the most
    technical evidence. Returns the reel path, or None when no frames could
    be written (callers should fall back to the original video).
    """
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
      capture.release()
      return None

    src_fps = capture.get(cv2.CAP_PROP_FPS)
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if src_fps <= 0 or total_frames <= 0 or width <= 0 or height <= 0:
      capture.release()
      return None

    segments = []
    for rally in rallies:
      start_frame = max(0, int(rally.get("start_frame", 0)))
      end_frame = min(
          int(rally.get("end_frame", total_frames - 1)), total_frames - 1
      )
      if start_frame <= end_frame:
        segments.append((start_frame, end_frame))
    if not segments:
      capture.release()
      return None

    # Always keep the fresh-form and late-match rallies; spend the remaining
    # duration budget on the longest rallies.
    head = segments[:3]
    chosen = head + [
        segment for segment in segments[-3:] if segment not in head
    ]
    budget_sec = sum(end - start + 1 for start, end in chosen) / src_fps
    remaining = sorted(
        (segment for segment in segments if segment not in chosen),
        key=lambda segment: segment[1] - segment[0],
        reverse=True,
    )
    for segment in remaining:
      segment_sec = (segment[1] - segment[0] + 1) / src_fps
      if budget_sec + segment_sec > max_duration_sec:
        continue
      chosen.append(segment)
      budget_sec += segment_sec
    chosen.sort()

    scale = min(1.0, max_dimension / max(width, height))
    output_size = (int(width * scale), int(height * scale))
    frame_step = max(1, round(src_fps / output_fps))

    output_file = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    reel_path = output_file.name
    output_file.close()
    writer = cv2.VideoWriter(
        reel_path,
        cv2.VideoWriter_fourcc(*"avc1"),
        src_fps / frame_step,
        output_size,
    )
    if not writer.isOpened():
      capture.release()
      os.unlink(reel_path)
      return None

    written_frames = 0
    try:
      for start_frame, end_frame in chosen:
        capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        for frame_index in range(start_frame, end_frame + 1):
          read_ok, frame = capture.read()
          if not read_ok:
            break
          if (frame_index - start_frame) % frame_step:
            continue
          if scale < 1.0:
            frame = cv2.resize(frame, output_size, interpolation=cv2.INTER_AREA)
          writer.write(frame)
          written_frames += 1
    finally:
      capture.release()
      writer.release()

    if not written_frames:
      os.unlink(reel_path)
      return None
    return reel_path