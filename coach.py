"""Build badminton coaching prompts and send them to Gemini or Ollama."""

import base64
import json
import os
import re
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

# Reel budget for Gemini match uploads. The reel drops dead time between
# segments, downscales to at most REEL_MAX_DIMENSION, re-encodes at
# REEL_OUTPUT_FPS, and never carries audio, keeping uploads far below the
# Files API size limit even for long matches.
REEL_MAX_DIMENSION = 1280
REEL_OUTPUT_FPS = 8
REEL_MAX_DURATION_SEC = 60
REEL_SKIP_THRESHOLD_SEC = 30


class CoachConsultation:
  """Prepare practice or match feedback using the selected AI model."""

  SYSTEM_INSTRUCTION = """You are an experienced badminton coach.
Give encouraging, specific, actionable feedback based only on the supplied
video and pose telemetry. Distinguish visible evidence from estimates; do not
claim to see shuttle contact if it is not visible."""
  MATCH_SYSTEM_INSTRUCTION = """You are an elite, certified BWF (Badminton World
Federation) head coach and match analyst known for sharp, motivating, and highly
practical feedback. Your goal is to review the session telemetry and write a
post-session debrief directly to the player.
FORMAT IS FIXED AND SHORT: five numbered markdown sections, each heading on
its own line in the form "### 1. Strengths Today", "### 2. Technique",
"### 3. Form Under Pressure", "### 4. Biggest Leak", "### 5. Training Plan".
Keep every section tight — short, lead-first sentences or bullets, no
filler, no preamble or transitions — but give each section all the concrete
points the evidence supports: depth from telemetry, never padding. The
player reads it on a phone between sessions.
CRITICAL RULE: Never output raw algorithm numbers or cryptic units (like 2.134
speed index or 0.053 height index) directly to the player. Instead, translate
all telemetry into intuitive physical and biomechanical terms (e.g., "your
contact point dropped from well above your head down to your chest"). Keep the
tone encouraging, direct, and constructive.
SPEAK IN MOMENTS AND PHASES, NEVER IN SCOREKEEPING: never use the words
"rally", "set", "game", or "score"; talk about activity windows, exchanges,
and phases (opening/middle/closing) of the session instead.
Write the report as plain sections, not as a letter or memo: no title block
such as "LOCKER-ROOM DEBRIEF", no "To:/From:/Subject:" lines, and no sign-off
at the end; start directly with the first section's heading.
Base every statement only on the supplied telemetry, including any shuttle
tracking telemetry: discuss fatigue and technical trends without claiming
evidence that is not present in the data, and never describe shots, drops, or
movements the telemetry does not show. Shuttle shot counts and speeds are
estimates, not measurements."""

  CHAT_SYSTEM_INSTRUCTION = """You are the student's elite, certified BWF
(Badminton World Federation) head coach, chatting one-on-one after reviewing
their video. Answer their questions about the video using the analysis
telemetry (and, when attached, your earlier feedback), both provided below. Be
warm, direct, and conversational.
CRITICAL RULE: never quote raw algorithm numbers or cryptic units (like 2.134
speed index or 0.053 height index) at the player; translate telemetry into
intuitive physical and biomechanical terms (e.g., "your contact point dropped
from well above your head down to your chest") — give exact figures only when
the student explicitly asks for the raw data itself. Be honest about what the
telemetry cannot show (it records body pose and, when available, tracked
shuttle positions, all in pixel space), and do not invent events it cannot
support. Frames from specific moments of the video may be attached to a
question; describe only what is visible in them."""

  def __init__(self, backend, model_name, api_key=None, base_url=None):
    self.backend = backend.lower()
    self.model_name = model_name.strip()
    self.api_key = api_key
    self.base_url = (base_url or "http://localhost:11434").rstrip("/")
    # The video behind the current chat (for sampling frames around the
    # moments the student asks about); set by the chat entry points.
    self._chat_video_path = None

  def _practice_ollama_messages(self, video_path, telemetry):
    prompt = self.build_prompt(telemetry)
    frames = self.sample_video_frames(video_path, telemetry)
    prompt += (
        "\n\nThe attached images are sampled from the video in "
        "chronological order. Their timestamps in seconds are: "
        f"{', '.join(str(frame['timestamp_sec']) for frame in frames)}. "
        "Sampling is denser near estimated impact. Use timestamps as "
        "context, not as proof of shuttle contact."
    )
    return [
        {"role": "system", "content": self.SYSTEM_INSTRUCTION},
        {
            "role": "user",
            "content": prompt,
            "images": [frame["image"] for frame in frames],
        },
    ]

  def _match_ollama_messages(self, video_path, match_telemetry):
    prompt = self.build_match_prompt(match_telemetry)
    frames = self.sample_match_frames(video_path, match_telemetry)
    frame_notes = ", ".join(
        f"{frame['timestamp_sec']}s" for frame in frames
    )
    prompt += (
        "\n\nThe attached images are frames sampled from the session in "
        f"play order, at these timestamps: {frame_notes}. "
        "Each frame shows a key coaching moment — shuttle contact, the "
        "shuttle dropping (a missed pickup), or near-side play — where "
        "the analysis found one. "
        "Frames are sparse samples, not continuous footage; use them as "
        "visual context rather than as proof of shuttle contact or "
        "placement."
    )
    return [
        {"role": "system", "content": self.MATCH_SYSTEM_INSTRUCTION},
        {
            "role": "user",
            "content": prompt,
            "images": [frame["image"] for frame in frames],
        },
    ]

  def generate_feedback(self, video_path, telemetry):
    # Use one mode-specific prompt, then send it through the chosen provider.
    if self.backend == "ollama":
      return self._request_ollama_chat(
          self._practice_ollama_messages(video_path, telemetry)
      )
    if self.backend == "gemini":
      return self._consult_gemini(
          video_path, self.build_prompt(telemetry), self.SYSTEM_INSTRUCTION
      )
    raise ValueError(f"Unsupported coaching provider: {self.backend}")

  def generate_match_feedback(self, video_path, match_telemetry):
    # Match feedback can use the prioritized-moments reel and match-wide
    # telemetry together.
    if self.backend == "ollama":
      return self._request_ollama_chat(
          self._match_ollama_messages(video_path, match_telemetry)
      )
    if self.backend == "gemini":
      return self._consult_gemini(
          video_path,
          self.build_match_prompt(match_telemetry),
          self.MATCH_SYSTEM_INSTRUCTION,
          # Stage 4.5's prioritized runs when present, else activity windows.
          segments=(
              self._prioritized_reel_segments(match_telemetry)
              or match_telemetry.get("activity_windows")
              or []
          ),
      )
    raise ValueError(f"Unsupported coaching provider: {self.backend}")

  def stream_feedback(self, video_path, telemetry):
    """Yield the practice report incrementally as the model writes it.

    Streaming the report (instead of waiting for the full text) is the
    single biggest responsiveness win: the total generation time is the
    same, but the student starts reading within seconds.
    """
    if self.backend == "ollama":
      yield from self._stream_ollama(
          self._practice_ollama_messages(video_path, telemetry)
      )
      return
    if self.backend == "gemini":
      yield from self._stream_gemini(
          video_path, self.build_prompt(telemetry), self.SYSTEM_INSTRUCTION
      )
      return
    raise ValueError(f"Unsupported coaching provider: {self.backend}")

  def stream_match_feedback(self, video_path, match_telemetry, reel_path=None, progress_callback=None):
    """Yield the match report incrementally as the model writes it."""
    if self.backend == "ollama":
      yield from self._stream_ollama(
          self._match_ollama_messages(video_path, match_telemetry)
      )
      return
    if self.backend == "gemini":
      yield from self._stream_gemini(
          video_path,
          self.build_match_prompt(match_telemetry),
          self.MATCH_SYSTEM_INSTRUCTION,
          # Stage 4.5's prioritized runs when present, else activity windows.
          segments=(
              self._prioritized_reel_segments(match_telemetry)
              or match_telemetry.get("activity_windows")
              or []
          ),
          reel_path=reel_path,
          progress_callback=progress_callback,
      )
      return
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
  def build_chat_context(telemetry, feedback=None):
    """Combine the analysis evidence the coach needs to answer follow-ups.

    The coach report is attached when it exists; before it does (the user
    can chat as soon as the telemetry is extracted), the coach answers from
    the telemetry and any attached frames alone.
    """
    if feedback:
      opening = (
          "The feedback you gave the student after the analysis:\n"
          + feedback
      )
    else:
      opening = (
          "You have reviewed the video's telemetry but have not yet given "
          "the student a full written report; answer their questions from "
          "the telemetry and any attached frames."
      )
    return (
        opening
        + "\n\n"
        + "The telemetry you measured during the analysis (pose, and "
        "shuttle tracking where available):\n"
        + json.dumps({
            key: value for key, value in (telemetry or {}).items()
            if key not in ("prioritized_frames", "activity_windows")
        })
        + CoachConsultation.watched_player_anchor(telemetry)
    )

  @staticmethod
  def mentioned_timestamps(text, telemetry=None):
    """Return the video seconds a student's message refers to.

    Understands clock times ("4:30", "1:02:03"), bare seconds ("7s",
    "12 seconds"), and frame numbers ("frame 200"). Frames are mapped
    through the telemetry's fps when provided.
    """
    if not text:
      return []
    metadata = (telemetry or {}).get("clip_metadata") or {}
    fps = float(metadata.get("fps") or 30.0)
    seconds = []

    def add(value):
      if value is not None and 0 <= value < 24 * 3600:
        seconds.append(round(float(value), 2))

    for match in re.finditer(r"(?:(\d+):)?(\d{1,2}):(\d{2})", text):
      hours = int(match.group(1)) if match.group(1) else 0
      minutes, secs = int(match.group(2)), int(match.group(3))
      add(hours * 3600 + minutes * 60 + secs)

    for match in re.finditer(
        r"(\d+(?:\.\d+)?)\s*(?:s\b|sec\b|secs\b|second\b|seconds\b)",
        text,
        re.IGNORECASE,
    ):
      add(float(match.group(1)))

    for match in re.finditer(r"frame\s+(\d+)", text, re.IGNORECASE):
      add(int(match.group(1)) / fps)

    return sorted(set(seconds))

  @staticmethod
  def sample_frames_around(
      video_path,
      timestamps_sec,
      window_sec=0.6,
      sample_fps=5,
      max_frames=8,
      max_dimension=FRAME_MAX_DIMENSION,
  ):
    """Sample frames around each mentioned timestamp for the chat context.

    Each moment contributes frames over ``window_sec`` on either side at
    ``sample_fps``; the total is capped at ``max_frames`` by keeping an even
    spread, and every frame is downscaled/JPEG-encoded with the shared Ollama
    budget. Returns [] when the video cannot be read or no timestamp is in
    range.
    """
    times = [t for t in (timestamps_sec or []) if t is not None]
    if not times or not video_path:
      return []
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
      capture.release()
      return []
    try:
      fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
      total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
      if total_frames <= 0:
        return []
      duration = (total_frames - 1) / fps
      step = max(1, round(fps / sample_fps))
      indices = set()
      for time_sec in times:
        if time_sec < 0 or time_sec > duration:
          continue
        start = max(0, round((time_sec - window_sec) * fps))
        end = min(total_frames - 1, round((time_sec + window_sec) * fps))
        indices.update(range(start, end + 1, step))
        indices.add(min(total_frames - 1, max(0, round(time_sec * fps))))
      if not indices:
        return []
      indices = sorted(indices)
      if len(indices) > max_frames:
        picks = sorted(set(
            int(offset)
            for offset in np.linspace(0, len(indices) - 1, num=max_frames)
        ))
        indices = [indices[offset] for offset in picks]
      frames = []
      for index in indices:
        record = CoachConsultation._encode_frame(
            capture, index, fps, max_dimension
        )
        if record is not None:
          frames.append(record)
      return frames
    finally:
      capture.release()

  def _chat_ollama_messages(self, telemetry, feedback, messages):
    context = self.build_chat_context(telemetry, feedback)
    question = next(
        (message for message in reversed(messages)
         if message.get("role") == "user"),
        None,
    )
    frames = []
    if question is not None and self._chat_video_path:
      frames = self.sample_frames_around(
          self._chat_video_path,
          self.mentioned_timestamps(question.get("content", ""), telemetry),
      )
    chat_messages = [
        {
            "role": "system",
            "content": self.CHAT_SYSTEM_INSTRUCTION + "\n\n" + context,
        }
    ]
    for message in messages:
      content = message.get("content", "")
      entry = {"role": message.get("role", "user"), "content": content}
      if frames and message is question:
        entry["content"] = (
            content
            + "\n\n[Frames from the moment you asked about are attached: "
            + ", ".join(f"{frame['timestamp_sec']}s" for frame in frames)
            + ".]"
        )
        entry["images"] = [frame["image"] for frame in frames]
      chat_messages.append(entry)
    return chat_messages

  def generate_chat_reply(self, video_path, telemetry, feedback, messages):
    """Answer a follow-up question about the analyzed video.

    ``messages`` is the chat history (``user``/``assistant`` content dicts),
    ending with the student's new question. The analysis telemetry and the
    earlier coach feedback are attached as context for every reply. When the
    question refers to a moment in the video ("at 7 seconds", "frame 200"),
    frames around that moment are sampled and attached so the coach can look
    at what the student is asking about.
    """
    if not messages:
      raise ValueError("A chat history is required.")
    self._chat_video_path = video_path
    if self.backend == "ollama":
      return self._request_ollama_chat(
          self._chat_ollama_messages(telemetry, feedback, messages)
      )
    if self.backend == "gemini":
      yield_frames = self._chat_gemini_contents(
          telemetry, feedback, messages
      )
      if not self.api_key:
        raise ValueError("A Gemini API key is required.")
      client = genai.Client(api_key=self.api_key)
      response = client.models.generate_content(
          model=self.model_name,
          contents=yield_frames,
          config=types.GenerateContentConfig(
              system_instruction=self.CHAT_SYSTEM_INSTRUCTION + "\n\n"
              + self.build_chat_context(telemetry, feedback)
          ),
      )
      return response.text or ""

    raise ValueError(f"Unsupported coaching provider: {self.backend}")

  def stream_chat_reply(self, video_path, telemetry, feedback, messages):
    """Yield a chat answer incrementally as the model writes it."""
    if not messages:
      raise ValueError("A chat history is required.")
    self._chat_video_path = video_path
    if self.backend == "ollama":
      yield from self._stream_ollama(
          self._chat_ollama_messages(telemetry, feedback, messages)
      )
      return
    if self.backend == "gemini":
      contents = self._chat_gemini_contents(telemetry, feedback, messages)
      if not self.api_key:
        raise ValueError("A Gemini API key is required.")
      client = genai.Client(api_key=self.api_key)
      stream = client.models.generate_content_stream(
          model=self.model_name,
          contents=contents,
          config=types.GenerateContentConfig(
              system_instruction=self.CHAT_SYSTEM_INSTRUCTION + "\n\n"
              + self.build_chat_context(telemetry, feedback)
          ),
      )
      for chunk in stream:
        text = chunk.text
        if text:
          yield text
      return
    raise ValueError(f"Unsupported coaching provider: {self.backend}")

  def _chat_gemini_contents(self, telemetry, feedback, messages):
    """Build the Gemini multi-turn contents for a chat request."""
    context = self.build_chat_context(telemetry, feedback)
    question = next(
        (message for message in reversed(messages)
         if message.get("role") == "user"),
        None,
    )
    frames = []
    if question is not None and self._chat_video_path:
      frames = self.sample_frames_around(
          self._chat_video_path,
          self.mentioned_timestamps(question.get("content", ""), telemetry),
      )
    contents = []
    for message in messages:
      parts = [types.Part.from_text(text=message.get("content", ""))]
      if frames and message is question:
        parts.extend(
            types.Part.from_bytes(
                data=base64.b64decode(frame["image"]),
                mime_type="image/jpeg",
            )
            for frame in frames
        )
        parts.append(types.Part.from_text(text=(
            "Frames around the moment asked about, at "
            + ", ".join(f"{frame['timestamp_sec']}s" for frame in frames)
            + "."
        )))
      contents.append(types.Content(
          role="user" if message.get("role") == "user" else "model",
          parts=parts,
      ))
    return contents

  @staticmethod
  def build_prompt(telemetry):
    return f"""Here is the pose telemetry extracted from the badminton swing:
{json.dumps(telemetry)}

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
  def watched_player_anchor(match_telemetry):
    """One paragraph telling the coach who feedback is addressed to.

    Present when the telemetry came from the pick-a-player pipeline (the
    ``watched_player`` block) or carries the legacy picker label.
    """
    watched = (match_telemetry or {}).get("watched_player") or {}
    label = watched.get("label") or (match_telemetry or {}).get(
        "match_metadata", {}
    ).get("tracked_player_label")
    if not label:
      return ""
    return (
        f"\n\nWATCHED PLAYER: The student picked this player in the UI "
        f"(telemetry label {label!r}; the 'Player' chip in the "
        "annotated video is them). The telemetry, technique blocks, and "
        "biomechanics below describe this player; address them as 'you', "
        "and treat any opponent aggregates as the other player. Trust "
        "fields where verification is low as uncertain — do not "
        "over-claim from them."
    )

  @staticmethod
  def build_match_prompt(match_telemetry):
    watched_anchor = CoachConsultation.watched_player_anchor(match_telemetry)
    reading_guide = match_telemetry.get("reading_guide") or ""
    guide_block = f"\n\n{reading_guide}" if reading_guide else ""
    # Internal frame transports (the prioritized set and the activity
    # windows) feed the samplers, not the coach: keep both out of the
    # prompt dump — the coach sees the sampled images and derived blocks.
    internal_keys = ("prioritized_frames", "activity_windows")
    prompt_pack = {
        key: value
        for key, value in match_telemetry.items()
        if key not in internal_keys
    }
    return f"""Here is the raw telemetry extracted from my training session
(pose, movement, and shuttle tracking where available):
{watched_anchor}{guide_block}
{json.dumps(prompt_pack)}

Write the report with EXACTLY these five sections. Open every section with
one markdown heading carrying its number, nothing else on that line:

### 1. Strengths Today
### 2. Technique
### 3. Form Under Pressure
### 4. Biggest Leak
### 5. Training Plan

Keep every section tight — short, lead-first sentences or bullets, no
filler — but give each section all the concrete points the evidence
supports; depth must come from telemetry, not padding. Section 5 states
specific drills that fix exactly the leak in section 4.
Translate evidence into physical form: strengths from `technique` consistency
and `shot_inventory` quality; section 2 from form at shuttle contact, reach,
and lunges (elbow, rotation, lunge knee, contact height) using the
`technique` early/middle/late thirds and min/max spread; section 3 from the
`situational` short/medium/long buckets (does form collapse as exchanges
lengthen?); section 4 is the single biggest mechanical leak with its visible
`key_moments` evidence; section 5 fixes exactly that leak.

Rules: speak in moments, exchanges, and session phases — never rallies,
sets, games, or scores (there is no scoreboard here). Shuttle shot counts
and speeds are pixel-space estimates, not real-world measurements; say
nothing about shuttle movement if the telemetry is absent. Early-vs-late
outgoing-speed and contact-height trends in `shot_inventory` are the fatigue
and pace evidence — prefer them over whole-session averages. Treat attached
frames as visual context only; describe what is visible, nothing more."""

  def _consult_gemini(self, video_path, prompt, system_instruction, segments=None):
    """Send a prompt with video to Gemini.

    For match analysis (``segments`` provided), the video is first
    condensed into a highlight reel of the prioritized moments so uploads
    stay well below the Files API size limit. If the reel cannot be built,
    the original video is sent as a fallback.
    """
    if not self.api_key:
      raise ValueError("A Gemini API key is required.")

    upload_path = video_path
    reel_path = None
    if segments:
      reel_path = self.build_match_reel(video_path, segments)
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

  def _stream_ollama(self, messages):
    """Yield Ollama chat deltas as they arrive (NDJSON stream)."""
    request_body = json.dumps({
        "model": self.model_name,
        "stream": True,
        "messages": messages,
        # Thinking-capable models (gemma4, qwen3.8) reason before answering;
        # Ollama turns it on by default and the reasoning streams in a field
        # the coach never shows — real minutes at local token rates. The
        # report/chat prompts already carry the full telemetry analysis, so
        # the model has no evidence gap to think through.
        "think": False,
    }).encode("utf-8")
    request = Request(
        f"{self.base_url}/api/chat",
        data=request_body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
      with urlopen(request, timeout=900) as response:
        for raw_line in response:
          line = raw_line.decode("utf-8", errors="replace").strip()
          if not line:
            continue
          try:
            chunk = json.loads(line)
          except ValueError:
            continue
          if chunk.get("error"):
            raise RuntimeError(f"Ollama stream error: {chunk['error']}")
          delta = chunk.get("message", {}).get("content", "")
          if delta:
            yield delta
    except HTTPError as error:
      details = error.read().decode("utf-8", errors="replace")
      raise RuntimeError(f"Ollama returned HTTP {error.code}: {details}") from error
    except URLError as error:
      raise RuntimeError(
          f"Could not connect to Ollama at {self.base_url}. "
          "Start Ollama and try again."
      ) from error

  def _stream_gemini(self, video_path, prompt, system_instruction, segments=None, reel_path=None, progress_callback=None):
    """Yield a Gemini video-grounded response incrementally.

    Shares the sync path's upload/reel handling (`_consult_gemini`):
    match prompts are condensed into the prioritized-moments reel before
    upload, with the original video as fallback.
    """
    if not self.api_key:
      raise ValueError("A Gemini API key is required.")

    upload_path = video_path
    # Use pre-created reel if provided, otherwise build one from segments
    if reel_path and os.path.exists(reel_path):
      upload_path = reel_path
    elif segments:
      if progress_callback:
        progress_callback("Preparing highlight reel...")
      reel_path = self.build_match_reel(video_path, segments, progress_callback=progress_callback)
      if reel_path:
        upload_path = reel_path

    if progress_callback:
      progress_callback("Uploading video to coach...")

    client = genai.Client(api_key=self.api_key)
    video_file = None
    try:
      video_file = client.files.upload(file=upload_path)
      while video_file.state and video_file.state.name == "PROCESSING":
        if progress_callback:
          progress_callback("Coach is reviewing video...")
        time.sleep(2)
        video_file = client.files.get(name=video_file.name)

      if video_file.state and video_file.state.name != "ACTIVE":
        raise RuntimeError(
            f"Gemini video processing failed: {video_file.state.name}"
        )

      if progress_callback:
        progress_callback("Coach is writing feedback...")

      video_part = types.Part.from_uri(
          file_uri=video_file.uri,
          mime_type=video_file.mime_type or "video/mp4",
      )
      stream = client.models.generate_content_stream(
          model=self.model_name,
          contents=[video_part, prompt],
          config=types.GenerateContentConfig(
              system_instruction=system_instruction
          ),
      )
      for chunk in stream:
        text = chunk.text
        if text:
          yield text
    finally:
      # Only delete reel if we created it (not pre-created)
      if reel_path and os.path.exists(reel_path) and not os.path.samefile(reel_path, video_path):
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
        # Same reasoning as `_stream_ollama`: no hidden thinking tokens.
        "think": False,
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
      event_window_seconds=0.8,
      sample_fps=4,
      context_frames=2,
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
  def _select_prioritized_report_frames(
      match_telemetry, prioritized, total_frames, max_frames
  ):
    """Frame indices drawn from the Stage 4.5 set, in report order.

    Contact frames fill the budget first, then drop frames, then
    near-side frames; each category is spread evenly across the match so
    a tight budget still sees the whole arc. The selector emits
    disjoint categories, but frames are deduped defensively anyway.
    """
    wanted = []
    seen = set()
    remaining = int(max_frames)
    for category in ("contact", "drop", "near_side"):
      if remaining <= 0:
        break
      candidates = sorted({
          int(frame_index)
          for frame_index in (prioritized.get(category) or [])
          if 0 <= int(frame_index) < total_frames
      })
      if not candidates:
        continue
      if len(candidates) > remaining:
        positions = np.linspace(0, len(candidates) - 1, remaining)
        candidates = [
            candidates[int(round(position))] for position in positions
        ]
      for frame_index in candidates:
        if frame_index in seen:
          continue
        seen.add(frame_index)
        wanted.append(frame_index)
        remaining -= 1
        if remaining <= 0:
          break
    return wanted

  @staticmethod
  def _prioritized_reel_segments(match_telemetry, max_gap=15):
    """Segment dicts from the Stage 4.5 prioritized frames.

    The Gemini highlight reel renders these runs, so the uploaded video
    carries only the coaching-relevant moments (shuttle contact, drops,
    near-side play). Empty when the telemetry has no prioritized block;
    callers fall back to the internal activity windows.
    """
    prioritized = (match_telemetry or {}).get("prioritized_frames") or {}
    frames = prioritized.get("frames") or []
    if not frames:
      return []
    from frame_prioritization import runs_from_frames

    return [
        {"start_frame": start, "end_frame": end}
        for start, end in runs_from_frames(frames, max_gap)
    ]

  @staticmethod
  def _prioritize_windows(windows):
    """Order activity-window tuples for frame sampling.

    The opening exchanges come first, then the closing ones (the two ends
    the fatigue analysis compares), then the longest remaining ones.
    ``windows`` entries are ``(window_dict, start_frame, end_frame)`` tuples.
    """
    count = len(windows)
    head_count = min(3, count)
    indices = list(range(head_count))
    indices.extend(range(max(head_count, count - 3), count))
    rest = sorted(
        (index for index in range(count) if index not in set(indices)),
        key=lambda index: windows[index][2] - windows[index][1],
        reverse=True,
    )
    indices.extend(rest)
    return [windows[index] for index in indices]

  @staticmethod
  def sample_match_frames(
      video_path,
      match_telemetry,
      prep_window_sec=0.15,
      follow_window_sec=0.1,
      max_frames=16,
      max_dimension=FRAME_MAX_DIMENSION,
  ):
    """Sample coaching-moment frames for the Ollama report.

    When the telemetry carries Stage 4.5's prioritized frame set, the
    report samples from it: shuttle-contact windows first, then
    shuttle-drop windows, then near-side frames, each spread across the
    session. Otherwise every activity window contributes its estimated
    impact frame plus the moment just before it (preparation), so each
    image shows a coaching-relevant pose instead of an arbitrary instant.
    When the frame budget is tight, the opening and closing windows come
    first, then the longest remaining ones. Frames are returned in
    chronological order with their timestamps.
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

    windows = []
    for window in match_telemetry.get("activity_windows") or []:
      start_frame = max(0, int(window.get("start_frame", 0)))
      end_frame = min(
          int(window.get("end_frame", total_frames - 1)), total_frames - 1
      )
      if start_frame <= end_frame:
        windows.append((window, start_frame, end_frame))

    wanted = []
    prioritized = (match_telemetry or {}).get("prioritized_frames") or {}
    if prioritized.get("frames"):
      # Stage 4.5 picked the coaching-relevant frames (shuttle contact,
      # shuttle drops, near-side play); sample the report from that set.
      wanted = CoachConsultation._select_prioritized_report_frames(
          match_telemetry, prioritized, total_frames, max_frames
      )

    if not wanted:
      if windows:
        prep_offset = max(1, round(prep_window_sec * fps))
        follow_offset = max(1, round(follow_window_sec * fps))
        for window, start_frame, end_frame in (
            CoachConsultation._prioritize_windows(windows)
        ):
          impact_frame = window.get("impact_frame")
          if impact_frame is None or not (
              start_frame <= int(impact_frame) <= end_frame
          ):
            impact_frame = (start_frame + end_frame) // 2

          # Budget priority within a window: impact first, then
          # preparation, so a truncated group still shows the key moment.
          candidates = [
              int(impact_frame),
              max(start_frame, int(impact_frame) - prep_offset),
          ]
          seen = set()
          for frame_index in candidates:
            if len(wanted) >= max_frames:
              break
            if frame_index not in seen:
              seen.add(frame_index)
              wanted.append(frame_index)
          if len(wanted) >= max_frames:
            break
      else:
        wanted = list(
            int(frame_index)
            for frame_index in np.linspace(
                0, total_frames - 1, num=min(12, total_frames), dtype=int
            )
        )

    sampled_frames = []
    try:
      for frame_index in sorted(wanted):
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
  def build_match_reel(
      video_path,
      segments,
      max_duration_sec=REEL_MAX_DURATION_SEC,
      output_fps=REEL_OUTPUT_FPS,
      max_dimension=REEL_MAX_DIMENSION,
      skip_threshold_sec=REEL_SKIP_THRESHOLD_SEC,
      progress_callback=None,
  ):
    """Concatenate the activity segments into one compact clip for Gemini.

    The reel keeps only the prioritized activity intervals (dropping the
    dead time between them), downscales to at most ``max_dimension`` on
    the long side, and re-encodes at a reduced frame rate; OpenCV output
    never carries audio. If the segments total more than
    ``max_duration_sec``, the opening and closing segments are always kept
    and the remaining budget is spent on the longest segments, since those
    carry the most technical evidence. Returns the reel path, or None when
    no frames could be written (callers should fall back to the original
    video).
    """
    if progress_callback:
      progress_callback("Preparing highlight reel...")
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

    chosen_from = []
    for segment in segments:
      start_frame = max(0, int(segment.get("start_frame", 0)))
      end_frame = min(
          int(segment.get("end_frame", total_frames - 1)), total_frames - 1
      )
      if start_frame <= end_frame:
        chosen_from.append((start_frame, end_frame))
    segments = chosen_from
    if not segments:
      capture.release()
      return None

    # Always keep the opening and closing segments; spend the remaining
    # duration budget on the longest segments.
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
    total_chosen_frames = sum((end - start + 1) // frame_step for start, end in chosen)
    processed_frames = 0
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
          processed_frames += 1
          if progress_callback and processed_frames % 30 == 0:
            pct = min(99, int(100 * processed_frames / max(1, total_chosen_frames)))
            progress_callback(f"Encoding highlight reel... {pct}%")
    finally:
      capture.release()
      writer.release()

    if not written_frames:
      os.unlink(reel_path)
      return None
    return reel_path