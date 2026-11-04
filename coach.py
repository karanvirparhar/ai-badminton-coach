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

# Rally-reel budget for Gemini match uploads. The reel drops dead time between
# rallies, downscales to at most REEL_MAX_DIMENSION, re-encodes at
# REEL_OUTPUT_FPS, and never carries audio, keeping uploads far below the
# Files API size limit even for long matches.
REEL_MAX_DIMENSION = 1280
REEL_OUTPUT_FPS = 15
REEL_MAX_DURATION_SEC = 600


class CoachConsultation:
  """Prepare practice or match feedback using the selected AI model."""

  SYSTEM_INSTRUCTION = """You are an experienced badminton coach.
Give encouraging, specific, actionable feedback based only on the supplied
video and pose telemetry. Distinguish visible evidence from estimates; do not
claim to see shuttle contact if it is not visible."""
  MATCH_SYSTEM_INSTRUCTION = """You are an elite, certified BWF (Badminton World
Federation) head coach and match analyst known for sharp, motivating, and highly
practical feedback. Your goal is to review multi-rally match telemetry and write
a post-match "locker-room debrief" directly to the player.
CRITICAL RULE: Never output raw algorithm numbers or cryptic units (like 2.134
speed index or 0.053 height index) directly to the player. Instead, translate
all telemetry into intuitive physical and biomechanical terms (e.g., "your
contact point dropped from well above your head down to your chest"). Keep the
tone encouraging, direct, and constructive.
Write the report as plain sections, not as a letter or memo: no title block
such as "LOCKER-ROOM DEBRIEF", no "To:/From:/Subject:" lines, and no sign-off
at the end; start directly with the first section's heading.
Base every statement only on the supplied match telemetry, including any shuttle
tracking telemetry: discuss fatigue and technical trends without claiming
evidence that is not present in the data, and never describe set boundaries,
shots, or rallies the telemetry does not show. Shuttle shot counts and speeds
are estimates, not measurements."""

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
    # Match feedback can use the rally reel and match-wide telemetry together.
    if self.backend == "ollama":
      return self._request_ollama_chat(
          self._match_ollama_messages(video_path, match_telemetry)
      )
    if self.backend == "gemini":
      return self._consult_gemini(
          video_path,
          self.build_match_prompt(match_telemetry),
          self.MATCH_SYSTEM_INSTRUCTION,
          # Stage 4.5's prioritized runs when present, else rally spans.
          rallies=(
              self._prioritized_reel_segments(match_telemetry)
              or match_telemetry.get("rally_breakdown")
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

  def stream_match_feedback(self, video_path, match_telemetry):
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
          # Stage 4.5's prioritized runs when present, else rally spans.
          rallies=(
              self._prioritized_reel_segments(match_telemetry)
              or match_telemetry.get("rally_breakdown")
          ),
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
        + json.dumps(telemetry)
        + CoachConsultation.watched_player_anchor(telemetry)
    )

  @staticmethod
  def mentioned_timestamps(text, telemetry=None):
    """Return the video seconds a student's message refers to.

    Understands clock times ("4:30", "1:02:03"), bare seconds ("7s",
    "12 seconds"), frame numbers ("frame 200"), and — in match mode — rally
    references ("rally 4"), mapped through the telemetry's rally breakdown
    to that rally's estimated impact moment.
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

    breakdown = (telemetry or {}).get("rally_breakdown") or []
    for match in re.finditer(r"rally\s*#?\s*(\d+)", text, re.IGNORECASE):
      rally_id = int(match.group(1))
      rally = next(
          (item for item in breakdown if item.get("rally_id") == rally_id),
          None,
      )
      if not rally:
        continue
      if rally.get("impact_frame") is not None:
        add(rally["impact_frame"] / fps)
      elif rally.get("start_frame") is not None:
        end_frame = rally.get("end_frame", rally["start_frame"])
        add((rally["start_frame"] + end_frame) / 2 / fps)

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
    question refers to a moment in the video ("at 7 seconds", "rally 3",
    "frame 200"), frames around that moment are sampled and attached so the
    coach can look at what the student is asking about.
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
        "annotated video is them). Rally rows and "
        "biomechanics below describe this player; address them as 'you', "
        "and treat any opponent column as the other player. Rows with a "
        "low labels_verified_ratio are uncertain — do not over-claim "
        "from them."
    )

  @staticmethod
  def build_match_prompt(match_telemetry):
    sets_detected = match_telemetry.get("match_metadata", {}).get(
        "total_sets_detected"
    )
    if not sets_detected:
      sets_detected = "an unknown number of"
    watched_anchor = CoachConsultation.watched_player_anchor(match_telemetry)
    reading_guide = match_telemetry.get("reading_guide") or ""
    guide_block = f"\n\n{reading_guide}" if reading_guide else ""
    # The prioritized-frames block is a frame-index transport for the
    # samplers, not coach-readable evidence (the coach sees the sampled
    # images); keep it out of the prompt dump.
    prompt_pack = {
        key: value
        for key, value in match_telemetry.items()
        if key != "prioritized_frames"
    }
    return f"""Here is the raw match telemetry JSON extracted from my match
(which includes {sets_detected} detected sets):
{watched_anchor}{guide_block}
{json.dumps(prompt_pack)}

Please write an engaging, high-impact post-match coaching report using the
following structure:

1. **The Match Story (Overview):**
   - A quick, motivating summary of the overall effort, match dynamic, and how
   the momentum evolved from the opening rally through the final point.
2. **Set-by-Set Breakdown:**
   - Analyze how your performance, technical execution (like elbow extension),
   and consistency shifted across each set played. If it went to 3 sets,
   highlight how stamina held up in the decider.
3. **Where the Match Slipped (Fatigue & Form Breakdown):**
   - Analyze how physical fatigue affected performance over time. Translate
   shuttle speed and contact height trends into clear physical terms (e.g.,
   hitting late, losing reach, or arm-muscular fatigue).
4. **The Core Technical Leak:**
   - Highlight the single biggest mechanical flaw that cost points (e.g., the
   bent-arm impact in late rallies) and explain why it hurt your performance
   on court.
5. **Your Training Action Plan:**
   - Give 2 specific, highly actionable drills or mindset shifts to fix these
   exact leaks before the next training session.

Rules for reading the telemetry: base the set-by-set breakdown strictly on the
``set_id`` groupings present in the rally data — if only one set was detected,
compare how play evolved from the opening rallies to the closing ones instead
of describing set boundaries that do not exist. Shuttle shot counts and speeds
are pixel-space estimates from shuttle tracking, not real-world measurements;
say nothing about shuttle movement if the telemetry is absent. Per-rally
``contact_metrics`` join the shuttle to each rally's estimated impact
(direction-reversal confirmation, contact height relative to the head, outgoing
speed); ``shuttle_summary``'s early-vs-late outgoing-speed and contact-height
trends are the direct evidence for the fatigue analysis — prefer them over
whole-match averages. Where video or sampled frames are attached, use them as
visual context and describe only what is visible."""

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

  def _stream_ollama(self, messages):
    """Yield Ollama chat deltas as they arrive (NDJSON stream)."""
    request_body = json.dumps({
        "model": self.model_name,
        "stream": True,
        "messages": messages,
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

  def _stream_gemini(self, video_path, prompt, system_instruction, rallies=None):
    """Yield a Gemini video-grounded response incrementally.

    Shares the sync path's upload/reel handling (`_consult_gemini`):
    match prompts are condensed into the rally reel before upload, with
    the original video as fallback.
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
  def _rally_id_for_frame(rally_rows, frame_index):
    """Rally id whose span contains the frame (nearest span otherwise)."""
    best_id = None
    best_distance = None
    for row in rally_rows:
      start_frame = row.get("start_frame")
      end_frame = row.get("end_frame")
      if start_frame is None or end_frame is None:
        continue
      if int(start_frame) <= frame_index <= int(end_frame):
        return row.get("rally_id")
      distance = min(
          abs(frame_index - int(start_frame)),
          abs(frame_index - int(end_frame)),
      )
      if best_distance is None or distance < best_distance:
        best_distance = distance
        best_id = row.get("rally_id")
    return best_id

  @staticmethod
  def _select_prioritized_report_frames(
      match_telemetry, prioritized, total_frames, max_frames
  ):
    """(rally_id, frame_index) pairs drawn from the Stage 4.5 set.

    Contact frames fill the budget first, then drop frames, then
    near-side frames; each category is spread evenly across the match so
    a tight budget still sees the whole arc. The selector emits
    disjoint categories, but frames are deduped defensively anyway.
    """
    rally_rows = (match_telemetry or {}).get("rally_breakdown") or []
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
        wanted.append((
            CoachConsultation._rally_id_for_frame(rally_rows, frame_index),
            frame_index,
        ))
        remaining -= 1
        if remaining <= 0:
          break
    return wanted

  @staticmethod
  def _prioritized_reel_segments(match_telemetry, max_gap=15):
    """Rally-style segment dicts from the Stage 4.5 prioritized frames.

    The Gemini highlight reel renders these runs instead of whole rally
    spans, so the uploaded video carries only the coaching-relevant
    moments (shuttle contact, drops, near-side play). Empty when the
    telemetry has no prioritized block; callers fall back to the rally
    spans.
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
      prep_window_sec=0.15,
      follow_window_sec=0.1,
      max_frames=16,
      max_dimension=FRAME_MAX_DIMENSION,
  ):
    """Sample impact-anchored frames from each rally for the Ollama report.

    When the telemetry carries Stage 4.5's prioritized frame set, the
    report samples from it instead: shuttle-contact windows first, then
    shuttle-drop windows, then near-side frames, each spread across the
    match. Otherwise every selected rally contributes its estimated
    impact frame plus the moment just before it (preparation), so each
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
    prioritized = (match_telemetry or {}).get("prioritized_frames") or {}
    if prioritized.get("frames"):
      # Stage 4.5 picked the coaching-relevant frames (shuttle contact,
      # shuttle drops, near-side play); sample the report from that set.
      wanted = CoachConsultation._select_prioritized_report_frames(
          match_telemetry, prioritized, total_frames, max_frames
      )

    if not wanted:
      if rallies:
        prep_offset = max(1, round(prep_window_sec * fps))
        follow_offset = max(1, round(follow_window_sec * fps))
        for rally, start_frame, end_frame in (
            CoachConsultation._prioritize_rallies(rallies)
        ):
          impact_frame = rally.get("impact_frame")
          if impact_frame is None or not (
              start_frame <= int(impact_frame) <= end_frame
          ):
            impact_frame = (start_frame + end_frame) // 2

          # Budget priority within a rally: impact first, then preparation,
          # so a truncated group still shows the key moment. Follow-through
          # frame removed to reduce frame count per rally from 3 to 2.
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