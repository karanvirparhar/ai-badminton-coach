"""Detect the playable-match window in a recording and trim analysis to it.

A recording often opens with warm-up footage (players hitting casually,
bystanders walking through, the camera still being set up) and ends with
post-match footage (handshakes, players leaving). The extraction pipeline
and the player identification should only process frames from the actual
match, so a cleanup step runs before them and trims the video to a match
window. The trim is logical — frame ranges handed to each stage, never a
re-encoded copy — so the original video stays untouched and no generation
cost is paid.

The window is derived from the rally segmentation the app already computes
(``match_analysis.segment_match_rallies``), so detection adds no second
decode pass:

1. **Rally-like filter.** A detected rally much longer than a real rally
   (``MAX_RALLY_LIKE_SEC``) is not match play: continuous minutes-long
   activity reads as warm-up hitting or exercise, and must not locate the
   match.
2. **Cadence.** Match play is sustained: rally-like stretches separated by
   quiet gaps no longer than a set rest (``CADENCE_GAP_SEC``). The longest
   such run is the match; it is confident only when it holds at least
   ``MIN_CADENCE_RALLIES`` rallies.
3. **Roll.** The window opens ``PRE_ROLL_SEC`` before the first cadence
   rally (serve preparation — also where the picker's serve-moment scan
   finds both players) and closes ``POST_ROLL_SEC`` after the last.

Everything outside the window is pre-/post-match footage and is dropped
from rally segmentation, the player-identification scan, court-homography
probing, shuttle background estimation, and the match telemetry.

Honest limitations (documented, not hidden): warm-up played in short bursts
with short breaks is indistinguishable from match play by motion alone, and
is included in the auto window; a genuine marathon rally longer than
``MAX_RALLY_LIKE_SEC`` is excluded from window detection. The app therefore
shows the detected boundaries and lets the student adjust them — or analyze
the full video — instead of guessing silently.
"""

# A stretch of continuous activity longer than this is not a rally: real
# rallies are punctuated (serve, retrieval) and rarely run this long, while
# warm-up hitting and exercise run for minutes. Club rallies measured 2-19 s.
MAX_RALLY_LIKE_SEC = 45.0

# Rallies a cadence run needs before the window is called confident. Below
# this the window still spans the best run, flagged low.
MIN_CADENCE_RALLIES = 3

# Quiet gap that still belongs to the same match: between rallies inside a
# set it is seconds, between sets it is a rest (~2 min on the sample match:
# 121 s). Warm-up further out than this from the first real rally is left
# out of the window.
CADENCE_GAP_SEC = 240.0

# Context kept around the detected play: the serve wind-up before the first
# rally, and the follow-through after the last.
PRE_ROLL_SEC = 10.0
POST_ROLL_SEC = 10.0


def detect_match_window(
    rallies,
    fps,
    total_frames,
    max_rally_like_sec=MAX_RALLY_LIKE_SEC,
    min_cadence_rallies=MIN_CADENCE_RALLIES,
    cadence_gap_sec=CADENCE_GAP_SEC,
    pre_roll_sec=PRE_ROLL_SEC,
    post_roll_sec=POST_ROLL_SEC,
):
  """Derive the match footage window from detected rallies.

  Pure post-processing over the rally list (see the module docstring for the
  algorithm). Returns::

      {
        "start_frame": int,          # first match frame (original timeline)
        "end_frame": int,            # last match frame (inclusive)
        "confidence": high|low|none, # whether a sustained cadence was found
        "cadence_rallies": int,      # rally-like stretches the window spans
        "trimmed_start_sec": float,  # pre-match footage before the window
        "trimmed_end_sec": float,    # post-match footage after the window
      }

  With no rallies at all the window is the whole video with confidence
  "none" — the caller decides whether that footage is worth analyzing.
  """
  fps = float(fps) if fps and fps > 0 else 30.0
  total_frames = int(total_frames) if total_frames and int(total_frames) > 0 else 1
  last_frame = total_frames - 1

  def _whole(confidence):
    return {
        "start_frame": 0,
        "end_frame": last_frame,
        "confidence": confidence,
        "cadence_rallies": 0,
        "trimmed_start_sec": 0.0,
        "trimmed_end_sec": 0.0,
    }

  ordered = sorted(
      (
          rally
          for rally in (rallies or [])
          if rally.get("start_frame") is not None
          and rally.get("end_frame") is not None
      ),
      key=lambda rally: (rally["start_frame"], rally["end_frame"]),
  )
  rally_like = [
      rally
      for rally in ordered
      if (rally["end_frame"] - rally["start_frame"]) / fps
      <= max_rally_like_sec
  ]
  if not rally_like:
    # No sustained rally-like play anywhere: nothing to anchor a window.
    return _whole("none")

  # Cadence runs: rally-like stretches whose quiet gaps stay within a set
  # rest. A long warm-up block before the match is not rally-like and never
  # starts a run, so the first run starts at real match play.
  runs = []
  current = []
  for rally in rally_like:
    if (
        current
        and (rally["start_frame"] - current[-1]["end_frame"]) / fps
        > cadence_gap_sec
    ):
      runs.append(current)
      current = []
    current.append(rally)
  if current:
    runs.append(current)

  def _play_time(run):
    return sum(
        (rally["end_frame"] - rally["start_frame"] + 1) / fps for rally in run
    )

  # The match is the strongest cadence run (most rallies, then most play).
  best = max(runs, key=lambda run: (len(run), _play_time(run)))
  confidence = "high" if len(best) >= min_cadence_rallies else "low"

  start_frame = max(0, int(best[0]["start_frame"] - round(pre_roll_sec * fps)))
  end_frame = min(
      last_frame, int(best[-1]["end_frame"] + round(post_roll_sec * fps))
  )
  return {
      "start_frame": start_frame,
      "end_frame": end_frame,
      "confidence": confidence,
      "cadence_rallies": len(best),
      "trimmed_start_sec": round(start_frame / fps, 1),
      "trimmed_end_sec": round((last_frame - end_frame) / fps, 1),
  }


def clip_rallies_to_window(rallies, start_frame, end_frame, fps):
  """Keep the rallies inside [start_frame, end_frame], clipped and renumbered.

  Rallies only partially inside the window keep their overlapping part
  (frame indices stay on the original timeline — the annotated video, the
  coach prompts, and chat timestamps all refer to the recording the student
  watched). Kept rallies are renumbered from 1, since downstream maps key
  on ``rally_id``. Rally ``set_id`` annotations are dropped: the stage
  pipeline (Stage 4) numbers rallies itself, and the legacy set grouping
  is gone.
  """
  fps = float(fps) if fps and fps > 0 else 30.0
  kept = []
  for rally in sorted(rallies or [], key=lambda r: r.get("start_frame") or 0):
    start = max(int(rally.get("start_frame") or 0), int(start_frame))
    end = min(int(rally.get("end_frame") or 0), int(end_frame))
    if start > end:
      continue
    clipped = {
        key: value for key, value in rally.items() if key != "set_id"
    }
    clipped["start_frame"] = start
    clipped["end_frame"] = end
    clipped["duration_sec"] = round((end - start + 1) / fps, 2)
    kept.append(clipped)
  for rally_id, rally in enumerate(kept, start=1):
    rally["rally_id"] = rally_id
  return kept


def format_clock(seconds):
  """Seconds → "m:ss" (or "h:mm:ss" for long recordings)."""
  seconds = max(0, int(round(seconds or 0)))
  hours, remainder = divmod(seconds, 3600)
  minutes, secs = divmod(remainder, 60)
  if hours:
    return f"{hours}:{minutes:02d}:{secs:02d}"
  return f"{minutes}:{secs:02d}"