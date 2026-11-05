"""Helpers for the confirmed analysis window (logical trim).

The window comes from the app's trim control (the student confirms where
the match starts and ends). Frame indices stay on the original video
timeline — the window is a frame range, never a re-encoded copy.
"""


def clip_rallies_to_window(rallies, start_frame, end_frame, fps):
  """Keep the rallies inside [start_frame, end_frame], clipped and renumbered."""
  fps = float(fps) if fps and fps > 0 else 30.0
  kept = []
  for rally in sorted(rallies or [], key=lambda r: r.get("start_frame") or 0):
    start = max(int(rally.get("start_frame") or 0), int(start_frame))
    end = min(int(rally.get("end_frame") or 0), int(end_frame))
    if start > end:
      continue
    clipped = dict(rally)
    clipped["start_frame"] = start
    clipped["end_frame"] = end
    clipped["duration_sec"] = round((end - start + 1) / fps, 2)
    kept.append(clipped)
  for rally_id, rally in enumerate(kept, start=1):
    rally["rally_id"] = rally_id
  return kept


def format_clock(seconds):
  """Seconds -> "m:ss" (or "h:mm:ss" for long recordings)."""
  seconds = max(0, int(round(seconds or 0)))
  hours, remainder = divmod(seconds, 3600)
  minutes, secs = divmod(remainder, 60)
  if hours:
    return f"{hours}:{minutes:02d}:{secs:02d}"
  return f"{minutes}:{secs:02d}"
