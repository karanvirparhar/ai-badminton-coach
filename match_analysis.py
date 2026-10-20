import cv2
from statistics import mean
from perception import PerceptionCore


def segment_match_rallies(
  video_path, motion_threshold=1.5, min_rally_duration_sec=2.0
):
  """Scans a full match video and segments it into individual active rally chunks

  based on frame-to-frame pixel motion changes.
  """
  cap = cv2.VideoCapture(video_path)
  if not cap.isOpened():
    cap.release()
    return []

  fps = cap.get(cv2.CAP_PROP_FPS)
  fps = fps if fps > 0 else 30
  rallies = []
  in_rally = False
  rally_start_frame = 0
  consecutive_low_motion_frames = 0
  gap_tolerance_frames = int(
      fps * 1.5
  )  # Allow 1.5s pause before cutting a rally
  try:
    ret, prev_frame = cap.read()
    if not ret:
      return []

    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    prev_gray = cv2.resize(prev_gray, (320, 180))
    frame_idx = 0

    print("Scanning match video for rally boundaries...")
    while cap.isOpened():
      ret, frame = cap.read()
      if not ret:
        break
      frame_idx += 1

      gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
      gray = cv2.resize(gray, (320, 180))
      motion_score = cv2.absdiff(gray, prev_gray).mean()
      prev_gray = gray

      if motion_score > motion_threshold:
        if not in_rally:
          in_rally = True
          rally_start_frame = frame_idx
        consecutive_low_motion_frames = 0
      elif in_rally:
        consecutive_low_motion_frames += 1
        if consecutive_low_motion_frames > gap_tolerance_frames:
          rally_end_frame = frame_idx - consecutive_low_motion_frames
          rally_duration = (rally_end_frame - rally_start_frame) / fps
          if rally_duration >= min_rally_duration_sec:
            rallies.append({
                "rally_id": len(rallies) + 1,
                "start_frame": rally_start_frame,
                "end_frame": rally_end_frame,
                "duration_sec": round(rally_duration, 2),
            })
          in_rally = False

    if in_rally:
      rally_duration = (frame_idx - rally_start_frame) / fps
      if rally_duration >= min_rally_duration_sec:
        rallies.append({
            "rally_id": len(rallies) + 1,
            "start_frame": rally_start_frame,
            "end_frame": frame_idx,
            "duration_sec": round(rally_duration, 2),
        })
  finally:
    cap.release()

  return rallies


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


def process_full_match(
  video_path, perception=None, detected_rallies=None, annotate=False
):
  rallies = detected_rallies or segment_match_rallies(video_path)
  if not rallies:
    print("No valid rallies detected.")
    return None

  cap = cv2.VideoCapture(video_path)
  fps = cap.get(cv2.CAP_PROP_FPS) or 30
  total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
  cap.release()

  perception = perception or PerceptionCore()
  result = perception.analyze(video_path, segments=rallies, annotate=annotate)
  if result is None:
    return None
  perception_telemetry, annotated_video_path = result

  match_rally_reports = []
  all_elbow_angles = []
  for rally, segment in zip(rallies, perception_telemetry["segments"]):
    avg_rally_elbow = segment["avg_elbow_angle"]
    if avg_rally_elbow > 0:
      all_elbow_angles.append(avg_rally_elbow)

    match_rally_reports.append({
        "rally_id": rally["rally_id"],
        "duration_sec": segment["duration_sec"],
        "avg_elbow_angle": avg_rally_elbow,
        "avg_torsion_angle": segment["avg_torsion_angle"],
        "avg_lunge_knee_angle": segment["avg_lunge_knee_angle"],
        "frames_analyzed": segment["frames_analyzed"],
        "status": (
            "Optimal" if avg_rally_elbow >= 155 else "Flaw: Bent arm detected"
        ),
    })

  match_telemetry = {
      "match_metadata": {
          "total_duration_min": round((total_frames / fps) / 60, 2),
          "total_rallies_analyzed": len(rallies),
      },
      "macro_statistics": {
          "overall_avg_elbow_angle": (
              round(mean(all_elbow_angles), 1) if all_elbow_angles else 0.0
          ),
          "fatigue_indicator": (
              "Form degradation observed in late rallies"
              if len(all_elbow_angles) > 5
              and mean(all_elbow_angles[-3:])
              < mean(all_elbow_angles[:3])
              else "Stable form throughout match"
          ),
      },
      "clip_metadata": perception_telemetry["clip_metadata"],
      "rally_breakdown": match_rally_reports,
  }

  return match_telemetry, annotated_video_path, rallies
