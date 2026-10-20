import cv2
from statistics import mean

from pose_analysis import PoseAnalyzer
from shuttle_tracking import compact_summary, contact_metrics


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


def process_full_match(
  video_path,
  pose_analyzer=None,
  detected_rallies=None,
  shuttle_tracker=None,
  annotate=False,
):
  rallies = detected_rallies or segment_match_rallies(video_path)
  if not rallies:
    print("No valid rallies detected.")
    return None

  cap = cv2.VideoCapture(video_path)
  fps = cap.get(cv2.CAP_PROP_FPS) or 30
  total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
  video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
  video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
  cap.release()

  pose_analyzer = pose_analyzer or PoseAnalyzer()
  result = pose_analyzer.analyze(video_path, segments=rallies, annotate=annotate)
  if result is None:
    return None
  pose_telemetry, annotated_video_path = result

  # Optional shuttle tracking over the detected rallies. The tracker budgets
  # its frames (first 3, last 3, then longest) so long matches do not grow
  # the analysis time unboundedly.
  shuttle_by_rally = {}
  positions_by_rally = {}
  if shuttle_tracker is not None and shuttle_tracker.available:
    shuttle_result = shuttle_tracker.track(video_path, segments=rallies)
    for range_report in (shuttle_result or {}).get("ranges", []):
      rally_id = range_report.get("rally_id")
      if rally_id is not None:
        shuttle_by_rally[rally_id] = compact_summary(range_report)
        positions_by_rally[rally_id] = range_report.get("frames", [])

  match_rally_reports = []
  all_elbow_angles = []
  for rally, segment in zip(rallies, pose_telemetry["segments"]):
    avg_rally_elbow = segment["avg_elbow_angle"]
    if avg_rally_elbow > 0:
      all_elbow_angles.append(avg_rally_elbow)

    report = {
        "rally_id": rally["rally_id"],
        "start_frame": rally["start_frame"],
        "end_frame": rally["end_frame"],
        "impact_frame": segment["impact_frame"],
        "duration_sec": segment["duration_sec"],
        "avg_elbow_angle": avg_rally_elbow,
        "avg_torsion_angle": segment["avg_torsion_angle"],
        "avg_lunge_knee_angle": segment["avg_lunge_knee_angle"],
        "frames_analyzed": segment["frames_analyzed"],
        "status": (
            "Optimal" if avg_rally_elbow >= 155 else "Flaw: Bent arm detected"
        ),
    }
    if rally["rally_id"] in shuttle_by_rally:
      report["shuttle_metrics"] = shuttle_by_rally[rally["rally_id"]]
    # Join the rally's shuttle positions with its pose-estimated impact.
    rally_positions = positions_by_rally.get(rally["rally_id"])
    if rally_positions and segment["impact_frame"] is not None:
      joined = contact_metrics(
          rally_positions,
          segment["impact_frame"],
          fps,
          video_width,
          video_height,
          nose_y=segment.get("impact_nose_y_normalized"),
          wrist_y=segment.get("impact_wrist_y_normalized"),
      )
      if joined is not None:
        report["contact_metrics"] = joined
    match_rally_reports.append(report)

  shuttle_summaries = list(shuttle_by_rally.values())
  shuttle_summary = None
  if shuttle_summaries:
    shot_counts = [
        summary.get("estimated_shots", 0) for summary in shuttle_summaries
    ]
    visibility_ratios = [
        summary.get("visibility_ratio", 0.0)
        for summary in shuttle_summaries
    ]
    mean_speeds = [
        summary.get("mean_speed_frame_widths_per_sec", 0.0)
        for summary in shuttle_summaries
    ]
    shuttle_summary = {
        "rallies_with_shuttle_tracking": len(shuttle_summaries),
        "total_estimated_shots": int(sum(shot_counts)),
        "mean_visibility_ratio": round(mean(visibility_ratios), 3),
        "overall_mean_shuttle_speed_frame_widths_per_sec": (
            round(mean(mean_speeds), 3) if mean_speeds else 0.0
        ),
    }

    # Early-vs-late contact trends: the fatigue story needs the same contact
    # evidence from the rallies the fatigue indicator already compares.
    # Outgoing shuttle speed (pixel-space power transfer) and contact height
    # are averaged over the first three and last three rallies that carry
    # contact metrics.
    ordered = sorted(
        (r for r in match_rally_reports if "contact_metrics" in r),
        key=lambda r: r["rally_id"],
    )

    def _side_mean(rally_reports, key):
      values = [
          r["contact_metrics"].get(key) for r in rally_reports
      ]
      values = [v for v in values if v is not None]
      return round(mean(values), 3) if values else None

    early = ordered[:3]
    late = ordered[-3:] if len(ordered) > 3 else []
    early_speed = _side_mean(early, "outgoing_speed_frame_widths_per_sec")
    late_speed = _side_mean(late, "outgoing_speed_frame_widths_per_sec")
    if early_speed is not None and late_speed is not None:
      shuttle_summary["outgoing_speed_early_rallies"] = early_speed
      shuttle_summary["outgoing_speed_late_rallies"] = late_speed
      if late_speed < early_speed * 0.9:
        trend = "declining (possible fatigue)"
      elif late_speed > early_speed * 1.1:
        trend = "increasing"
      else:
        trend = "stable"
      shuttle_summary["outgoing_speed_trend"] = trend
    early_height = _side_mean(early, "shuttle_height_vs_head")
    late_height = _side_mean(late, "shuttle_height_vs_head")
    if early_height is not None and late_height is not None:
      shuttle_summary["contact_height_vs_head_early_mean"] = early_height
      shuttle_summary["contact_height_vs_head_late_mean"] = late_height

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
      "clip_metadata": pose_telemetry["clip_metadata"],
      "rally_breakdown": match_rally_reports,
  }
  if shuttle_summary is not None:
    match_telemetry["shuttle_summary"] = shuttle_summary

  return match_telemetry, annotated_video_path, rallies
