"""Find match rallies and combine pose and shuttle data into match reports."""

import cv2
from concurrent.futures import ThreadPoolExecutor
from statistics import mean

from pose_analysis import PoseAnalyzer
from shuttle_tracking import compact_summary, contact_metrics


def segment_match_rallies(
  video_path, motion_threshold=1.5, min_rally_duration_sec=2.0, stride=1
):
  """Scans a full match video and segments it into individual active rally chunks

  based on frame-to-frame pixel motion changes.

  ``stride`` skips frames with cheap `cap.grab()` calls, decoding only every
  stride-th frame for the diff. It defaults to **1** and should stay there:
  the motion score grows with the interval between compared frames, so any
  stride > 1 shifts the metric's scale — measured on the sample match, a
  stride of 3 pushed slow between-rally walking above the "active"
  threshold (quiet p95 ≈ 2.35 vs active p95 ≈ 1.91 score distributions),
  fragmenting 33 real rallies into 64 bogus ones. The parameter remains
  for experimentation; the safe segmentation speedup is none, because the
  decode is the cost and the diff needs adjacent frames.
  """
  cap = cv2.VideoCapture(video_path)
  if not cap.isOpened():
    cap.release()
    return []

  fps = cap.get(cv2.CAP_PROP_FPS)
  fps = fps if fps > 0 else 30
  stride = max(1, int(stride))
  rallies = []
  in_rally = False
  rally_start_frame = 0
  quiet_samples = 0
  gap_tolerance_sec = 1.5
  # Same 1.5 s pause tolerance, counted in decoded samples.
  gap_tolerance_samples = max(1, round(fps * gap_tolerance_sec / stride))

  try:
    ret, prev_frame = cap.read()
    if not ret:
      return []

    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    prev_gray = cv2.resize(prev_gray, (320, 180))
    frame_idx = 0

    print("Scanning match video for rally boundaries...")
    while cap.isOpened():
      # grab() advances without the full decode; only every stride-th
      # frame pays for one.
      ret = cap.grab()
      if not ret:
        break
      frame_idx += 1
      if frame_idx % stride:
        continue
      ret, frame = cap.retrieve()
      if not ret:
        break

      gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
      gray = cv2.resize(gray, (320, 180))
      # Large average pixel changes suggest play; a quiet gap marks a rally break.
      motion_score = cv2.absdiff(gray, prev_gray).mean()
      prev_gray = gray

      if motion_score > motion_threshold:
        if not in_rally:
          in_rally = True
          rally_start_frame = frame_idx
        quiet_samples = 0
      elif in_rally:
        quiet_samples += 1
        if quiet_samples > gap_tolerance_samples:
          rally_end_frame = frame_idx - quiet_samples * stride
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
      # End on the last decoded frame, quantized to the stride grid.
      last_decoded = frame_idx - (frame_idx % stride)
      rally_duration = (last_decoded - rally_start_frame) / fps
      if rally_duration >= min_rally_duration_sec:
        rallies.append({
            "rally_id": len(rallies) + 1,
            "start_frame": rally_start_frame,
            "end_frame": last_decoded,
            "duration_sec": round(rally_duration, 2),
        })
  finally:
    cap.release()

  return rallies


def group_rallies_into_sets(rallies, fps, set_break_gap_sec=60.0):
  """Annotate rallies with ``set_id`` values, using long quiet gaps as breaks.

  Players retrieve the shuttle and serve again within seconds between
  rallies, but rest for about two minutes between sets — and switch court
  ends at that break. A quiet gap longer than ``set_break_gap_sec`` seconds
  is therefore treated as a set boundary: rallies after it belong to a new
  set (and the chosen player may now stand at the other end of the court).
  Rallies are annotated in place and the sets are returned as a list of
  ``{"set_id", "rallies", "start_frame", "end_frame"}`` dicts.
  """
  set_id = 1
  previous_end = None
  for rally in rallies:
    if previous_end is not None:
      gap_sec = (rally["start_frame"] - previous_end) / fps
      if gap_sec >= set_break_gap_sec:
        set_id += 1
    rally["set_id"] = set_id
    previous_end = max(previous_end or 0, rally["end_frame"])

  sets = []
  current = None
  for rally in rallies:
    if current is None or rally["set_id"] != current["set_id"]:
      current = {
          "set_id": rally["set_id"],
          "rallies": [],
          "start_frame": rally["start_frame"],
          "end_frame": rally["end_frame"],
      }
      sets.append(current)
    current["rallies"].append(rally)
    current["end_frame"] = max(current["end_frame"], rally["end_frame"])
  return sets


def process_full_match(
  video_path,
  pose_analyzer=None,
  detected_rallies=None,
  shuttle_tracker=None,
  annotate=False,
  player_bbox=None,
  player_appearance=None,
  player_proportions=None,
  player_embedding=None,
):
  """Analyze each rally and return summary data, optional video, and ranges."""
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

  # Sets are detected from the rally gaps before any pose analysis: the
  # chosen player's tracker is re-identified once per set (players switch
  # court ends at set breaks), not at every rally.
  sets = group_rallies_into_sets(rallies, fps)

  pose_analyzer = pose_analyzer or PoseAnalyzer()

  # Pose (CPU/XNNPACK) and shuttle tracking (MPS/GPU) use different
  # hardware, so running them concurrently shortens wall time without
  # changing either pipeline. Both open their own captures, so the streams
  # stay independent; exceptions propagate unchanged from either.
  shuttle_by_rally = {}
  positions_by_rally = {}
  tracks_shuttle = shuttle_tracker is not None and shuttle_tracker.available
  with ThreadPoolExecutor(max_workers=2) as pool:
    pose_future = pool.submit(
        pose_analyzer.analyze,
        video_path,
        segments=rallies,
        annotate=annotate,
        player_bbox=player_bbox,
        player_appearance=player_appearance,
        player_proportions=player_proportions,
        player_embedding=player_embedding,
    )
    shuttle_future = (
        pool.submit(shuttle_tracker.track, video_path, segments=rallies)
        if tracks_shuttle
        else None
    )
    result = pose_future.result()
    shuttle_result = shuttle_future.result() if shuttle_future else None
  if result is None:
    return None
  pose_telemetry, annotated_video_path = result

  if tracks_shuttle:
    for range_report in (shuttle_result or {}).get("ranges", []):
      rally_id = range_report.get("rally_id")
      if rally_id is not None:
        shuttle_by_rally[rally_id] = compact_summary(range_report)
        # Filter shuttle positions to only include frames where the chosen
        # player was tracked. The pose telemetry's segment frame_data
        # contains only frames where the chosen player was visible.
        all_shuttle_frames = range_report.get("frames", [])
        positions_by_rally[rally_id] = all_shuttle_frames

  match_rally_reports = []
  all_elbow_angles = []
  # Keep measurements grouped by rally so the coach can compare early and late play.
  for rally, segment in zip(rallies, pose_telemetry["segments"]):
    avg_rally_elbow = segment["avg_elbow_angle"]
    if avg_rally_elbow > 0:
      all_elbow_angles.append(avg_rally_elbow)

    report = {
        "rally_id": rally["rally_id"],
        "set_id": rally.get("set_id"),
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
      # Filter shuttle positions to only include frames where the chosen
      # player was tracked (non-playing frames are excluded).
      tracked_frame_indices = {fd["frame_idx"] for fd in segment.get("frame_data", [])}
      rally_positions = [fp for fp in rally_positions if fp.get("frame_idx") in tracked_frame_indices]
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
          "total_sets_detected": len(sets),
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
  if player_bbox is not None:
    # Same honest coverage summary as practice mode, over the rally frames.
    tracked = sum(r["frames_analyzed"] for r in match_rally_reports)
    rally_frames = sum(
        r["end_frame"] - r["start_frame"] + 1 for r in match_rally_reports
    )
    match_telemetry["player_tracking"] = {
        "frames_tracked": tracked,
        "frames_seen": rally_frames,
        "coverage_ratio": (
            round(tracked / rally_frames, 3) if rally_frames else 0.0
        ),
    }
    set_identity = (
        pose_telemetry.get("player_tracking", {}).get("set_identity")
    )
    if set_identity:
      # How the chosen player was identified at each set's start, so a
      # same-kit position guess after a side switch is never silent.
      match_telemetry["player_tracking"]["set_identity"] = set_identity
  if shuttle_summary is not None:
    match_telemetry["shuttle_summary"] = shuttle_summary

  return match_telemetry, annotated_video_path, rallies
