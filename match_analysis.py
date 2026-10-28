"""Find match rallies and combine pose and shuttle data into match reports."""

import cv2
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from statistics import mean

import numpy as np

from biomechanics import calculate_angle, calculate_torsion
from court_homography import CourtHomography, build_homography_for_video, project_ankles_to_court
from court_tracker import CourtSpaceTracker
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
  set. Rallies are annotated in place and the sets are returned as a list of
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


def _concatenate_annotated_rallies(annotated_segments, video_width, video_height, fps):
  """Concatenate per-rally annotated videos into a single output."""
  if not annotated_segments:
    return None

  scale = min(1.0, 640 / max(video_width, video_height))
  output_size = (int(video_width * scale), int(video_height * scale))
  output_fps = max(1, round(fps / 5))

  output_file = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
  output_path = output_file.name
  output_file.close()

  writer = cv2.VideoWriter(
      output_path,
      cv2.VideoWriter_fourcc(*"avc1"),
      output_fps,
      output_size,
  )
  if not writer.isOpened():
    os.unlink(output_path)
    raise RuntimeError("Could not create concatenated annotated video.")

  try:
    for seg_path, segment in annotated_segments:
      cap = cv2.VideoCapture(seg_path)
      if not cap.isOpened():
        continue
      while True:
        read_ok, frame = cap.read()
        if not read_ok:
          break
        if scale < 1.0:
          frame = cv2.resize(frame, output_size, interpolation=cv2.INTER_AREA)
        writer.write(frame)
      cap.release()
      try:
        os.unlink(seg_path)
      except Exception:
        pass
  finally:
    writer.release()

  return output_path


def _process_set(
    video_path,
    set_rallies,
    fps,
    video_width,
    video_height,
    homography,
    annotate=False,
    yolo_model_path="yolov8n-pose.pt",
    frame_stride=1,
    player_bbox=None,
    player_appearance=None,
    player_proportions=None,
    player_embedding=None,
):
  """Process all rallies in one set sequentially with CourtSpaceTracker.

  Returns (segments, all_frame_data, annotated_segments) where:
  - segments: list of per-rally report dicts
  - all_frame_data: list of per-rally frame_data lists (parallel to segments)
  - annotated_segments: list of (annotated_path, segment_report) for concat

  ``frame_stride`` skips pose detection on intervening frames (default **1**).
  Stride > 1 speeds up extraction but reduces temporal resolution — impact
  timing and angle estimates can shift. Use only when speed matters more than
  per-frame precision.
  """
  tracker = CourtSpaceTracker(
      yolo_model_path=yolo_model_path,
      seed_bbox_norm=player_bbox,
      seed_appearance=player_appearance,
      seed_proportions=player_proportions,
      seed_embedding=player_embedding,
  )

  segments = []
  all_frame_data = []
  annotated_segments = []

  # Open one capture for this set; seek to each rally's start frame.
  cap = cv2.VideoCapture(video_path)
  if not cap.isOpened():
    cap.release()
    return segments, all_frame_data, annotated_segments

  try:
    for rally in set_rallies:
      start_frame = max(0, int(rally["start_frame"]))
      end_frame = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - 1, int(rally["end_frame"]))
      if start_frame > end_frame:
        continue

      cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
      segment_frame_data = []
      tracked_frames = 0
      seen_frames = 0
      annotated_path = None
      annotated_writer = None

      if annotate:
        scale = min(1.0, 640 / max(video_width, video_height))
        output_size = (int(video_width * scale), int(video_height * scale))
        output_frame_step = max(1, round(fps / 5))
        output_file = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
        annotated_path = output_file.name
        output_file.close()
        annotated_writer = cv2.VideoWriter(
            annotated_path,
            cv2.VideoWriter_fourcc(*"avc1"),
            fps / output_frame_step,
            output_size,
        )

      for frame_index in range(start_frame, end_frame + 1):
        if (frame_index - start_frame) % frame_stride != 0:
          # Cheap advance: skip decode for non-stride frames.
          if not cap.grab():
            break
          continue
        read_ok, frame = cap.read()
        if not read_ok:
          break
        seen_frames += 1

        tracks = tracker.update(frame, homography)

        if not tracks:
          if annotate and annotated_writer and frame_index % max(1, round(fps / 5)) == 0:
            if scale < 1.0:
              frame = cv2.resize(frame, output_size, interpolation=cv2.INTER_AREA)
            annotated_writer.write(frame)
          continue

        # Use the first (primary) tracked player
        player = tracks[0]
        court_pos = player["court_pos"]
        keypoints_px = player["keypoints_px"]
        kpt_confs = player["keypoint_conf"]

        # Compute pose metrics from keypoints (same as PoseAnalyzer)
        if keypoints_px and len(keypoints_px) >= 17:
          # Map YOLOv8-Pose keypoints to metric calculation
          nose = keypoints_px[0]
          right_shoulder = keypoints_px[6]
          right_elbow = keypoints_px[8]
          right_wrist = keypoints_px[10]
          left_shoulder = keypoints_px[5]
          left_hip = keypoints_px[11]
          right_hip = keypoints_px[12]
          right_knee = keypoints_px[14]
          right_ankle = keypoints_px[16]

          try:
            wrist_y = right_wrist[1]
            elbow_angle = calculate_angle(right_shoulder, right_elbow, right_wrist)
            torsion_angle = calculate_torsion(left_hip, right_hip, left_shoulder, right_shoulder)
            lunge_knee_angle = calculate_angle(right_hip, right_knee, right_ankle)
            contact_height_diff = nose[1] - right_wrist[1]

            tracked_frames += 1
            segment_frame_data.append({
                "frame_idx": frame_index,
                "wrist_y": wrist_y,
                "elbow_angle": elbow_angle,
                "torsion_angle": torsion_angle,
                "lunge_knee_angle": lunge_knee_angle,
                "contact_height_diff": contact_height_diff,
                "court_x": court_pos[0] if court_pos else None,
                "court_y": court_pos[1] if court_pos else None,
            })
          except (IndexError, TypeError):
            pass

        if annotate and annotated_writer and frame_index % max(1, round(fps / 5)) == 0:
          if scale < 1.0:
            frame = cv2.resize(frame, output_size, interpolation=cv2.INTER_AREA)
          annotated_writer.write(frame)

      # Build segment report
      if segment_frame_data:
        impact_data = min(segment_frame_data, key=lambda m: m["wrist_y"])
        segment_report = {
            "segment_id": rally.get("rally_id", rally.get("segment_id", len(segments) + 1)),
            "start_frame": start_frame,
            "end_frame": end_frame,
            "duration_sec": round((end_frame - start_frame + 1) / fps, 2),
            "frames_analyzed": len(segment_frame_data),
            "frames_tracked": tracked_frames,
            "frames_seen": seen_frames,
            "coverage_ratio": round(tracked_frames / seen_frames, 3) if seen_frames else 0.0,
            "avg_elbow_angle": round(float(np.mean([d["elbow_angle"] for d in segment_frame_data])), 1) if segment_frame_data else 0.0,
            "avg_torsion_angle": round(float(np.mean([d["torsion_angle"] for d in segment_frame_data])), 1) if segment_frame_data else 0.0,
            "avg_lunge_knee_angle": round(float(np.mean([d["lunge_knee_angle"] for d in segment_frame_data])), 1) if segment_frame_data else 0.0,
            "impact_frame": impact_data["frame_idx"],
            "impact_elbow_angle": round(impact_data["elbow_angle"], 1),
            "impact_wrist_y_normalized": round(impact_data["wrist_y"], 3),
            "impact_nose_y_normalized": round(impact_data["wrist_y"] + impact_data["contact_height_diff"], 3),
            "rally_id": rally.get("rally_id"),
            "set_id": rally.get("set_id"),
        }
        segments.append(segment_report)
        all_frame_data.append(segment_frame_data)
        if annotated_path:
          annotated_segments.append((annotated_path, segment_report))

      if annotated_writer:
        annotated_writer.release()
  finally:
    cap.release()
    tracker.reset()

  return segments, all_frame_data, annotated_segments


def process_full_match(
    video_path,
    detected_rallies=None,
    shuttle_tracker=None,
    annotate=False,
    player_bbox=None,
    player_appearance=None,
    player_proportions=None,
    player_embedding=None,
    yolo_model_path="yolov8n-pose.pt",
    max_set_workers=3,
    frame_stride=1,
):
  """Analyze each rally and return summary data, optional video, and ranges.

  Rallies are grouped into sets and processed in parallel across sets
  (each set gets its own CourtSpaceTracker with YOLOv8-Pose + ByteTrack).
  Tracking happens in court space via CourtHomography, so court-end swaps
  between sets require no re-identification or mirroring logic.

  ``frame_stride`` skips pose detection on intervening frames (default **1**).
  Stride > 1 speeds up extraction but reduces temporal resolution — impact
  timing and angle estimates can shift.
  """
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

  # Sets are detected from rally gaps; court-space tracking is invariant to
  # side swaps so no mirroring or re-identification is needed at boundaries.
  sets = group_rallies_into_sets(rallies, fps)

  # Build court homography once per video.
  homography = build_homography_for_video(video_path)

  # Process sets in parallel; each set runs sequentially with its own tracker.
  all_segments = []
  all_frame_data_map = {}  # rally_id -> frame_data
  all_annotated_segments = []

  def _process_set_wrapper(set_data):
    set_idx, set_info = set_data
    return _process_set(
        video_path,
        set_info["rallies"],
        fps,
        video_width,
        video_height,
        homography,
        annotate=annotate,
        yolo_model_path=yolo_model_path,
        frame_stride=frame_stride,
        player_bbox=player_bbox,
        player_appearance=player_appearance,
        player_proportions=player_proportions,
        player_embedding=player_embedding,
    )

  with ThreadPoolExecutor(max_workers=max_set_workers) as pool:
    # Submit set processing tasks
    set_futures = {pool.submit(_process_set_wrapper, (i, s)): i
                   for i, s in enumerate(sets)}
    # Also submit shuttle tracking concurrently (runs on GPU/MPS)
    shuttle_future = (
        pool.submit(shuttle_tracker.track, video_path, segments=rallies)
        if shuttle_tracker is not None and shuttle_tracker.available
        else None
    )
    set_results = [None] * len(sets)
    for future in as_completed(set_futures):
      i = set_futures[future]
      try:
        set_results[i] = future.result()
      except Exception as e:
        print(f"Set {i} processing failed: {e}")
        set_results[i] = ([], [], [])

    # Get shuttle result
    shuttle_result = shuttle_future.result() if shuttle_future else None
  rally_segment_map = {}
  for seg_list, frame_data_list, annot_list in set_results:
    for segment_report, frame_data in zip(seg_list, frame_data_list):
      rally_id = segment_report.get("rally_id")
      rally_segment_map[rally_id] = {
          "segment": segment_report,
          "frame_data": frame_data,
      }
      if annot_list:
        for annot_path, annot_seg in annot_list:
          if annot_seg.get("rally_id") == rally_id:
            all_annotated_segments.append((annot_path, annot_seg))

  # Order segments by rally_id (which follows original rally order)
  ordered_rally_ids = [r["rally_id"] for r in rallies]
  segments = []
  all_frame_data = []
  for rally_id in ordered_rally_ids:
    if rally_id in rally_segment_map:
      segments.append(rally_segment_map[rally_id]["segment"])
      all_frame_data.append(rally_segment_map[rally_id]["frame_data"])

  # Build pose_telemetry
  pose_telemetry = {
      "clip_metadata": {
          "fps": fps,
          "total_frames": total_frames,
          "duration_sec": round(total_frames / fps, 2),
      },
      "segments": segments,
  }
  tracked = sum(s.get("frames_tracked", 0) for s in segments)
  seen = sum(s.get("frames_seen", 0) for s in segments)
  pose_telemetry["player_tracking"] = {
      "frames_tracked": tracked,
      "frames_seen": seen,
      "coverage_ratio": round(tracked / seen, 3) if seen else 0.0,
  }

  # Concatenate annotated rally videos if requested
  annotated_video_path = None
  if annotate and all_annotated_segments:
    annotated_video_path = _concatenate_annotated_rallies(
        all_annotated_segments, video_width, video_height, fps
    )

  # Shuttle tracking (runs on GPU/MPS, concurrent with pose)
  shuttle_by_rally = {}
  positions_by_rally = {}
  if shuttle_tracker is not None and shuttle_tracker.available:
    shuttle_result = shuttle_tracker.track(video_path, segments=rallies)
    if shuttle_result:
      for range_report in shuttle_result.get("ranges", []):
        rally_id = range_report.get("rally_id")
        if rally_id is not None:
          shuttle_by_rally[rally_id] = compact_summary(range_report)
          all_shuttle_frames = range_report.get("frames", [])
          positions_by_rally[rally_id] = all_shuttle_frames

  # Build rally reports
  match_rally_reports = []
  all_elbow_angles = []
  for rally_idx, (rally, segment) in enumerate(zip(rallies, segments)):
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
    # Join shuttle positions with pose-estimated impact.
    rally_positions = positions_by_rally.get(rally["rally_id"])
    if rally_positions and segment["impact_frame"] is not None:
      frame_data = all_frame_data[rally_idx] if rally_idx < len(all_frame_data) else []
      tracked_frame_indices = {fd["frame_idx"] for fd in frame_data}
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
        summary.get("visibility_ratio", 0.0) for summary in shuttle_summaries
    ]
    mean_speeds = [
        summary.get("mean_speed_frame_widths_per_sec", 0.0) for summary in shuttle_summaries
    ]
    shuttle_summary = {
        "rallies_with_shuttle_tracking": len(shuttle_summaries),
        "total_estimated_shots": int(sum(shot_counts)),
        "mean_visibility_ratio": round(mean(visibility_ratios), 3),
        "overall_mean_shuttle_speed_frame_widths_per_sec": (
            round(mean(mean_speeds), 3) if mean_speeds else 0.0
        ),
    }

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
  if shuttle_summary is not None:
    match_telemetry["shuttle_summary"] = shuttle_summary

  return match_telemetry, annotated_video_path, rallies
