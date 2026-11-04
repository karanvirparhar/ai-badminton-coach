"""Extract body poses and movement measurements from badminton videos.

PoseAnalyzer shares the same frame-processing and angle calculations between
practice clips and match rallies. Pose estimation runs on every frame in each
segment; match-mode player tracking (following the chosen player through the
rallies) is the stage pipeline's job — ``pipeline.perform_match_analysis``
leading into ``player_tracking``.
"""

import os
import tempfile
from types import SimpleNamespace

import cv2
import mediapipe as mp
import numpy as np

from biomechanics import calculate_angle, calculate_torsion


class PoseAnalyzer:
  """Extract body landmarks and calculate movement metrics for video frames."""

  def __init__(self, model_complexity=1, min_detection_confidence=0.5):
    self.model_complexity = model_complexity
    self.min_detection_confidence = min_detection_confidence

  def analyze(
      self,
      video_path,
      segments=None,
      annotate=False,
      frame_stride=None,
  ):
    """Analyze the whole clip or selected frame ranges with shared pose math.

    `segments` is a list of {start_frame, end_frame} dicts. When None, the
    whole video is treated as one segment. Pose estimation runs on every
    frame in each segment; no player tracking is performed here — match-mode
    tracking of the chosen player through the rallies is the stage
    pipeline's job (``pipeline.perform_match_analysis``).

    `frame_stride` skips pose detection on intervening frames (default 1 —
    see the note below). Analysis requires dense frames: the impact estimate
    is a wrist-height minimum over the trajectory, MediaPipe's landmark
    smoothing is a temporal filter keyed to uniform frame timing, so striding
    is not shipped.
    """
    if frame_stride is None:
      frame_stride = 1
    frame_stride = max(1, int(frame_stride))
    pose_api = mp.solutions.pose
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
      capture.release()
      return None

    fps = capture.get(cv2.CAP_PROP_FPS)
    fps = fps if fps > 0 else 30
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
      capture.release()
      return None

    pose = pose_api.Pose(
        static_image_mode=False,
        model_complexity=self.model_complexity,
        smooth_landmarks=True,
        min_detection_confidence=self.min_detection_confidence,
    )
    annotated_video_path = None
    writer = None
    if annotate:
      output_file = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
      annotated_video_path = output_file.name
      output_file.close()
      scale = min(1.0, 640 / max(width, height))
      output_size = (int(width * scale), int(height * scale))
      output_frame_step = max(1, round(fps / 5))
      writer = cv2.VideoWriter(
          annotated_video_path,
          cv2.VideoWriter_fourcc(*"avc1"),
          fps / output_frame_step,
          output_size,
      )
      if not writer.isOpened():
        capture.release()
        pose.close()
        os.unlink(annotated_video_path)
        raise RuntimeError("Could not create the pose-annotated output video.")

    if segments is None:
      segment_specs = [{
          "segment_id": 1,
          "start_frame": 0,
          "end_frame": total_frames - 1,
      }]
    else:
      segment_specs = segments

    segment_reports = []
    practice_frame_data = []
    drawing_utils = mp.solutions.drawing_utils
    tracked_frames = 0
    seen_frames = 0
    try:
      for segment_index, segment in enumerate(segment_specs):
        if segment_index:
          # Start fresh so pose smoothing from one rally cannot affect the next.
          pose.reset()
        start_frame = max(0, int(segment["start_frame"]))
        end_frame = min(total_frames - 1, int(segment["end_frame"]))
        if start_frame > end_frame:
          continue

        capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        segment_frame_data = []
        for frame_index in range(start_frame, end_frame + 1):
          if frame_stride > 1 and (frame_index - start_frame) % frame_stride:
            if not capture.grab():
              break
            continue
          read_ok, frame = capture.read()
          if not read_ok:
            break
          seen_frames += 1

          results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

          # Skip frames where no pose is detected.
          if results.pose_landmarks is None:
            if annotate:
              cv2.putText(
                  frame,
                  "Pose not detected",
                  (20, 35),
                  cv2.FONT_HERSHEY_SIMPLEX,
                  0.8,
                  (0, 0, 255),
                  2,
                  cv2.LINE_AA,
              )
              if writer and frame_index % output_frame_step == 0:
                if scale < 1.0:
                  frame = cv2.resize(
                      frame, output_size, interpolation=cv2.INTER_AREA
                  )
                writer.write(frame)
            continue

          frame_metrics = PoseAnalyzer._extract_frame_metrics(results, pose_api)
          tracked_frames += 1
          if annotate:
            drawing_utils.draw_landmarks(
                frame,
                results.pose_landmarks,
                pose_api.POSE_CONNECTIONS,
                drawing_utils.DrawingSpec(color=(0, 255, 0), thickness=2),
                drawing_utils.DrawingSpec(color=(0, 0, 255), thickness=2),
            )
          if frame_metrics:
            if annotate:
              PoseAnalyzer._draw_metrics(frame, frame_metrics)
            segment_frame_data.append({
                "frame_idx": frame_index,
                **frame_metrics,
            })
          elif annotate:
            cv2.putText(
                frame,
                "Pose not detected",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

          if writer and frame_index % output_frame_step == 0:
            if scale < 1.0:
              frame = cv2.resize(
                  frame, output_size, interpolation=cv2.INTER_AREA
              )
            writer.write(frame)

        segment_reports.append(PoseAnalyzer._summarize_segment(
            segment,
            segment_index,
            start_frame,
            end_frame,
            fps,
            segment_frame_data,
        ))
        if segments is None:
          practice_frame_data = segment_frame_data
    finally:
      capture.release()
      pose.close()
      if writer is not None:
        writer.release()

    if not any(report["frames_analyzed"] for report in segment_reports):
      if annotated_video_path:
        os.unlink(annotated_video_path)
      return None

    telemetry = {
        "clip_metadata": {
            "fps": fps,
            "total_frames": total_frames,
            "duration_sec": round(total_frames / fps, 2),
        },
        "segments": segment_reports,
    }
    if segments is None:
      telemetry.update(PoseAnalyzer._build_practice_telemetry(
          practice_frame_data, telemetry["clip_metadata"]
      ))
    return telemetry, annotated_video_path

  @staticmethod
  def _summarize_segment(
      segment, segment_index, start_frame, end_frame, fps, frame_data
  ):
    report = {
        "segment_id": segment.get(
            "rally_id", segment.get("segment_id", segment_index + 1)
        ),
        "start_frame": start_frame,
        "end_frame": end_frame,
        "duration_sec": round((end_frame - start_frame + 1) / fps, 2),
        "frames_analyzed": len(frame_data),
    }
    for metric, output_key in (
        ("elbow_angle", "avg_elbow_angle"),
        ("torsion_angle", "avg_torsion_angle"),
        ("lunge_knee_angle", "avg_lunge_knee_angle"),
    ):
      values = [frame[metric] for frame in frame_data]
      report[output_key] = round(float(np.mean(values)), 1) if values else 0.0

    if frame_data:
      impact_data = min(frame_data, key=lambda metrics: metrics["wrist_y"])
      report["impact_frame"] = impact_data["frame_idx"]
      report["impact_elbow_angle"] = round(impact_data["elbow_angle"], 1)
      report["impact_wrist_y_normalized"] = round(
          impact_data["wrist_y"], 3
      )
      report["impact_nose_y_normalized"] = round(
          impact_data["wrist_y"] + impact_data["contact_height_diff"], 3
      )
    else:
      report["impact_frame"] = None
      report["impact_elbow_angle"] = 0.0
      report["impact_wrist_y_normalized"] = None
      report["impact_nose_y_normalized"] = None
    return report

  @staticmethod
  def _build_practice_telemetry(frame_data, clip_metadata):
    impact_data = min(frame_data, key=lambda metrics: metrics["wrist_y"])
    impact_elbow = impact_data["elbow_angle"]
    return {
        "detected_event": "Overhead Stroke (Smash/Clear)",
        "impact_metrics": {
            "impact_frame": impact_data["frame_idx"],
            "timestamp_sec": round(
                impact_data["frame_idx"] / clip_metadata["fps"], 2
            ),
            "elbow_angle_deg": round(impact_elbow, 1),
            "elbow_status": (
                "Optimal" if impact_elbow >= 155 else "Flaw: Bent arm at contact"
            ),
            "contact_height_relative_to_head": round(
                impact_data["contact_height_diff"], 3
            ),
            "wrist_y_normalized": round(impact_data["wrist_y"], 3),
            "nose_y_normalized": round(
                impact_data["wrist_y"] + impact_data["contact_height_diff"], 3
            ),
        },
        "power_metrics": {
            "shoulder_torsion_angle_deg": round(
                impact_data["torsion_angle"], 1
            )
        },
        "footwork_metrics": {
            "lunge_knee_angle_deg": round(
                impact_data["lunge_knee_angle"], 1
            )
        },
    }

  @staticmethod
  def _extract_frame_metrics(results, pose_api):
    if not results.pose_landmarks:
      return None

    landmarks = results.pose_landmarks.landmark
    landmark = pose_api.PoseLandmark
    try:
      right_shoulder = PoseAnalyzer._point(landmarks, landmark.RIGHT_SHOULDER)
      right_elbow = PoseAnalyzer._point(landmarks, landmark.RIGHT_ELBOW)
      right_wrist = PoseAnalyzer._point(landmarks, landmark.RIGHT_WRIST)
      nose = PoseAnalyzer._point(landmarks, landmark.NOSE)
      left_shoulder = PoseAnalyzer._point(landmarks, landmark.LEFT_SHOULDER)
      left_hip = PoseAnalyzer._point(landmarks, landmark.LEFT_HIP)
      right_hip = PoseAnalyzer._point(landmarks, landmark.RIGHT_HIP)
      right_knee = PoseAnalyzer._point(landmarks, landmark.RIGHT_KNEE)
      right_ankle = PoseAnalyzer._point(landmarks, landmark.RIGHT_ANKLE)

      return {
          "wrist_y": right_wrist[1],
          "elbow_angle": calculate_angle(
              right_shoulder, right_elbow, right_wrist
          ),
          "torsion_angle": calculate_torsion(
              left_hip, right_hip, left_shoulder, right_shoulder
          ),
          "lunge_knee_angle": calculate_angle(
              right_hip, right_knee, right_ankle
          ),
          "contact_height_diff": nose[1] - right_wrist[1],
      }
    except IndexError:
      return None

  @staticmethod
  def _point(landmarks, landmark):
    point = landmarks[landmark.value]
    return [point.x, point.y]

  @staticmethod
  def _draw_metrics(frame, metrics):
    panel = frame.copy()
    cv2.rectangle(panel, (12, 12), (390, 174), (20, 25, 30), -1)
    frame[:] = cv2.addWeighted(panel, 0.76, frame, 0.24, 0)
    lines = [
        f"Elbow angle: {metrics['elbow_angle']:.1f} deg",
        f"Trunk torsion: {metrics['torsion_angle']:.1f} deg",
        f"Lunge knee: {metrics['lunge_knee_angle']:.1f} deg",
        f"Wrist vs head: {metrics['contact_height_diff']:+.3f} normalized",
    ]
    for line_index, text in enumerate(lines):
      cv2.putText(
          frame,
          text,
          (26, 47 + line_index * 34),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.62,
          (255, 255, 255),
          2,
          cv2.LINE_AA,
      )
