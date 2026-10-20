import os
import tempfile

import cv2
import mediapipe as mp
import numpy as np


class PerceptionCore:
  def __init__(self, model_complexity=1, min_detection_confidence=0.5):
    self.model_complexity = model_complexity
    self.min_detection_confidence = min_detection_confidence

  @staticmethod
  def calculate_angle(point_a, point_b, point_c):
    point_a = np.array(point_a)
    point_b = np.array(point_b)
    point_c = np.array(point_c)
    radians = np.arctan2(
        point_c[1] - point_b[1], point_c[0] - point_b[0]
    ) - np.arctan2(
        point_a[1] - point_b[1], point_a[0] - point_b[0]
    )
    angle = abs(radians * 180.0 / np.pi)
    return 360 - angle if angle > 180 else angle

  @staticmethod
  def calculate_torsion(left_hip, right_hip, left_shoulder, right_shoulder):
    hip_angle = np.degrees(np.arctan2(
        right_hip[1] - left_hip[1], right_hip[0] - left_hip[0]
    ))
    shoulder_angle = np.degrees(np.arctan2(
        right_shoulder[1] - left_shoulder[1],
        right_shoulder[0] - left_shoulder[0],
    ))
    torsion = abs(shoulder_angle - hip_angle)
    return 360 - torsion if torsion > 180 else torsion

  def analyze(self, video_path, segments=None, annotate=False):
    """Analyze the whole clip or selected frame ranges with shared pose math."""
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
    try:
      for segment_index, segment in enumerate(segment_specs):
        if segment_index:
          pose.reset()
        start_frame = max(0, int(segment["start_frame"]))
        end_frame = min(total_frames - 1, int(segment["end_frame"]))
        if start_frame > end_frame:
          continue

        capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        segment_frame_data = []
        for frame_index in range(start_frame, end_frame + 1):
          read_ok, frame = capture.read()
          if not read_ok:
            break

          results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
          frame_metrics = self._extract_frame_metrics(results, pose_api)
          if results.pose_landmarks:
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
                self._draw_metrics(frame, frame_metrics)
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

          if writer is not None and frame_index % output_frame_step == 0:
            if scale < 1.0:
              frame = cv2.resize(
                  frame, output_size, interpolation=cv2.INTER_AREA
              )
            writer.write(frame)

        segment_reports.append(self._summarize_segment(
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
      telemetry.update(self._build_practice_telemetry(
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
    else:
      report["impact_frame"] = None
      report["impact_elbow_angle"] = 0.0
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

  def _extract_frame_metrics(self, results, pose_api):
    if not results.pose_landmarks:
      return None

    landmarks = results.pose_landmarks.landmark
    landmark = pose_api.PoseLandmark
    try:
      right_shoulder = self._point(landmarks, landmark.RIGHT_SHOULDER)
      right_elbow = self._point(landmarks, landmark.RIGHT_ELBOW)
      right_wrist = self._point(landmarks, landmark.RIGHT_WRIST)
      nose = self._point(landmarks, landmark.NOSE)
      left_shoulder = self._point(landmarks, landmark.LEFT_SHOULDER)
      left_hip = self._point(landmarks, landmark.LEFT_HIP)
      right_hip = self._point(landmarks, landmark.RIGHT_HIP)
      right_knee = self._point(landmarks, landmark.RIGHT_KNEE)
      right_ankle = self._point(landmarks, landmark.RIGHT_ANKLE)

      return {
          "wrist_y": right_wrist[1],
          "elbow_angle": self.calculate_angle(
              right_shoulder, right_elbow, right_wrist
          ),
          "torsion_angle": self.calculate_torsion(
              left_hip, right_hip, left_shoulder, right_shoulder
          ),
          "lunge_knee_angle": self.calculate_angle(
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