import os
import tempfile

import cv2
import mediapipe as mp
import numpy as np


class PerceptionPipeline:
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

  def analyze(self, video_path):
    """Return telemetry and an annotated MP4 path, or None if pose is absent."""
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
    output_file = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    annotated_video_path = output_file.name
    output_file.close()
    writer = cv2.VideoWriter(
        annotated_video_path,
        cv2.VideoWriter_fourcc(*"avc1"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
      capture.release()
      pose.close()
      os.unlink(annotated_video_path)
      raise RuntimeError("Could not create the pose-annotated output video.")

    frame_data = []
    drawing_utils = mp.solutions.drawing_utils
    frame_index = 0
    try:
      while capture.isOpened():
        read_ok, frame = capture.read()
        if not read_ok:
          break

        results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        frame_metrics = self._extract_frame_metrics(results, pose_api)
        if results.pose_landmarks:
          drawing_utils.draw_landmarks(
              frame,
              results.pose_landmarks,
              pose_api.POSE_CONNECTIONS,
              drawing_utils.DrawingSpec(color=(0, 255, 0), thickness=2),
              drawing_utils.DrawingSpec(color=(0, 0, 255), thickness=2),
          )
          if frame_metrics:
            self._draw_metrics(frame, frame_metrics)
            frame_data.append({"frame_idx": frame_index, **frame_metrics})
        else:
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

        writer.write(frame)
        frame_index += 1
    finally:
      capture.release()
      pose.close()
      writer.release()

    if not frame_data:
      os.unlink(annotated_video_path)
      return None

    impact_data = min(frame_data, key=lambda metrics: metrics["wrist_y"])
    impact_elbow = impact_data["elbow_angle"]
    telemetry = {
        "clip_metadata": {
            "fps": fps,
            "total_frames": total_frames,
            "duration_sec": round(total_frames / fps, 2),
        },
        "detected_event": "Overhead Stroke (Smash/Clear)",
        "impact_metrics": {
            "impact_frame": impact_data["frame_idx"],
            "timestamp_sec": round(impact_data["frame_idx"] / fps, 2),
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
    return telemetry, annotated_video_path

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