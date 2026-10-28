"""Extract body poses and movement measurements from badminton videos.

PoseAnalyzer shares the same frame-processing and angle calculations between
practice clips and selected match rallies, with optional annotated video output.
When a player bbox is supplied (from the app's player picker), the analysis
follows that player with a moving crop window instead of whoever happens to be
most prominent in the frame.
"""

import os
import tempfile
from types import SimpleNamespace

import cv2
import mediapipe as mp
import numpy as np

from biomechanics import calculate_angle, calculate_torsion
from player_tracking import PlayerCropTracker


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
      player_bbox=None,
      player_appearance=None,
      player_proportions=None,
      frame_stride=None,
      player_embedding=None,
  ):
    """Analyze the whole clip or selected frame ranges with shared pose math.

    `player_bbox` is a normalized [x, y, w, h] box around the player to
    follow, as produced by `player_tracking.find_player_tracking_candidates`;
    `player_appearance`, `player_proportions`, and `player_embedding` are
    that player's shirt-color and body-shape descriptors and OSNet person
    embedding from the same snapshot. When a player is given, pose
    detection follows that player (by OSNet person re-identification at
    each set's start, falling back through shirt color, body
    proportions, and position when kits are identical, then a moving
    window) so the telemetry (and any annotated video) stays with them
    through the whole video, across court-end swaps between sets.

    `frame_stride` skips pose detection on intervening frames with cheap
    `grab()` calls (default **1** — see the note below). Analysis currently
    requires dense frames: the impact estimate is a wrist-height *minimum*
    over the trajectory, MediaPipe's landmark smoothing is a temporal
    filter keyed to uniform frame timing, and the player tracker's drift
    gates are per-frame tuned — measured on the sample clip, a stride of 2
    moved the estimated impact frame by 34 frames and the impact elbow by
    ~17° even with stride-scaled gates, so striding is not shipped. The
    parameter stays for future experimentation (e.g. smoothing disabled).
    Annotated output always uses stride 1 (it renders every frame).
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
    # Per-set tracker lifecycle: None until the first segment with a picked
    # player; recreated when the set changes.
    player_tracker = None
    tracked_set_id = None
    # Track which side the player is on (normalized center-x: 0=left, 1=right).
    # Players switch sides at each set boundary.
    player_side = None
    needs_relock = False
    segment_identity_note = None
    identity_notes = {}
    try:
      for segment_index, segment in enumerate(segment_specs):
        if segment_index:
          # Start fresh so pose smoothing from one rally cannot affect the next.
          pose.reset()
        start_frame = max(0, int(segment["start_frame"]))
        end_frame = min(total_frames - 1, int(segment["end_frame"]))
        if start_frame > end_frame:
          continue

        # Tracker lifecycle follows the SET structure: a fresh tracker is
        # created when the set changes (players switch court ends between
        # sets, so the chosen player is re-identified by appearance there),
        # and carried across the rallies inside a set, where `relock`
        # (continuity first, appearance as fallback) re-finds them at each
        # rally start. Practice analysis (whole clip) keeps honest absence:
        # a solo clip can genuinely feature the picked player off-frame.
        segment_set_id = segment.get("set_id")
        if player_bbox is not None and (
            player_tracker is None
            or segment_set_id != tracked_set_id
        ):
          # New set: player has switched sides. Mirror the bbox horizontally.
          if tracked_set_id is not None and player_side is not None:
            x, y, w, h = player_bbox
            # Mirror horizontally: new_x = 1 - x - w
            player_bbox = [1.0 - x - w, y, w, h]
            # Update player_side to the new side
            player_side = 1.0 - player_side
          elif player_side is None:
            # First set: determine initial side from bbox center
            x, y, w, h = player_bbox
            player_side = 0.0 if (x + w / 2) < 0.5 else 1.0
          
          player_tracker = PlayerCropTracker(
              pose,
              player_bbox,
              player_appearance,
              player_proportions,
              absent_ok=segments is None,
              frame_stride=frame_stride,
              seed_embedding=player_embedding,
          )
          tracked_set_id = segment_set_id
          needs_relock = False
          segment_identity_note = None
        elif player_tracker is not None and player_bbox is not None:
          needs_relock = True
          segment_identity_note = None
        capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        segment_frame_data = []
        for frame_index in range(start_frame, end_frame + 1):
          if frame_stride > 1 and (frame_index - start_frame) % frame_stride:
            # Cheap advance: skip the decode for non-analyzed frames.
            if not capture.grab():
              break
            continue
          read_ok, frame = capture.read()
          if not read_ok:
            break
          seen_frames += 1

          if player_tracker is not None:
            # Follow the chosen player: the detector sees their window, and
            # the returned landmarks already carry full-frame coordinates.
            # None means the chosen player could not be confirmed in this
            # frame; skip it rather than analyzing someone else.
            if needs_relock:
              frame_landmarks = player_tracker.relock(frame)
              needs_relock = False
            else:
              frame_landmarks = player_tracker.track(frame)
            results = SimpleNamespace(pose_landmarks=frame_landmarks)
          else:
            results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
          
          # If chosen player is not visible, skip this frame entirely
          if results.pose_landmarks is None:
            seen_frames += 1
            # Still write to annotated video if requested, showing "not visible"
            if annotate:
              cv2.putText(
                  frame,
                  "Selected player not visible",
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
            continue
          
          frame_metrics = self._extract_frame_metrics(results, pose_api)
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
              self._draw_metrics(frame, frame_metrics)
            segment_frame_data.append({
                "frame_idx": frame_index,
                **frame_metrics,
            })
          elif annotate:
            cv2.putText(
                frame,
                (
                    "Selected player not visible"
                    if player_tracker is not None
                    else "Pose not detected"
                ),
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
        if (
            player_bbox is not None
            and player_tracker is not None
            and player_tracker.identity_note
        ):
          # How identity was resolved for this set (shirt / proportions /
          # position guess / not found) — recorded per set, idempotent
          # within a set because the tracker is only bootstrapped there.
          identity_notes[segment_set_id if segment_set_id is not None else 1] = (
              player_tracker.identity_note
          )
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
    if player_bbox is not None:
      # Honest coverage: the share of analyzed frames where the chosen
      # player could actually be confirmed and followed.
      telemetry["player_tracking"] = {
          "frames_tracked": tracked_frames,
          "frames_seen": seen_frames,
          "coverage_ratio": (
              round(tracked_frames / seen_frames, 3) if seen_frames else 0.0
          ),
      }
      if identity_notes:
        # How the chosen player was identified at each set's start: shirt
        # color, body proportions, or a position guess (identical kits) —
        # surfaced so ambiguous identity is never silent.
        telemetry["player_tracking"]["set_identity"] = identity_notes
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
      # Highest wrist position is an impact estimate, not proof of shuttle contact.
      impact_data = min(frame_data, key=lambda metrics: metrics["wrist_y"])
      report["impact_frame"] = impact_data["frame_idx"]
      report["impact_elbow_angle"] = round(impact_data["elbow_angle"], 1)
      # Normalized landmark heights at impact, for the shuttle-contact join.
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
            # Normalized landmark heights at impact, so shuttle positions
            # (also normalizable by frame size) can be joined at contact.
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