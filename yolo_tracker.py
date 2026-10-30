"""YOLOv8-Pose + ByteTrack player tracker for badminton match video.

Detects both players simultaneously and maintains stable IDs across frames
via ByteTrack (Kalman + ReID). Runs on GPU/MPS for high-FPS pose estimation.
Works in pixel space; court-homography projection happens upstream.

ByteTrack's internal ReID model handles identity across occlusions — no
separate embedding model needed. Court-space tracking is invariant to side
swaps, so no re-identification logic is required at set boundaries.
"""

import os
from typing import Optional

import cv2
import numpy as np
from ultralytics import YOLO

# COCO keypoint indices used by biomechanics calculations.
# YOLOv8-Pose uses COCO 17-keypoint layout:
#   0: nose, 1: left_eye, 2: right_eye, 3: left_ear, 4: right_ear,
#   5: left_shoulder, 6: right_shoulder, 7: left_elbow, 8: right_elbow,
#   9: left_wrist, 10: right_wrist, 11: left_hip, 12: right_hip,
#   13: left_knee, 14: right_knee, 15: left_ankle, 16: right_ankle
KEYPOINT_NOSE = 0
KEYPOINT_LEFT_SHOULDER = 5
KEYPOINT_RIGHT_SHOULDER = 6
KEYPOINT_LEFT_ELBOW = 7
KEYPOINT_RIGHT_ELBOW = 8
KEYPOINT_LEFT_WRIST = 9
KEYPOINT_RIGHT_WRIST = 10
KEYPOINT_LEFT_HIP = 11
KEYPOINT_RIGHT_HIP = 12
KEYPOINT_LEFT_KNEE = 13
KEYPOINT_RIGHT_KNEE = 14
KEYPOINT_LEFT_ANKLE = 15
KEYPOINT_RIGHT_ANKLE = 16

# Keypoint index → name mapping.
KEYPOINT_NAMES = {
    KEYPOINT_NOSE: "nose",
    KEYPOINT_LEFT_SHOULDER: "left_shoulder",
    KEYPOINT_RIGHT_SHOULDER: "right_shoulder",
    KEYPOINT_LEFT_ELBOW: "left_elbow",
    KEYPOINT_RIGHT_ELBOW: "right_elbow",
    KEYPOINT_LEFT_WRIST: "left_wrist",
    KEYPOINT_RIGHT_WRIST: "right_wrist",
    KEYPOINT_LEFT_HIP: "left_hip",
    KEYPOINT_RIGHT_HIP: "right_hip",
    KEYPOINT_LEFT_KNEE: "left_knee",
    KEYPOINT_RIGHT_KNEE: "right_knee",
    KEYPOINT_LEFT_ANKLE: "left_ankle",
    KEYPOINT_RIGHT_ANKLE: "right_ankle",
}

# Default model: nano variant for speed. Auto-downloaded by ultralytics.
DEFAULT_POSE_MODEL = "yolov8n-pose.pt"

# A single badminton player is never wider than they are tall by a wide
# margin (the lunge-hit widest stance measured ~0.75 aspect across three
# rallies of real match footage). Crowd/bench/tarp clusters — several
# people grouped in the background — emit one horizontal blob: aspect
# varies but the observed junk always hangs off the frame's TOP edge
# (its box top sits at the literal image top while real bodies stand on
# the court's lower half). The gate rejects only that signature, so a
# wide running/falling player (rare, head well below the frame top)
# survives.
MAX_PERSON_ASPECT = 1.15  # widest plausible single-player box (w / h)
TOP_ATTACHMENT_FRACTION = 0.2  # box top must sit BELOW this line when wide


def plausible_person_box(bbox_px, frame_w, frame_h):
  """Whether a raw detection box could be ONE player on a court.

  Rejects the horizontal multi-person blob signature (aspect > 1.15 AND
  box top attached to the top ~20% line of the frame): real players
  crowd clusters junk identity labels and picker portraits alike, so
  this gate runs at every candidate birthplace (``track`` for the rally
  path, ``detect`` + the picker's YOLO/MediaPipe scans elsewhere).
  """
  x, y, w, h = bbox_px
  w, h, y = float(w), float(h), float(y)
  if h <= 0 or w <= 0:
    return False
  if w / h <= MAX_PERSON_ASPECT:
    return True
  return y >= TOP_ATTACHMENT_FRACTION * frame_h


def _default_pose_device() -> Optional[str]:
  """Fastest port-safe default for pose inference.

  Ultralytics' own auto resolution refuses Apple MPS (it lands on CPU even
  when MPS works — measured 26 ms CPU vs 16 ms MPS per tracked frame with
  identical detections), so pick MPS explicitly when torch reports it.
  Every other machine keeps ultralytics' auto behavior unchanged.
  """
  try:
    import torch
  except ImportError:
    return None
  if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
    return "mps"
  return None


class YOLOPoseTracker:
  """YOLOv8-Pose + ByteTrack multi-player tracker.

  Each call to ``track(frame)`` runs YOLOv8-Pose detection + ByteTrack
  association, returning a list of tracked players with stable IDs and
  their pose landmarks.

  Usage:
      tracker = YOLOPoseTracker(model_path="yolov8n-pose.pt")
      for frame in video_frames:
          players = tracker.track(frame)
          for player in players:
              court_pos = homography.pixel_to_court(
                  *player["ankles_mean_px"]
              )
  """

  def __init__(
      self,
      model_path: str = DEFAULT_POSE_MODEL,
      conf: float = 0.25,
      iou: float = 0.7,
      max_det: int = 10,
      classes: Optional[list] = None,
      device: Optional[str] = None,
      imgsz: int = 640,
  ):
    """Initialize the tracker.

    ``model_path`` can be a local file or a Ultralytics model name
    (auto-downloaded on first use). ``device`` defaults to the MPS-aware
    choice above (MPS on Apple machines, otherwise ultralytics auto); the
    previous hardcoded "mps" broke on CUDA/CPU-only machines, so a None
    here still means auto everywhere MPS is unavailable.
    ``imgsz`` controls input resolution (lower = faster but may miss
    distant players).
    """
    self.model_path = model_path
    self.conf = conf
    self.iou = iou
    self.max_det = max_det
    self.classes = classes or [0]
    self.device = device or _default_pose_device()
    self.imgsz = imgsz

    self.model = YOLO(model_path)
    self._persist = True

  def detect(self, frame: np.ndarray) -> list:
    """Run raw YOLOv8-Pose detection on one frame — no tracker, no IDs.

    ``track()`` drops EVERY detection on an isolated or seeked frame
    (ByteTrack cannot assign track IDs without temporal continuity, so
    ``track_ids is None`` skips the whole result) — useless for scanning
    sampled frames. This returns every person visible in the frame, which
    is what the picker needs: MediaPipe's Pose detector finds at most one
    person per run, so a picker built on it can miss the second player
    whenever the two never share a frame; one YOLOv8-Pose pass sees both.

    Returns a list of per-person dicts:
      {
        "bbox_px": [x, y, w, h],
        "conf": float,
        "keypoints_px": [(x, y), ...],   # COCO 17-keypoint layout
        "keypoint_conf": [...],
      }
    """
    results = self.model(
        frame,
        conf=self.conf,
        iou=self.iou,
        max_det=self.max_det,
        classes=self.classes,
        device=self.device,
        imgsz=self.imgsz,
        verbose=False,
    )
    detections = []
    for result in results:
      if result.boxes is None or result.keypoints is None:
        continue
      boxes = result.boxes.xyxy.cpu().numpy()
      confs = result.boxes.conf.cpu().numpy()
      kpts = result.keypoints.xy.cpu().numpy()
      kpt_confs = result.keypoints.conf
      kpt_confs = (
          kpt_confs.cpu().numpy()
          if kpt_confs is not None and len(kpts)
          else np.zeros((len(boxes), 17))
      )
      for i in range(len(boxes)):
        if i >= len(kpts):
          break
        x1, y1, x2, y2 = boxes[i]
        conf_row = (
            kpt_confs[i] if i < len(kpt_confs) else np.zeros(17)
        )
        detections.append({
            "bbox_px": [
                float(x1), float(y1),
                float(x2 - x1), float(y2 - y1),
            ],
            "conf": float(confs[i]),
            "keypoints_px": [(float(p[0]), float(p[1])) for p in kpts[i]],
            "keypoint_conf": [float(c) for c in conf_row],
        })

    frame_h, frame_w = frame.shape[:2]
    detections = [
        d for d in detections
        if plausible_person_box(d["bbox_px"], frame_w, frame_h)
    ]
    return detections

  def track(self, frame: np.ndarray) -> list:
    """Run detection + tracking on one frame.

    Returns a list of player dicts:
      {
        "track_id": int,
        "bbox_px": [x, y, w, h],
        "conf": float,
        "keypoints_px": [(x, y), ...],
        "ankles_mean_px": (x, y),
        "keypoint_conf": [...],
      }
    """
    results = self.model.track(
        frame,
        conf=self.conf,
        iou=self.iou,
        max_det=self.max_det,
        classes=self.classes,
        device=self.device,
        imgsz=self.imgsz,
        persist=self._persist,
        tracker="bytetrack.yaml",
        verbose=False,
    )

    players = []
    for result in results:
      if result.boxes is None or result.keypoints is None:
        continue

      boxes = result.boxes.xyxy.cpu().numpy()
      confs = result.boxes.conf.cpu().numpy()
      track_ids = result.boxes.id
      kpts = result.keypoints.xy.cpu().numpy()
      kpt_confs = result.keypoints.conf.cpu().numpy()

      if track_ids is None:
        continue
      track_ids = track_ids.cpu().numpy().astype(int)

      for i in range(len(boxes)):
        x1, y1, x2, y2 = boxes[i]
        track_id = int(track_ids[i])

        kpts_i = kpts[i]
        kpt_confs_i = kpt_confs[i]

        left_ankle = (float(kpts_i[15, 0]), float(kpts_i[15, 1]))
        right_ankle = (float(kpts_i[16, 0]), float(kpts_i[16, 1]))
        left_conf = float(kpt_confs_i[15])
        right_conf = float(kpt_confs_i[16])

        ankle_candidates = []
        if left_conf > 0.3:
          ankle_candidates.append(left_ankle)
        if right_conf > 0.3:
          ankle_candidates.append(right_ankle)
        if ankle_candidates:
          ankles_mean = (
              sum(a[0] for a in ankle_candidates) / len(ankle_candidates),
              sum(a[1] for a in ankle_candidates) / len(ankle_candidates),
          )
        else:
          ankles_mean = None

        players.append({
            "track_id": track_id,
            "bbox_px": [
                float(x1), float(y1),
                float(x2 - x1), float(y2 - y1),
            ],
            "conf": float(confs[i]),
            "keypoints_px": [(float(p[0]), float(p[1])) for p in kpts_i],
            "keypoint_conf": [float(c) for c in kpt_confs_i],
            "ankles_mean_px": ankles_mean,
            "left_ankle_px": left_ankle if left_conf > 0.3 else None,
            "right_ankle_px": right_ankle if right_conf > 0.3 else None,
        })

    # Crowd/bench blobs in the background would poison identity labels
    # and the chosen player's matching; keep single-player geometry only.
    frame_h, frame_w = frame.shape[:2]
    players = [
        p for p in players
        if plausible_person_box(p["bbox_px"], frame_w, frame_h)
    ]

    return players

  def reset(self):
    """Reset tracker state (call at video start or set boundary)."""
    self.model = YOLO(self.model_path)
