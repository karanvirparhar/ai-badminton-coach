"""Court-space player tracker with identity safety.

Tracks the chosen player using YOLOv8-Pose + ByteTrack. Identity is protected
throughout: at bootstrap, OSNet re-identification + shirt-color appearance
decide which detection is the chosen player; on every subsequent frame,
appearance verification prevents adopting the opponent when players cross
paths or occlude each other. Frames where identity is unclear are skipped
honestly — never analyzed as someone else.

Both players are labelled by the separate `DualIdentityLabeler`
(player_tracking) when one is supplied to `update()` — the same
detections flow to it, so no extra YOLO pass is paid and the annotated
video can draw identity-verified Player A / Player B boxes that survive
court-end swaps.
"""

from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from court_homography import CourtHomography, project_ankles_to_court
from player_tracking import (
    DualIdentityLabeler,
    _appearance_descriptor,
    _appearance_similarity,
    _proportion_descriptor,
    _proportion_similarity,
    get_reidentifier,
)
from yolo_tracker import YOLOPoseTracker

# Track buffer: frames to keep a track alive after last detection.
TRACK_BUFFER_FRAMES = 30

# Maximum distance between consecutive detections for the same track.
# In court space: metres. In pixel space: pixels (fallback when no homography).
# 1080p frame: a fast-moving player can cross 300+ pixels per frame.
MAX_TRACK_JUMP_M = 2.0
MAX_TRACK_JUMP_PX = 400.0

# Minimum appearance similarity to adopt a detection as the chosen player.
# Cross-player shirt similarity measured ≤0.25, same-player ≥0.6.
MIN_REACQUIRE_SIMILARITY = 0.35


@dataclass
class CourtTrack:
  """A single player's track."""
  track_id: int
  positions: deque = field(default_factory=lambda: deque(maxlen=TRACK_BUFFER_FRAMES))
  frames_seen: int = 0
  frames_lost: int = 0
  active: bool = True
  last_pos: Optional[tuple] = None

  def update(self, pos: tuple):
    """Add a new position to the track."""
    self.positions.append(pos)
    self.last_pos = pos
    self.frames_seen += 1
    self.frames_lost = 0
    self.active = True

  def mark_lost(self):
    """Mark this frame as lost for the track."""
    self.frames_lost += 1
    if self.frames_lost > TRACK_BUFFER_FRAMES:
      self.active = False

  def get_smoothed_position(self) -> Optional[tuple]:
    """Return the smoothed (averaged) position over recent frames."""
    if not self.positions:
      return None
    xs = [p[0] for p in self.positions]
    ys = [p[1] for p in self.positions]
    return (sum(xs) / len(xs), sum(ys) / len(ys))


class CourtSpaceTracker:
  """Tracks the chosen player using YOLOv8-Pose + ByteTrack with identity safety.

  When homography is available, positions are in court space (metres).
  When homography is not available, positions fall back to pixel space
  (bbox centre).

  Identity safety:
  - Bootstrap: OSNet re-ID → shirt color → body proportions → positional prior.
    Decides which YOLO detection is the chosen player at the start.
  - Per-frame: appearance verification (shirt color + proportions) gates
    every adoption. Detections that don't match the chosen player are
    skipped, never analyzed.
  - If the tracker loses the player for too many frames, it re-bootstraps
    on the next frame where the chosen player reappears.
  """

  def __init__(
      self,
      yolo_model_path: str = "yolov8n-pose.pt",
      max_players: int = 2,
      track_buffer_frames: int = TRACK_BUFFER_FRAMES,
      seed_bbox_norm: Optional[tuple] = None,
      seed_appearance: Optional[list] = None,
      seed_proportions: Optional[list] = None,
      seed_embedding: Optional[np.ndarray] = None,
  ):
    self.yolo_tracker = YOLOPoseTracker(model_path=yolo_model_path)
    self.max_players = max_players
    self.track_buffer_frames = track_buffer_frames

    # Identity seed from the picker snapshot.
    self.seed_bbox_norm = seed_bbox_norm
    self.seed_appearance = seed_appearance
    self.seed_proportions = seed_proportions
    self.seed_embedding = seed_embedding

    self.tracks: dict[int, CourtTrack] = {}
    self._next_track_id = 0
    # Which track ID corresponds to the chosen player (set at bootstrap).
    self.chosen_track_id: Optional[int] = None
    # Whether the tracker has been bootstrapped (chosen player identified).
    self.bootstrapped: bool = False

  def update(
      self,
      frame: np.ndarray,
      homography: CourtHomography,
      labeler: Optional["DualIdentityLabeler"] = None,
  ) -> dict:
    """Process one frame; return the chosen player's track plus labels.

    Returns ``{"chosen": [...], "labels": ...}``:
    ``chosen`` is the list [chosen-player dict] or [] when the chosen
    player could not be confirmed this frame:
      {
        "track_id": int,
        "court_pos": (x_m, y_m) | None,
        "raw_pos": (x, y),
        "bbox_px": [x, y, w, h],
        "conf": float,
        "keypoints_px": [...],
        "keypoint_conf": [...],
        "active": bool,
      }
    ``labels`` is None without a labeler, else the DualIdentityLabeler's
    per-label map for BOTH detected players this frame ({} when nobody
    was detected):
      {"A": {"bbox_px": [...], "keypoints_px": [...], "conf": 0.9,
             "verified": True}, "B": {...}}
    """
    # Run YOLOv8-Pose + ByteTrack
    players = self.yolo_tracker.track(frame)

    labelled = None
    if labeler is not None and labeler.functional:
      # Identity labels for BOTH players, from the picker's two snapshots.
      # Called even when ByteTrack returned nothing: the labeler's
      # continuity clock must age through detection gaps.
      labelled = labeler.observe(players, frame)

    if not players:
      # No detections at all — mark the chosen player's track lost.
      if self.chosen_track_id is not None and self.chosen_track_id in self.tracks:
        self.tracks[self.chosen_track_id].mark_lost()
        if not self.tracks[self.chosen_track_id].active:
          del self.tracks[self.chosen_track_id]
          self.chosen_track_id = None
          self.bootstrapped = False  # Allow re-bootstrap next frame
      return {"chosen": [], "labels": labelled}

    # Build detections: project to court space if homography available,
    # otherwise use bbox centre in pixel space.
    detections = []
    for player in players:
      court_pos = project_ankles_to_court(
          homography,
          player.get("left_ankle_px"),
          player.get("right_ankle_px"),
      )
      if court_pos is not None:
        pos = court_pos
        pos_space = "court"
      else:
        x, y, w, h = player["bbox_px"]
        pos = (x + w / 2, y + h / 2)
        pos_space = "pixel"
      detections.append({
          **player,
          "pos": pos,
          "pos_space": pos_space,
      })

    # Bootstrap on first frame: identify which detection is the chosen player
    # using OSNet re-ID → shirt color → body proportions → positional prior.
    if not self.bootstrapped:
      self._bootstrap(detections, frame)
      if self.chosen_track_id is None:
        # Chosen player not found — skip honestly.
        return {"chosen": [], "labels": labelled}
      # Bootstrap succeeded; fall through to normal tracking below.

    # Match detections to the chosen player's track only.
    # We do NOT match other detections to other tracks — only the chosen
    # player matters. This prevents island-hopping when ByteTrack IDs swap
    # during player crossings.
    detection = self._find_matching_detection(detections, homography, frame)
    if detection is None:
      # No detection matches the chosen player — mark track lost.
      if self.chosen_track_id is not None and self.chosen_track_id in self.tracks:
        self.tracks[self.chosen_track_id].mark_lost()
        if not self.tracks[self.chosen_track_id].active:
          del self.tracks[self.chosen_track_id]
          self.chosen_track_id = None
          self.bootstrapped = False  # Allow re-bootstrap next frame
      return {"chosen": [], "labels": labelled}

    # Update the chosen player's track.
    track = self.tracks[self.chosen_track_id]
    track.update(detection["pos"])
    detection["track_id"] = self.chosen_track_id

    # Clean up any stray tracks (shouldn't happen normally).
    self.tracks = {tid: t for tid, t in self.tracks.items() if t.active}

    return {
        "chosen": [{
            "track_id": self.chosen_track_id,
            "court_pos": track.get_smoothed_position() if homography.available else None,
            "raw_pos": track.last_pos,
            "bbox_px": detection["bbox_px"],
            "conf": detection["conf"],
            "keypoints_px": detection["keypoints_px"],
            "keypoint_conf": detection["keypoint_conf"],
            "active": track.active,
        }],
        "labels": labelled,
    }

  def _appearance_matches(self, detection: dict, frame: np.ndarray) -> bool:
    """Check whether a detection matches the chosen player's appearance.

    Uses shirt-color histogram similarity and body proportion similarity.
    Returns True if the detection is likely the chosen player, False if it's
    likely the opponent (or appearance is too ambiguous to tell).
    """
    if self.seed_appearance is None and self.seed_proportions is None:
      # No seed appearance — accept any detection (fallback mode).
      return True

    # Extract shirt-color patch from the detection bbox.
    x, y, w, h = detection["bbox_px"]
    frame_h, frame_w = frame.shape[:2]
    x0, y0 = max(0, int(x)), max(0, int(y))
    x1, y1 = min(frame_w, int(x + w)), min(frame_h, int(y + h))
    if x1 - x0 < 4 or y1 - y0 < 8:
      return False

    patch = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
    descriptor = _appearance_descriptor(patch)
    if descriptor is None:
      return False

    # Shirt-color similarity check.
    if self.seed_appearance is not None:
      app_sim = _appearance_similarity(descriptor, self.seed_appearance)
      if app_sim < MIN_REACQUIRE_SIMILARITY:
        return False  # Clearly not the chosen player.

    # Body proportion check (depth-invariant).
    if self.seed_proportions is not None and detection.get("keypoints_px"):
      from types import SimpleNamespace
      landmark_list = []
      confs = detection.get("keypoint_conf", [1.0] * 17)
      for i, (px, py) in enumerate(detection["keypoints_px"]):
        landmark_list.append(
            SimpleNamespace(
                x=px / frame_w,
                y=py / frame_h,
                visibility=confs[i] if i < len(confs) else 1.0,
            )
        )
      landmarks = SimpleNamespace(landmark=landmark_list)
      prop_descriptor = _proportion_descriptor(landmarks)
      if prop_descriptor is not None:
        prop_sim = _proportion_similarity(prop_descriptor, self.seed_proportions)
        if prop_sim < MIN_REACQUIRE_SIMILARITY:
          return False  # Clearly not the chosen player.

    return True

  def _bootstrap(self, detections: list, frame: np.ndarray):
    """Identify which YOLO detection is the chosen player at tracker startup.

    Uses OSNet re-identification (embedding similarity to the picked
    snapshot) as the primary identity signal, with shirt-color and body
    proportions as fallbacks. If no appearance seed is available at all,
    falls back to the positional prior (picked bbox center) — the chosen
    player should be near the picked position at the start of a set.

    Sets ``self.chosen_track_id`` to the matching track ID, or leaves it
    None if identity cannot be confirmed.
    """
    reidentifier = get_reidentifier()
    frame_h, frame_w = frame.shape[:2]

    # Create tracks for all detections first.
    for detection in detections:
      new_track = CourtTrack(track_id=self._next_track_id)
      new_track.update(detection["pos"])
      self.tracks[self._next_track_id] = new_track
      detection["track_id"] = self._next_track_id
      self._next_track_id += 1

    if not self.tracks:
      self.chosen_track_id = None
      self.bootstrapped = True
      return

    # Try OSNet re-identification first (strongest signal).
    if reidentifier is not None and self.seed_embedding is not None:
      best_sim = -1.0
      best_track_id = None
      for detection in detections:
        x, y, w, h = detection["bbox_px"]
        x0, y0 = max(0, int(x)), max(0, int(y))
        x1, y1 = min(frame_w, int(x + w)), min(frame_h, int(y + h))
        if x1 - x0 < 4 or y1 - y0 < 8:
          continue
        patch = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
        embedding = reidentifier.embed_crop(patch)
        if embedding is None:
          continue
        sim = reidentifier.similarity(self.seed_embedding, embedding)
        if sim is not None and sim > best_sim:
          best_sim = sim
          best_track_id = detection["track_id"]

      if best_track_id is not None and best_sim >= 0.55:
        self.chosen_track_id = best_track_id
        self.bootstrapped = True
        return

    # Fallback: shirt-color similarity.
    if self.seed_appearance is not None:
      best_sim = -1.0
      best_track_id = None
      for detection in detections:
        x, y, w, h = detection["bbox_px"]
        x0, y0 = max(0, int(x)), max(0, int(y))
        x1, y1 = min(frame_w, int(x + w)), min(frame_h, int(y + h))
        if x1 - x0 < 4 or y1 - y0 < 8:
          continue
        patch = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
        descriptor = _appearance_descriptor(patch)
        if descriptor is None:
          continue
        sim = _appearance_similarity(descriptor, self.seed_appearance)
        if sim > best_sim:
          best_sim = sim
          best_track_id = detection["track_id"]

      if best_track_id is not None and best_sim >= MIN_REACQUIRE_SIMILARITY:
        self.chosen_track_id = best_track_id
        self.bootstrapped = True
        return

    # Last resort: positional prior — the chosen player should be near
    # the picked bbox position at the start of a set. Compare in pixel
    # space using the detection's bbox center.
    if self.seed_bbox_norm is not None:
      bx, by, bw, bh = self.seed_bbox_norm
      seed_cx = (bx + bw / 2) * frame_w
      seed_cy = (by + bh / 2) * frame_h
      best_dist = float("inf")
      best_track_id = None
      for detection in detections:
        x, y, w, h = detection["bbox_px"]
        det_cx = x + w / 2
        det_cy = y + h / 2
        dist = np.hypot(det_cx - seed_cx, det_cy - seed_cy)
        if dist < best_dist:
          best_dist = dist
          best_track_id = detection["track_id"]

      if best_track_id is not None and best_dist < frame_w * 0.4:
        self.chosen_track_id = best_track_id
        self.bootstrapped = True
        return

    # Bootstrap failed — chosen player not found in this frame.
    self.chosen_track_id = None
    self.bootstrapped = False  # Allow retry on next frame

  def _find_matching_detection(
      self, detections: list, homography: CourtHomography,
      frame: np.ndarray
  ) -> Optional[dict]:
    """Find the detection that matches the chosen player's track.

    Matches by position (proximity to last known position) AND appearance
    (shirt color + proportions must match the chosen player). Returns the
    matching detection, or None if none match.
    """
    if self.chosen_track_id is None or self.chosen_track_id not in self.tracks:
      return None

    track = self.tracks[self.chosen_track_id]
    last_pos = track.get_smoothed_position() or track.last_pos
    if last_pos is None:
      return None

    # Use appropriate jump threshold based on position space.
    max_jump = MAX_TRACK_JUMP_M if homography.available else MAX_TRACK_JUMP_PX
    best_detection = None
    best_dist = max_jump

    for detection in detections:
      dist = np.hypot(detection["pos"][0] - last_pos[0], detection["pos"][1] - last_pos[1])
      if dist < best_dist:
        # Also require appearance match — this is the identity gate.
        if self._appearance_matches(detection, frame):
          best_dist = dist
          best_detection = detection

    return best_detection

  def reset(self):
    """Reset all track state (call at video start or set boundary)."""
    self.tracks.clear()
    self._next_track_id = 0
    self.chosen_track_id = None
    self.bootstrapped = False
    self.yolo_tracker.reset()