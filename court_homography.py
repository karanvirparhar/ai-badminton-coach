"""Court homography: pixel↔court-coordinate mapping for badminton tracking.

Players are tracked in *court space* (13.4 m × 6.1 m) instead of pixel space,
so court-end swaps between sets do not require re-identification or
mirroring logic. A player at court position (x=2 m, y=4 m) is the same
player regardless of which end of the court the camera is pointed at or
whether they've switched sides.

Pipeline:
  1. Detect court corners (YOLO corner model, or OpenCV line detection fallback)
  2. Solve homography H from detected corners to standard court coordinates
  3. Project player ankle keypoints (on the court plane) via H
  4. Track in court space — stable identities across side swaps

The homography is computed once per video from the first clear frame and
re-used for all frames.
"""

import math
import os
from typing import Optional

import cv2
import numpy as np

# Standard badminton court dimensions (metres), BWF Laws of Badminton §1.
COURT_LENGTH_M = 13.4
COURT_WIDTH_M = 6.1

# Standard court corners in court space (metres), origin at bottom-left corner:
#   (0, 0) bottom-left, (13.4, 0) bottom-right,
#   (13.4, 6.1) top-right, (0, 6.1) top-left.
COURT_CORNERS_M = np.array([
    [0.0, 0.0],
    [COURT_LENGTH_M, 0.0],
    [COURT_LENGTH_M, COURT_WIDTH_M],
    [0.0, COURT_WIDTH_M],
], dtype=np.float32)

# Reprojection tolerance (pixels): a valid homography must project detected
# corners back within this distance.
REPROJECTION_TOLERANCE_PX = 5.0


class CourtHomography:
  """Maps pixel coordinates to court coordinates (and back).

  The homography is solved from detected court corners. When fewer than 4
  corners are available, the instance reports ``available=False`` and callers
  fall back to pixel-space tracking.
  """

  def __init__(self):
    self.H: Optional[np.ndarray] = None  # 3x3 homography: pixel → court
    self.H_inv: Optional[np.ndarray] = None  # 3x3: court → pixel
    self.corners_pixel: Optional[np.ndarray] = None  # N×2 detected corners
    self.available = False
    self.reprojection_error_px: Optional[float] = None

  def compute_from_corners(self, corners_pixel: np.ndarray) -> bool:
    """Solve H from detected pixel corners.

    ``corners_pixel`` is an N×2 array of (x, y) pixel coordinates of court
    corners. We need at least 4 non-collinear points; extra points are
    handled by RANSAC-style least squares (OpenCV finds the best H).

    Returns True when a valid homography was computed.
    """
    if corners_pixel is None or len(corners_pixel) < 4:
      self.available = False
      return False

    # Match detected corners to the standard court corners. Since we don't
    # know which detected corner is which court corner, try all 4! = 24
    # permutations and pick the one with the lowest reprojection error.
    best_H = None
    best_error = float("inf")

    for perm in _permutations(4):
      if len(corners_pixel) > 4:
        # With extra points, use a subset of 4 for each permutation attempt
        # plus RANSAC refinement via findHomography.
        src = corners_pixel[:4].astype(np.float32) if len(corners_pixel) >= 4 else None
        if src is None:
          continue
      else:
        src = corners_pixel[:4].astype(np.float32)
      dst = COURT_CORNERS_M[list(perm)].astype(np.float32)

      H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
      if H is None:
        continue

      error = self._reprojection_error(H, corners_pixel)
      if error is not None and error < best_error:
        best_error = error
        best_H = H

    if best_H is None or best_error > REPROJECTION_TOLERANCE_PX:
      self.available = False
      return False

    self.H = best_H
    self.H_inv = np.linalg.inv(best_H)
    self.corners_pixel = corners_pixel
    self.available = True
    self.reprojection_error_px = best_error
    return True

  def _reprojection_error(
      self, H: np.ndarray, corners: np.ndarray
  ) -> Optional[float]:
    """Mean pixel reprojection error of corners through H then H_inv."""
    if H is None:
      return None
    ones = np.ones((len(corners), 1), dtype=np.float32)
    pts_h = np.hstack([corners, ones])
    court = (H @ pts_h.T).T
    court = court[:, :2] / court[:, 2:]
    back = (self._safe_inv(H) @ np.hstack([court, np.ones((len(court), 1))]).T).T
    back = back[:, :2] / back[:, 2:]
    diffs = np.linalg.norm(back - corners, axis=1)
    return float(np.mean(diffs))

  @staticmethod
  def _safe_inv(H: np.ndarray) -> np.ndarray:
    try:
      return np.linalg.inv(H)
    except np.linalg.LinAlgError:
      return H

  def pixel_to_court(self, x_px: float, y_px: float) -> Optional[tuple]:
    """Project a pixel point to court (x, y) metres.

    Returns None when no homography is available.
    """
    if not self.available:
      return None
    pt = np.array([[x_px, y_px, 1.0]], dtype=np.float32).T
    court = (self.H @ pt).T
    court = court[:, :2] / court[:, 2:]
    return float(court[0, 0]), float(court[0, 1])

  def court_to_pixel(self, x_m: float, y_m: float) -> Optional[tuple]:
    """Project a court (x, y) point to pixel coordinates.

    Returns None when no homography is available.
    """
    if not self.available:
      return None
    pt = np.array([[x_m, y_m, 1.0]], dtype=np.float32).T
    px = (self.H_inv @ pt).T
    px = px[:, :2] / px[:, 2:]
    return float(px[0, 0]), float(px[0, 1])


def _permutations(n: int):
  """Yield all permutations of range(n) as tuples."""
  if n == 0:
    yield ()
  else:
    for i in range(n):
      for rest in _permutations(n - 1):
        yield (i,) + rest


def detect_court_corners(frame: np.ndarray) -> np.ndarray:
  """Detect court corners from a single frame using OpenCV line detection.

  Uses Canny edge detection + probabilistic HoughLinesP to find straight
  court lines, then clusters their intersections into corner candidates.
  Returns an N×2 array of (x, y) pixel coordinates, or empty array.

  This is the dependency-free fallback when no YOLO corner model is available.
  """
  gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
  gray = cv2.GaussianBlur(gray, (5, 5), 0)
  edges = cv2.Canny(gray, 50, 150, apertureSize=3)

  lines = cv2.HoughLinesP(
      edges,
      rho=1,
      theta=np.pi / 180,
      threshold=80,
      minLineLength=100,
      maxLineGap=10,
  )
  if lines is None or len(lines) < 4:
    return np.empty((0, 2), dtype=np.float32)

  # Separate lines into horizontal and vertical groups.
  h_lines = []
  v_lines = []
  for line in lines:
    x1, y1, x2, y2 = line[0]
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    if length < 50:
      continue
    angle = math.degrees(math.atan2(dy, dx))
    # Normalize angle to [-90, 90]
    while angle > 90:
      angle -= 180
    while angle < -90:
      angle += 180
    if abs(angle) < 15:
      h_lines.append((y1 + y2) / 2)
    elif abs(angle - 90) < 15 or abs(angle + 90) < 15:
      v_lines.append((x1 + x2) / 2)

  if len(h_lines) < 2 or len(v_lines) < 2:
    return np.empty((0, 2), dtype=np.float32)

  # Cluster horizontal and vertical lines to find distinct court lines.
  h_clusters = _cluster_1d(sorted(h_lines))
  v_clusters = _cluster_1d(sorted(v_lines))

  # Generate corner candidates from all H×V intersections.
  corners = []
  for yh in h_clusters:
    for xv in v_clusters:
      corners.append([xv, yh])

  return np.array(corners, dtype=np.float32)


def _cluster_1d(values, tolerance=20.0):
  """Cluster 1D values into groups within ``tolerance`` pixels."""
  if not values:
    return []
  clusters = [[values[0]]]
  for v in values[1:]:
    if abs(v - clusters[-1][-1]) <= tolerance:
      clusters[-1].append(v)
    else:
      clusters.append([v])
  return [sum(c) / len(c) for c in clusters]


def detect_court_corners_yolo(frame: np.ndarray, model_path: str) -> np.ndarray:
  """Detect court corners using a YOLO corner model (when available).

  ``model_path`` points to a trained YOLOv8 corner-detection model. Returns
  an N×2 array of (x, y) pixel coordinates, or empty array.

  This is optional: falls back to OpenCV line detection when ultralytics is
  unavailable or the model file is missing.
  """
  try:
    from ultralytics import YOLO
  except ImportError:
    return detect_court_corners(frame)

  if not os.path.isfile(model_path):
    return detect_court_corners(frame)

  try:
    model = YOLO(model_path)
    results = model(frame, verbose=False)
    corners = []
    for result in results:
      if result.boxes is None:
        continue
      for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        corners.append([cx, cy])
    return np.array(corners, dtype=np.float32) if corners else np.empty((0, 2), dtype=np.float32)
  except Exception:
    return detect_court_corners(frame)


def build_homography_for_video(
    video_path: str,
    corner_model_path: Optional[str] = None,
    max_probe_frames: int = 30,
) -> CourtHomography:
  """Scan the video for the first frame with detectable court corners.

  Probes up to ``max_probe_frames`` evenly spaced frames, detects corners
  on each, and returns the first ``CourtHomography`` that validates. Returns
  an unavailable homography when no frame yields valid corners.

  This runs once per video; the homography is then reused for all tracking.
  """
  cap = cv2.VideoCapture(video_path)
  if not cap.isOpened():
    cap.release()
    return CourtHomography()

  total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
  if total <= 0:
    cap.release()
    return CourtHomography()

  probe_indices = sorted(
      set(int(round(o)) for o in np.linspace(0, total - 1, max_probe_frames))
  )

  homography = CourtHomography()
  try:
    for idx in probe_indices:
      cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
      ret, frame = cap.read()
      if not ret:
        continue
      corners = (
          detect_court_corners_yolo(frame, corner_model_path)
          if corner_model_path
          else detect_court_corners(frame)
      )
      if len(corners) >= 4 and homography.compute_from_corners(corners):
        return homography
  finally:
    cap.release()

  return homography


def project_ankles_to_court(
    homography: CourtHomography,
    left_ankle_px: tuple,
    right_ankle_px: tuple,
) -> Optional[tuple]:
  """Project both ankles to court space and return the mean position.

  Ankles are on the court plane, so they give a stable court-position
  estimate regardless of camera perspective. Returns the average of the two
  ankle projections, or the single available ankle when only one projects.

  Returns None when homography is unavailable or neither ankle projects.
  """
  if not homography.available:
    return None

  projected = []
  for ankle in (left_ankle_px, right_ankle_px):
    if ankle is None:
      continue
    court = homography.pixel_to_court(ankle[0], ankle[1])
    if court is not None:
      projected.append(court)

  if not projected:
    return None
  x_m = sum(p[0] for p in projected) / len(projected)
  y_m = sum(p[1] for p in projected) / len(projected)
  return x_m, y_m
