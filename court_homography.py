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

# Every court-line coordinate the BWF court drawing produces, in court
# metres. A correct homography maps detected line intersections onto this
# grid — which is the discriminating score between candidate solves: any
# invertible H round-trips its own corners exactly, but only the correct
# correspondence snaps the whole lattice onto the real line positions.
#   along the length (13.4 m): back boundaries 0/13.4, doubles long-service
#   0.76 from each back line, short service 1.98 from the 6.7 net line.
#   along the width (6.1 m): doubles sidelines 0/6.1, singles side line
#   0.46 in, and the 3.05 centre line.
COURT_LINE_X_M = np.array([0.0, 0.76, 4.72, 6.7, 8.68, 12.64, 13.4])
COURT_LINE_Y_M = np.array([0.0, 0.46, 3.05, 5.64, 6.1])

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
    self.line_score_m: Optional[float] = None
    self.snap_fraction: Optional[float] = None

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

    corners_pixel = _dedupe_corners(np.asarray(corners_pixel, dtype=np.float32))

    # Match detected corners to the standard court corners. Since we don't
    # know which detected corner is which court corner, try a bounded set of
    # 4-corner subsets (never just the first four — lattice detectors often
    # report the first four on one row, which yields a degenerate solve) ×
    # all 24 permutations, and pick the lowest-reprojection-error mapping
    # that also passes the plausibility gates below.
    best_H = None
    best_error = float("inf")
    best_score = float("inf")
    best_frac = 0.0

    # findHomography's RANSAC is randomized; pin the generator so repeated
    # runs pick the same candidate for the same frame.
    cv2.setRNGSeed(0)
    for src in _corner_subsets(corners_pixel):
      # Indices of the solve inputs in the deduplicated corner array — the
      # line-score must ignore them (they match court corners exactly for
      # ANY candidate, correctly or not).
      src_indices = [
          int(np.argmin(np.linalg.norm(corners_pixel - p, axis=1)))
          for p in src
      ]
      for perm in _permutations(4):
        dst = COURT_CORNERS_M[list(perm)].astype(np.float32)
        H, _ = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        if H is None:
          continue
        if not _plausible_homography(H, src, corners_pixel):
          continue
        # Prefer the candidate that snaps the whole lattice onto the real
        # court-line grid; round-trip error only breaks numeric ties (see
        # _plausible_homography — the round trip alone is an identity).
        mapped = _map_through(H, corners_pixel)
        if mapped is None:
          continue
        keep = np.ones(len(corners_pixel), dtype=bool)
        keep[src_indices] = False
        distances = _intersection_distances(mapped[keep])
        score = float(np.mean(np.minimum(distances, 1.5)))
        frac = float(np.mean(distances <= 0.45))
        error = self._reprojection_error(H, corners_pixel)
        if error is None:
          continue
        # Strictly better line-snapping wins; on a tie (same snapping to
        # float noise) the lower numeric round-trip error wins.
        if score < best_score - 1e-6 or (
            abs(score - best_score) <= 1e-6 and error < best_error
        ):
          best_score = score
          best_error = error
          best_H = H
          best_frac = frac

    # A poor line score means no candidate correspondence snapped the
    # detected lattice onto the real court grid: the mean snapping distance
    # is too large (the candidate stretches Hall lines onto court lines) or
    # too few detected corners sit near real grid intersections. Both
    # reject so the probe loop can try another frame. Calibrated against
    # real gym footage: good lattices land at ~0.3-0.75 mean with a third
    # to four-fifths of corners near intersections, while deliberate
    # non-court grids fail one or both.
    if best_H is None or best_error > REPROJECTION_TOLERANCE_PX or (
        best_score > 0.8 or best_frac < 0.35
    ):
      self.available = False
      self.line_score_m = None
      self.snap_fraction = None
      return False

    self.H = best_H
    self.H_inv = np.linalg.pinv(best_H)
    self.corners_pixel = corners_pixel
    self.available = True
    self.reprojection_error_px = best_error
    self.line_score_m = best_score
    self.snap_fraction = best_frac
    return True

  def _reprojection_error(
      self, H: np.ndarray, corners: np.ndarray
  ) -> Optional[float]:
    """Mean pixel reprojection error of corners through H then pinv(H)."""
    if H is None:
      return None
    ones = np.ones((len(corners), 1), dtype=np.float32)
    pts_h = np.hstack([corners, ones])
    court = (H @ pts_h.T).T
    denom = court[:, 2:]
    if not np.all(np.isfinite(denom)) or np.any(np.abs(denom) < 1e-6):
      return None
    court = court[:, :2] / denom
    back = (self._safe_inv(H) @ np.hstack([court, np.ones((len(court), 1))]).T).T
    back = back[:, :2] / back[:, 2:]
    if not np.all(np.isfinite(back)):
      return None
    diffs = np.linalg.norm(back - corners, axis=1)
    return float(np.mean(diffs))

  @staticmethod
  def _safe_inv(H: np.ndarray) -> np.ndarray:
    """Least-squares inverse. Unlike ``np.linalg.inv`` this never raises on
    a singular matrix — and the plausibility gates reject collapses before
    the round trip can look exact."""
    return np.linalg.pinv(H)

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


def _dedupe_corners(
    corners: np.ndarray, tol_px: float = 8.0
) -> np.ndarray:
  """Merge detected corner points that are within ``tol_px`` of each other.

  The lattice detectors report one point per line intersection per source
  line, so crossings get duplicated slightly offset; duplicates poison the
  row clustering and the subset search. Keeps one point per cluster (closest
  to the cluster's mean).
  """
  if len(corners) <= 4:
    return corners
  keep = []
  used = np.zeros(len(corners), dtype=bool)
  for i in range(len(corners)):
    if used[i]:
      continue
    near = np.where(
        (np.linalg.norm(corners - corners[i], axis=1) <= tol_px) & ~used
    )[0]
    used[near] = True
    keep.append(corners[near].mean(axis=0))
  return np.array(keep, dtype=np.float32)


def _corner_rows(corners: np.ndarray, gap_px: float = 32.0) -> list:
  """Group corner points into horizontal rows (sorted by y, split on gaps).

  Returns rows ordered by member count, each an ndarray sorted by x.
  A real court lattice has several such rows (short-service line, long
  service lines, baselines); line-noise rows are small and are only tried
  as a last resort.
  """
  order = corners[np.argsort(corners[:, 1])]
  rows = []
  current = [order[0]]
  for point in order[1:]:
    if point[1] - current[-1][1] > gap_px:
      rows.append(current)
      current = [point]
    else:
      current.append(point)
  rows.append(current)
  # Largest rows first; within a row, leftmost first.
  arrays = [
      np.array(sorted(row, key=lambda p: p[0]), dtype=np.float32)
      for row in rows
  ]
  arrays.sort(key=len, reverse=True)
  return [r for r in arrays if len(r) >= 2]


def _corner_subsets(corners: np.ndarray) -> list:
  """Bounded candidate 4-corner subsets for the correspondence search.

  Uses per-row extremes (leftmost / rightmost of two distinct rows): a
  rectangle-ish quartet that solve(→outer court corners) supports at least
  the correct lattice geometry. Two row-clusterings run — coarse (32 px
  gaps) and fine (12 px) — because the court's far rows converge to well
  under 30 px of pixel separation while a single detected row jitters by
  ~10 px, so neither granularity alone segments every lattice. Duplicates
  are skipped; the set stays bounded so bad frames remain cheap.
  """
  subsets = []
  for gap_px in (32.0, 12.0):
    rows = _corner_rows(corners, gap_px=gap_px)
    if len(rows) < 2:
      continue
    pairs = [(rows[0], rows[-1])]
    if len(rows) >= 3:
      pairs.append((rows[1], rows[-1]))
      pairs.append((rows[0], rows[1]))
    for a, b in pairs:
      candidate = np.array(
          [a[0], a[-1], b[0], b[-1]], dtype=np.float32
      )
      if not any(np.allclose(candidate, s, atol=1.0) for s in subsets):
        subsets.append(candidate)
  if len(corners) == 4 and not subsets:
    subsets.append(corners.astype(np.float32))
  # Global extremes as a diversity fallback (min/max on x and y), deduped —
  # the same corner can be both min-x and min-y, which repeats a point and
  # makes the solve singular.
  indices = {
      int(np.argmin(corners[:, 0])),
      int(np.argmax(corners[:, 0])),
      int(np.argmin(corners[:, 1])),
      int(np.argmax(corners[:, 1])),
  }
  while len(indices) < 4:
    lengths = np.linalg.norm(
        corners[:, None] - corners[None, list(indices)], axis=-1
    ).min(axis=1)
    lengths[list(indices) if indices else []] = -1
    indices.add(int(np.argmax(lengths)))
  extreme = corners[sorted(indices)].astype(np.float32)
  first_four = corners[:4].astype(np.float32)
  if not any(np.allclose(first_four, s, atol=1.0) for s in subsets):
    subsets.append(first_four)
  if not any(np.allclose(extreme, s, atol=1.0) for s in subsets):
    subsets.append(extreme)
  return subsets


def _plausible_homography(
    H: np.ndarray, src: np.ndarray, corners: np.ndarray
) -> bool:
  """Reject degenerate correspondences BEFORE the round-trip check.

  The pixel round trip is an algebraic identity for any invertible H
  (x → Hx → pinv(H)·Hx = x), so it discriminates nothing on its own; the
  geometric gates here are what stand between a collapse and validation:
  - the four solver inputs must map to mutually-distant court points
    (a collapse/non-invertible solve puts them together);
  - a noise-tolerant fraction of the detected corners must map to finite,
    bounded court positions that spread plausibly over the court plane
    (line detectors report hall structure alongside the court; individual
    garbage points must not veto an otherwise correct solve).
  """
  ones = np.ones((len(corners), 1), dtype=np.float64)
  pts = np.hstack([corners.astype(np.float64), ones])
  court = (H.astype(np.float64) @ pts.T).T
  denom = court[:, 2:]
  if not np.all(np.isfinite(court)) or np.any(np.abs(denom) < 1e-6):
    return False
  court = court[:, :2] / denom
  finite = np.all(np.isfinite(court), axis=1)

  src_pts = np.hstack([np.asarray(src, dtype=np.float64), np.ones((len(src), 1))])
  src_court = (H.astype(np.float64) @ src_pts.T).T
  src_denom = src_court[:, 2:]
  if not np.all(np.isfinite(src_court)) or np.any(np.abs(src_denom) < 1e-6):
    return False
  src_court = src_court[:, :2] / src_denom
  src_distances = np.linalg.norm(
      src_court[:, None] - src_court[None, :], axis=-1
  )
  # Exclude the zero self-distance diagonal: a min including i==j is
  # always 0 and would reject every candidate.
  if src_distances.size > 1:
    np.fill_diagonal(src_distances, np.inf)
    if float(src_distances.min()) < 1.0:
      return False

  inside = finite & (np.abs(court[:, 0]) <= 20.0) & (np.abs(court[:, 1]) <= 20.0)
  if int(inside.sum()) < max(4, int(0.5 * len(corners))):
    return False
  sane = court[inside]
  x_span = float(sane[:, 0].max() - sane[:, 0].min())
  y_span = float(sane[:, 1].max() - sane[:, 1].min())
  return bool(x_span >= 4.0 and y_span >= 2.0)


def _map_through(
    H: np.ndarray, corners: np.ndarray
) -> Optional[np.ndarray]:
  """Project pixel corners to court space; None when not numerically sane."""
  ones = np.ones((len(corners), 1), dtype=np.float64)
  court = (H.astype(np.float64) @ np.hstack([corners.astype(np.float64), ones]).T).T
  denom = court[:, 2:]
  if not np.all(np.isfinite(court)) or np.any(np.abs(denom) < 1e-6):
    return None
  return court[:, :2] / denom


def _intersection_distances(court: np.ndarray) -> np.ndarray:
  """Per-point distance to the nearest BWF grid INTERSECTION.

  Both axes count at once (hypot): a point far along a court line is NOT
  on the lattice, while a per-axis minimum would let whole stretched rows
  off the line grid count as snapping. The four solve inputs of a
  candidate map onto court corners exactly by construction (any four-point
  solve does), so callers must loop in only the NON-solve points — else
  their exact zeros mask garbage among the rest.
  """
  if len(court) == 0:
    return np.empty(0, dtype=np.float64)
  rest = np.asarray(court, dtype=np.float64)
  dx = np.full(len(rest), np.inf)
  dy = np.full(len(rest), np.inf)
  for line_x in COURT_LINE_X_M:
    dx = np.minimum(dx, np.abs(rest[:, 0] - line_x))
  for line_y in COURT_LINE_Y_M:
    dy = np.minimum(dy, np.abs(rest[:, 1] - line_y))
  return np.hypot(dx, dy)


def _court_line_score(court: np.ndarray) -> float:
  """Mean intersection-snapping distance (capped per point at 1.5 m)."""
  if len(court) == 0:
    return float("inf")
  return float(np.mean(np.minimum(_intersection_distances(court), 1.5)))


def _permutations(n: int):
  """Yield all true permutations of range(n) as tuples (no repeats)."""
  if n == 0:
    yield ()
  else:
    for i in range(n):
      rest_items = [j for j in range(n) if j != i]
      for rest in _permutations_rest(rest_items):
        yield (i,) + rest


def _permutations_rest(items: list):
  """Permutations of an explicit pool of items."""
  if len(items) <= 1:
    yield tuple(items)
    return
  for k, item in enumerate(items):
    remaining = items[:k] + items[k + 1:]
    for rest in _permutations_rest(remaining):
      yield (item,) + rest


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
    frame_bounds: Optional[tuple] = None,
) -> CourtHomography:
  """Scan the video for the first frame with detectable court corners.

  Probes up to ``max_probe_frames`` evenly spaced frames, detects corners
  on each, and returns the first ``CourtHomography`` that validates. Returns
  an unavailable homography when no frame yields valid corners.

  ``frame_bounds`` is the ``(start_frame, end_frame)`` match window from the
  cleanup step: probing stays inside it, so warm-up frames (players off
  court, the camera still settling) never define the court mapping. None
  probes the whole video.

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

  first, last = 0, total - 1
  if frame_bounds:
    first = max(0, min(int(frame_bounds[0]), last))
    last = min(max(first, int(frame_bounds[1])), total - 1)

  probe_indices = sorted(
      set(int(round(o)) for o in np.linspace(first, last, max_probe_frames))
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
