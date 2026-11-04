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
  5. Per-frame H update via hybrid LK optical flow + ORB re-detection on court lines

The homography is computed once per video from the first clear frame and
updated per-frame to compensate for camera motion.
"""

import math
import os
from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict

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

# Per-frame homography update parameters
LK_WIN_SIZE = (21, 21)
LK_MAX_LEVEL = 3
LK_CRITERIA = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
MIN_LK_POINTS = 8          # Minimum tracked points for valid H update
ORB_REDETECT_INTERVAL = 30  # Re-detect features every N frames
ORB_NFEATURES = 500
RANSAC_THRESHOLD_PX = 3.0  # For per-frame findHomography

# Coordinate bounds for valid projections (pixels)
MAX_VALID_PIXEL_COORD = 1e6  # Reject projections beyond this (vanishing line artifacts)


def is_finite_point(pt: Optional[Tuple[float, float]]) -> bool:
    """Check if a point has finite, reasonable coordinates."""
    if pt is None:
        return False
    x, y = pt
    return (np.isfinite(x) and np.isfinite(y) and 
            abs(x) < MAX_VALID_PIXEL_COORD and abs(y) < MAX_VALID_PIXEL_COORD)


@dataclass
class CourtLineColors:
    """Adaptive HSV ranges for court line detection."""
    white_lower: np.ndarray  # (H, S, V)
    white_upper: np.ndarray
    yellow_lower: np.ndarray
    yellow_upper: np.ndarray
    
    @classmethod
    def from_court_region(cls, frame: np.ndarray, court_polygon: np.ndarray) -> "CourtLineColors":
        """Learn line colors from a known court region in the first good frame."""
        # Mask to court area only
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [court_polygon.astype(np.int32)], 255)
        
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        court_hsv = cv2.bitwise_and(hsv, hsv, mask=mask)
        
        # Sample pixels that are likely lines (high brightness, low saturation = white;
        # or specific hue range = yellow)
        pixels = court_hsv[mask > 0]
        if len(pixels) == 0:
            return cls.default()
        
        # White lines: low saturation, high value
        white_mask = (pixels[:, 1] < 60) & (pixels[:, 2] > 180)
        white_pixels = pixels[white_mask]
        
        # Yellow lines: hue 15-40, decent saturation
        yellow_mask = (pixels[:, 0] >= 15) & (pixels[:, 0] <= 40) & (pixels[:, 1] > 80)
        yellow_pixels = pixels[yellow_mask]
        
        def compute_range(px, hue_wrap=False):
            if len(px) < 20:
                return None, None
            if hue_wrap:
                # Handle hue wrap-around for yellow/orange
                h = px[:, 0].astype(np.float32)
                # Map to continuous space
                h[h < 30] += 180
                h_mean = h.mean()
                h_std = h.std()
                h_lower = max(0, int(h_mean - 2 * h_std))
                h_upper = min(179, int(h_mean + 2 * h_std))
                if h_lower > 179:
                    h_lower -= 180
                if h_upper > 179:
                    h_upper -= 180
                return h_lower, h_upper
            return int(px[:, 0].mean() - 2 * px[:, 0].std()), int(px[:, 0].mean() + 2 * px[:, 0].std())
        
        # White: saturation and value ranges
        if len(white_pixels) >= 20:
            w_s_lower, w_s_upper = int(max(0, white_pixels[:, 1].mean() - 2 * white_pixels[:, 1].std())), \
                                    int(min(255, white_pixels[:, 1].mean() + 2 * white_pixels[:, 1].std()))
            w_v_lower, w_v_upper = int(max(0, white_pixels[:, 2].mean() - 2 * white_pixels[:, 2].std())), \
                                    int(min(255, white_pixels[:, 2].mean() + 2 * white_pixels[:, 2].std()))
            white_lower = np.array([0, w_s_lower, w_v_lower], dtype=np.uint8)
            white_upper = np.array([179, w_s_upper, w_v_upper], dtype=np.uint8)
        else:
            white_lower, white_upper = np.array([0, 0, 200], dtype=np.uint8), np.array([179, 50, 255], dtype=np.uint8)
        
        # Yellow: hue, saturation, value ranges
        if len(yellow_pixels) >= 20:
            y_h_lower, y_h_upper = compute_range(yellow_pixels, hue_wrap=True)
            y_s_lower, y_s_upper = int(max(0, yellow_pixels[:, 1].mean() - 2 * yellow_pixels[:, 1].std())), \
                                    int(min(255, yellow_pixels[:, 1].mean() + 2 * yellow_pixels[:, 1].std()))
            y_v_lower, y_v_upper = int(max(0, yellow_pixels[:, 2].mean() - 2 * yellow_pixels[:, 2].std())), \
                                    int(min(255, yellow_pixels[:, 2].mean() + 2 * yellow_pixels[:, 2].std()))
            yellow_lower = np.array([y_h_lower, y_s_lower, y_v_lower], dtype=np.uint8)
            yellow_upper = np.array([y_h_upper, y_s_upper, y_v_upper], dtype=np.uint8)
        else:
            yellow_lower, yellow_upper = np.array([15, 100, 100], dtype=np.uint8), np.array([40, 255, 255], dtype=np.uint8)
        
        return cls(white_lower, white_upper, yellow_lower, yellow_upper)
    
    @classmethod
    def default(cls) -> "CourtLineColors":
        return cls(
            np.array([0, 0, 200], dtype=np.uint8),
            np.array([179, 50, 255], dtype=np.uint8),
            np.array([15, 100, 100], dtype=np.uint8),
            np.array([40, 255, 255], dtype=np.uint8),
        )
    
    def create_mask(self, hsv_frame: np.ndarray) -> np.ndarray:
        """Create binary mask of court lines in HSV frame."""
        white_mask = cv2.inRange(hsv_frame, self.white_lower, self.white_upper)
        yellow_mask = cv2.inRange(hsv_frame, self.yellow_lower, self.yellow_upper)
        return cv2.bitwise_or(white_mask, yellow_mask)


def detect_court_line_features(
    frame: np.ndarray,
    line_colors: CourtLineColors,
    existing_corners: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Detect dense feature points ON court lines (intersections + mid-line points).
    
    Uses adaptive color thresholding → Canny → HoughLinesP → cluster → all intersections.
    Returns N×2 array of (x, y) pixel coordinates suitable for LK tracking.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    line_mask = line_colors.create_mask(hsv)
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    edges = cv2.bitwise_and(edges, edges, mask=line_mask)
    
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=60,
        minLineLength=80,
        maxLineGap=15,
    )
    if lines is None or len(lines) < 4:
        # Fallback: use existing corners if available
        if existing_corners is not None and len(existing_corners) >= 4:
            return existing_corners.astype(np.float32)
        return np.empty((0, 2), dtype=np.float32)
    
    # Separate lines into horizontal and vertical groups
    h_lines = []
    v_lines = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        if length < 50:
            continue
        angle = math.degrees(math.atan2(dy, dx))
        while angle > 90:
            angle -= 180
        while angle < -90:
            angle += 180
        if abs(angle) < 20:  # Horizontal-ish
            h_lines.append(line[0])
        elif abs(angle - 90) < 20 or abs(angle + 90) < 20:  # Vertical-ish
            v_lines.append(line[0])
    
    if len(h_lines) < 2 or len(v_lines) < 2:
        if existing_corners is not None and len(existing_corners) >= 4:
            return existing_corners.astype(np.float32)
        return np.empty((0, 2), dtype=np.float32)
    
    # Cluster lines to get distinct court lines
    h_clusters = _cluster_lines(h_lines, axis=1)  # cluster by y
    v_clusters = _cluster_lines(v_lines, axis=0)  # cluster by x
    
    # Generate dense feature points: all intersections + midpoints on long segments
    features = []
    
    # All H×V intersections (corners + T-junctions)
    for h_line in h_clusters:
        x1, y1, x2, y2 = h_line
        hy = (y1 + y2) / 2
        hx1, hx2 = min(x1, x2), max(x1, x2)
        for v_line in v_clusters:
            vx1, vy1, vx2, vy2 = v_line
            vx = (vx1 + vx2) / 2
            vy1, vy2 = min(vy1, vy2), max(vy1, vy2)
            # Check if intersection falls within both line segments
            if hx1 - 20 <= vx <= hx2 + 20 and vy1 - 20 <= hy <= vy2 + 20:
                features.append([vx, hy])
    
    # Add midpoints of long line segments (for better LK distribution)
    for h_line in h_clusters:
        x1, y1, x2, y2 = h_line
        if abs(x2 - x1) > 100:
            features.append([(x1 + x2) / 2, (y1 + y2) / 2])
    for v_line in v_clusters:
        x1, y1, x2, y2 = v_line
        if abs(y2 - y1) > 100:
            features.append([(x1 + x2) / 2, (y1 + y2) / 2])
    
    features = np.array(features, dtype=np.float32)
    if len(features) == 0:
        if existing_corners is not None and len(existing_corners) >= 4:
            return existing_corners.astype(np.float32)
        return np.empty((0, 2), dtype=np.float32)
    
    # Deduplicate
    features = _dedupe_corners(features, tol_px=10.0)
    return features


def _cluster_lines(lines: list, axis: int, tolerance: float = 25.0) -> list:
    """Cluster line segments by their center coordinate on given axis.
    
    Args:
        lines: List of line segments [x1, y1, x2, y2]
        axis: 0 for vertical lines (cluster by x), 1 for horizontal (cluster by y)
        tolerance: Max distance between line centers to be in same cluster
    
    Returns:
        List of averaged line segments [x1, y1, x2, y2] per cluster
    """
    if not lines:
        return []
    centers = [(line[axis] + line[axis + 2]) / 2 for line in lines]
    order = np.argsort(centers)
    clusters = [[order[0]]]
    for idx in order[1:]:
        c = centers[idx]
        last_idx = clusters[-1][-1]
        if abs(c - centers[last_idx]) <= tolerance:
            clusters[-1].append(idx)
        else:
            clusters.append([idx])
    averaged = []
    for cluster in clusters:
        cluster_lines = [lines[i] for i in cluster]
        arr = np.array(cluster_lines, dtype=np.float32)
        averaged.append(arr.mean(axis=0))
    return averaged


class CourtHomography:
  """Maps pixel coordinates to court coordinates (and back).

  The homography is solved from detected court corners. When fewer than 4
  corners are available, the instance reports ``available=False`` and callers
  fall back to pixel-space tracking.

  Supports per-frame updates via hybrid LK optical flow + ORB re-detection
  on court lines to compensate for camera motion.
  """

  def __init__(self):
    self.H: Optional[np.ndarray] = None  # 3x3 homography: pixel → court
    self.H_inv: Optional[np.ndarray] = None  # 3x3: court → pixel
    self.corners_pixel: Optional[np.ndarray] = None  # N×2 detected corners
    self.available = False
    self.reprojection_error_px: Optional[float] = None
    self.line_score_m: Optional[float] = None
    self.snap_fraction: Optional[float] = None
    self.homography_per_frame: Dict[int, np.ndarray] = {}  # Pre-computed H per frame

    # Per-frame tracking state
    self.prev_gray: Optional[np.ndarray] = None
    self.prev_pts: Optional[np.ndarray] = None  # N×1×2 for LK
    self.line_colors: Optional[CourtLineColors] = None
    self.orb = cv2.ORB_create(nfeatures=ORB_NFEATURES)
    self.frame_count = 0
    self.last_valid_H: Optional[np.ndarray] = None
    self.consecutive_failures = 0
    self.MAX_CONSECUTIVE_FAILURES = 5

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

  def warp_to_canonical(self, frame: np.ndarray, output_size: Optional[Tuple[int, int]] = None) -> np.ndarray:
    """Warp a frame to a canonical court view using the homography.

    Maps the frame from pixel space to a standardized court view where
    the court is axis-aligned with standard dimensions. Useful for
    background estimation when the camera pans.

    Args:
        frame: Input BGR frame (H, W, 3)
        output_size: Output (width, height) in pixels. Defaults to
            (512, 288) to match TrackNet input geometry.

    Returns:
        Warped frame in BGR format, or original frame if homography unavailable.
    """
    if not self.available or self.H is None:
      return frame
    if output_size is None:
      output_size = (512, 288)  # TrackNet input size
    out_w, out_h = output_size
    # We want to map from pixel space to court space, then scale to output_size
    # Court is 13.4m x 6.1m. Map court meters to output pixels.
    scale_x = out_w / COURT_LENGTH_M
    scale_y = out_h / COURT_WIDTH_M
    # Create transformation: pixel -> court meters -> output pixels
    # This is: scale * H * pixel
    M = np.array([
      [scale_x, 0, 0],
      [0, scale_y, 0],
      [0, 0, 1]
    ], dtype=np.float32) @ self.H
    # Warp using the combined transform
    warped = cv2.warpPerspective(frame, M, (out_w, out_h), flags=cv2.INTER_LINEAR)
    return warped

  # ---------------------------------------------------------------------
  # Per-frame homography update (hybrid LK + ORB)
  # ---------------------------------------------------------------------

  def initialize_tracking(self, frame: np.ndarray) -> bool:
    """
    Initialize per-frame tracking from a frame with a valid homography.
    
    Detects dense court-line features and calibrates adaptive color thresholds.
    Must be called after compute_from_corners() succeeds, before update_homography().
    """
    if not self.available or self.H is None:
      return False
    
    # Project court corners to pixel space to get court polygon for color calibration
    court_corners_px = []
    for cx, cy in COURT_CORNERS_M:
      px = self.court_to_pixel(cx, cy)
      if px is not None:
        court_corners_px.append(px)
    
    if len(court_corners_px) < 4:
      return False
    
    court_polygon = np.array(court_corners_px, dtype=np.float32)
    
    # Learn adaptive line colors from court region
    self.line_colors = CourtLineColors.from_court_region(frame, court_polygon)
    
    # Detect dense feature points on court lines
    features = detect_court_line_features(frame, self.line_colors, self.corners_pixel)
    
    if len(features) < MIN_LK_POINTS:
      return False
    
    # Initialize LK tracking state
    self.prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    self.prev_pts = features.reshape(-1, 1, 2).astype(np.float32)
    self.frame_count = 0
    self.consecutive_failures = 0
    self.last_valid_H = self.H.copy()
    
    return True

  def update_homography(self, frame: np.ndarray) -> bool:
    """
    Update homography for a new frame using hybrid LK optical flow + ORB re-detection.
    
    Returns True if H was updated successfully, False if keeping previous H.
    """
    if not self.available or self.prev_gray is None or self.prev_pts is None:
      return False
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    self.frame_count += 1
    
    # Try LK optical flow first
    next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
        self.prev_gray, gray, self.prev_pts, None,
        winSize=LK_WIN_SIZE, maxLevel=LK_MAX_LEVEL,
        criteria=LK_CRITERIA
    )
    
    if next_pts is not None:
      good_new = next_pts[status.ravel() == 1]
      good_old = self.prev_pts[status.ravel() == 1]
      
      if len(good_new) >= MIN_LK_POINTS:
        # Compute homography from tracked points
        H, mask = cv2.findHomography(good_old, good_new, cv2.RANSAC, RANSAC_THRESHOLD_PX)
        
        if H is not None and self._validate_homography_update(H, good_old, good_new, mask):
          # Success: update state
          self.H = H
          self.H_inv = np.linalg.pinv(H)
          self.prev_gray = gray
          self.prev_pts = good_new.reshape(-1, 1, 2)
          self.consecutive_failures = 0
          self.last_valid_H = H.copy()
          return True
    
    # LK failed or insufficient points: try ORB re-detection periodically
    self.consecutive_failures += 1
    
    if self.frame_count % ORB_REDETECT_INTERVAL == 0 or self.consecutive_failures >= 3:
      if self._redetect_and_compute(frame):
        return True
    
    # Too many consecutive failures: reset to last valid H
    if self.consecutive_failures >= self.MAX_CONSECUTIVE_FAILURES:
      if self.last_valid_H is not None:
        self.H = self.last_valid_H.copy()
        self.H_inv = np.linalg.pinv(self.H)
      self.consecutive_failures = 0
    
    return False

  def _validate_homography_update(
      self, H: np.ndarray, src_pts: np.ndarray, dst_pts: np.ndarray, mask: np.ndarray
  ) -> bool:
    """Validate a candidate homography update."""
    if mask is None:
      return False
    
    inliers = mask.ravel().astype(bool)
    if inliers.sum() < MIN_LK_POINTS:
      return False
    
    # Check reprojection error on inliers
    # src_pts/dst_pts from LK have shape (N, 1, 2); index with inliers keeps 3D
    src_in = src_pts[inliers].reshape(-1, 2)
    dst_in = dst_pts[inliers].reshape(-1, 2)
    
    ones = np.ones((len(src_in), 1), dtype=np.float32)
    src_h = np.hstack([src_in, ones])
    projected = (H @ src_h.T).T
    denom = projected[:, 2:]
    if not np.all(np.isfinite(denom)) or np.any(np.abs(denom) < 1e-6):
      return False
    projected = projected[:, :2] / denom
    
    errors = np.linalg.norm(projected - dst_in, axis=1)
    mean_error = float(np.mean(errors))
    
    if mean_error > 5.0:  # pixels
      return False
    
    # Check that court corners project to plausible positions
    if self.corners_pixel is not None and len(self.corners_pixel) >= 4:
      court_proj = self._project_corners_check(H)
      if court_proj is None:
        return False
    
    return True

  def _project_corners_check(self, H: np.ndarray) -> Optional[np.ndarray]:
    """Project known court corners through H and check they're reasonable."""
    if self.corners_pixel is None:
      return None
    
    ones = np.ones((len(self.corners_pixel), 1), dtype=np.float32)
    pts_h = np.hstack([self.corners_pixel.astype(np.float32), ones])
    court = (H @ pts_h.T).T
    denom = court[:, 2:]
    if not np.all(np.isfinite(denom)) or np.any(np.abs(denom) < 1e-6):
      return None
    court = court[:, :2] / denom
    
    # Check bounds: should be roughly within court + margin
    inside = (court[:, 0] >= -2.0) & (court[:, 0] <= COURT_LENGTH_M + 2.0) & \
             (court[:, 1] >= -2.0) & (court[:, 1] <= COURT_WIDTH_M + 2.0)
    
    if inside.sum() < max(4, len(self.corners_pixel) * 0.5):
      return None
    
    return court

  def _redetect_and_compute(self, frame: np.ndarray) -> bool:
    """Re-detect court line features using ORB + color thresholding, recompute H."""
    if self.line_colors is None:
      return False
    
    # Detect features using adaptive color thresholding
    features = detect_court_line_features(frame, self.line_colors, self.corners_pixel)
    
    if len(features) < MIN_LK_POINTS:
      return False
    
    # Match to previous frame's features using ORB
    prev_kp = [cv2.KeyPoint(float(p[0]), float(p[1]), 10) for p in self.prev_pts.reshape(-1, 2)]
    curr_kp = [cv2.KeyPoint(float(p[0]), float(p[1]), 10) for p in features]
    
    # Compute ORB descriptors
    prev_gray = self.prev_gray
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    _, prev_desc = self.orb.compute(prev_gray, prev_kp)
    _, curr_desc = self.orb.compute(gray, curr_kp)
    
    if prev_desc is None or curr_desc is None:
      return False
    
    # Match descriptors
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = matcher.match(prev_desc, curr_desc)
    
    if len(matches) < MIN_LK_POINTS:
      return False
    
    # Sort by distance
    matches = sorted(matches, key=lambda m: m.distance)
    good_matches = matches[:min(len(matches), 50)]
    
    src_pts = np.float32([prev_kp[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([curr_kp[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    
    # Compute homography
    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, RANSAC_THRESHOLD_PX)
    
    if H is None:
      return False
    
    if self._validate_homography_update(H, src_pts, dst_pts, mask):
      self.H = H
      self.H_inv = np.linalg.pinv(H)
      self.prev_gray = gray
      self.prev_pts = dst_pts[mask.ravel() == 1].reshape(-1, 1, 2)
      self.consecutive_failures = 0
      self.last_valid_H = H.copy()
      return True
    
    return False

  def get_tracking_quality(self) -> dict:
    """Return diagnostics about tracking quality."""
    return {
        "available": self.available,
        "frame_count": self.frame_count,
        "consecutive_failures": self.consecutive_failures,
        "num_tracked_points": len(self.prev_pts) if self.prev_pts is not None else 0,
        "reprojection_error_px": self.reprojection_error_px,
        "line_score_m": self.line_score_m,
    }

  def precompute_homographies(
      self,
      video_path: str,
      frame_bounds: Optional[tuple] = None,
      frame_stride: int = 1,
  ) -> Dict[int, np.ndarray]:
    """
    Pre-compute homography for every frame in the range by running sequential LK tracking.
    
    This runs once in the main thread (sequential), storing H for each frame.
    Workers in Stage 2 can then look up the pre-computed H instead of doing
    live tracking, which requires sequential frame processing.
    
    Args:
        video_path: Path to video file
        frame_bounds: (start_frame, end_frame) inclusive range
        frame_stride: Process every Nth frame (default 1 = every frame)
    
    Returns:
        Dict mapping frame_idx -> 3x3 homography matrix (pixel to court)
    """
    if not self.available:
      return {}
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
      return {}
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_bounds:
      start_frame = max(0, frame_bounds[0])
      end_frame = min(total_frames - 1, frame_bounds[1])
    else:
      start_frame = 0
      end_frame = total_frames - 1
    
    # Store homography matrices for each frame
    homography_per_frame: Dict[int, np.ndarray] = {}
    
    # Save current tracking state
    orig_prev_gray = self.prev_gray
    orig_prev_pts = self.prev_pts
    orig_H = self.H.copy() if self.H is not None else None
    orig_H_inv = self.H_inv.copy() if self.H_inv is not None else None
    orig_frame_count = self.frame_count
    orig_consecutive_failures = self.consecutive_failures
    orig_last_valid_H = self.last_valid_H.copy() if self.last_valid_H is not None else None
    
    try:
      cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
      
      for frame_idx in range(start_frame, end_frame + 1):
        ret, frame = cap.read()
        if not ret:
          break
        
        # Only store homography for stride frames
        if (frame_idx - start_frame) % frame_stride == 0:
          if self.H is not None:
            homography_per_frame[frame_idx] = self.H.copy()
        
        # Update homography for next frame (sequential LK tracking)
        self.update_homography(frame)
      
      # Also store the final frame's homography if not already stored
      if (end_frame - start_frame) % frame_stride != 0 and self.H is not None:
        homography_per_frame[end_frame] = self.H.copy()
      
    finally:
      cap.release()
      # Restore original tracking state
      self.prev_gray = orig_prev_gray
      self.prev_pts = orig_prev_pts
      self.H = orig_H
      self.H_inv = orig_H_inv
      self.frame_count = orig_frame_count
      self.consecutive_failures = orig_consecutive_failures
      self.last_valid_H = orig_last_valid_H
    
    return homography_per_frame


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
  - the homography must preserve orientation (court x increases left-to-right
    in image space, not right-to-left).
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
  if not (x_span >= 4.0 and y_span >= 2.0):
    return False

  # --- Orientation check: court x must increase left-to-right in image ---
  # H maps pixel -> court. To project court -> pixel, use pinv(H).
  H_inv = np.linalg.pinv(H.astype(np.float64))
  
  # Project court corners and verify correct ordering
  # Court corners in order: bottom-left (0,0), bottom-right (13.4,0), 
  # top-right (13.4,6.1), top-left (0,6.1)
  court_corners_ct = np.array([
      [0.0, 0.0, 1.0],
      [13.4, 0.0, 1.0],
      [13.4, 6.1, 1.0],
      [0.0, 6.1, 1.0],
  ], dtype=np.float64).T
  
  px_corners = (H_inv @ np.array([
      [0.0, 0.0, 1.0],
      [13.4, 0.0, 1.0],
      [13.4, 6.1, 1.0],
      [0.0, 6.1, 1.0],
  ], dtype=np.float64).T)
  
  if not np.all(np.isfinite(px_corners)):
    return False
  
  px_corners = px_corners[:2, :] / px_corners[2:3, :]
  
  # Check horizontal orientation: bottom-left (0,0) should have SMALLER x than bottom-right (13.4,0)
  bl_x = px_corners[0, 0]  # bottom-left
  br_x = px_corners[0, 1]  # bottom-right
  tl_x = px_corners[0, 3]  # top-left
  tr_x = px_corners[0, 2]  # top-right
  
  # Left side (x=0) corners should have SMALLER x than right side (x=13.4) corners
  if not (px_corners[0, 0] < px_corners[0, 1] and px_corners[0, 3] < px_corners[0, 2]):
    return False
  
  # Also check vertical: top corners should have SMALLER y than bottom corners (image coords: y increases downward)
  # Top-left (0,6.1) and top-right (13.4,6.1) should have SMALLER y than bottom corners
  if not (px_corners[1, 3] < px_corners[1, 0] and px_corners[1, 2] < px_corners[1, 1]):
    return False
  
  return True


def _clone_homography(base: "CourtHomography") -> "CourtHomography":
    """Static copy of a CourtHomography for worker threads.

    Avoids shared mutable state across threads. The cloned instance
    gets its own H/H_inv matrices and available flag.
    """
    clone = CourtHomography()
    clone.H = None if base.H is None else base.H.copy()
    clone.H_inv = None if base.H_inv is None else base.H_inv.copy()
    clone.available = bool(base.available)
    clone.prev_gray = None
    clone.prev_pts = None
    clone.frame_count = 0
    clone.consecutive_failures = 0
    clone.last_valid_H = None
    return clone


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


def build_local_homography(
    frame: np.ndarray, video_height: Optional[int] = None
) -> Optional["CourtHomography"]:
  """Build a fresh, thread-safe CourtHomography anchored to one frame.

  Processing passes that run chunked readers in parallel cannot share one
  mutable homography; each reader instead re-anchors its own copy from a
  fully visible frame (court corners via the classical line detector, then
  LK tracking state via initialize_tracking). Returns None when the frame
  has no detectable full-court lattice.
  """
  corners = detect_court_corners(frame)
  if corners is None or len(corners) < 4:
    return None
  local = CourtHomography()
  if not local.compute_from_corners(corners):
    return None
  if not local.initialize_tracking(frame):
    return None
  return local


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
    initialize_tracking: bool = True,
    precompute_homographies: bool = True,
    homography_stride: int = 1,
) -> CourtHomography:
  """Scan the video for the first frame with detectable court corners.

  Probes up to ``max_probe_frames`` evenly spaced frames FROM THE FULL VIDEO
  (ignoring frame_bounds) to find a frame where the court is fully visible.
  Players in rally frames often occlude court lines, so we need frames from
  warm-up, breaks, or between rallies where the court is clear.

  ``frame_bounds`` is the ``(start_frame, end_frame)`` match window from the
  cleanup step: it is used ONLY to pick a frame for tracking initialization
  (preferring a frame within the match window). The homography itself is
  computed from the best frame in the entire video.

  If ``precompute_homographies`` is True (default), pre-computes homography
  matrices for all frames in ``frame_bounds`` (or full video) during the
  tracking initialization pass. This enables parallel Stage 2 workers to
  look up pre-computed H instead of doing live tracking.
  
  ``homography_stride`` controls the density of pre-computed frames (1 = every frame).
  """
  cap = cv2.VideoCapture(video_path)
  if not cap.isOpened():
    cap.release()
    return CourtHomography()

  total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
  if total <= 0:
    cap.release()
    return CourtHomography()

  # ALWAYS probe the full video for homography (court detection needs clear view)
  probe_indices = sorted(
      set(int(round(o)) for o in np.linspace(0, total - 1, max_probe_frames))
  )

  # We'll find the best homography and best tracking init frame
  best_homography = None
  best_h_frame = None
  best_h_idx = None
  tracking_candidates = []  # list of (idx, frame, homography, num_features, in_bounds)

  try:
    # First pass: find ALL valid homographies and score them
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
      if len(corners) >= 4:
        # Compute fresh homography for THIS frame
        test_h = CourtHomography()
        if test_h.compute_from_corners(corners):
          # Test if this frame is good for tracking initialization
          if initialize_tracking:
            court_corners_px = []
            for cx, cy in COURT_CORNERS_M:
              px = test_h.court_to_pixel(cx, cy)
              if px is not None:
                court_corners_px.append(px)
            
            if len(court_corners_px) >= 4:
              court_polygon = np.array(court_corners_px, dtype=np.float32)
              line_colors = CourtLineColors.from_court_region(frame, court_polygon)
              features = detect_court_line_features(frame, line_colors, test_h.corners_pixel)
              num_features = len(features)
              
              in_bounds = False
              if frame_bounds:
                fb_first, fb_last = frame_bounds
                in_bounds = fb_first <= idx <= fb_last
              
              tracking_candidates.append((idx, frame, test_h, num_features, in_bounds))
              print(f"  Frame {idx}: H=OK, features={num_features}, in_bounds={in_bounds}")
          
          # Keep the first valid H as fallback
          if best_homography is None:
            best_homography = test_h
            best_h_frame = frame
            best_h_idx = idx

  finally:
    cap.release()

  # Select best frame for tracking initialization
  best_frame_for_tracking = None
  best_frame_idx = None
  selected_h = None

  if tracking_candidates:
    # Prefer: in bounds AND enough features (>= MIN_LK_POINTS)
    in_bounds_good = [c for c in tracking_candidates if c[4] and c[3] >= MIN_LK_POINTS]
    if in_bounds_good:
      best = max(in_bounds_good, key=lambda x: x[3])
      best_frame_for_tracking, best_frame_idx, selected_h = best[1], best[0], best[2]
    else:
      good = [c for c in tracking_candidates if c[3] >= MIN_LK_POINTS]
      if good:
        best = max(good, key=lambda x: x[3])
        best_frame_for_tracking, best_frame_idx, selected_h = best[1], best[0], best[2]
      else:
        best = max(tracking_candidates, key=lambda x: x[3])
        best_frame_for_tracking, best_frame_idx, selected_h = best[1], best[0], best[2]
    print(f"  Selected tracking init frame: {best_frame_idx} (features: {best[3]})")

  # Use the selected homography (or fallback)
  if selected_h is not None:
    homography = selected_h
  elif best_homography is not None:
    homography = best_homography
    best_frame_for_tracking = best_h_frame
    best_frame_idx = best_h_idx
    print(f"  No tracking candidates, using fallback H frame: {best_frame_idx}")
  else:
    return CourtHomography()  # No valid H found

  # Initialize tracking on the best frame using ITS homography
  if initialize_tracking and best_frame_for_tracking is not None:
    print(f"  Initializing tracking on frame {best_frame_idx}")
    homography.initialize_tracking(best_frame_for_tracking)

  # Pre-compute homographies for all frames in the window (single sequential pass)
  # This replaces the per-frame update_homography calls in parallel Stage 2 workers.
  if precompute_homographies and initialize_tracking:
    # Determine the range to pre-compute
    if frame_bounds:
      pre_start = max(0, frame_bounds[0])
      pre_end = frame_bounds[1]
    else:
      cap2 = cv2.VideoCapture(video_path)
      if cap2.isOpened():
        total2 = int(cap2.get(cv2.CAP_PROP_FRAME_COUNT))
        cap2.release()
        pre_start = 0
        pre_end = total2 - 1
      else:
        pre_start = 0
        pre_end = 0
    
    if pre_end >= pre_start:
      print(f"  Pre-computing homographies for frames {pre_start}-{pre_end} (stride {homography_stride})...")
      homography.homography_per_frame = homography.precompute_homographies(
          video_path, (pre_start, pre_end), frame_stride=homography_stride
      )
      print(f"  Pre-computed {len(homography.homography_per_frame)} homography matrices")
  else:
    # Ensure attribute exists even when disabled
    homography.homography_per_frame = {}

  return homography


def project_ankles_to_court(
    homography: CourtHomography,
    left_ankle_px: tuple,
    right_ankle_px: tuple,
    explicit_H: Optional[np.ndarray] = None,
) -> Optional[tuple]:
  """Project both ankles to court space and return the mean position.

  Ankles are on the court plane, so they give a stable court-position
  estimate regardless of camera perspective. Returns the average of the two
  ankle projections, or the single available ankle when only one projects.

  If explicit_H is provided, use it instead of the homography's internal H.
  This enables parallel workers to use pre-computed homography matrices.
  """
  H = explicit_H if explicit_H is not None else homography.H
  if H is None:
    return None

  projected = []
  for ankle in (left_ankle_px, right_ankle_px):
    if ankle is None:
      continue
    pt = np.array([[ankle[0], ankle[1], 1.0]], dtype=np.float32).T
    court = (H @ pt).T
    court = court[:, :2] / court[:, 2:]
    projected.append((float(court[0, 0]), float(court[0, 1])))

  if not projected:
    return None
  x_m = sum(p[0] for p in projected) / len(projected)
  y_m = sum(p[1] for p in projected) / len(projected)
  return x_m, y_m
