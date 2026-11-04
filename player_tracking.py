"""
STAGE 3: Offline Multi-Object Tracking & Interpolation

Responsibilities:
1. Run ByteTrack on Stage 2 detections for initial tracklets
2. Forward-backward RTS smoothing / cubic spline interpolation
3. Re-identification (OSNet) for global ID consistency
4. Dual-identity labeling (Player A / Player B)
"""

import cv2
import math
import numpy as np
from bisect import bisect_left
from typing import Any, List, Dict, Optional, Tuple
from collections import defaultdict
from scipy.interpolate import CubicSpline
from scipy.signal import savgol_filter
from scipy.optimize import linear_sum_assignment

from pipeline import (
    Stage2Output, Stage3Output, PlayerTrack, DualIdentityMap,
    PlayerDetection, FrameDetections, PipelineConfig, NEAR_BBOX_AREA
)
from court_homography import CourtHomography
from player_identity import DualIdentityLabeler, get_reidentifier, _proportion_descriptor
from yolo_tracker import (
    YOLOPoseTracker,
    KEYPOINT_NOSE, KEYPOINT_LEFT_SHOULDER, KEYPOINT_RIGHT_SHOULDER,
    KEYPOINT_LEFT_ELBOW, KEYPOINT_RIGHT_ELBOW,
    KEYPOINT_LEFT_WRIST, KEYPOINT_RIGHT_WRIST,
    KEYPOINT_LEFT_HIP, KEYPOINT_RIGHT_HIP,
    KEYPOINT_LEFT_KNEE, KEYPOINT_RIGHT_KNEE,
    KEYPOINT_LEFT_ANKLE, KEYPOINT_RIGHT_ANKLE
)
from biomechanics import calculate_angle, calculate_torsion


def clamp_court_position(
    pos: Tuple[float, float],
    margin: float = 0.0
) -> Tuple[float, float]:
    """Clamp a court-space position to within court bounds with optional margin."""
    x, y = pos
    x = max(-margin, min(13.4 + margin, x))
    y = max(-margin, min(6.1 + margin, y))
    return (x, y)


# =============================================================================
# Kalman Filter for RTS Smoother
# =============================================================================

class KalmanFilter:
    """Constant-velocity Kalman filter for 2D court-space tracking."""
    
    def __init__(self, dt: float = 1.0/30.0, q: float = 0.1, r: float = 1.0):
        """
        dt: time step (seconds)
        q: process noise variance (m^2/s^4)
        r: measurement noise variance (m^2)
        """
        self.dt = dt
        
        # State: [x, y, vx, vy]
        self.x = np.zeros(4)
        self.P = np.eye(4) * 1000  # high initial uncertainty
        
        # State transition
        self.F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])
        
        # Measurement matrix (observe position only)
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ])
        
        # Process noise
        self.Q = np.eye(4) * q
        self.Q[2, 2] = q * dt**2
        self.Q[3, 3] = q * dt**2
        
        # Measurement noise
        self.R = np.eye(2) * r
        
    def predict(self):
        """Predict next state."""
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x[:2]
    
    def update(self, z: np.ndarray):
        """Update with measurement z = [x, y]."""
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P
        return self.x[:2]
    
    def smooth(self, measurements: List[Optional[np.ndarray]]) -> List[Optional[np.ndarray]]:
        """
        RTS smoother: forward pass + backward pass.
        
        Args:
            measurements: List of [x, y] or None for each frame
            
        Returns:
            Smoothed positions for each frame
        """
        n = len(measurements)
        if n == 0:
            return []
        
        # Forward pass (filter)
        filtered_states = []
        filtered_covs = []
        
        for z in measurements:
            if z is not None:
                self.predict()
                self.update(np.array(z))
            else:
                self.predict()
            filtered_states.append(self.x.copy())
            filtered_covs.append(self.P.copy())
        
        # Backward pass (smoother)
        smoothed = [None] * n
        smoothed[-1] = filtered_states[-1][:2]
        
        for k in range(n - 2, -1, -1):
            if filtered_states[k] is None:
                continue
            Pk = filtered_covs[k]
            Pk1 = filtered_covs[k + 1]
            xk = filtered_states[k]
            xk1 = filtered_states[k + 1]
            
            # Gain
            C = Pk @ self.F.T @ np.linalg.inv(Pk1)
            
            # Smoothed state
            xk_smooth = xk + C @ (xk1 - self.F @ xk)
            smoothed[k] = xk_smooth[:2]
        
        return smoothed


# =============================================================================
# Interpolation & Smoothing
# =============================================================================

def interpolate_track_cubic(
    frame_indices: List[int],
    positions: List[Optional[Tuple[float, float]]],
    max_gap: int = 10
) -> List[Optional[Tuple[float, float]]]:
    """
    Interpolate missing positions using cubic spline for gaps 3-10 frames.
    
    Args:
        frame_indices: List of frame indices where positions exist
        positions: List of (x, y) or None at each frame_idx
        max_gap: Maximum gap to interpolate (frames), design spec: 3-10
        
    Returns:
        List of positions for ALL frames (interpolated where missing)
    """
    if not frame_indices:
        return [None] * (max(frame_indices) + 1 if frame_indices else 0)
    
    # Get valid (frame, position) pairs
    valid = [(fi, pos) for fi, pos in zip(frame_indices, positions) if pos is not None]
    if len(valid) < 4:  # Need at least 4 points for cubic spline
        return _linear_interpolate(frame_indices, positions, max_gap)
    
    valid_pos_by_frame = dict(valid)
    valid_frames_sorted = sorted(valid_pos_by_frame.keys())
    
    # Create cubic splines
    cs_x = CubicSpline(
        valid_frames_sorted,
        [valid_pos_by_frame[f][0] for f in valid_frames_sorted],
        bc_type='natural',
    )
    cs_y = CubicSpline(
        valid_frames_sorted,
        [valid_pos_by_frame[f][1] for f in valid_frames_sorted],
        bc_type='natural',
    )
    
    # Evaluate at all frame indices (bisect keeps this O(n log n): the naive
    # per-frame scan over all valid indices is O(n*m) and costs minutes on
    # full-match track lengths).
    result = []
    for fi in frame_indices:
        pos = valid_pos_by_frame.get(fi)
        if pos is not None:
            result.append(pos)
            continue
        idx = bisect_left(valid_frames_sorted, fi)
        gaps = []
        if idx > 0:
            gaps.append(abs(fi - valid_frames_sorted[idx - 1]))
        if idx < len(valid_frames_sorted):
            gaps.append(abs(fi - valid_frames_sorted[idx]))
        if gaps and min(gaps) <= max_gap:
            # Interpolate
            result.append((float(cs_x(fi)), float(cs_y(fi))))
        else:
            result.append(None)
    
    return result


def _linear_interpolate(
    frame_indices: List[int],
    positions: List[Optional[Tuple[float, float]]],
    max_gap: int
) -> List[Optional[Tuple[float, float]]]:
    """Simple linear interpolation for small gaps."""
    result = []
    valid = [(fi, pos) for fi, pos in zip(frame_indices, positions) if pos is not None]
    
    if not valid:
        return [None] * len(frame_indices)
    
    for fi in frame_indices:
        if any(v[0] == fi for v in valid):
            result.append(next(v[1] for v in valid if v[0] == fi))
        else:
            before = [v for v in valid if v[0] < fi]
            after = [v for v in valid if v[0] > fi]
            if before and after:
                bf, bp = before[-1]
                af, ap = after[0]
                if af - bf <= max_gap:
                    t = (fi - bf) / (af - bf)
                    x = bp[0] + t * (ap[0] - bp[0])
                    y = bp[1] + t * (ap[1] - bp[1])
                    result.append((x, y))
                else:
                    result.append(None)
            else:
                result.append(None)
    return result


def smooth_track_savgol(
    positions: List[Optional[Tuple[float, float]]],
    window: int = 7,
    polyorder: int = 2
) -> List[Optional[Tuple[float, float]]]:
    """Apply Savitzky-Golay filter to smooth trajectory."""
    valid_idx = [i for i, p in enumerate(positions) if p is not None]
    if len(valid_idx) < window:
        return positions
    
    x_vals = [positions[i][0] for i in valid_idx]
    y_vals = [positions[i][1] for i in valid_idx]
    
    x_smooth = savgol_filter(x_vals, window, polyorder)
    y_smooth = savgol_filter(y_vals, window, polyorder)
    
    result = positions.copy()
    for idx, i in enumerate(valid_idx):
        result[i] = (float(x_smooth[idx]), float(y_smooth[idx]))
    return result


def rts_smooth_track(
    positions: List[Optional[Tuple[float, float]]],
    fps: float = 30.0,
    process_noise: float = 0.1,
    meas_noise: float = 0.5
) -> List[Optional[Tuple[float, float]]]:
    """
    Apply RTS (Rauch-Tung-Striebel) smoother for forward-backward Kalman smoothing.
    
    This provides optimal smoothing for constant-velocity model.
    """
    n = len(positions)
    if n == 0:
        return []
    
    # Build measurement list (None for missing)
    measurements = []
    for p in positions:
        if p is not None:
            measurements.append(np.array(p))
        else:
            measurements.append(None)
    
    kf = KalmanFilter(dt=1.0/fps, q=process_noise, r=meas_noise)
    smoothed = kf.smooth(measurements)
    
    # Convert back to list of tuples
    result = []
    for s in smoothed:
        if s is not None:
            result.append((float(s[0]), float(s[1])))
        else:
            result.append(None)
    return result




# =============================================================================
# Main Tracking Function
# =============================================================================

# Despiking thresholds. A real per-frame court displacement stays well under
# 1 m (an elite 9 m/s burst is 0.3 m/frame at 30 fps), while homography jitter
# produces multi-metre single-frame spikes that snap back within a few frames.
# A windowed-median test rejects those spikes without touching real motion.
DESPIKE_WINDOW_RADIUS = 5
DESPIKE_MAX_DEV_M = 0.35

# Same-person fragment splice: detector dropouts split one physical player
# into consecutive fragments. Fragments closer in time than MERGE_MAX_GAP_FRAMES
# with an almost unchanged seam position belong to the same player.
MERGE_MAX_GAP_FRAMES = 240
MERGE_MAX_JUMP_M = 1.0


def despike_track_positions(
    positions: List[Optional[Tuple[float, float]]],
    window_radius: int = DESPIKE_WINDOW_RADIUS,
    max_dev_m: float = DESPIKE_MAX_DEV_M,
) -> List[Optional[Tuple[float, float]]]:
    """Replace court positions that jump far from their local median.

    Projection spikes are single-frame outliers (position jumps then returns);
    a windowed-median test flags and repairs them. For symmetric windows even
    monotonic motion keeps the local median near the current value, so real
    bursts are preserved.
    """
    n = len(positions)
    despiked = list(positions)
    for i, pos in enumerate(positions):
        if pos is None:
            continue
        neighbors = []
        for j in range(max(0, i - window_radius), min(n, i + window_radius + 1)):
            if j != i and positions[j] is not None:
                neighbors.append(positions[j])
        if len(neighbors) < 3:
            continue
        median_x = float(np.median([p[0] for p in neighbors]))
        median_y = float(np.median([p[1] for p in neighbors]))
        if math.hypot(pos[0] - median_x, pos[1] - median_y) > max_dev_m:
            despiked[i] = (median_x, median_y)
    return despiked


def merge_fragment_histories(
    tracks_history: Dict[int, List[Tuple[int, PlayerDetection]]],
    max_gap_frames: int = MERGE_MAX_GAP_FRAMES,
    max_jump_m: float = MERGE_MAX_JUMP_M,
) -> Dict[int, List[Tuple[int, PlayerDetection]]]:
    """Merge sequential fragment histories of the same physical player.

    Greedy chronological splice: a fragment is appended onto the previous one
    when its start follows within max_gap_frames and the seam position is
    nearly unchanged (a walking player cannot move far during the dropout).
    Returns a new dict keyed by the earliest fragment's track id.
    """
    if len(tracks_history) < 2:
        return dict(tracks_history)

    fragments: List[Tuple[int, List[Tuple[int, PlayerDetection]]]] = []
    for tid, history in tracks_history.items():
        if history:
            fragments.append((tid, sorted(history, key=lambda entry: entry[0])))
    fragments.sort(key=lambda frag: frag[1][0][0])

    merged: List[Tuple[int, List[Tuple[int, PlayerDetection]]]] = []
    for tid, history in fragments:
        if merged:
            base_tid, base_history = merged[-1]
            base_end_frame = base_history[-1][0]
            base_last_det = base_history[-1][1]
            first_frame, first_det = history[0]
            gap = first_frame - base_end_frame
            seam = None
            if (
                base_last_det.court_pos is not None
                and first_det.court_pos is not None
            ):
                seam = math.hypot(
                    base_last_det.court_pos[0] - first_det.court_pos[0],
                    base_last_det.court_pos[1] - first_det.court_pos[1],
                )
            if 0 <= gap <= max_gap_frames and seam is not None and seam <= max_jump_m:
                base_history.extend(history)
                continue
        merged.append((tid, list(history)))

    if len(merged) == len(fragments):
        return dict(tracks_history)
    return {tid: sorted(history, key=lambda entry: entry[0]) for tid, history in merged}


def cluster_two_identities(
    track_avg_emb: Dict[int, np.ndarray],
    first_frame_by_track: Dict[int, int],
    max_rounds: int = 10,
) -> Optional[Dict[int, str]]:
    """Deterministic two-cluster identity assignment from OSNet embeddings.

    Used when no picker seeds exist: the two most-dissimilar fragments seed
    the clusters, assignment iterates to a stable 2-means state, and the
    cluster whose member appears earliest in the video becomes Player A.
    Fragments of the same physical player share one identity.
    """
    track_ids = sorted(track_avg_emb.keys())
    if len(track_ids) < 2:
        return None

    base_id = track_ids[0]
    similarities = {
        tid: float(np.dot(track_avg_emb[base_id], track_avg_emb[tid]))
        for tid in track_ids
    }
    other_id = min(track_ids, key=lambda tid: similarities[tid])
    if other_id == base_id or similarities[other_id] >= 0.95:
        return None  # anchor embeddings indistinguishable; keep unlabelled

    centroid_a = track_avg_emb[base_id]
    centroid_b = track_avg_emb[other_id]
    assignment: Dict[int, int] = {tid: 0 for tid in track_ids}
    for _ in range(max_rounds):
        assignment = {
            tid: (
                0
                if float(np.dot(track_avg_emb[tid], centroid_a))
                >= float(np.dot(track_avg_emb[tid], centroid_b))
                else 1
            )
            for tid in track_ids
        }
        members_a = [track_avg_emb[t] for t in track_ids if assignment[t] == 0]
        members_b = [track_avg_emb[t] for t in track_ids if assignment[t] == 1]
        if not members_a or not members_b:
            break  # degenerate cluster; keep current assignment
        new_a = np.mean(members_a, axis=0)
        new_b = np.mean(members_b, axis=0)
        new_a = new_a / np.linalg.norm(new_a)
        new_b = new_b / np.linalg.norm(new_b)
        if np.allclose(new_a, centroid_a) and np.allclose(new_b, centroid_b):
            break
        centroid_a, centroid_b = new_a, new_b

    def _cluster_first_frame(cluster: int) -> int:
        frames = [
            first_frame_by_track.get(tid, 1 << 30)
            for tid in track_ids if assignment[tid] == cluster
        ]
        return min(frames) if frames else 1 << 30

    a_is_cluster0 = _cluster_first_frame(0) <= _cluster_first_frame(1)

    track_id_to_label: Dict[int, str] = {}
    for tid in track_ids:
        is_cluster0 = assignment[tid] == 0
        if (is_cluster0 and a_is_cluster0) or (not is_cluster0 and not a_is_cluster0):
            track_id_to_label[tid] = "A"
        else:
            track_id_to_label[tid] = "B"
    return track_id_to_label


def merge_player_fragments(
    tracks_by_id: Dict[int, PlayerTrack],
    member_ids: List[int],
) -> int:
    """Merge PlayerTrack fragments of one physical player into the strongest.

    Members sharing an identity label are combined frame by frame: each frame
    comes from the fragment with the most raw detections first. The base
    track's arrays are updated in place; returns its id.
    """
    ordered = sorted(
        member_ids,
        key=lambda tid: int(tracks_by_id[tid].frames_seen or 0),
        reverse=True,
    )
    base_tid = ordered[0]
    base = tracks_by_id[base_tid]
    n = len(base.positions or [])

    merged: Dict[str, List[Any]] = {}
    for field in ("positions", "bboxes_px", "keypoints", "confs"):
        arrays = [getattr(tracks_by_id[tid], field) or [] for tid in ordered]
        row: List[Any] = []
        for i in range(n):
            cell = None
            for arr in arrays:
                if i < len(arr) and arr[i]:
                    cell = arr[i]
                    break
            row.append(cell)
        merged[field] = row

    for field, row in merged.items():
        setattr(base, field, row)
    return base_tid


def run_player_tracking(
    stage2_output: Stage2Output,
    homography: CourtHomography,
    video_path: str,
    player_seed: Optional[Dict] = None,
    opponent_seed: Optional[Dict] = None,
    config: Optional[PipelineConfig] = None,
    precomputed_dual_identity: Optional[Any] = None,
    identity_labeler: Optional[Any] = None,
) -> Stage3Output:
    """
    Run offline tracking on Stage 2 detections.
    
    Pipeline:
    1. Use Stage 2 detections directly (no re-running YOLO)
    2. ByteTrack-style association on court-space positions
    3. Global ID assignment via OSNet embeddings
    4. RTS smoothing + cubic spline interpolation
    5. Dual-identity labeling (Player A/B)
    """
    if config is None:
        from pipeline import PipelineConfig
        config = PipelineConfig()
    
    frame_detections = stage2_output.frame_detections
    if not frame_detections:
        return Stage3Output()
    
    fps = stage2_output.fps
    video_width = stage2_output.video_width
    video_height = stage2_output.video_height
    
    # Extract frame range
    start_frame = frame_detections[0].frame_idx
    end_frame = frame_detections[-1].frame_idx
    num_frames = end_frame - start_frame + 1
    frame_indices = list(range(start_frame, end_frame + 1))
    all_frame_indices = list(range(start_frame, end_frame + 1))
    frame_idx_to_dets = {fd.frame_idx: fd.detections for fd in frame_detections}
    
    print(f"  Tracking {num_frames} frames at {fps:.1f} fps")
    
    # Build frame_idx -> detections map from Stage 2
    
    # Dual identity labeler
    labeler = None
    if player_seed or opponent_seed:
        labeler = DualIdentityLabeler(player_seed, opponent_seed)
    
    # Build initial tracklets using simple IoU association on court positions
    track_history: Dict[int, List[Tuple[int, PlayerDetection]]] = defaultdict(list)
    next_track_id = 0
    track_embeddings: Dict[int, np.ndarray] = {}  # track_id -> OSNet embedding
    
    # Re-ID model
    reid = get_reidentifier()
    
    # Process each frame using Stage 2 detections (no re-running YOLO)
    for frame_idx in all_frame_indices:
        stage2_dets = frame_idx_to_dets.get(frame_idx, [])
        
        # Update homography for this frame
        # Note: We need the frame image for homography update
        # For now, homography was already updated in Stage 2
        pass  # Homography was updated in Stage 2
        
        dets = stage2_dets
        if not dets:
            continue
        
        # Filter detections: only keep those with valid court positions within bounds
        valid_dets = []
        for det in dets:
            if det.court_pos is not None:
                x, y = det.court_pos
                if -0.5 <= x <= 13.9 and -0.5 <= y <= 6.6:
                    valid_dets.append(det)
        
        dets = valid_dets
        if not dets:
            continue
        
        # Filter existing tracks: only keep those with valid last known positions
        active_tracks = {}
        for tid, hist in track_history.items():
            if hist and hist[-1][1].court_pos is not None:
                x, y = hist[-1][1].court_pos
                if -0.5 <= x <= 13.9 and -0.5 <= y <= 6.6:
                    active_tracks[tid] = hist[-1][1]
        
        # Build cost matrix: track -> detection IoU on court positions
        track_ids = list(active_tracks.keys())
        det_ids = list(range(len(dets)))
        
        matched_tracks = set()
        matched_dets = set()
        
        if track_ids and det_ids:
            cost_matrix = np.zeros((len(track_ids), len(det_ids)))
            for i, tid in enumerate(track_ids):
                track_pos = active_tracks[tid].court_pos
                for j, det in enumerate(dets):
                    if det.court_pos is not None:
                        dist = np.hypot(track_pos[0] - det.court_pos[0], track_pos[1] - det.court_pos[1])
                        cost_matrix[i, j] = dist
                    else:
                        cost_matrix[i, j] = 100.0  # Large cost for missing pos
            
            # Hungarian assignment
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            
            matched_tracks = set()
            matched_dets = set()
            for i, j in zip(row_ind, col_ind):
                if cost_matrix[i, j] < 2.0:  # 2m threshold
                    tid = track_ids[i]
                    det = dets[det_ids[j]]
                    track_history[tid].append((frame_idx, det))
                    matched_tracks.add(tid)
                    matched_dets.add(det_ids[j])
        
        # Unmatched detections -> new tracks (always runs, even when no active tracks)
        for j in range(len(dets)):
            if j not in matched_dets:
                det = dets[j]
                track_history[next_track_id].append((frame_idx, det))
                next_track_id += 1
    
    # =====================================================================
    # OSNet Re-ID: Extract embeddings and assign global IDs
    # (skipped in fast mode: the greedy court-space association above keeps
    # IDs consistent within spans, and fragment merging bridges the gaps)
    # =====================================================================
    track_id_to_label = {}
    track_embeddings: Dict[int, List[np.ndarray]] = {}
    reid_enabled = bool(getattr(config, "use_reid", False))

    if reid_enabled:
        cap = cv2.VideoCapture(video_path)
        # Extract embeddings for each track
        for track_id, history in track_history.items():
            if not history:
                continue
            
            # Sample frames from track to build embedding gallery
            embeddings = []
            for frame_idx, det in history:
                if len(embeddings) >= 8:  # Max 8 embeddings per track
                    break
                
                # Need to extract crop from video frame
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                if not ret:
                    continue
                
                x, y, w, h = det.bbox_px
                x0, y0 = max(0, int(x)), max(0, int(y))
                x1, y1 = min(int(x + w), frame.shape[1]), min(int(y + h), frame.shape[0])
                if x1 - x0 < 10 or y1 - y0 < 10:
                    continue
                
                crop = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
                
                # Get OSNet embedding
                reid_model = get_reidentifier()
                if reid_model:
                    emb = reid_model.embed_crop(crop)
                    if emb is not None:
                        embeddings.append(emb)
            
            if embeddings:
                track_embeddings[track_id] = embeddings
            
        
        cap.release()
    else:
        print("  Re-ID skipped (use_reid=False); identity built from continuity")
    
    
    # =====================================================================
    # Global ID Assignment: Merge tracks that are same person (OSNet)
    # =====================================================================
    track_ids = list(track_history.keys())
    track_id_map = {}  # old_id -> global_id
    
    # Filter out tracks with no embeddings or too few detections
    valid_track_ids = []
    for tid in track_history:
        if tid in track_embeddings and len(track_embeddings[tid]) > 0:
            if len(track_history[tid]) >= 5:  # Minimum 5 detections
                valid_track_ids.append(tid)
    
    track_ids = valid_track_ids
    track_id_map = {}  # old_id -> global_id
    
    
    if len(track_ids) > 1:
        # Build similarity matrix
        sim_matrix = np.zeros((len(track_ids), len(track_ids)))
        for i, tid1 in enumerate(track_ids):
            for j, tid2 in enumerate(track_ids):
                if i == j:
                    sim_matrix[i, j] = 1.0
                elif tid1 in track_embeddings and tid2 in track_embeddings:
                    # Average similarity across all embedding pairs
                    sims = []
                    for e1 in track_embeddings[tid1]:
                        for e2 in track_embeddings[tid2]:
                            sim = float(np.dot(e1, e2))
                            sims.append(sim)
                    if sims:
                        sim_matrix[i, j] = np.mean(sims)
        
        
        # Improved clustering: only merge tracks with non-overlapping time spans
        global_id = 0
        assigned = set()
        for i, tid in enumerate(track_ids):
            if tid in assigned:
                continue
            
            # Find all tracks similar to this one with non-overlapping time spans
            cluster = [tid]
            tid_history = track_history[tid]
            tid_start = min(f for f, _ in tid_history)
            tid_end = max(f for f, _ in tid_history)
            
            for j, tid2 in enumerate(track_ids):
                if tid2 in assigned or tid2 == tid:
                    continue
                
                # Check time overlap
                tid2_history = track_history[tid2]
                tid2_start = min(f for f, _ in tid2_history)
                tid2_end = max(f for f, _ in tid2_history)
                
                # Only merge if time spans don't overlap significantly AND similarity is high
                time_overlap = max(0, min(tid_end, tid2_end) - max(tid_start, tid2_start))
                track_duration = max(tid_end - tid_start, tid2_end - tid2_start)
                
                if time_overlap < track_duration * 0.3 and sim_matrix[i, j] >= 0.65:  # Higher threshold, low time overlap
                    cluster.append(tid2)
                    assigned.add(tid2)
            
            for t in cluster:
                track_id_map[t] = global_id
                assigned.add(t)
            global_id += 1
    
    
    # Apply global ID mapping - clamp invalid positions instead of discarding tracks
    final_tracks = {}
    for old_tid, history in track_history.items():
        global_tid = track_id_map.get(old_tid, old_tid)
        
        # Clamp any invalid positions to court bounds instead of discarding track
        clamped_history = []
        for frame_idx, det in history:
            if det.court_pos is not None:
                x, y = det.court_pos
                # Clamp to court bounds with margin
                x = max(-0.5, min(13.9, x))
                y = max(-0.5, min(6.6, y))
                # Create new detection with clamped position
                from copy import deepcopy
                new_det = deepcopy(det)
                new_det.court_pos = (x, y)
                clamped_history.append((frame_idx, new_det))
            else:
                clamped_history.append((frame_idx, det))
        
        global_tid = track_id_map.get(old_tid, old_tid)
        if global_tid not in final_tracks:
            final_tracks[global_tid] = []
        final_tracks[global_tid].extend(clamped_history)
    
    # Merge sequential same-person fragments (detector dropouts) so that the
    # same physical player does not count as several tracks downstream.
    final_tracks = merge_fragment_histories(final_tracks)
    
    # Build tracks with interpolation + RTS smoothing
    # =====================================================================
    tracks: Dict[int, PlayerTrack] = {}
    frame_indices = list(range(start_frame, end_frame + 1))
    
    # Re-initialize labeler for consistent labeling
    # (when the pipeline already observed the labeler inside Stage 2's decode
    # loop, skip rebuilding and re-reading the video here entirely; the
    # labeler instance still arrives so its honesty summary can print)
    if identity_labeler is not None and precomputed_dual_identity is not None:
        labeler = identity_labeler
    else:
        labeler = None
        if player_seed or opponent_seed:
            labeler = DualIdentityLabeler(player_seed, opponent_seed)
    
    for track_id, history in final_tracks.items():
        if not history:
            continue
        
        
        # Create position array for all frames
        pos_array: List[Optional[Tuple[float, float]]] = [None] * num_frames
        bbox_array: List[Optional[Tuple[float, float, float, float]]] = [None] * num_frames
        kpt_array: List[Optional[List]] = [None] * num_frames
        conf_array: List[float] = [0.0] * num_frames
        
        for frame_idx, det in history:
            local_idx = frame_idx - start_frame
            if 0 <= local_idx < num_frames:
                pos_array[local_idx] = det.court_pos
                bbox_array[local_idx] = det.bbox_px
                kpt_array[local_idx] = det.keypoints
                conf_array[local_idx] = det.conf
        
        # Interpolate missing positions (cubic spline for gaps 3-10)
        pos_array = interpolate_track_cubic(
            frame_indices, pos_array, max_gap=config.interpolation_max_gap
        )
        
        # RTS smoothing (forward-backward Kalman)
        pos_array = rts_smooth_track(pos_array, fps=fps)
        
        # Clamp positions to court bounds after RTS smoothing
        pos_array = [clamp_court_position(p) if p is not None else None for p in pos_array]
        
        # Remove projection spikes before Savitzky-Golay smoothing (otherwise
        # the spike is smeared into neighbouring frames instead of removed).
        pos_array = despike_track_positions(pos_array)
        
        # Optional: Additional Savitzky-Golay smoothing
        pos_array = smooth_track_savgol(pos_array)
        
        # Clamp again after Savitzky-Golay smoothing
        pos_array = [clamp_court_position(p) if p is not None else None for p in pos_array]
        
        # Count tracked/seen
        frames_tracked = sum(1 for p in pos_array if p is not None)
        frames_seen = sum(1 for h in history if h[1].court_pos is not None)
        
        # Compute biomechanics per frame
        elbow_angles = []
        torsion_angles = []
        for frame_idx, det in history:
            if det.keypoints and len(det.keypoints) >= 17:
                kp = det.keypoints
                try:
                    elbow = calculate_angle(
                        (kp[KEYPOINT_RIGHT_SHOULDER].x, kp[KEYPOINT_RIGHT_SHOULDER].y),
                        (kp[KEYPOINT_RIGHT_ELBOW].x, kp[KEYPOINT_RIGHT_ELBOW].y),
                        (kp[KEYPOINT_RIGHT_WRIST].x, kp[KEYPOINT_RIGHT_WRIST].y),
                    )
                    torsion = calculate_torsion(
                        (kp[KEYPOINT_LEFT_HIP].x, kp[KEYPOINT_LEFT_HIP].y),
                        (kp[KEYPOINT_RIGHT_HIP].x, kp[KEYPOINT_RIGHT_HIP].y),
                        (kp[KEYPOINT_LEFT_SHOULDER].x, kp[KEYPOINT_LEFT_SHOULDER].y),
                        (kp[KEYPOINT_RIGHT_SHOULDER].x, kp[KEYPOINT_RIGHT_SHOULDER].y),
                    )
                    elbow_angles.append(elbow)
                    torsion_angles.append(torsion)
                except (IndexError, TypeError):
                    pass
        
        track = PlayerTrack(
            track_id=track_id,
            positions=pos_array,
            bboxes_px=bbox_array,
            keypoints=kpt_array,
            confs=conf_array,
            frames_tracked=frames_tracked,
            frames_seen=frames_seen,
            coverage_ratio=min(1.0, frames_seen / num_frames) if num_frames else 0.0,
        )
        # Filter out tracks with too few actual detections (not interpolated)
        if frames_seen >= 5:  # Minimum 5 actual detections
            tracks[track_id] = track
        # else: track has too few detections, skip it
    # =====================================================================
    # =====================================================================
    # Dual Identity Labeling (Player A / Player B)
    # =====================================================================
    track_id_to_label = {}
    dual_labels = DualIdentityMap()
    
    # Seed-anchored spatial identity: a picker seed names one physical
    # person at one timestamp; any track overlapping that box there is that
    # identity — no appearance model needed, and fragments of the same
    # person (both overlap the seed) collapse into one label for merging.
    for label, seed in (("A", player_seed), ("B", opponent_seed)):
        if not seed:
            continue
        seed_bbox = seed.get("bbox") or seed.get("bbox_px")
        if not seed_bbox:
            continue
        seed_frame = seed.get("frame_number")
        if seed_frame is None:
            continue
        sx, sy, sw, sh = seed_bbox
        for tid, history in final_tracks.items():
            if tid in track_id_to_label:
                continue
            for frame_idx, det in history:
                if abs(frame_idx - seed_frame) > 15:
                    continue
                x, y, w, h = det.bbox_px
                ix1 = max(sx, x)
                iy1 = max(sy, y)
                ix2 = min(sx + sw, x + w)
                iy2 = min(sy + sh, y + h)
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                union = sw * sh + w * h - inter
                if union > 0 and inter / union > 0.3:
                    track_id_to_label[tid] = label
                    break
    
    # PRIMARY: Global track clustering by OSNet embeddings
    # Cluster all tracks into 2 groups (Player A, Player B) using their average embeddings
    # This works across set boundaries because embeddings are identity-based
    reid = get_reidentifier()
    seed_a_emb = player_seed.get("embedding") if player_seed else None
    seed_b_emb = opponent_seed.get("embedding") if opponent_seed else None
    
    # Compute average embedding for each track
    track_avg_emb = {}
    for track_id, history in final_tracks.items():
        if track_id not in track_embeddings or not track_embeddings[track_id]:
            continue
        embeddings = track_embeddings[track_id]
        if embeddings:
            avg_emb = np.mean(embeddings, axis=0)
            avg_emb = avg_emb / np.linalg.norm(avg_emb)
            track_avg_emb[track_id] = avg_emb
    
    # Seedless mode: deterministic two-mean embedding clustering so that
    # fragments of the same physical player receive one shared identity.
    if seed_a_emb is None and seed_b_emb is None and len(track_avg_emb) >= 2:
        first_frame_by_track = {
            tid: history[0][0]
            for tid, history in final_tracks.items() if history
        }
        identity_labels = cluster_two_identities(track_avg_emb, first_frame_by_track)
        if identity_labels:
            for tid, label in identity_labels.items():
                # Seed-anchored labels win over embedding clusters.
                track_id_to_label.setdefault(tid, label)
    
    
    # Cluster tracks into 2 groups using k-means on embeddings
    if len(track_avg_emb) >= 2 and seed_a_emb is not None and seed_b_emb is not None:
        try:
            from sklearn.cluster import KMeans
            
            track_ids = list(track_avg_emb.keys())
            embeddings_array = np.array([track_avg_emb[tid] for tid in track_ids])
            
            # K-means with 2 clusters
            kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
            cluster_labels = kmeans.fit_predict(embeddings_array)
            
            # Assign cluster 0 -> seed A, cluster 1 -> seed B based on centroid similarity
            cluster_centers = kmeans.cluster_centers_
            seed_a_norm = seed_a_emb / np.linalg.norm(seed_a_emb)
            seed_b_norm = seed_b_emb / np.linalg.norm(seed_b_emb)
            
            sim_0_to_a = float(np.dot(cluster_centers[0], seed_a_norm))
            sim_0_to_b = float(np.dot(cluster_centers[0], seed_b_norm))
            sim_1_to_a = float(np.dot(cluster_centers[1], seed_a_norm))
            sim_1_to_b = float(np.dot(cluster_centers[1], seed_b_norm))
            
            # Determine which cluster is A and which is B
            # Cluster with higher similarity to seed A gets label A
            if sim_0_to_a > sim_0_to_b:
                cluster_to_label = {0: "A", 1: "B"}
            else:
                cluster_to_label = {0: "B", 1: "A"}
            
            for i, tid in enumerate(track_ids):
                if tid not in track_id_to_label:
                    track_id_to_label[tid] = cluster_to_label[cluster_labels[i]]
            
        except ImportError:
            pass
    
    # Fallback: assign each track to closer seed
    if seed_a_emb is not None and seed_b_emb is not None:
        seed_a_norm = seed_a_emb / np.linalg.norm(seed_a_emb)
        seed_b_norm = seed_b_emb / np.linalg.norm(seed_b_emb)
        
        for track_id, avg_emb in track_avg_emb.items():
            if track_id in track_id_to_label:
                continue
            sim_a = float(np.dot(avg_emb, seed_a_norm))
            sim_b = float(np.dot(avg_emb, seed_b_norm))
            if sim_a > sim_b:
                track_id_to_label[track_id] = "A"
            else:
                track_id_to_label[track_id] = "B"
        
    elif seed_a_emb is not None:
        seed_a_norm = seed_a_emb / np.linalg.norm(seed_a_emb)
        for track_id, avg_emb in track_avg_emb.items():
            if track_id in track_id_to_label:
                continue
            sim_a = float(np.dot(avg_emb, seed_a_norm))
            if sim_a > 0.5:
                track_id_to_label[track_id] = "A"
    elif seed_b_emb is not None:
        seed_b_norm = seed_b_emb / np.linalg.norm(seed_b_emb)
        for track_id, avg_emb in track_avg_emb.items():
            if track_id in track_id_to_label:
                continue
            sim_b = float(np.dot(avg_emb, seed_b_norm))
            if sim_b > 0.5:
                track_id_to_label[track_id] = "B"
    
    
    # SECONDARY: Dual-identity labels — per-frame A/B evidence. The fast
    # pipeline observed the labeler inside Stage 2's decode loop and ships
    # the map here precomputed; the legacy seek loop (tests, direct runs)
    # stays as fallback. Per-frame counts then verify track labels that
    # OSNet produced and CREATE labels for tracks no embedding reached.
    dual_labels = DualIdentityMap()
    if precomputed_dual_identity is not None:
        dual_labels = precomputed_dual_identity
    elif labeler and labeler.functional:
        cap = cv2.VideoCapture(video_path)
        for frame_idx in all_frame_indices:
            dets = frame_idx_to_dets.get(frame_idx, [])
            if not dets:
                # Without detections observe() records nothing; skip the
                # expensive decode entirely.
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                continue
            
            players = []
            for det in dets:
                players.append({
                    "bbox_px": det.bbox_px,
                    "conf": det.conf,
                    "keypoints_px": [(kp.x, kp.y) for kp in det.keypoints],
                    "keypoint_conf": [kp.conf for kp in det.keypoints],
                })
            
            labels = labeler.observe(players, frame)
            # Record this frame's A/B assignment (bbox_px + honest per-label
            # verified flag) so the app bridge can render annotation overlays
            # and telemetry can measure how much labelling was confident.
            if labels:
                dual_labels.labels[frame_idx] = labels
        cap.release()
    
    # Verify/create track labels from the per-frame dual-identity counts.
    track_a_counts = defaultdict(int)
    track_b_counts = defaultdict(int)
    if dual_labels.labels and (
        precomputed_dual_identity is not None
        or (labeler and labeler.functional)
    ):
        for frame_idx, frame_labels in dual_labels.labels.items():
            for label, entry in frame_labels.items():
                # Find matching track by bbox IoU (smoothed bboxes)
                best_tid = None
                best_iou = 0
                entry_bbox = entry["bbox_px"]
                ex1, ey1 = entry_bbox[0], entry_bbox[1]
                ex2, ey2 = entry_bbox[0] + entry_bbox[2], entry_bbox[1] + entry_bbox[3]
                
                frame_offset = frame_idx - start_frame
                if 0 <= frame_offset < len(next(iter(tracks.values())).bboxes_px) if tracks else False:
                    for tid, track in tracks.items():
                        if frame_offset < len(track.bboxes_px):
                            track_bbox = track.bboxes_px[frame_offset]
                            if track_bbox is not None:
                                tx1, ty1 = track_bbox[0], track_bbox[1]
                                tx2, ty2 = track_bbox[0] + track_bbox[2], track_bbox[1] + track_bbox[3]
                                ix1 = max(ex1, tx1)
                                iy1 = max(ey1, ty1)
                                ix2 = min(ex2, tx2)
                                iy2 = min(ey2, ty2)
                                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                                union = (ex2 - ex1) * (ey2 - ey1) + (tx2 - tx1) * (ty2 - ty1) - inter
                                iou = inter / union if union > 0 else 0
                                if iou > best_iou:
                                    best_iou = iou
                                    best_tid = tid
                
                # Fallback: raw history
                if best_tid is None:
                    for tid, history in final_tracks.items():
                        for f_idx, det in history:
                            if f_idx == frame_idx:
                                bx1, by1, bw1, bh1 = entry["bbox_px"]
                                bx2, by2, bw2, bh2 = det.bbox_px
                                ix1 = max(bx1, bx2)
                                iy1 = max(by1, by2)
                                ix2 = min(bx1 + bw1, bx2 + bw2)
                                iy2 = min(by1 + bh1, by2 + bh2)
                                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                                union = bw1 * bh1 + bw2 * bh2 - inter
                                iou = inter / union if union > 0 else 0
                                if iou > best_iou:
                                    best_iou = iou
                                    best_tid = tid
                
                if best_tid is not None:
                    if label == "A":
                        track_a_counts[best_tid] += 1
                    elif label == "B":
                        track_b_counts[best_tid] += 1
        
        # Use labeler to verify primary assignments (only for tracks already
        # labeled), and create labels for tracks no embedding reached (fast
        # mode skips OSNet; the labeler's appearance+continuity votes are
        # then the best identity evidence available).
        for tid in tracks:
            a_count = track_a_counts[tid]
            b_count = track_b_counts[tid]
            total_votes = a_count + b_count
            if total_votes == 0:
                continue
            dominant = max(a_count, b_count)
            if dominant < 4 or dominant / total_votes < 0.75:
                # Weak or contested evidence: no identity claim (a track the
                # labeler barely claims must not inherit a strong identity).
                continue
            if tid in track_id_to_label and track_id_to_label[tid] == ("A" if a_count > b_count else "B"):
                continue
            track_id_to_label[tid] = "A" if a_count > b_count else "B"
    
    # MERGE TRACKS: combine fragments sharing an assigned label into one
    # physical-player track frame by frame. Even runs without picker seeds now
    # produce one track per physical identity when embeddings allowed labelling.
    label_to_tracks = defaultdict(list)
    for tid, label in track_id_to_label.items():
        if tid in tracks:  # ignore labels for fragments that were dropped
            label_to_tracks[label].append(tid)
    
    merged_tracks = {}
    merged_track_id_to_label = {}
    merged_track_map = {}
    
    for label, tids in label_to_tracks.items():
        if not tids:
            continue
        base_tid = merge_player_fragments(tracks, tids)
        seen_frames: set = set()
        for tid in tids:
            merged_track_map[tid] = base_tid
            seen_frames.update(frame for frame, _ in final_tracks.get(tid, ()))
        merged_track = tracks[base_tid]
        merged_track.frames_seen = len(seen_frames)
        merged_track.frames_tracked = sum(
            1 for pos in (merged_track.positions or []) if pos is not None
        )
        merged_track.coverage_ratio = (
            min(1.0, merged_track.frames_seen / num_frames) if num_frames else 0.0
        )
        merged_tracks[base_tid] = merged_track
        merged_track_id_to_label[base_tid] = label
    
    if merged_tracks:
        # Keep unlabelled tracks; replace labelled fragments by their merge.
        unlabeled_tracks = {
            tid: track for tid, track in tracks.items()
            if tid not in merged_track_map
        }
        tracks = {**unlabeled_tracks, **merged_tracks}
        track_id_to_label = merged_track_id_to_label
    
    # Update final_tracks for any remaining logic
    final_tracks = tracks
    
    # FINAL FALLBACK: Only if labeler AND embeddings both failed
    # Assign by court position but ONLY within the first set (first third of
    # frames) to avoid side-switch confusion. Small fragments are excluded:
    # a 40-frame spurious fragment carries no honest court side and would
    # otherwise steal a label from the players we can actually see.
    # Single-player picks skip this: the fallback would fabricate an "opponent"
    # label for bystander tracks the user never chose.
    seed_anchored_player = bool(player_seed) and (
        (player_seed.get("bbox") or player_seed.get("bbox_px")) is not None
        and player_seed.get("frame_number") is not None
    )
    unassigned = [tid for tid in tracks if tid not in track_id_to_label]
    if unassigned and not (seed_anchored_player and not opponent_seed):
        # Compute average court x position using ONLY first set frames (first third)
        # positions array is indexed by frame offset from start_frame
        min_seen_frames = max(12, int(0.04 * num_frames))
        first_set_frame_count = max(1, len(all_frame_indices) // 3)
        eligible = {}
        avg_x = {}
        for tid, track in tracks.items():
            if tid in track_id_to_label:
                continue
            if track.frames_seen < min_seen_frames:
                continue
            # Only use frames from first set (first third of positions array)
            valid_x = []
            for pos in track.positions[:first_set_frame_count]:
                if pos is not None:
                    valid_x.append(pos[0])
            if valid_x:
                avg_x[tid] = np.mean(valid_x)
                eligible[tid] = track.frames_seen
        
        if len(avg_x) >= 2:
            # Watched-player semantics: the track we can mostly see becomes A
            # (the best data drives the coach); coverage ties break by court
            # side for determinism. Remaining eligible tracks keep the legacy
            # "everything else is B" merge behaviour (fragment-safe).
            sorted_tids = sorted(
                avg_x.keys(),
                key=lambda k: (-eligible[k], avg_x[k]),
            )
            for i, tid in enumerate(sorted_tids):
                if tid not in track_id_to_label:
                    track_id_to_label[tid] = "A" if i == 0 else "B"
        elif len(avg_x) == 1:
            track_id_to_label[list(avg_x.keys())[0]] = "A"
    
    # Seed-anchored honesty: tracks that no seed claimed and that carry too
    # little data to be a real player (spurious fragments, bystanders with a
    # few frames) would pollute per-player telemetry — drop them. A real
    # opponent that the picker missed still has substantial coverage and
    # stays, just unlabelled.
    if player_seed:
        labeled_tracks = {
            tid: track for tid, track in tracks.items()
            if track_id_to_label.get(tid)
        }
        unlabeled_tracks = {
            tid: track for tid, track in tracks.items()
            if tid not in labeled_tracks
        }
        min_keep_seen = max(60, int(0.05 * num_frames))
        keep_tracks = dict(labeled_tracks)
        keep_tracks.update({
            tid: track for tid, track in unlabeled_tracks.items()
            if track.frames_seen >= min_keep_seen
        })
        if labeled_tracks and len(keep_tracks) < len(tracks):
            dropped = len(tracks) - len(keep_tracks)
            tracks = keep_tracks
            print(
                f"  Dropped {dropped} junk track(s) "
                "(no seed claim and too few detections)"
            )
    
    # Apply labels
    for tid, track in tracks.items():
        track.player_label = track_id_to_label.get(tid)
    
    # dual_labels was built (and populated frame by frame) in the labeler
    # pass above; it carries bbox_px + honest verified flags per frame.
    
    return Stage3Output(
        tracks=tracks,
        dual_identity=dual_labels,
        track_id_to_label=track_id_to_label,
        labeling_summary=(
            labeler.summary() if labeler is not None else None
        ),
    )


# =============================================================================
# SINGLE-PLAYER TRACKING (Coach Mode)
# =============================================================================
# Tracks only the chosen player (from seed), verifies with ReID when near,
# interpolates through far side, builds single rich PlayerTrack.


def _court_valid_detections(detections: List[PlayerDetection]) -> List[PlayerDetection]:
    """Detections whose ankle projection lies inside the court ROI."""
    return [
        d for d in detections
        if d.court_pos is not None
        and -0.5 <= d.court_pos[0] <= 13.9
        and -0.5 <= d.court_pos[1] <= 6.6
    ]


def _pick_near_side_seed(
    frame_idx_to_dets: Dict[int, List[PlayerDetection]],
    in_play_span: List[bool],
    start_frame: int,
    end_frame: int,
) -> Tuple[Optional[Tuple[float, float, float, float]], int]:
    """Auto-pick the chosen player when no seed was provided.

    Coach rule: only the near-side player is tracked, and without a picker
    choice the near side IS the student. Across in-play frames the player
    nearest the camera owns the largest bounding box, so the single largest
    court-valid detection is that player at their closest approach.

    Returns ((x, y, w, h), frame_number) or (None, 0) when no detection.
    """
    best = None  # (area, frame_idx, det)
    for frame_idx in range(start_frame, end_frame + 1):
        if not in_play_span[frame_idx - start_frame]:
            continue
        for det in _court_valid_detections(
            frame_idx_to_dets.get(frame_idx, [])
        ):
            area = det.bbox_px[2] * det.bbox_px[3]
            if best is None or area > best[0]:
                best = (area, frame_idx, det)
    if best is None:
        return None, 0
    _, frame_idx, det = best
    x, y, w, h = det.bbox_px
    return (float(x), float(y), float(w), float(h)), int(frame_idx)


def run_single_player_tracking(
    stage2_output: Stage2Output,
    homography: CourtHomography,
    video_path: str,
    player_seed: Optional[Dict] = None,
    config: Optional[PipelineConfig] = None,
    play_spans: Optional[List[Tuple[int, int]]] = None,
) -> Stage3Output:
    """Single-player tracking for coach mode (the pipeline default).

    Tracks only the chosen player: ByteTrack-style association over Stage 2
    detections (single near-camera candidate per frame), ReID verification
    against the seed embedding when the player is near the camera, and
    far-side interpolation that keeps the track alive without pose. The
    single persistent PlayerTrack (label A) feeds Stage 4 tactical analysis
    and the coach MLLM telemetry.

    Without a player seed the near-side player is auto-picked from the
    in-play detections, so seedless runs still produce the coach flow.
    """
    if config is None:
        from pipeline import PipelineConfig
        config = PipelineConfig()
    
    frame_detections = stage2_output.frame_detections
    if not frame_detections:
        return Stage3Output()
    
    fps = stage2_output.fps
    video_width = stage2_output.video_width
    video_height = stage2_output.video_height
    
    # Extract frame range
    start_frame = frame_detections[0].frame_idx
    end_frame = frame_detections[-1].frame_idx
    num_frames = end_frame - start_frame + 1
    all_frame_indices = list(range(start_frame, end_frame + 1))
    frame_idx_to_dets = {fd.frame_idx: fd.detections for fd in frame_detections}
    
    print(f"  Single-player tracking {num_frames} frames at {fps:.1f} fps")
    
    # Play-span lookup first: the auto-pick below must seed from real play
    # (warm-up frames and standing pauses never pick the near-side player).
    in_play_span = [False] * (end_frame - start_frame + 1)
    if play_spans:
        for span_start, span_end in play_spans:
            for f in range(max(start_frame, span_start), min(end_frame, span_end) + 1):
                in_play_span[f - start_frame] = True
    else:
        for i in range(len(in_play_span)):
            in_play_span[i] = True
    
    # Resolve the chosen-player seed. Picker records carry either key
    # ("bbox_px" here, "bbox" from the app picker); without any seed the
    # near-side player is auto-picked, so seedless runs still get the coach
    # flow (single-player is the pipeline default).
    seed_bbox = None
    seed_frame = 0
    if player_seed and player_seed.get("frame_number") is not None:
        raw_seed_bbox = player_seed.get("bbox_px") or player_seed.get("bbox")
        if raw_seed_bbox:
            seed_bbox = tuple(float(v) for v in raw_seed_bbox)
            seed_frame = int(player_seed.get("frame_number"))
    if seed_bbox is None:
        seed_bbox, seed_frame = _pick_near_side_seed(
            frame_idx_to_dets, in_play_span, start_frame, end_frame
        )
        if seed_bbox is None:
            print("  WARNING: no player seed and no court detections to auto-pick from")
            return Stage3Output()
        print(f"  Auto-picked near-side player at frame {seed_frame}")
    
    # ---- Build ReID reference embedding from seed frames ----
    reid = get_reidentifier()
    seed_embedding = None
    if reid and config.use_reid:
        reid_frames = config.reid_seed_frames or 8
        half_window = reid_frames // 2
        embeddings = []
        
        cap = cv2.VideoCapture(video_path)
        if cap.isOpened():
            for f in range(max(start_frame, seed_frame - half_window), min(end_frame, seed_frame + half_window) + 1):
                cap.set(cv2.CAP_PROP_POS_FRAMES, f)
                ret, frame = cap.read()
                if not ret:
                    continue
                x, y, w, h = seed_bbox
                x0, y0 = max(0, int(x)), max(0, int(y))
                x1, y1 = min(int(x + w), frame.shape[1]), min(int(y + h), frame.shape[0])
                if x1 - x0 < 10 or y1 - y0 < 10:
                    continue
                crop = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
                emb = reid.embed_crop(crop)
                if emb is not None:
                    embeddings.append(emb)
            cap.release()
        
        if embeddings:
            seed_embedding = np.mean(embeddings, axis=0)
            seed_embedding = seed_embedding / np.linalg.norm(seed_embedding)
            print(f"  Built ReID reference from {len(embeddings)} seed frames")
    
    # ---- ByteTrack-style single-player tracking (decode-free here) ----
    # Stage 2's single-player coach flow already decoded each sampled
    # in-span frame once, picked the near-side candidate, and attached its
    # OSNet embedding to that detection. Stage 3 therefore reads identity
    # straight off the stored embeddings and never opens the video here.
    
    reid_matches: Dict[int, bool] = {}
    if config.use_reid and seed_embedding is not None:
        embedded_count = 0
        for frame_idx in range(start_frame, end_frame + 1):
            if not in_play_span[frame_idx - start_frame]:
                continue
            dets = _court_valid_detections(frame_idx_to_dets.get(frame_idx, []))
            if not dets:
                continue
            best_det = max(dets, key=lambda d: d.bbox_px[2] * d.bbox_px[3])
            embedding = getattr(best_det, "embedding", None)
            if embedding is None:
                continue
            embedded_count += 1
            sim = float(np.dot(embedding, seed_embedding))
            dynamic_threshold = config.reid_match_threshold
            if abs(frame_idx - seed_frame) > 5000:
                # Far from seed: require stronger match (cosine >= 0.85)
                dynamic_threshold = max(0.85, config.reid_match_threshold + 0.07)
            reid_matches[frame_idx] = sim >= dynamic_threshold
        if embedded_count == 0:
            print("  WARNING: no Stage 2 ReID embeddings; tracking without identity checks")
        else:
            print(f"  ReID matches: {sum(1 for v in reid_matches.values() if v)}/{embedded_count}")
    elif config.use_reid:
        print("  ReID unavailable; tracking without identity checks")
    
    # Track history from Stage 2 geometry: the best per-frame court
    # candidate, accepted by continuity (or ReID-confirmed identity when
    # the jump exceeds the tolerance).
    track_history: List[Tuple[int, PlayerDetection]] = []
    track_id = 0  # Single persistent track ID
    near_confirmed = False
    near_confirm_count = 0
    near_cooldown = 0
    last_known_pos = None
    last_known_frame = -1
    
    for frame_idx in range(start_frame, end_frame + 1):
        if not in_play_span[frame_idx - start_frame]:
            continue
        
        stage2_dets = frame_idx_to_dets.get(frame_idx, [])
        dets = _court_valid_detections(stage2_dets)
        if not dets:
            continue
        
        best_det = max(dets, key=lambda d: d.bbox_px[2] * d.bbox_px[3])
        is_near = best_det.bbox_px[2] * best_det.bbox_px[3] > NEAR_BBOX_AREA
        
        reid_match = reid_matches.get(frame_idx, False)
        
        # Additional safeguard: if a confirmed near-side track suddenly
        # jumps > 4 m in one frame (court length is 13.4 m), reject it
        # as an identity swap. Normal movement max ~3 m/frame at 30 fps.
        identity_swap = False
        if last_known_pos is not None:
            jump_dist = np.hypot(
                best_det.court_pos[0] - last_known_pos[0],
                best_det.court_pos[1] - last_known_pos[1],
            )
            if jump_dist > 4.0:
                identity_swap = True
        
        # Near-side confirmation logic
        if is_near and reid_match and not identity_swap:
            near_confirm_count += 1
            if near_confirm_count >= config.reid_confirm_frames:
                near_confirmed = True
                near_cooldown = config.reid_cooldown_frames
        elif is_near:
            near_confirm_count = 0
        
        if near_cooldown > 0:
            near_cooldown -= 1
            near_confirmed = True
        
        # Additional safeguard: if a confirmed near-side track suddenly
        # jumps > 4 m in one frame (court length is 13.4 m), reject it
        # as an identity swap. Normal movement max ~3 m/frame at 30 fps.
        identity_swap = False
        if last_known_pos is not None:
            jump_dist = np.hypot(
                best_det.court_pos[0] - last_known_pos[0],
                best_det.court_pos[1] - last_known_pos[1],
            )
            if jump_dist > 4.0:
                identity_swap = True
        
        if track_id == 0:
            track_id = 1
            track_history.append((frame_idx, best_det))
            last_known_pos = best_det.court_pos
            last_known_frame = frame_idx
        else:
            if last_known_pos is not None:
                dist = np.hypot(best_det.court_pos[0] - last_known_pos[0], best_det.court_pos[1] - last_known_pos[1])
                if dist < config.max_track_jump_m:
                    track_history.append((frame_idx, best_det))
                    last_known_pos = best_det.court_pos
                    last_known_frame = frame_idx
                else:
                    if near_confirmed and reid_match:
                        track_history.append((frame_idx, best_det))
                        last_known_pos = best_det.court_pos
                        last_known_frame = frame_idx
    
    if not track_history:
        print("  No detections for chosen player")
        return Stage3Output()
    
    # ---- Build single rich PlayerTrack with interpolation ----
    # Create position array for all frames
    pos_array: List[Optional[Tuple[float, float]]] = [None] * num_frames
    bbox_array: List[Optional[Tuple[float, float, float, float]]] = [None] * num_frames
    kpt_array: List[Optional[List]] = [None] * num_frames
    conf_array: List[float] = [0.0] * num_frames
    
    for frame_idx, det in track_history:
        local_idx = frame_idx - start_frame
        if 0 <= local_idx < num_frames:
            pos_array[local_idx] = det.court_pos
            bbox_array[local_idx] = det.bbox_px
            kpt_array[local_idx] = det.keypoints
            conf_array[local_idx] = det.conf
    
    # Interpolate missing positions (cubic spline for gaps up to max_gap)
    max_gap = config.interpolation_max_gap
    pos_array = interpolate_track_cubic(list(range(num_frames)), pos_array, max_gap=max_gap)
    
    # RTS smoothing
    pos_array = rts_smooth_track(pos_array, fps=fps)
    
    # Clamp to court bounds
    pos_array = [clamp_court_position(p) if p is not None else None for p in pos_array]
    
    # Despike and Savitzky-Golay
    pos_array = despike_track_positions(pos_array)
    pos_array = smooth_track_savgol(pos_array)
    pos_array = [clamp_court_position(p) if p is not None else None for p in pos_array]
    
    # Count tracked/seen
    frames_tracked = sum(1 for p in pos_array if p is not None)
    frames_seen = len(track_history)
    
    # Compute biomechanics per frame (only for frames with detections)
    elbow_angles = []
    torsion_angles = []
    lunge_angles = []
    for frame_idx, det in track_history:
        if det.keypoints and len(det.keypoints) >= 17:
            kp = det.keypoints
            try:
                elbow = calculate_angle(
                    (kp[KEYPOINT_RIGHT_SHOULDER].x, kp[KEYPOINT_RIGHT_SHOULDER].y),
                    (kp[KEYPOINT_RIGHT_ELBOW].x, kp[KEYPOINT_RIGHT_ELBOW].y),
                    (kp[KEYPOINT_RIGHT_WRIST].x, kp[KEYPOINT_RIGHT_WRIST].y),
                )
                torsion = calculate_torsion(
                    (kp[KEYPOINT_LEFT_HIP].x, kp[KEYPOINT_LEFT_HIP].y),
                    (kp[KEYPOINT_RIGHT_HIP].x, kp[KEYPOINT_RIGHT_HIP].y),
                    (kp[KEYPOINT_LEFT_SHOULDER].x, kp[KEYPOINT_LEFT_SHOULDER].y),
                    (kp[KEYPOINT_RIGHT_SHOULDER].x, kp[KEYPOINT_RIGHT_SHOULDER].y),
                )
                lunge = calculate_angle(
                    (kp[KEYPOINT_LEFT_HIP].x, kp[KEYPOINT_LEFT_HIP].y),
                    (kp[KEYPOINT_LEFT_KNEE].x, kp[KEYPOINT_LEFT_KNEE].y),
                    (kp[KEYPOINT_LEFT_ANKLE].x, kp[KEYPOINT_LEFT_ANKLE].y),
                )
                # Also check right leg
                lunge_r = calculate_angle(
                    (kp[KEYPOINT_RIGHT_HIP].x, kp[KEYPOINT_RIGHT_HIP].y),
                    (kp[KEYPOINT_RIGHT_KNEE].x, kp[KEYPOINT_RIGHT_KNEE].y),
                    (kp[KEYPOINT_RIGHT_ANKLE].x, kp[KEYPOINT_RIGHT_ANKLE].y),
                )
                lunge = min(lunge, lunge_r)
                elbow_angles.append(elbow)
                torsion_angles.append(torsion)
                lunge_angles.append(lunge)
            except (IndexError, TypeError):
                pass
    
    # Build single PlayerTrack
    track = PlayerTrack(
        track_id=1,
        positions=pos_array,
        bboxes_px=bbox_array,
        keypoints=kpt_array,
        confs=conf_array,
        frames_tracked=frames_tracked,
        frames_seen=frames_seen,
        coverage_ratio=min(1.0, frames_seen / num_frames) if num_frames else 0.0,
        player_label="A",  # Chosen player is always A
    )
    
    tracks = {1: track}
    track_id_to_label = {1: "A"}
    
    print(f"  Single track: {frames_tracked}/{frames_seen} frames, coverage={track.coverage_ratio:.2f}")
    
    # Empty dual_identity (single player mode)
    dual_identity = DualIdentityMap()
    
    return Stage3Output(
        tracks=tracks,
        dual_identity=dual_identity,
        track_id_to_label=track_id_to_label,
        labeling_summary={"mode": "single_player", "chosen_player": "A"},
    )

# =============================================================================
# END OF SINGLE-PLAYER TRACKING
# =============================================================================