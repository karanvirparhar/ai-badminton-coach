"""
STAGE 4: Tactical Feature Extraction & Action Classification

Consumes Stage 3 outputs (smoothed player tracks in court space) plus optional
shuttle detections from Stage 2B, and produces the match telemetry consumed by
the coach LLM and the Stage 5 exporters.

Responsibilities (DESIGN spec):
1. Speed & acceleration from court coordinates over dt -> footwork speed (m/s),
   acceleration spikes, total distance covered.
2. Recovery position tracking -> time to return to the base (central) position.
3. Rule-based stroke classification (smash/clear/drop/drive/net/serve) from
   shuttle trajectory kinematics, with a pose-based fallback when the shuttle
   tracker is unavailable.
4. Rule-based footwork classification (lunge/sidestep/backpedal/chasse/
   split_step/recovery) from court-space displacement direction and speed.
5. Shuttle analysis in real units: court-projected positions and speeds (m/s)
   via the Stage 1 homography, shot events with incoming/outgoing speeds,
   contact height relative to the player's head, and landing zones.

Court axes: x along the 13.4 m length (net at x = 6.7 m), y along the 6.1 m
width. Positions may sit slightly outside [0, 13.4] x [0, 6.1] due to the
Stage 3 clamping margin. All public functions are stateless; no ML model is
required for the default rule-based classifiers.
"""

import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from pipeline import (
    KeyPoint,
    MatchTelemetry,
    PipelineConfig,
    RallyMetrics,
    Stage2Output,
    Stage2ShuttleOutput,
    Stage3Output,
    Stage4Output,
)
from yolo_tracker import (
    KEYPOINT_LEFT_ANKLE,
    KEYPOINT_LEFT_WRIST,
    KEYPOINT_NOSE,
    KEYPOINT_RIGHT_ANKLE,
    KEYPOINT_RIGHT_WRIST,
)

# COCO ear indices (3/4) — not exported by yolo_tracker.
KEYPOINT_LEFT_EAR = 3
KEYPOINT_RIGHT_EAR = 4

# ---------------------------------------------------------------------------
# Court geometry + thresholds
# ---------------------------------------------------------------------------

COURT_LENGTH_M = 13.4
COURT_WIDTH_M = 6.1
NET_X_M = 6.7
COURT_CENTRE_BASE = (NET_X_M, COURT_WIDTH_M / 2.0)

# A sprinting player tops out around 8 m/s; per-step speeds above ~9 m/s are
# treated as projection noise from an unstable homography update, not motion.
MAX_PLAUSIBLE_SPEED_M_S = 9.0

# Base (central ready) position radii, in metres.
BASE_HOLD_M = 0.8         # "at base" when within this distance of base
RECOVERY_EXIT_M = 1.2     # excursion starts beyond this radius
RECOVERY_RETURN_M = 0.6   # excursion ends when re-entering this radius

# Footwork activity bands (m/s).
SPEED_ACTIVE_MIN = 0.3
LUNGE_SPEED_MIN = 1.6
SPLIT_STEP_PREV_SPEED = 0.9
SPLIT_STEP_SPEED = 0.35

# Rally segmentation.
STILL_SPLIT_SPEED = 1.0        # all players slower -> stillness (below 1 m/s)
STILL_SPLIT_FRAMES = 45        # consecutive still frames separating rallies (1.5s)
MIN_RALLY_FRAMES = 25          # ignore shorter bursts (~0.83s minimum rally)
SHUTTLE_GAP_SPLIT_FRAMES = 45  # invisible-shuttle gap separating rallies

FOOTWORK_LABELS = (
    "lunge", "sidestep", "backpedal", "chasse", "split_step", "recovery",
)

# Shuttle kinematics.
MAX_SHUTTLE_STEP_GAP = 6              # frames between usable detections
MAX_PLAUSIBLE_SHUTTLE_SPEED_M_S = 120.0
SHOT_ANGLE_TRIGGER_DEG = 50.0         # heading change that marks an impact
SHOT_MIN_OUT_SPEED_M_S = 2.0          # ignore micro-wiggles
SHOT_SERVE_SPEED_M_S = 12.0           # first slow shot of a rally is a serve
SMASH_MIN_SPEED_M_S = 20.0
CLEAR_MIN_SPEED_M_S = 12.0
CLEAR_TRAVEL_MIN_M = 6.0
NET_PROXIMITY_M = 1.5
MIN_SHOT_GAP_FRAMES = 5               # merge impact triggers too close apart

# Pose fallback stroke thresholds (pixel-space hand speed, px/s).
POSE_SMASH_SPEED_PX_S = 2500.0
POSE_KEYPOINT_CONF = 0.3


# ---------------------------------------------------------------------------
# Data structures (stage-internal contracts)
# ---------------------------------------------------------------------------


@dataclass
class PlayerKinematics:
    """Per-frame kinematic series for one player track.

    Every list is aligned 1:1 with the track's positions list; entries are
    None where the position (or its serial-neighbour pair) is missing or
    physically implausible.
    """

    speeds_m_s: List[Optional[float]] = field(default_factory=list)
    accels_m_s2: List[Optional[float]] = field(default_factory=list)
    step_distances_m: List[Optional[float]] = field(default_factory=list)
    distances_to_base_m: List[Optional[float]] = field(default_factory=list)
    at_base: List[bool] = field(default_factory=list)
    footwork: List[str] = field(default_factory=list)
    total_distance_m: float = 0.0
    avg_speed_m_s: Optional[float] = None
    max_speed_m_s: Optional[float] = None


@dataclass
class RecoveryEvent:
    """One leave-base excursion for a player."""

    start_frame: int
    end_frame: int
    duration_s: float
    returned: bool


@dataclass
class ShuttlePoint:
    """One shuttle detection enriched with court-space coordinates."""

    frame_idx: int
    x_px: float
    y_px: float
    visibility: float
    court_x: Optional[float] = None
    court_y: Optional[float] = None
    speed_m_s: Optional[float] = None


@dataclass
class ShuttleShot:
    """One detected shuttle impact (shot event)."""

    frame_idx: int
    shot_type: str
    speed_in_m_s: Optional[float] = None
    speed_out_m_s: Optional[float] = None
    angle_change_deg: Optional[float] = None
    travel_m: Optional[float] = None
    contact_height_vs_head: Optional[float] = None
    landing_zone: Optional[str] = None
    # Court-space landing point (end of this shot's travel window).
    landing_court: Optional[Tuple[float, float]] = None


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def _valid_indices(values: List[Optional[Any]]) -> List[int]:
    """Indices of non-None entries."""
    return [i for i, v in enumerate(values) if v is not None]


def _distance_m(
    a: Tuple[float, float], b: Tuple[float, float]
) -> float:
    """Euclidean distance in metres between two court positions."""
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _mean(values: List[float]) -> Optional[float]:
    """Mean of non-empty list, else None."""
    return float(np.mean(values)) if values else None


def _max_val(values: List[float]) -> Optional[float]:
    """Max of non-empty list, else None."""
    return float(np.max(values)) if values else None


def _jsonable(value: Any) -> Any:
    """Convert numpy scalars/arrays (and nested containers) to JSON types."""
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _resolve_fps(
    stage2_shuttle: Optional[Stage2ShuttleOutput],
    video_path: Optional[str],
) -> float:
    """Resolve the video frame rate; default to 30 fps when unknown."""
    if stage2_shuttle is not None and stage2_shuttle.fps > 0:
        return float(stage2_shuttle.fps)
    if video_path and os.path.exists(video_path):
        capture = cv2.VideoCapture(video_path)
        fps = capture.get(cv2.CAP_PROP_FPS)
        capture.release()
        if fps and fps > 1:
            return float(fps)
    return 30.0


def _dominant_label(
    labels: List[str], exclude_unknown: bool = True
) -> Optional[str]:
    """Most frequent label, or None when nothing qualifies."""
    counts: Dict[str, int] = {}
    for label in labels:
        if label is None:
            continue
        if exclude_unknown and label == "unknown":
            continue
        counts[label] = counts.get(label, 0) + 1
    if not counts:
        return None
    return max(counts, key=lambda k: counts[k])  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Kinematics: speed / acceleration / distance from court trajectories
# ---------------------------------------------------------------------------


def compute_kinematics(
    positions: List[Optional[Tuple[float, float]]],
    fps: float,
    base: Tuple[float, float],
    max_gap: int = 10,
) -> PlayerKinematics:
    """Differentiate a court-space trajectory over dt.

    Speed is computed between consecutive valid samples when their frame gap
    is at most max_gap (longer gaps mean real tracking holes, not motion).
    Segments implying implausible speeds (projection spikes) are rejected and
    excluded from distance and statistics.
    """
    n = len(positions)
    kin = PlayerKinematics(
        speeds_m_s=[None] * n,
        accels_m_s2=[None] * n,
        step_distances_m=[None] * n,
        distances_to_base_m=[None] * n,
        at_base=[False] * n,
        footwork=["unknown"] * n,
    )
    if n == 0 or fps <= 0:
        return kin

    valid = _valid_indices(positions)
    allowed_step = max(2, max_gap)

    speeds: Dict[int, float] = {}
    for prev_i, cur_i in zip(valid, valid[1:]):
        step = cur_i - prev_i
        if step > allowed_step:
            continue
        pos_a, pos_b = positions[prev_i], positions[cur_i]
        assert pos_a is not None and pos_b is not None
        dist = _distance_m(pos_a, pos_b)
        speed = dist / (step / fps)
        if speed > MAX_PLAUSIBLE_SPEED_M_S:
            continue  # projection noise: reject the segment entirely
        speeds[cur_i] = speed
        kin.step_distances_m[cur_i] = dist

    speed_order = sorted(speeds.keys())
    for prev_i, cur_i in zip(speed_order, speed_order[1:]):
        step = cur_i - prev_i
        if step > allowed_step:
            continue
        kin.accels_m_s2[cur_i] = (
            speeds[cur_i] - speeds[prev_i]
        ) / (step / fps)

    for idx, speed in speeds.items():
        kin.speeds_m_s[idx] = speed
    kin.total_distance_m = float(sum(
        d for d in kin.step_distances_m if d is not None
    ))

    for i in valid:
        pos = positions[i]
        assert pos is not None
        dist_to_base = _distance_m(pos, base)
        kin.distances_to_base_m[i] = dist_to_base
        kin.at_base[i] = dist_to_base <= BASE_HOLD_M

    speed_values = [s for s in kin.speeds_m_s if s is not None]
    kin.avg_speed_m_s = _mean(speed_values)
    kin.max_speed_m_s = _max_val(speed_values)
    return kin


# ---------------------------------------------------------------------------
# Footwork classification (rule-based, per frame)
# ---------------------------------------------------------------------------


def classify_footwork(
    court_pos: Optional[Tuple[float, float]],
    prev_court_pos: Optional[Tuple[float, float]],
    speed: Optional[float],
    prev_speed: Optional[float],
    base: Tuple[float, float] = COURT_CENTRE_BASE,
    distance_to_base: Optional[float] = None,
) -> str:
    """Classify one footwork sample from court-space displacement.

    Priority cascade: split_step -> lunge -> backpedal -> recovery ->
    sidestep/chasse -> unknown. "Toward net" means along court x toward the
    net line (x = 6.7 m) from the player's current side.

    Returns: one of FOOTWORK_LABELS or "unknown".
    """
    if court_pos is None or prev_court_pos is None or speed is None:
        return "unknown"

    dx = court_pos[0] - prev_court_pos[0]
    dy = court_pos[1] - prev_court_pos[1]
    dist = math.hypot(dx, dy)

    # Rapid stop after motion = split step.
    if prev_speed is not None:
        if prev_speed >= SPLIT_STEP_PREV_SPEED and speed <= SPLIT_STEP_SPEED:
            return "split_step"

    if dist < 1e-6:
        return "unknown"

    if distance_to_base is None:
        distance_to_base = _distance_m(court_pos, base)

    # Dedicated fast movements first: approach vs rear-court retreat.
    # Displacement direction dominates here (speed carries the magnitude);
    # a per-frame step is small, so distance gates would never trigger.
    if speed >= LUNGE_SPEED_MIN:
        net_dir = 1.0 if court_pos[0] < NET_X_M else -1.0
        toward_net = dx * net_dir
        if abs(dy) <= 0.5 * abs(toward_net) + 0.2:
            if toward_net > 0:
                return "lunge"
            # Away from net: heading home beats rear-court retreat whenever
            # the movement points at the base position (the dot gate carries
            # the intent; distance is irrelevant since passing through the
            # ready position is still a return).
            to_base = (base[0] - court_pos[0], base[1] - court_pos[1])
            to_base_norm = math.hypot(*to_base) + 1e-6
            dot = (dx * to_base[0] + dy * to_base[1]) / (dist * to_base_norm)
            if dot > 0.35:
                return "recovery"
            return "backpedal"

    # Returning home: heading toward base while clearly outside base hold.
    if distance_to_base > BASE_HOLD_M and speed >= SPEED_ACTIVE_MIN:
        to_base = (base[0] - court_pos[0], base[1] - court_pos[1])
        to_base_norm = math.hypot(*to_base) + 1e-6
        dot = (dx * to_base[0] + dy * to_base[1]) / (dist * to_base_norm)
        if dot > 0.35:
            return "recovery"

    # Lateral-dominant movement: explosive sidestep vs controlled chasse.
    if abs(dy) > 2.0 * abs(dx) and abs(dy) >= 0.15:
        if speed >= LUNGE_SPEED_MIN:
            return "sidestep"
        if speed >= SPEED_ACTIVE_MIN:
            return "chasse"

    return "unknown"


def classify_footwork_frames(
    positions: List[Optional[Tuple[float, float]]],
    kin: PlayerKinematics,
    fps: float,
    base: Tuple[float, float],
    enabled: bool = True,
    max_gap: int = 10,
) -> List[str]:
    """Per-frame footwork labels for one track.

    Direction is computed against the previous valid sample within max_gap
    frames so tracking holes do not fabricate headings. When disabled, all
    labels come back "unknown" (classification off in the pipeline config).
    """
    n = len(positions)
    labels = ["unknown"] * n
    if not enabled or n == 0:
        return labels

    valid_set = set(_valid_indices(positions))
    allowed_step = max(2, max_gap)

    prev_valid: Dict[int, Optional[int]] = {}
    last: Optional[int] = None
    for i in range(n):
        prev_valid[i] = last
        if i in valid_set:
            last = i

    for i in sorted(valid_set):
        prev_i = prev_valid[i]
        prev_speed = kin.speeds_m_s[prev_i] if prev_i is not None else None
        prev_pos = None
        if prev_i is not None and (i - prev_i) <= allowed_step:
            prev_pos = positions[prev_i]
        labels[i] = classify_footwork(
            positions[i], prev_pos, kin.speeds_m_s[i], prev_speed,
            base=base, distance_to_base=kin.distances_to_base_m[i],
        )
    return labels


# ---------------------------------------------------------------------------
# Recovery detection
# ---------------------------------------------------------------------------


def detect_recoveries(
    kin: PlayerKinematics,
    start_frame: int,
    fps: float,
) -> List[RecoveryEvent]:
    """Detect leave-base excursions and time-to-base for one player.

    An excursion starts when the player first exceeds RECOVERY_EXIT_M from the
    base point and ends when they re-enter RECOVERY_RETURN_M (or when the data
    ends). The duration is the leave-to-return (or leave-to-data-end) time.
    """
    events: List[RecoveryEvent] = []
    in_excursion = False
    start_idx: Optional[int] = None
    last_valid_idx = 0

    for i, dist_val in enumerate(kin.distances_to_base_m):
        if dist_val is None:
            continue
        last_valid_idx = i
        if not in_excursion:
            if dist_val > RECOVERY_EXIT_M:
                in_excursion = True
                start_idx = i
        elif dist_val <= RECOVERY_RETURN_M:
            assert start_idx is not None
            events.append(RecoveryEvent(
                start_frame=start_frame + start_idx,
                end_frame=start_frame + i,
                duration_s=(i - start_idx) / fps,
                returned=True,
            ))
            in_excursion = False
            start_idx = None

    if in_excursion and start_idx is not None:
        events.append(RecoveryEvent(
            start_frame=start_frame + start_idx,
            end_frame=start_frame + last_valid_idx,
            duration_s=(last_valid_idx - start_idx) / fps,
            returned=False,
        ))
    return events


# ---------------------------------------------------------------------------
# Keypoint helpers (pose biomechanics + contact height)
# ---------------------------------------------------------------------------


def _angle_at_joint(
    keypoints: Optional[List[KeyPoint]],
    a: int, b: int, c: int,
    min_conf: float = POSE_KEYPOINT_CONF,
) -> Optional[float]:
    """Interior angle abc in degrees; None when any keypoint is low conf."""
    if not keypoints or len(keypoints) <= max(a, b, c):
        return None
    pa, pc, pb = keypoints[a], keypoints[c], keypoints[b]
    if pa.conf < min_conf or pc.conf < min_conf or pb.conf < min_conf:
        return None
    v1 = (pa.x - pb.x, pa.y - pb.y)
    v2 = (pc.x - pb.x, pc.y - pb.y)
    n1 = math.hypot(*v1)
    n2 = math.hypot(*v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return None
    cos_angle = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
    return math.degrees(math.acos(cos_angle))


def _elbow_angle(keypoints: Optional[List[KeyPoint]]) -> Optional[float]:
    """Arm extension angle at the elbow (either arm, first available)."""
    for shoulder, elbow, wrist in ((6, 8, 10), (5, 7, 9)):
        angle = _angle_at_joint(keypoints, shoulder, elbow, wrist)
        if angle is not None:
            return angle
    return None


def _lunge_knee_angle(keypoints: Optional[List[KeyPoint]]) -> Optional[float]:
    """Flexion angle of the more-bent knee (min of hip-knee-ankle angles)."""
    present = [
        a for a in (
            _angle_at_joint(keypoints, 12, 14, 16),
            _angle_at_joint(keypoints, 11, 13, 15),
        ) if a is not None
    ]
    return min(present) if present else None


def _head_pixel_y(keypoints: Optional[List[KeyPoint]]) -> Optional[float]:
    """Head line y in pixels (min y among confident face keypoints)."""
    if not keypoints or len(keypoints) <= max(
        KEYPOINT_NOSE, KEYPOINT_LEFT_EAR, KEYPOINT_RIGHT_EAR
    ):
        return None
    good = [
        keypoints[i] for i in
        (KEYPOINT_NOSE, KEYPOINT_LEFT_EAR, KEYPOINT_RIGHT_EAR)
        if keypoints[i].conf >= POSE_KEYPOINT_CONF
    ]
    if not good:
        return None
    return min(k.y for k in good)


def _body_height_px(keypoints: Optional[List[KeyPoint]]) -> Optional[float]:
    """Pixel height of the player (head line y minus lowest confident ankle y)."""
    head_y = _head_pixel_y(keypoints)
    if head_y is None or len(keypoints) <= max(
        KEYPOINT_LEFT_ANKLE, KEYPOINT_RIGHT_ANKLE
    ):
        return None
    ankles = [
        keypoints[i] for i in (KEYPOINT_LEFT_ANKLE, KEYPOINT_RIGHT_ANKLE)
        if keypoints[i].conf >= POSE_KEYPOINT_CONF
    ]
    if not ankles:
        return None
    return max(k.y for k in ankles) - head_y


def _wrist_speeds_px(
    keypoints_per_frame: List[Optional[List[KeyPoint]]],
    fps: float,
) -> List[Optional[float]]:
    """Pixel-space speed of the fastest hand per frame (impact detection)."""
    n = len(keypoints_per_frame)
    out: List[Optional[float]] = [None] * n
    prev_left: Optional[Tuple[int, KeyPoint]] = None
    prev_right: Optional[Tuple[int, KeyPoint]] = None
    for i, keypoints in enumerate(keypoints_per_frame):
        if not keypoints or len(keypoints) <= KEYPOINT_RIGHT_WRIST:
            continue
        hand_speeds: List[float] = []
        left = keypoints[KEYPOINT_LEFT_WRIST]
        if left.conf >= POSE_KEYPOINT_CONF:
            if prev_left is not None and 0 < i - prev_left[0] <= 3:
                dt = (i - prev_left[0]) / fps
                hand_speeds.append(
                    math.hypot(left.x - prev_left[1].x, left.y - prev_left[1].y) / dt
                )
            prev_left = (i, left)
        right = keypoints[KEYPOINT_RIGHT_WRIST]
        if right.conf >= POSE_KEYPOINT_CONF:
            if prev_right is not None and 0 < i - prev_right[0] <= 3:
                dt = (i - prev_right[0]) / fps
                hand_speeds.append(
                    math.hypot(right.x - prev_right[1].x, right.y - prev_right[1].y) / dt
                )
            prev_right = (i, right)
        if hand_speeds:
            out[i] = max(hand_speeds)
    return out


def _contact_height_vs_head(
    tracks_by_frame: Dict[int, List[Tuple[float, List[KeyPoint]]]],
    shot_frame: int,
    shuttle_y_px: float,
) -> Optional[float]:
    """Contact height relative to the head, normalised by body pixel height.

    Positive means contact above the head line (overhead technique).
    Looks up player keypoints up to +-3 frames around the shot frame.
    """
    candidates: List[Tuple[float, float]] = []  # (weight, normalised height)
    for offset in range(-3, 4):
        for body_height, keypoints in tracks_by_frame.get(shot_frame + offset, []):
            head_y = _head_pixel_y(keypoints)
            if head_y is None or body_height < 40:
                continue
            weight = 1.0 / (1 + abs(offset))
            candidates.append((weight, (head_y - shuttle_y_px) / body_height))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return float(candidates[0][1])


# ---------------------------------------------------------------------------
# Shuttle series construction (Stage 2B -> enriched series)
# ---------------------------------------------------------------------------


def build_shuttle_series(
    stage2_shuttle: Optional[Stage2ShuttleOutput],
    homography: Any,
    fps: float,
    shuttle_tracker: Optional[Any] = None,
) -> List[ShuttlePoint]:
    """Flatten shuttle detections into a frame-ordered enriched series.

    Court coordinates come straight from the detector when it knows them
    (court-plane blob path, ``det.court_x/court_y``); otherwise they are
    projected from pixels with the Stage 1 homography (pixel_to_court).
    Speeds are m/s over the court plane whenever coordinates are available.
    A legacy ShuttleTracker (frame -> (x, y, visibility) dict) is accepted as
    a fallback detection source.

    Note: a homography maps the ground plane, so an airborne shuttle projects
    to its ground position ("shadow") — depth is a proxy until landing.
    """
    # frame_idx -> (x_px, y_px, (court_x, court_y) | None, visibility)
    detections_by_frame: Dict[int, Tuple[float, float, Optional[Tuple[float, float]], float]] = {}

    if stage2_shuttle is not None:
        for frame in stage2_shuttle.raw_detections:
            for det in frame.detections:
                det_court: Optional[Tuple[float, float]] = None
                if det.court_x is not None and det.court_y is not None:
                    det_court = (float(det.court_x), float(det.court_y))
                if det.x is None or det.y is None or det.x <= 0 or det.y <= 0:
                    continue
                existing = detections_by_frame.get(frame.frame_idx)
                if existing is None or det.visibility > existing[3]:
                    detections_by_frame[frame.frame_idx] = (
                        float(det.x), float(det.y), det_court, float(det.visibility)
                    )
    elif shuttle_tracker is not None:
        # Legacy ShuttleTracker compatibility: {frame_idx: (x, y, visibility)}.
        tracked = getattr(shuttle_tracker, "tracked", None)
        if isinstance(tracked, dict):
            for frame_idx, point in tracked.items():
                x, y, vis = point
                detections_by_frame[int(frame_idx)] = (
                    float(x), float(y), None, float(vis)
                )

    series: List[ShuttlePoint] = []
    for frame_idx in sorted(detections_by_frame.keys()):
        x_px, y_px, det_court, visibility = detections_by_frame[frame_idx]
        if det_court is not None:
            court_x, court_y = det_court
        else:
            court_x = court_y = None
            if homography is not None and getattr(homography, "available", False):
                court = homography.pixel_to_court(x_px, y_px)
                if court is not None:
                    court_x, court_y = float(court[0]), float(court[1])
        series.append(ShuttlePoint(
            frame_idx=frame_idx,
            x_px=x_px,
            y_px=y_px,
            visibility=visibility,
            court_x=court_x,
            court_y=court_y,
        ))

    _compute_shuttle_speeds(series, fps)
    return series


def _compute_shuttle_speeds(series: List[ShuttlePoint], fps: float) -> None:
    """Court-plane speeds (m/s) between adjacent usable samples (in place)."""
    for point in series:
        point.speed_m_s = None
    if fps <= 0:
        return
    for prev_p, cur_p in zip(series, series[1:]):
        step = cur_p.frame_idx - prev_p.frame_idx
        if step <= 0 or step > MAX_SHUTTLE_STEP_GAP:
            continue
        if prev_p.court_x is None or cur_p.court_x is None:
            continue
        dist = math.hypot(
            cur_p.court_x - prev_p.court_x,
            (cur_p.court_y or 0.0) - (prev_p.court_y or 0.0),
        )
        speed = dist / (step / fps)
        if speed <= MAX_PLAUSIBLE_SHUTTLE_SPEED_M_S:
            cur_p.speed_m_s = speed


# ---------------------------------------------------------------------------
# Shuttle shot detection + classification
# ---------------------------------------------------------------------------


def _shuttle_velocity_m_s(
    point_a: ShuttlePoint, point_b: ShuttlePoint, fps: float
) -> Optional[Tuple[float, float, float]]:
    """Court-plane velocity (vx, vy, |v|) in m/s between two shuttle points.

    Pairs implying a physically impossible speed (> MAX_PLAUSIBLE_SHUTTLE_
    SPEED_M_S) are treated as projection noise and return None — TrackNet's
    1-2 px identification jumps otherwise surface as 560 m/s "smashes".
    """
    if point_a.court_x is None or point_b.court_x is None:
        return None
    step = point_b.frame_idx - point_a.frame_idx
    if step <= 0 or step > MAX_SHUTTLE_STEP_GAP or fps <= 0:
        return None
    dt = step / fps
    vx = (point_b.court_x - point_a.court_x) / dt
    vy = ((point_b.court_y or 0.0) - (point_a.court_y or 0.0)) / dt
    speed = math.hypot(vx, vy)
    if speed > MAX_PLAUSIBLE_SHUTTLE_SPEED_M_S:
        return None
    return vx, vy, speed


def detect_shuttle_shots(
    series: List[ShuttlePoint],
    fps: float,
    tracks_by_frame: Optional[Dict[int, List[Tuple[float, List[KeyPoint]]]]] = None,
) -> List[ShuttleShot]:
    """Detect impact events as significant shuttle heading changes.

    A shot is recorded where the shuttle heading changes by more than
    SHOT_ANGLE_TRIGGER_DEG and outgoing speed clears SHOT_MIN_OUT_SPEED.
    Impacts closer than MIN_SHOT_GAP_FRAMES are merged (the more confident
    outgoing speed wins). Each shot is classified from outgoing speed plus
    travel distance and tagged with contact height vs head when player
    keypoints are available near the impact frame.
    """
    if len(series) < 4 or fps <= 0:
        return []

    # Velocity vector (m/s) at each point with a usable predecessor.
    velocities: Dict[int, Tuple[float, float, float]] = {}
    frame_to_point = {p.frame_idx: p for p in series}
    for point_a, point_b in zip(series, series[1:]):
        vel = _shuttle_velocity_m_s(point_a, point_b, fps)
        if vel is not None:
            velocities[point_b.frame_idx] = vel

    raw_shots: List[Tuple[int, float]] = []  # (frame_idx, angle_deg)
    vel_frames = sorted(velocities.keys())
    for prev_frame, cur_frame in zip(vel_frames, vel_frames[1:]):
        if cur_frame - prev_frame > MAX_SHUTTLE_STEP_GAP:
            continue
        vel_in = velocities[prev_frame]
        vel_out = velocities[cur_frame]
        if vel_out[2] < SHOT_MIN_OUT_SPEED_M_S:
            continue
        dot = vel_in[0] * vel_out[0] + vel_in[1] * vel_out[1]
        denom = vel_in[2] * vel_out[2]
        if denom < 1e-9:
            continue
        angle_deg = math.degrees(math.acos(max(-1.0, min(1.0, dot / denom))))
        if angle_deg >= SHOT_ANGLE_TRIGGER_DEG:
            raw_shots.append((cur_frame, angle_deg))

    merged = _merge_close_shots(raw_shots, velocities)
    runs = _series_play_runs(series)

    def _run_for_frame(frame_idx: int) -> Optional[Tuple[int, int]]:
        """Series-index run (a, b) containing the frame, else None."""
        for run_a, run_b in runs:
            if series[run_a].frame_idx <= frame_idx <= series[run_b].frame_idx:
                return (run_a, run_b)
        return None

    result: List[ShuttleShot] = []
    for i, (shot_frame, angle_deg) in enumerate(merged):
        point = frame_to_point.get(shot_frame)
        if point is None or point.court_x is None:
            continue
        vel_out = velocities.get(shot_frame)
        vel_in_frame = max(
            (f for f in velocities if f < shot_frame), default=None
        )
        vel_in = velocities.get(vel_in_frame) if vel_in_frame is not None else None
        if vel_in is not None and shot_frame - vel_in_frame > MAX_SHUTTLE_STEP_GAP:
            vel_in = None

        # Travel window: inside this shot's play run, ending just before the
        # next impact (or at the run's end) — never across inter-rally gaps.
        landing_point: Optional[Tuple[float, float]] = None
        travel: Optional[float] = None
        run = _run_for_frame(shot_frame)
        if run is not None:
            run_a, run_b = run
            run_points = [
                series[k] for k in range(run_a, run_b + 1)
                if series[k].court_x is not None
            ]
            next_shot_frame = None
            for j in range(i + 1, len(merged)):
                cand = merged[j][0]
                if cand > shot_frame and any(
                    p.frame_idx == cand for p in run_points
                ):
                    next_shot_frame = cand
                    break
            end_frame = None
            if next_shot_frame is not None and run_points:
                earlier = [
                    p.frame_idx for p in run_points if p.frame_idx < next_shot_frame
                ]
                end_frame = max(earlier) if earlier else None
            elif run_points:
                end_frame = run_points[-1].frame_idx
            if end_frame is not None:
                end_point = frame_to_point[end_frame]
                landing_point = (end_point.court_x, end_point.court_y or 0.0)
                travel = _distance_m(
                    (point.court_x, point.court_y or 0.0), landing_point
                )

        contact = None
        if tracks_by_frame:
            contact = _contact_height_vs_head(
                tracks_by_frame, shot_frame, point.y_px
            )

        result.append(ShuttleShot(
            frame_idx=shot_frame,
            shot_type="unknown",
            speed_in_m_s=vel_in[2] if vel_in else None,
            speed_out_m_s=vel_out[2] if vel_out else None,
            angle_change_deg=float(angle_deg),
            travel_m=travel,
            contact_height_vs_head=contact,
            landing_court=landing_point,
        ))

    _classify_shots(result)
    return result


def _merge_close_shots(
    raw_shots: List[Tuple[int, float]],
    velocities: Dict[int, Tuple[float, float, float]],
) -> List[Tuple[int, float]]:
    """Merge impact triggers within MIN_SHOT_GAP_FRAMES of each other."""
    merged: List[Tuple[int, float]] = []
    for frame_idx, angle_deg in raw_shots:
        if merged and frame_idx - merged[-1][0] < MIN_SHOT_GAP_FRAMES:
            # Keep the trigger with the stronger outgoing speed.
            prev_frame, prev_angle = merged[-1]
            prev_out = velocities.get(prev_frame, (0, 0, 0))[2]
            cur_out = velocities.get(frame_idx, (0, 0, 0))[2]
            if cur_out >= prev_out:
                merged[-1] = (frame_idx, angle_deg)
            else:
                merged[-1] = (prev_frame, max(prev_angle, angle_deg))
        else:
            merged.append((frame_idx, angle_deg))
    return merged


def _landing_point_from(
    court_points: List[ShuttlePoint], from_frame: int
) -> Optional[Tuple[float, float]]:
    """Last court-space position at/after from_frame ('landing' proxy)."""
    tail = [p for p in court_points if p.frame_idx >= from_frame]
    if not tail:
        return None
    return (tail[-1].court_x, tail[-1].court_y or 0.0)  # type: ignore[return-value]


def _classify_shots(shots: List[ShuttleShot]) -> None:
    """Assign rule-based shot types using speed + travel distance.

    Speed thresholds are for court-plane (ground) speeds measured at 25-30 fps
    in phone footage; steep smashes lose their vertical component in the
    projection, hence the conservative SMASH_MIN_SPEED_M_S. Slow ground speed
    with long travel indicates a high lob (clear), slow with short travel a
    drop or net shot.
    """
    for order, shot in enumerate(shots):
        speed_out = shot.speed_out_m_s
        travel = shot.travel_m
        if speed_out is None:
            shot.shot_type = "unknown"
            continue

        landing = shot.landing_court
        near_net = (
            landing is not None and abs(landing[0] - NET_X_M) <= NET_PROXIMITY_M
        )

        if order == 0 and speed_out < SHOT_SERVE_SPEED_M_S:
            shot.shot_type = "serve"
        elif speed_out >= SMASH_MIN_SPEED_M_S:
            shot.shot_type = "smash"
        elif speed_out >= CLEAR_MIN_SPEED_M_S:
            shot.shot_type = (
                "drive" if travel is not None and travel < CLEAR_TRAVEL_MIN_M
                else "clear"
            )
        elif speed_out >= SHOT_SERVE_SPEED_M_S / 3:
            shot.shot_type = (
                "drop" if travel is not None and travel < CLEAR_TRAVEL_MIN_M
                else "clear"
            )
        else:
            # Very slow ground speed: long travel = high lob (clear).
            if travel is not None and travel >= CLEAR_TRAVEL_MIN_M:
                shot.shot_type = "clear"
            elif near_net:
                shot.shot_type = "net"
            else:
                shot.shot_type = "drop"


def landing_zone_name(court_x: float, court_y: float) -> Tuple[str, str]:
    """(depth_zone, width_zone) names for a court-space landing point.

    Depth thirds run along the court length; width thirds along its width,
    e.g. ("rear_third", "left_third").
    """
    third_len = COURT_LENGTH_M / 3.0
    third_width = COURT_WIDTH_M / 3.0
    depth = (
        "forecourt_third" if court_x < third_len
        else "midcourt_third" if court_x < 2.0 * third_len
        else "rear_third"
    )
    width = (
        "left_third" if court_y < third_width
        else "centre_third" if court_y < 2.0 * third_width
        else "right_third"
    )
    return depth, width


# ---------------------------------------------------------------------------
# Pose-based stroke fallback (no shuttle data)
# ---------------------------------------------------------------------------


def pose_based_stroke(
    keypoints_per_frame: List[Optional[List[KeyPoint]]],
    wrist_speeds: List[Optional[float]],
    impact_index: int,
) -> Optional[str]:
    """Coarse stroke type from the contact pose when shuttle data is absent.

    A hand above the head line at the swing peak maps to smash (fast swing)
    or clear (moderate swing); contact at or below the head line maps to
    drop (net-area shot). Returns None when the pose is unusable.
    """
    if impact_index < 0 or impact_index >= len(keypoints_per_frame):
        return None
    keypoints = keypoints_per_frame[impact_index]
    if not keypoints or len(keypoints) <= KEYPOINT_RIGHT_WRIST:
        return None
    wrists = [
        keypoints[i] for i in (KEYPOINT_LEFT_WRIST, KEYPOINT_RIGHT_WRIST)
        if keypoints[i].conf >= POSE_KEYPOINT_CONF
    ]
    if not wrists:
        return None
    head_y = _head_pixel_y(keypoints)
    if head_y is None:
        return None

    contact_y = min(w.y for w in wrists)
    speed = wrist_speeds[impact_index]
    if contact_y < head_y:
        if speed is not None and speed > POSE_SMASH_SPEED_PX_S:
            return "smash"
        return "clear"
    return "drop"


# ---------------------------------------------------------------------------
# Rally segmentation
# ---------------------------------------------------------------------------


def segment_rallies_by_players(
    kin_by_track: Dict[int, PlayerKinematics],
    num_frames: int,
    shuttle_active: Optional[List[bool]] = None,
) -> List[Tuple[int, int]]:
    """Split a track-local frame window into rallies using badminton-specific cues.

    A rally break is detected when ALL tracked players are simultaneously
    near their base positions (at_base) AND moving slowly (< STILL_SPLIT_SPEED)
    for STILL_SPLIT_FRAMES consecutive frames. This captures the between-rally
    period where both players return to base and pause before the next serve.
    Frames with no tracking evidence for any player are treated as breaks,
    and a shuttle still in flight keeps a frame inside play (a serve move
    leaves the receiver standing — a pure player stillness would cut it).
    Returns inclusive (local_start, local_end) spans; a fallback span covers
    the whole window.
    """
    if num_frames <= 0:
        return []

    shuttle_activity = shuttle_active if shuttle_active is not None else [False] * num_frames

    # A frame is a "break candidate" if all tracked players are at base
    # and moving slowly. If a player has no data (None), we can't confirm
    # they're at base, so we don't count that frame as a break.
    break_candidate = [False] * num_frames
    for i in range(num_frames):
        all_at_base_and_slow = True
        any_tracked = False
        for k in kin_by_track.values():
            # Check if this track has data for this frame
            if i >= len(k.speeds_m_s):
                # Track data doesn't extend this far
                continue
            speed = k.speeds_m_s[i]
            at_base = k.at_base[i] if i < len(k.at_base) else False
            dist_to_base = k.distances_to_base_m[i] if i < len(k.distances_to_base_m) else None
            if speed is not None:
                any_tracked = True
                if not at_base or speed > STILL_SPLIT_SPEED:
                    all_at_base_and_slow = False
                    break
            # If speed is None but we have position data, check at_base
            elif dist_to_base is not None:
                any_tracked = True
                if not at_base:
                    all_at_base_and_slow = False
                    break
        if any_tracked and all_at_base_and_slow and not shuttle_activity[i]:
            break_candidate[i] = True

    # Find consecutive runs of break candidates
    break_runs: List[Tuple[int, int]] = []
    run_start: Optional[int] = None
    for i in range(num_frames):
        if break_candidate[i]:
            if run_start is None:
                run_start = i
        elif run_start is not None:
            break_runs.append((run_start, i - 1))
            run_start = None
    if run_start is not None:
        break_runs.append((run_start, num_frames - 1))

    # Filter runs that are long enough to be genuine between-rally breaks
    gaps = [r for r in break_runs if r[1] - r[0] + 1 >= STILL_SPLIT_FRAMES]

    # If no gaps found with strict criteria, fall back to original speed-only method
    if not gaps:
        # Fallback: any frame where all tracked players are slow
        still = [True] * num_frames
        for i in range(num_frames):
            if shuttle_activity[i]:
                still[i] = False
                continue
            speeds = []
            for k in kin_by_track.values():
                if i < len(k.speeds_m_s) and k.speeds_m_s[i] is not None:
                    speeds.append(k.speeds_m_s[i])
            if not speeds:
                continue
            if max(speeds) > STILL_SPLIT_SPEED:
                still[i] = False

        still_runs: List[Tuple[int, int]] = []
        run_start = None
        for i in range(num_frames):
            if still[i]:
                if run_start is None:
                    run_start = i
            elif run_start is not None:
                still_runs.append((run_start, i - 1))
                run_start = None
        if run_start is not None:
            still_runs.append((run_start, num_frames - 1))
        gaps = [r for r in still_runs if r[1] - r[0] + 1 >= STILL_SPLIT_FRAMES]

    rallies: List[Tuple[int, int]] = []
    cursor = 0
    for gap_start, gap_end in gaps:
        if gap_start - cursor >= MIN_RALLY_FRAMES:
            rallies.append((cursor, gap_start - 1))
        cursor = gap_end + 1
    if num_frames - cursor >= MIN_RALLY_FRAMES:
        rallies.append((cursor, num_frames - 1))
    if not rallies:
        rallies.append((0, num_frames - 1))
    return rallies


def _series_play_runs(series: List[ShuttlePoint]) -> List[Tuple[int, int]]:
    """Contiguous play runs (series index slices) regardless of duration.

    A run breaks wherever consecutive detections are more than
    SHUTTLE_GAP_SPLIT_FRAMES apart (shuttle out of view between rallies).
    """
    if not series:
        return []
    runs: List[Tuple[int, int]] = []
    run_start = 0
    for pos, (prev_p, cur_p) in enumerate(zip(series, series[1:]), start=0):
        if cur_p.frame_idx - prev_p.frame_idx > SHUTTLE_GAP_SPLIT_FRAMES:
            runs.append((run_start, pos))
            run_start = pos + 1
    runs.append((run_start, len(series) - 1))
    return runs


def segment_rallies_by_shuttle(
    series: List[ShuttlePoint],
) -> List[Tuple[int, int]]:
    """Split shuttle series into play segments at long invisible gaps.

    Returns (series_start_index, series_end_index) inclusive slices into the
    series list; segments shorter than MIN_RALLY_FRAMES are dropped.
    """
    if not series:
        return []
    return [
        (a, b) for a, b in _series_play_runs(series)
        if series[b].frame_idx - series[a].frame_idx >= MIN_RALLY_FRAMES
    ]


# ---------------------------------------------------------------------------
# Pose biomechanics per rally
# ---------------------------------------------------------------------------


def compute_rally_biomechanics(
    keypoints_per_frame: List[Optional[List[KeyPoint]]],
    fps: float,
) -> Dict[str, Optional[Any]]:
    """Rally biomechanics summary from keypoint sequences.

    Returns a dict with avg_elbow_angle, avg_torsion_angle,
    avg_lunge_knee_angle, impact_frame (local index of peak hand speed),
    impact_elbow_angle, and impact_index (-1 when none).
    """
    elbow_vals: List[float] = []
    knee_vals: List[float] = []
    torsion_vals: List[float] = []
    n = len(keypoints_per_frame)
    for i in range(n):
        keypoints = keypoints_per_frame[i]
        if not keypoints or len(keypoints) <= KEYPOINT_RIGHT_WRIST:
            continue
        elbow = _elbow_angle(keypoints)
        if elbow is not None:
            elbow_vals.append(elbow)
        knee = _lunge_knee_angle(keypoints)
        if knee is not None:
            knee_vals.append(knee)
        if len(keypoints) > 12:
            left_hip, right_hip = keypoints[11], keypoints[12]
            left_sho, right_sho = keypoints[5], keypoints[6]
            if all(
                k.conf >= POSE_KEYPOINT_CONF
                for k in (left_hip, right_hip, left_sho, right_sho)
            ):
                v1 = (right_hip.x - left_hip.x, right_hip.y - left_hip.y)
                v2 = (right_sho.x - left_sho.x, right_sho.y - left_sho.y)
                n1 = math.hypot(*v1) + 1e-6
                n2 = math.hypot(*v2) + 1e-6
                cos_t = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
                torsion_vals.append(math.degrees(math.acos(cos_t)))

        # Impact frame: peak hand speed (pixel-space) inside the rally.
    wrist_speeds = _wrist_speeds_px(keypoints_per_frame, fps)
    impact_index, best_speed = -1, -1.0
    for i, speed in enumerate(wrist_speeds):
        if speed is not None and speed > best_speed:
            best_speed, impact_index = speed, i
    impact_elbow = (
        _elbow_angle(keypoints_per_frame[impact_index])
        if impact_index >= 0 else None
    )

    return {
        "avg_elbow_angle": _mean(elbow_vals),
        "avg_lunge_knee_angle": _mean(knee_vals),
        "avg_torsion_angle": _mean(torsion_vals),
        "impact_index": impact_index,
        "impact_elbow_angle": impact_elbow,
    }


# ---------------------------------------------------------------------------
# Primary player selection
# ---------------------------------------------------------------------------


def _select_primary_track(
    stage3_output: Optional[Stage3Output],
) -> Optional[int]:
    """Prefer the best-coverage track labelled A, then B, else best overall."""
    if stage3_output is None:
        return None
    label_map = stage3_output.track_id_to_label or {}
    tracks = stage3_output.tracks
    for wanted in ("A", "B"):
        candidates = [
            tid for tid, track in tracks.items() if label_map.get(tid) == wanted
        ]
        if candidates:
            return max(candidates, key=lambda tid: tracks[tid].coverage_ratio)
    if tracks:
        return max(tracks, key=lambda tid: tracks[tid].coverage_ratio)  # type: ignore[return-value]
    return None


def _slice_track_window(
    track: Any,
    window_start: int,
    window_end: int,
    track_start_frame: int,
) -> Tuple[List[Optional[Tuple[float, float]]], int, int]:
    """Track-local slice for a video-frame window.

    Returns (positions slice, local_start, local_end) clamped to the track.
    """
    lo = max(0, window_start - track_start_frame)
    hi = max(0, min(window_end - track_start_frame + 1, len(track.positions or [])))
    return list(track.positions[lo:hi]), lo, hi


# ---------------------------------------------------------------------------
# Per-rally metrics + telemetry assembly
# ---------------------------------------------------------------------------


# Shuttle-contact attribution radii (m): within LIKELY the nearest player is
# named confidently; up to UNCERTAIN we name them with low confidence;
# beyond that the shot stays unattributed.
SHUTTLE_HIT_LIKELY_RADIUS_M = 0.9
SHUTTLE_HIT_UNCERTAIN_RADIUS_M = 1.5
# Max frame distance between a shot and the shuttle sample used for
# the contact-position lookup.
SHOT_LOOKUP_MAX_FRAMES = 3


def _span_containing(
    frame_idx: Optional[int],
    rally_spans: List[Tuple[int, int]],
) -> Optional[int]:
    """1-based rally id whose span contains ``frame_idx`` (None outside)."""
    if frame_idx is None:
        return None
    for rally_id, (span_start, span_end) in enumerate(rally_spans, start=1):
        if span_start <= frame_idx <= span_end:
            return rally_id
    return None


def _nearest_series_court_point(
    series: List[ShuttlePoint],
    frame_idx: int,
    max_gap: int = SHOT_LOOKUP_MAX_FRAMES,
) -> Optional[Tuple[float, float]]:
    """Court-projection of the shuttle closest in time to ``frame_idx``."""
    best: Optional[Tuple[int, Tuple[float, float]]] = None
    for point in series:
        if point.court_x is None or point.court_y is None:
            continue
        distance = abs(point.frame_idx - frame_idx)
        if distance > max_gap:
            continue
        if best is None or distance < best[0]:
            best = (distance, (point.court_x, point.court_y))
    return best[1] if best is not None else None


def _attribute_shot_to_player(
    shot: ShuttleShot,
    shuttle_series: List[ShuttlePoint],
    tracks: Dict[int, Any],
    label_map: Dict[int, str],
    start_frame: int,
) -> Tuple[Optional[str], Optional[float], str]:
    """Best-guess hitter for a shuttle shot (label, distance_m, confidence).

    The shuttle tracker shows the shuttle, not the racket: attribution is
    positional only. The labeled player whose court-space position is
    closest to the shuttle's contact point is named; the confidence honest
    band states how far away they actually were. ``start_frame`` is the
    track-array anchor (offset 0 of every track's positions list).
    """
    contact = _nearest_series_court_point(shuttle_series, shot.frame_idx)
    if contact is None:
        return None, None, "unknown"
    best_label: Optional[str] = None
    best_distance: Optional[float] = None
    for track_id, track in tracks.items():
        label = label_map.get(track_id) or track.player_label
        if not label:
            continue
        offset = shot.frame_idx - start_frame
        positions = track.positions or []
        if not (0 <= offset < len(positions)):
            continue
        pos = positions[offset]
        if pos is None:
            continue
        step = _distance_m(pos, contact)
        if best_distance is None or step < best_distance:
            best_distance = step
            best_label = label
    if best_label is None or best_distance is None:
        return None, None, "unknown"
    if best_distance <= SHUTTLE_HIT_LIKELY_RADIUS_M:
        confidence = "likely"
    elif best_distance <= SHUTTLE_HIT_UNCERTAIN_RADIUS_M:
        confidence = "uncertain"
    else:
        best_label, confidence = None, "unknown"
    return best_label, (
        None if best_distance is None else round(best_distance, 2)
    ), confidence


def _annotate_shot_rows(
    shuttle_shots: List[ShuttleShot],
    shuttle_series: List[ShuttlePoint],
    tracks: Dict[int, Any],
    label_map: Dict[int, str],
    rally_spans: List[Tuple[int, int]],
    fps: float,
    start_frame: int,
) -> List[Dict[str, Any]]:
    """JSON shot-event rows for the MLLM: timing, kinematics, hitter."""
    rows: List[Dict[str, Any]] = []
    for shot in shuttle_shots:
        hitter, hit_distance, confidence = _attribute_shot_to_player(
            shot, shuttle_series, tracks, label_map, start_frame
        )
        landing = shot.landing_court
        zone = side = None
        if landing is not None:
            depth, width = landing_zone_name(landing[0], landing[1])
            side = "near_half" if landing[0] < NET_X_M else "far_half"
            zone = f"{depth}_{width}"
        rows.append({
            "frame_idx": shot.frame_idx,
            "t_sec": round(shot.frame_idx / fps, 2) if fps > 0 else None,
            "rally_id": _span_containing(shot.frame_idx, rally_spans),
            "type": shot.shot_type,
            "speed_in_m_s": (
                round(shot.speed_in_m_s, 2)
                if shot.speed_in_m_s is not None else None
            ),
            "speed_out_m_s": (
                round(shot.speed_out_m_s, 2)
                if shot.speed_out_m_s is not None else None
            ),
            "travel_m": (
                round(shot.travel_m, 2) if shot.travel_m is not None else None
            ),
            "contact_height_vs_head": (
                round(shot.contact_height_vs_head, 3)
                if shot.contact_height_vs_head is not None else None
            ),
            "landing_zone": zone,
            "landing_side": side,
            "likely_hitter": hitter,
            "hitter_confidence": confidence,
            "hitter_distance_m": hit_distance,
        })
    return rows


def _court_zone_counts(
    positions: List[Optional[Tuple[float, float]]],
    base: Tuple[float, float],
) -> Dict[str, int]:
    """Occupancy histogram relative to the player's own base position.

    Depth bands (metres from base): at_base <=0.8 (BASE_HOLD_M), mid
    0.8-2.5, deep >2.5. Width bands: left/centre/right third relative to
    base y. Counts positions only (missing frames omitted); keys like
    'mid_court_left'. Zones are position facts and stay honest regardless
    of identity confidence, so they are always computed.
    """
    counts: Dict[str, int] = {}
    for pos in positions:
        if pos is None:
            continue
        dx = pos[0] - base[0]
        dy = pos[1] - base[1]
        depth = (
            "at_base" if abs(dx) <= BASE_HOLD_M
            else "mid_court" if abs(dx) <= 2.5
            else "deep_court"
        )
        width = "centre" if abs(dy) <= 0.5 else ("left" if dy < 0 else "right")
        key = f"{depth}_{width}"
        counts[key] = counts.get(key, 0) + 1
    return counts


def _build_rally_detail(
    rally_id: int,
    span: Tuple[int, int],
    fps: float,
    primary_pack: Optional[Dict[str, Any]],
    opponent_pack: Optional[Dict[str, Any]],
    kin_by_track: Dict[int, PlayerKinematics],
    annotated_shots: List[Dict[str, Any]],
    base: Tuple[float, float],
) -> Dict[str, Any]:
    """MLLM-facing per-rally detail block.

    ``shots`` are the annotated shuttle-event rows inside this rally,
    ``opponent`` carries a lightweight snapshot of the other player's
    rally, and ``zones`` is the primary player's court occupancy. Only
    defined fields are emitted; an empty block stays truthy-safe for the
    dataclass default.
    """
    r_start, r_end = span
    detail: Dict[str, Any] = {"fps": fps}

    rally_shots = [
        row for row in annotated_shots if row.get("rally_id") == rally_id
    ]
    if rally_shots:
        detail["shots"] = rally_shots

    if primary_pack is not None:
        track = primary_pack["track"]
        positions_slice, _, _ = _slice_track_window(
            track, r_start, r_end, primary_pack["start_frame"]
        )
        zones = _court_zone_counts(positions_slice, base)
        if zones:
            detail["court_zones"] = zones

    if opponent_pack is not None:
        track = opponent_pack["track"]
        kin = kin_by_track[opponent_pack["track_id"]]
        positions_slice, _, _ = _slice_track_window(
            track, r_start, r_end, opponent_pack["start_frame"]
        )
        valid = [p for p in positions_slice if p is not None]
        speed_lo = max(0, r_start - opponent_pack["start_frame"])
        speed_hi = min(
            len(kin.speeds_m_s), r_end - opponent_pack["start_frame"] + 1
        )
        speeds = [
            kin.speeds_m_s[i]
            for i in range(speed_lo, speed_hi)
            if kin.speeds_m_s[i] is not None
        ]
        detail["opponent"] = {
            "label": opponent_pack.get("label"),
            "track_id": opponent_pack.get("track_id"),
            "distance_covered_m": round(
                _distance_covered(positions_slice, max_gap=10), 2
            ),
            "avg_speed_m_s": _round2(_mean(speeds) if speeds else None),
            "max_speed_m_s": _round2(max(speeds) if speeds else None),
            "avg_court_x": (
                _round2(_mean([p[0] for p in valid])) if valid else None
            ),
            "avg_court_y": (
                _round2(_mean([p[1] for p in valid])) if valid else None
            ),
        }

    return detail


def _build_rally_metrics(
    rally_id: int,
    span: Tuple[int, int],
    fps: float,
    primary: Optional[Dict[str, Any]],
    kin: Optional[PlayerKinematics],
    shuttle_series: List[ShuttlePoint],
    shuttle_shots: List[ShuttleShot],
    config: PipelineConfig,
    annotated_shots: Optional[List[Dict[str, Any]]] = None,
    opponent_pack: Optional[Dict[str, Any]] = None,
    kin_by_track: Optional[Dict[int, PlayerKinematics]] = None,
    base: Tuple[float, float] = (3.35, 3.05),
    set_id: int = 1,
) -> RallyMetrics:
    """RallyMetrics for one rally span for the primary (chosen) player."""
    r_start, r_end = span
    duration = max(0.0, (r_end - r_start) / fps)

    rally_speeds: List[Optional[float]] = []
    rally_footwork: List[str] = []
    rally_positions: List[Optional[Tuple[float, float]]] = []
    if primary is not None and kin is not None:
        track = primary["track"]
        offset = primary["start_frame"]
        positions_slice, local_lo, local_hi = _slice_track_window(
            track, r_start, r_end, offset
        )
        rally_positions = positions_slice
        idx = local_lo
        for pos in positions_slice:
            rally_speeds.append(kin.speeds_m_s[idx] if idx < len(kin.speeds_m_s) else None)
            rally_footwork.append(kin.footwork[idx] if idx < len(kin.footwork) else "unknown")
            idx += 1
    else:
        rally_positions = [None] * (r_end - r_start + 1)

    distance_m = _distance_covered(
        rally_positions, max_gap=int(config.interpolation_max_gap)
    )
    valid_speeds = [s for s in rally_speeds if s is not None]

    rally_recoveries: List[RecoveryEvent] = []
    returned_times: List[float] = []
    if primary is not None:
        for event in primary["recoveries"]:
            if r_start <= event.start_frame <= r_end and event.returned:
                rally_recoveries.append(event)
                returned_times.append(event.duration_s)

    # Shuttle metrics within the rally.
    rally_shots = [s for s in shuttle_shots if r_start <= s.frame_idx <= r_end]
    rally_points = [p for p in shuttle_series if r_start <= p.frame_idx <= r_end]
    shuttle_visibility = (
        sum(1 for p in rally_points if p.visibility > 0.5) / len(rally_points)
    ) if rally_points else 0.0

    fastest_shot = None
    if rally_shots:
        with_speed = [s for s in rally_shots if s.speed_out_m_s is not None]
        if with_speed:
            fastest_shot = max(with_speed, key=lambda s: s.speed_out_m_s)  # type: ignore[arg-type, return-value]

    stroke_type: Optional[str] = None
    if config.enable_stroke_classification:
        if rally_shots:
            stroke_type = _dominant_label([s.shot_type for s in rally_shots])
        elif primary is not None and config.enable_stroke_classification:
            track = primary["track"]
            kp_slice = list(track.keypoints or [])[
                max(0, r_start - primary["start_frame"]):
                max(0, r_end - primary["start_frame"] + 1)
            ]
            if any(kp is not None for kp in kp_slice):
                wrist_speeds = _wrist_speeds_px(kp_slice, fps)
                best, best_i = -1.0, -1
                for i, speed in enumerate(wrist_speeds):
                    if speed is not None and speed > best:
                        best, best_i = speed, i
                stroke_type = pose_based_stroke(kp_slice, wrist_speeds, best_i)

    # Biomechanics for the primary player in this rally.
    avg_elbow = avg_torsion = avg_knee = impact_elbow = None
    impact_frame: Optional[int] = None
    if primary is not None:
        track = primary["track"]
        kp_slice = list(track.keypoints or [])[
            max(0, r_start - primary["start_frame"]):
            max(0, r_end - primary["start_frame"] + 1)
        ]
        if any(kp is not None for kp in kp_slice):
            bio = compute_rally_biomechanics(kp_slice, fps)
            avg_elbow = bio["avg_elbow_angle"]
            avg_knee = bio["avg_lunge_knee_angle"]
            avg_torsion = bio["avg_torsion_angle"]
            impact_elbow = bio["impact_elbow_angle"]
            if bio["impact_index"] >= 0:
                impact_frame = r_start + bio["impact_index"]

    coverage = 0
    denominator = (r_end - r_start + 1)
    if primary is not None:
        coverage = sum(1 for p in rally_positions if p is not None)
        denominator = max(denominator, len(rally_positions))
    seen_ratio = coverage / denominator if denominator else 0.0

    return RallyMetrics(
        rally_id=rally_id,
        set_id=set_id,
        start_frame=r_start,
        end_frame=r_end,
        duration_sec=round(duration, 3),
        player_track_id=(
            primary.get("track_id") if primary is not None else None
        ),
        player_label=primary.get("label") if primary is not None else None,
        avg_elbow_angle=round(avg_elbow, 1) if avg_elbow is not None else 0.0,
        avg_torsion_angle=round(avg_torsion, 1) if avg_torsion is not None else 0.0,
        avg_lunge_knee_angle=round(avg_knee, 1) if avg_knee is not None else 0.0,
        impact_frame=impact_frame,
        impact_elbow_angle=round(impact_elbow, 1) if impact_elbow is not None else None,
        distance_covered_m=round(distance_m, 3),
        avg_speed_m_s=round(float(np.mean(valid_speeds)), 3) if valid_speeds else 0.0,
        max_speed_m_s=round(float(np.max(valid_speeds)), 3) if valid_speeds else 0.0,
        recovery_time_s=(
            round(float(np.mean(returned_times)), 3) if returned_times else None
        ),
        footwork_pattern=_dominant_label(rally_footwork),
        stroke_type=stroke_type,
        shuttle_visibility=round(shuttle_visibility, 3),
        estimated_shots=len(rally_shots),
        contact_height_vs_head=(
            round(fastest_shot.contact_height_vs_head, 3)
            if fastest_shot is not None and fastest_shot.contact_height_vs_head is not None
            else None
        ),
        incoming_speed_m_s=(
            round(fastest_shot.speed_in_m_s, 2)
            if fastest_shot is not None and fastest_shot.speed_in_m_s is not None
            else None
        ),
        outgoing_speed_m_s=(
            round(fastest_shot.speed_out_m_s, 2)
            if fastest_shot is not None and fastest_shot.speed_out_m_s is not None
            else None
        ),
        labels_seen_ratio=round(seen_ratio, 3),
        labels_verified_ratio=round(seen_ratio, 3),
        player_coverage_ratio=round(seen_ratio, 3),
        detail=_build_rally_detail(
            rally_id,
            span,
            fps,
            primary,
            opponent_pack,
            kin_by_track or {},
            annotated_shots or [],
            base,
        ),
    )


def _distance_covered(
    positions: List[Optional[Tuple[float, float]]],
    max_gap: int = 10,
) -> float:
    """Path length over a position slice (consecutive valid samples).

    Displacements spanning frame gaps longer than max_gap are skipped: those
    are tracking holes, not motion, and counting them fabricates distance.
    """
    total = 0.0
    prev: Optional[Tuple[int, Tuple[float, float]]] = None
    for idx, pos in enumerate(positions):
        if pos is None:
            continue
        if prev is not None and idx - prev[0] <= max_gap:
            total += _distance_m(prev[1], pos)
        prev = (idx, pos)
    return total


def _build_players_data(
    tracks: Dict[int, Any],
    label_map: Dict[int, str],
    kin_by_track: Dict[int, PlayerKinematics],
    recoveries_by_track: Dict[int, List[RecoveryEvent]],
    start_frame: int,
    fps: float,
    base: Optional[Tuple[float, float]] = None,
    annotated_shots: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Per-player telemetry: summary stats, footwork counts, per-frame rows.

    MLLM extras when ``base``/``annotated_shots`` arrive: whole-match court
    zone occupancy, time-at-base ratio, and stroke counts attributed by
    shuttle-contact proximity (likely_hitter == this label).
    """
    players_data: Dict[str, Dict[str, Any]] = {}
    used_labels: Dict[str, int] = {}
    for track_id, track in tracks.items():
        label = label_map.get(track_id) or track.player_label or f"track_{track_id}"
        if label in players_data:
            used_labels[label] = used_labels.get(label, 0) + 1
            label = f"{label}_{used_labels[label]}"
        kin = kin_by_track[track_id]

        recovery_events = recoveries_by_track.get(track_id, [])
        returned_times = [e.duration_s for e in recovery_events if e.returned]
        players_data[label] = {
            "track_id": int(track_id),
            "frames_tracked": int(track.frames_tracked),
            "frames_seen": int(track.frames_seen),
            "coverage_ratio": round(track.coverage_ratio, 3),
            "total_distance_m": round(kin.total_distance_m, 3),
            "avg_speed_m_s": round(kin.avg_speed_m_s, 3) if kin.avg_speed_m_s is not None else 0.0,
            "max_speed_m_s": round(kin.max_speed_m_s, 3) if kin.max_speed_m_s is not None else 0.0,
            "recovery_count": len(recovery_events),
            "recovery_count_returned": len(returned_times),
            "avg_recovery_time_s": (
                round(float(np.mean(returned_times)), 3) if returned_times else None
            ),
            "footwork_counts": {
                name: sum(1 for f in kin.footwork if f == name)
                for name in FOOTWORK_LABELS + ("unknown",)
            },
            "dominant_footwork": _dominant_label(kin.footwork),
        }
        if base is not None:
            players_data[label]["court_zones"] = _court_zone_counts(
                track.positions or [], base
            )
        valid_rows = sum(
            1 for pos in (track.positions or []) if pos is not None
        )
        at_base_rows = sum(
            1 for flag in kin.at_base if flag
        )
        if valid_rows:
            players_data[label]["time_at_base_ratio"] = round(
                at_base_rows / valid_rows, 3
            )
        if annotated_shots is not None and label:
            own_shots = [
                shot for shot in annotated_shots
                if shot.get("likely_hitter") == label
            ]
            players_data[label]["shots_hit"] = len(own_shots)
            shots_by_confidence = {
                "likely": sum(
                    1 for shot in own_shots
                    if shot.get("hitter_confidence") == "likely"
                ),
                "uncertain": sum(
                    1 for shot in own_shots
                    if shot.get("hitter_confidence") == "uncertain"
                ),
            }
            players_data[label]["shot_attribution"] = shots_by_confidence
            stroke_counts: Dict[str, int] = {}
            for shot in own_shots:
                stroke_counts[shot["type"]] = (
                    stroke_counts.get(shot["type"], 0) + 1
                )
            if stroke_counts:
                players_data[label]["stroke_counts"] = stroke_counts
    return players_data


def _build_shuttle_summary(
    shuttle_series: List[ShuttlePoint],
    shuttle_shots: List[ShuttleShot],
    annotated_shots: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Global shuttle analysis: speeds (m/s), shots, landing zones, frames.

    ``annotated_shots`` carries the per-shot rows shared with the rally
    detail blocks (t_sec, rally_id, hitter attribution); when absent the
    summary falls back to bare shot rows (no timing/attribution).
    """
    visible_points = [p for p in shuttle_series if p.visibility > 0.5]
    speeds_all = [p.speed_m_s for p in shuttle_series if p.speed_m_s is not None]
    has_court = any(p.court_x is not None for p in shuttle_series)

    landing_hist: Dict[str, int] = {}
    if annotated_shots is not None:
        for shot in annotated_shots:
            zone = shot.get("landing_zone")
            if zone:
                landing_hist[zone] = landing_hist.get(zone, 0) + 1
        shots_out = annotated_shots
    else:
        shots_out: List[Dict[str, Any]] = []
        for shot in shuttle_shots:
            landing = shot.landing_court
            if landing is None:
                landing = _landing_point_from(
                    [p for p in shuttle_series if p.court_x is not None],
                    shot.frame_idx,
                )
            zone = side = None
            if landing is not None:
                depth, width = landing_zone_name(landing[0], landing[1])
                side = "near_half" if landing[0] < NET_X_M else "far_half"
                zone = f"{depth}_{width}"
                hist_key = f"{depth}_{width}"
                landing_hist[hist_key] = landing_hist.get(hist_key, 0) + 1
            shots_out.append({
                "frame_idx": shot.frame_idx,
                "type": shot.shot_type,
                "speed_in_m_s": (
                    round(shot.speed_in_m_s, 2)
                    if shot.speed_in_m_s is not None else None
                ),
                "speed_out_m_s": (
                    round(shot.speed_out_m_s, 2)
                    if shot.speed_out_m_s is not None else None
                ),
                "angle_change_deg": (
                    round(shot.angle_change_deg, 1)
                    if shot.angle_change_deg is not None else None
                ),
                "travel_m": (
                    round(shot.travel_m, 2)
                    if shot.travel_m is not None else None
                ),
                "contact_height_vs_head": (
                    round(shot.contact_height_vs_head, 3)
                    if shot.contact_height_vs_head is not None else None
                ),
                "landing_zone": zone,
                "landing_side": side,
            })

    return {
        "available": bool(shuttle_series),
        "speed_unit": "m/s (court-projected)" if has_court else "unavailable",
        "detection_count": len(shuttle_series),
        "visible_ratio": (
            round(len(visible_points) / len(shuttle_series), 3)
            if shuttle_series else 0.0
        ),
        "avg_speed_m_s": _round2(_mean(speeds_all)),
        "max_speed_m_s": _round2(_max_val(speeds_all)),
        "total_shots": len(shuttle_shots),
        "shot_type_counts": {
            name: sum(1 for s in shuttle_shots if s.shot_type == name)
            for name in sorted({s.shot_type for s in shuttle_shots})
        },
        "shots": shots_out,
        "landing_zones": landing_hist,
    }


def _round2(value: Optional[float]) -> Optional[float]:
    """Round to 2 decimals (None-safe)."""
    return None if value is None else round(value, 2)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def run_tactical_analysis(
    stage3_output: Optional[Stage3Output],
    homography: Any,
    stage2_shuttle: Optional[Stage2ShuttleOutput] = None,
    shuttle_tracker: Optional[Any] = None,
    video_path: Optional[str] = None,
    frame_bounds: Optional[Tuple[int, int]] = None,
    config: Optional[PipelineConfig] = None,
    stage2_output: Optional[Stage2Output] = None,
    play_spans: Optional[List[Tuple[int, int]]] = None,
) -> Stage4Output:
    """Compute the complete Stage 4 match telemetry.

    Args:
        stage3_output: Stage 3 tracks (smoothed court positions per player).
        homography: CourtHomography instance for pixel -> court projection.
        stage2_shuttle: TrackNet shuttle detections (Stage 2B output).
        shuttle_tracker: Legacy ShuttleTracker (fallback detection source).
        video_path: Video path; used to resolve fps when unknown.
        frame_bounds: (start_frame, end_frame) match window from cleanup.
        config: Pipeline configuration.
        play_spans: Play-span mask-pass output ((start, end) spans of actual
            play) when the fast pipeline trimmed dead time upstream; rally
            spans get clipped to these regions. None keeps the legacy
            behaviour (tests, seeded app runs without the mask pass).

    Returns:
        Stage4Output whose MatchTelemetry carries macro statistics, per-rally
        metrics for the primary (chosen) player, per-player tactical series
        (speed/accel/distance/footwork/recovery), and the shuttle analysis in
        real units (m/s via the homography) with shot events and landing
        zones.
    """
    if config is None:
        config = PipelineConfig()

    fps = _resolve_fps(stage2_shuttle, video_path)
    base = (float(config.base_position[0]), float(config.base_position[1]))
    print(f"[STAGE 4] Tactical analysis: fps={fps:.2f}, base={base}")

    tracks: Dict[int, Any] = dict(stage3_output.tracks) if stage3_output else {}
    if frame_bounds is not None:
        start_frame = int(frame_bounds[0])
        num_frames = int(frame_bounds[1]) - start_frame + 1
    else:
        start_frame = 0
        num_frames = max((len(t.positions or []) for t in tracks.values()), default=0)

    # Kinematics + footwork + recovery per track.
    max_gap = int(config.interpolation_max_gap)
    kin_by_track: Dict[int, PlayerKinematics] = {}
    recoveries_by_track: Dict[int, List[RecoveryEvent]] = {}
    for track_id, track in tracks.items():
        kin = compute_kinematics(track.positions or [], fps, base, max_gap)
        kin.footwork = classify_footwork_frames(
            track.positions or [], kin, fps, base,
            enabled=config.enable_footwork_classification, max_gap=max_gap,
        )
        kin_by_track[track_id] = kin
        recoveries_by_track[track_id] = detect_recoveries(kin, start_frame, fps)

    # Keyframe index of (body height, keypoints) for contact-height matching.
    tracks_by_frame: Dict[int, List[Tuple[float, List[KeyPoint]]]] = {}
    for track in tracks.values():
        for i, keypoints in enumerate(track.keypoints or []):
            if keypoints is None:
                continue
            body_height = _body_height_px(keypoints)
            if body_height is None:
                continue
            tracks_by_frame.setdefault(start_frame + i, []).append(
                (body_height, keypoints)
            )

    # Shuttle series (court-projected m/s) + shot events.
    shuttle_series = build_shuttle_series(
        stage2_shuttle, homography, fps, shuttle_tracker
    )
    shuttle_shots = detect_shuttle_shots(shuttle_series, fps, tracks_by_frame)
    print(
        f"[STAGE 4] Shuttle points: {len(shuttle_series)}, "
        f"shots detected: {len(shuttle_shots)}"
    )

    # Rally segmentation: use player stillness as primary (reliable),
    # enrich with shuttle data. Only use shuttle gaps when detection
    # density is high enough to be trustworthy.
    shuttle_active: Optional[List[bool]] = None
    if shuttle_series:
        shuttle_active = [False] * num_frames
        flight_tolerance_frames = 3
        for point in shuttle_series:
            if point.visibility is not None and point.visibility < 0.4:
                continue
            local = point.frame_idx - start_frame
            if local < 0:
                continue
            for delta in range(-flight_tolerance_frames, flight_tolerance_frames + 1):
                active = local + delta
                if 0 <= active < num_frames:
                    shuttle_active[active] = True
    rally_spans = _rally_spans_from_players(
        kin_by_track, start_frame, num_frames, shuttle_active
    )
    segmentation_mode = "player-stillness"

    # Compute shuttle detection density to decide if shuttle gaps are usable
    shuttle_density = 0.0
    if shuttle_series and num_frames > 0:
        # Only count detections with reasonable visibility
        visible_shuttle = [p for p in shuttle_series if p.visibility > 0.5]
        shuttle_density = len(visible_shuttle) / num_frames

    # If shuttle density is high (>= 0.3 = detections in 30%+ frames),
    # use shuttle gaps to further split/merge player-stillness rallies
    if shuttle_density >= 0.3 and len(visible_shuttle) >= 2:
        shuttle_spans = _rally_spans_from_shuttle(
            visible_shuttle, start_frame, num_frames, allow_fallback=False
        )
        if shuttle_spans:
            # Merge player-stillness rallies with shuttle-gap boundaries
            rally_spans = _merge_rally_spans(rally_spans, shuttle_spans)
            segmentation_mode = "player-stillness+shuttle-gaps"

    # Play-span clip: when the upstream mask pass trimmed dead time, rally
    # spans must not extend into regions proven standing-still. Pieces that
    # end up below a viable rally length after clipping are boundary noise.
    if play_spans:
        ordered_spans = sorted((int(a), int(b)) for a, b in play_spans)
        min_piece_frames = max(6, int(round(0.5 * fps)))
        clipped: List[Tuple[int, int]] = []
        for r_start, r_end in rally_spans:
            for s_start, s_end in ordered_spans:
                lo = max(r_start, s_start)
                hi = min(r_end, s_end)
                if hi >= lo and hi - lo + 1 >= min_piece_frames:
                    clipped.append((lo, hi))
        if clipped:
            rally_spans = clipped
            segmentation_mode += "+play-spans-clip"

    # Fallback: if no rallies found at all, use whole window
    if not rally_spans:
        segmentation_mode = "whole-window-fallback"
        rally_spans = [(start_frame, start_frame + num_frames - 1)]

    print(
        f"[STAGE 4] Rallies segmented: {len(rally_spans)} "
        f"({segmentation_mode}, shuttle_density={shuttle_density:.3f})"
    )

    label_map: Dict[int, str] = dict(stage3_output.track_id_to_label) if stage3_output else {}
    for track_id, track in tracks.items():
        label = label_map.get(track_id) or track.player_label
        if label:
            label_map[track_id] = label

    primary_track_id = _select_primary_track(stage3_output)
    print(f"[STAGE 4] Primary track: {primary_track_id}")

    telemetry = _assemble_telemetry(
        stage3_output=stage3_output,
        tracks=tracks,
        label_map=label_map,
        kin_by_track=kin_by_track,
        recoveries_by_track=recoveries_by_track,
        shuttle_series=shuttle_series,
        shuttle_shots=shuttle_shots,
        rally_spans=rally_spans,
        start_frame=start_frame,
        num_frames=num_frames,
        fps=fps,
        base=base,
        primary_track_id=primary_track_id,
        config=config,
        video_path=video_path,
        frame_bounds=frame_bounds,
        stage2_output=stage2_output,
    )
    return telemetry


def _merge_rally_spans(
    player_spans: List[Tuple[int, int]],
    shuttle_spans: List[Tuple[int, int]],
) -> List[Tuple[int, int]]:
    """Merge player-stillness rally spans with shuttle-gap spans.

    Strategy: split player spans at shuttle-gap boundaries, but only
    keep resulting segments that meet MIN_RALLY_FRAMES.
    """
    if not player_spans or not shuttle_spans:
        return player_spans

    # Extract shuttle gap boundaries (end of one shuttle span + 1 = start of next)
    shuttle_gap_starts = []
    for i in range(len(shuttle_spans) - 1):
        gap_start = shuttle_spans[i][1] + 1
        gap_end = shuttle_spans[i + 1][0] - 1
        if gap_start <= gap_end:
            # There's a gap between shuttle spans
            mid_point = (gap_start + gap_end) // 2
            shuttle_gap_starts.append(mid_point)

    # Split player spans at shuttle gap mid-points
    result: List[Tuple[int, int]] = []
    for p_start, p_end in player_spans:
        current_start = p_start
        for gap_mid in shuttle_gap_starts:
            if p_start < gap_mid < p_end:
                # Split here if both parts are long enough
                left_len = gap_mid - current_start
                right_len = p_end - gap_mid + 1
                if left_len >= MIN_RALLY_FRAMES and right_len >= MIN_RALLY_FRAMES:
                    result.append((current_start, gap_mid - 1))
                    current_start = gap_mid
        result.append((current_start, p_end))

    # Filter out too-short segments
    result = [s for s in result if s[1] - s[0] + 1 >= MIN_RALLY_FRAMES]

    return result if result else player_spans


def _rally_spans_from_shuttle(
    series: List[ShuttlePoint],
    start_frame: int,
    num_frames: int,
    allow_fallback: bool = True,
) -> List[Tuple[int, int]]:
    """Shuttle-gap rally spans, clamped to the analysis window.

    With ``allow_fallback`` disabled the helper returns only genuinely
    shuttle-backed spans (an empty list when none reach the minimum length) —
    the caller then decides between player-stillness segmentation and the
    keep-one-span rescue, instead of a long video silently becoming one
    giant "rally".
    """
    window_end = start_frame + num_frames - 1
    spans: List[Tuple[int, int]] = []
    for seg_start, seg_end in segment_rallies_by_shuttle(series):
        span_start = max(series[seg_start].frame_idx, start_frame)
        span_end = min(series[seg_end].frame_idx, window_end)
        if span_end - span_start + 1 >= MIN_RALLY_FRAMES:
            spans.append((span_start, span_end))
    if not spans and series and allow_fallback:
        # Short-window shuttle data: keep one span so shuttle metrics survive.
        spans.append((
            max(series[0].frame_idx, start_frame),
            min(series[-1].frame_idx, window_end),
        ))
    return spans


def _rally_spans_from_players(
    kin_by_track: Dict[int, PlayerKinematics],
    start_frame: int,
    num_frames: int,
    shuttle_active: Optional[List[bool]] = None,
) -> List[Tuple[int, int]]:
    """Player-stillness rally spans in video-frame coordinates."""
    return [
        (start_frame + local_start, start_frame + local_end)
        for local_start, local_end
        in segment_rallies_by_players(kin_by_track, num_frames, shuttle_active)
    ]


def _assemble_telemetry(
    stage3_output: Optional[Stage3Output],
    tracks: Dict[int, Any],
    label_map: Dict[int, str],
    kin_by_track: Dict[int, PlayerKinematics],
    recoveries_by_track: Dict[int, List[RecoveryEvent]],
    shuttle_series: List[ShuttlePoint],
    shuttle_shots: List[ShuttleShot],
    rally_spans: List[Tuple[int, int]],
    start_frame: int,
    num_frames: int,
    fps: float,
    base: Tuple[float, float],
    primary_track_id: Optional[int],
    config: PipelineConfig,
    video_path: Optional[str],
    frame_bounds: Optional[Tuple[int, int]],
    stage2_output: Optional[Stage2Output] = None,
) -> Stage4Output:
    """Assemble the MatchTelemetry dataclass from the precomputed pieces."""
    primary_pack: Optional[Dict[str, Any]] = None
    if primary_track_id is not None and primary_track_id in tracks:
        primary_pack = {
            "track": tracks[primary_track_id],
            "start_frame": start_frame,
            "recoveries": recoveries_by_track.get(primary_track_id, []),
            "track_id": primary_track_id,
            "label": label_map.get(primary_track_id),
        }

    # Opponent pack: the best-coverage track carrying a DIFFERENT label than
    # the primary. Only labeled tracks qualify — an unlabeled fragment must
    # not silently masquerade as the opponent in coach-facing telemetry.
    opponent_pack: Optional[Dict[str, Any]] = None
    primary_label = label_map.get(primary_track_id)
    if primary_label is not None:
        candidates = [
            tid for tid, label in label_map.items()
            if tid in tracks and label and label != primary_label
        ]
        if candidates:
            wanted = "B" if primary_label == "A" else "A"
            ordered = sorted(
                candidates,
                key=lambda tid: tracks[tid].coverage_ratio,
                reverse=True,
            )
            preferred = [tid for tid in ordered if label_map[tid] == wanted]
            opponent_tid = (preferred or ordered)[0]
            opponent_pack = {
                "track": tracks[opponent_tid],
                "start_frame": start_frame,
                "recoveries": recoveries_by_track.get(opponent_tid, []),
                "track_id": opponent_tid,
                "label": label_map.get(opponent_tid),
            }

    # Annotated shuttle shot rows: timing + rally id + hitter attribution,
    # shared by the rally detail blocks and the global shuttle summary.
    annotated_shots = _annotate_shot_rows(
        shuttle_shots, shuttle_series, tracks, label_map, rally_spans, fps,
        start_frame,
    )

    # Rally ids/sets are internal bookkeeping only (activity windows for
    # aggregation + Stage 4.5 anchors); the coach MLLM never sees them.
    rally_breakdown = [
        _build_rally_metrics(
            rally_id,
            span,
            fps,
            primary_pack,
            kin_by_track.get(primary_track_id) if primary_pack else None,
            shuttle_series,
            shuttle_shots,
            config,
            annotated_shots=annotated_shots,
            opponent_pack=opponent_pack,
            kin_by_track=kin_by_track,
            base=base,
            set_id=1,
        )
        for rally_id, span in enumerate(rally_spans, start=1)
    ]

    players_data = _build_players_data(
        tracks, label_map, kin_by_track, recoveries_by_track, start_frame, fps,
        base=base, annotated_shots=annotated_shots,
    )

    primary_kin = kin_by_track.get(primary_track_id) if primary_track_id is not None else None
    avg_speeds = [
        k.avg_speed_m_s for k in kin_by_track.values()
        if k.avg_speed_m_s is not None
    ]
    max_speeds = [
        k.max_speed_m_s for k in kin_by_track.values()
        if k.max_speed_m_s is not None
    ]
    returned_times = [
        e.duration_s
        for events in recoveries_by_track.values() for e in events
        if e.returned
    ]
    shot_speeds = [
        s.speed_out_m_s for s in shuttle_shots if s.speed_out_m_s is not None
    ]

    macro_statistics: Dict[str, Any] = {
        "total_rallies": len(rally_spans),
        "total_distance_m": round(primary_kin.total_distance_m, 3) if primary_kin else 0.0,
        "total_distance_m_all_players": round(
            sum(p["total_distance_m"] for p in players_data.values()), 3
        ),
        "avg_speed_m_s": _round2(_mean(avg_speeds)) or 0.0,
        "max_speed_m_s": _round2(_max_val(max_speeds)) or 0.0,
        "total_recoveries": sum(len(e) for e in recoveries_by_track.values()),
        "avg_recovery_time_s": _round2(_mean(returned_times)),
        "total_shots": len(shuttle_shots),
        "avg_shot_speed_m_s": _round2(_mean(shot_speeds)),
        "max_shot_speed_m_s": _round2(_max_val(shot_speeds)),
        "avg_rally_duration_s": _round2(
            _mean([r.duration_sec for r in rally_breakdown])
        ) or 0.0,
    }

    # MLLM focus points: the fastest attributed shot and the longest rally,
    # each with a video timestamp the coach can sample frames around.
    fastest_shots = [
        shot for shot in annotated_shots
        if shot.get("speed_out_m_s") is not None
        and shot.get("likely_hitter")
    ]
    if fastest_shots:
        macro_statistics["fastest_shot"] = max(
            fastest_shots, key=lambda shot: shot["speed_out_m_s"]
        )
    if rally_breakdown:
        longest_rally = max(
            rally_breakdown, key=lambda rally: rally.duration_sec
        )
        macro_statistics["longest_rally"] = {
            "rally_id": longest_rally.rally_id,
            "start_frame": longest_rally.start_frame,
            "end_frame": longest_rally.end_frame,
            "duration_sec": longest_rally.duration_sec,
        }

    shuttle_summary = _build_shuttle_summary(
        shuttle_series, shuttle_shots, annotated_shots=annotated_shots
    )

    player_tracking: Dict[str, Any] = {
        "tracks": len(tracks),
        "total_frames_tracked": sum(t.frames_tracked for t in tracks.values()),
        "avg_coverage": (
            round(float(np.mean([t.coverage_ratio for t in tracks.values()])), 3)
            if tracks else 0.0
        ),
        "players": players_data,
        "primary_track_id": primary_track_id,
        "primary_label": (
            label_map.get(primary_track_id) if primary_track_id is not None else None
        ),
    }
    dual_tracking: Dict[str, Any] = {
        "track_id_to_label": {str(k): v for k, v in label_map.items()},
    }

    match_metadata: Dict[str, Any] = {
        "video": os.path.basename(video_path) if video_path else None,
        "fps": fps,
        "frame_bounds": list(frame_bounds) if frame_bounds else None,
        "num_frames": num_frames,
        "court_length_m": COURT_LENGTH_M,
        "court_width_m": COURT_WIDTH_M,
        "base_position": [base[0], base[1]],
        "shuttle_available": bool(shuttle_series),
        "stroke_classification": bool(config.enable_stroke_classification),
        "footwork_classification": bool(config.enable_footwork_classification),
    }

    telemetry = MatchTelemetry(
        match_metadata=_jsonable(match_metadata),
        macro_statistics=_jsonable(macro_statistics),
        rally_breakdown=rally_breakdown,
        shuttle_summary=_jsonable(shuttle_summary),
        player_tracking=_jsonable(player_tracking),
        dual_tracking=_jsonable(dual_tracking),
    )
    print(
        f"[STAGE 4] Telemetry ready: {len(rally_breakdown)} rallies, "
        f"{len(tracks)} players, distance "
        f"{macro_statistics['total_distance_m']} m, max speed "
        f"{macro_statistics['max_speed_m_s']} m/s"
    )
    return Stage4Output(
        match_telemetry=telemetry,
        stage3_output=stage3_output,
        stage2_output=stage2_output,
    )
