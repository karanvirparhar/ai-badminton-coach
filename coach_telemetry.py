"""
Coach-facing telemetry builder (pipeline -> MLLM).

Turns the Stage 4 ``Stage4Output`` into the single JSON the coach LLM reads,
centered on the CHOSEN player: identity block, per-rally rows with shot
events / opponent snapshots, shuttle analysis, and the
quality + honesty blocks that keep the coach from over-claiming. Also
produces the rally list for reel/chat frame sampling and the per-rally
identity map the annotation pass renders (numpy arrays, never sent to a
model).

Legacy app consumers (coach rally timing, chat timestamp parsing) keep
working: the dict preserves the ``match_metadata``/``clip_metadata``/
``rally_breakdown`` row keys those helpers read, upgraded rather than
restructured.
"""

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from pipeline import Stage4Output
from tactical_analysis import compute_kinematics

# COCO joint indices for the watched player's elbow overlay.
_SHOULDER, _ELBOW, _WRIST = 6, 8, 10
_KEYPOINT_CONF_FLOOR = 0.3
# Same slot mapping the annotation renderer draws from.
_LABEL_SLOT = {"A": 0, "B": 1}


def _elbow_angle_deg(keypoints: Optional[List[Any]]) -> Optional[float]:
    """Right-elbow angle (deg) from COCO keypoints, as in Stage 4."""
    if not keypoints or len(keypoints) <= _WRIST:
        return None
    shoulder, elbow, wrist = (
        keypoints[_SHOULDER], keypoints[_ELBOW], keypoints[_WRIST]
    )
    joints = (shoulder, elbow, wrist)
    if any(kp is None or kp.conf < _KEYPOINT_CONF_FLOOR for kp in joints):
        return None
    v1 = (shoulder.x - elbow.x, shoulder.y - elbow.y)
    v2 = (wrist.x - elbow.x, wrist.y - elbow.y)
    n1 = math.hypot(*v1) + 1e-9
    n2 = math.hypot(*v2) + 1e-9
    cos_t = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
    return math.degrees(math.acos(cos_t))


# ---------------------------------------------------------------------------
# Identity evidence per frame (for the annotation overlay)
# ---------------------------------------------------------------------------


def _evidence_by_frame(stage3_output: Any) -> Dict[int, Dict[str, Dict[str, Any]]]:
    """frame_idx -> {label: entry} taken from the labeler pass, when seeds ran.

    Entries carry ``bbox_px`` pixel coordinates plus the honest per-label
    ``verified`` flag from DualIdentityLabeler observations.
    """
    if stage3_output is None:
        return {}
    dual = getattr(stage3_output, "dual_identity", None)
    frame_map = getattr(dual, "labels", {}) if dual is not None else {}
    evidence: Dict[int, Dict[str, Dict[str, Any]]] = {}
    for frame_idx, entries in frame_map.items():
        usable = {
            label: entry
            for label, entry in entries.items()
            if label in _LABEL_SLOT and entry.get("bbox_px") is not None
        }
        if usable:
            evidence[int(frame_idx)] = usable
    return evidence


def _tracks_by_label(stage3_output: Any) -> Dict[str, List[Any]]:
    """label -> [tracks], best coverage first (fallback identity source)."""
    if stage3_output is None:
        return {}
    grouped: Dict[str, List[Any]] = {}
    label_map = stage3_output.track_id_to_label or {}
    for track_id, track in stage3_output.tracks.items():
        label = label_map.get(track_id) or track.player_label
        if label in _LABEL_SLOT:
            grouped.setdefault(label, []).append(track)
    for label, tracks in grouped.items():
        tracks.sort(key=lambda track: track.coverage_ratio, reverse=True)
    return grouped


def _keypoint_conf(entry: Dict[str, Any]) -> Optional[List[float]]:
    conf = entry.get("keypoint_conf")
    if isinstance(conf, (list, tuple)) and conf:
        return [float(c) for c in conf[:17]]
    return None


def _build_identity_frames(
    stage3_output: Any,
    rally_rows: List[Tuple[int, int, int]],
    watched_label: str,
    track_start_frame: int,
) -> Optional[Dict[int, Dict[str, Any]]]:
    """Annotation overlay map: {rally_id: recorded arrays}.

    Uses the CONSOLIDATED track_id_to_label (same as telemetry) for stable
    identity. Falls back to per-frame labeler evidence only for verified flags.
    Rows match ``match_analysis._identity_record`` ('s array contract):

    - ``frame_idx``      int32 [N]
    - ``label_bbox``     f32   [N,2,4]  A then B; -1 when absent
    - ``label_verified`` bool  [N,2]
    - ``keypoints``      f32   [N,2,17,2] NaN when absent
    - ``keypoint_conf``  f32   [N,2,17]
    - ``chosen_bbox``    f32   [N,4] NaN when untracked
    - ``elbow``          f32   [N] NaN when no metric
    """
    # Use consolidated labels from track_id_to_label (matches telemetry)
    track_id_to_label = stage3_output.track_id_to_label or {}
    tracks = stage3_output.tracks
    
    # Get per-frame labeler evidence for verified flags only
    evidence = _evidence_by_frame(stage3_output)
    
    frames: Dict[int, List[Dict[str, Any]]] = {}
    for rally_id, start, end in rally_rows:
        rows: List[Dict[str, Any]] = []
        for frame_idx in range(start, end + 1):
            entries: Dict[str, Dict[str, Any]] = {}
            
            # Build entries from consolidated track labels
            for tid, track in tracks.items():
                label = track_id_to_label.get(tid)
                if label not in _LABEL_SLOT:
                    continue
                offset = frame_idx - track_start_frame
                positions_len = len(track.bboxes_px or [])
                if not (0 <= offset < positions_len):
                    continue
                bbox = track.bboxes_px[offset]
                if bbox is None:
                    continue
                keypoints = None
                keypoint_list = (track.keypoints or [None] * positions_len)
                if 0 <= offset < len(keypoint_list):
                    keypoints = keypoint_list[offset]
                
                # Get verified flag from per-frame evidence if available
                verified = False
                frame_evidence = evidence.get(frame_idx, {})
                if label in frame_evidence:
                    verified = frame_evidence[label].get("verified", False)
                
                entries[label] = {
                    "bbox_px": [float(v) for v in bbox],
                    "verified": verified,
                    "keypoints_px": (
                        [(kp.x, kp.y) for kp in keypoints[:17]]
                        if keypoints else None
                    ),
                    "keypoint_conf": (
                        [kp.conf for kp in keypoints[:17]]
                        if keypoints else None
                    ),
                }
            
            if not entries:
                continue
            rows.append((frame_idx, entries))
        if rows:
            frames[rally_id] = rows
    if not frames:
        return None

    records: Dict[int, Dict[str, Any]] = {}
    for rally_id, rows in frames.items():
        count = len(rows)
        record: Dict[str, Any] = {"rally_id": rally_id}
        record["frame_idx"] = np.array(
            [row[0] for row in rows], dtype=np.int32
        )
        label_bbox = np.full((count, 2, 4), -1.0, dtype=np.float32)
        label_verified = np.zeros((count, 2), dtype=bool)
        keypoints = np.full((count, 2, 17, 2), np.nan, dtype=np.float32)
        keypoint_conf = np.full((count, 2, 17), np.nan, dtype=np.float32)
        chosen_bbox = np.full((count, 4), np.nan, dtype=np.float32)
        elbow = np.full(count, np.nan, dtype=np.float32)
        for row_number, (frame_idx, entries) in enumerate(rows):
            slot_of = _LABEL_SLOT  # local alias for readability
            for label, slot in slot_of.items():
                entry = entries.get(label)
                if entry is None:
                    continue
                label_bbox[row_number, slot] = entry["bbox_px"]
                label_verified[row_number, slot] = bool(
                    entry.get("verified")
                )
                kpts = entry.get("keypoints_px")
                confs = _keypoint_conf(entry)
                if kpts:
                    keypoints[row_number, slot] = [kpt[:2] for kpt in kpts]
                if confs:
                    keypoint_conf[row_number, slot] = confs
            watched_entry = entries.get(watched_label)
            if watched_entry is not None:
                chosen_bbox[row_number] = watched_entry["bbox_px"]
                if watched_entry.get("keypoints_px"):
                    stored = watched_entry["keypoints_px"]
                    angle = _elbow_angle_flat(
                        stored, watched_entry.get("keypoint_conf")
                    )
                    if angle is not None:
                        elbow[row_number] = angle
        record["label_bbox"] = label_bbox
        record["label_verified"] = label_verified
        record["keypoints"] = keypoints
        record["keypoint_conf"] = keypoint_conf
        record["chosen_bbox"] = chosen_bbox
        record["elbow"] = elbow
        records[rally_id] = record
    return records


class _FlatKeypoint:
    """Duck-typed KeyPoint for the elbow helper (x, y[, conf])."""

    __slots__ = ("x", "y", "conf")

    def __init__(self, x: float, y: float, conf: float = 1.0):
        self.x, self.y, self.conf = x, y, conf


def _elbow_angle_flat(
    points: List[Tuple[float, float]],
    confs: Optional[List[float]],
) -> Optional[float]:
    """Elbow angle from stored (x, y) pairs (Stage 4 joint indices)."""
    if not points or len(points) <= _WRIST:
        return None
    def _conf(index: int) -> float:
        if confs is None:
            return 1.0
        return float(confs[index]) if index < len(confs) else 1.0
    keypoints = [
        _FlatKeypoint(x, y, _conf(i)) for i, (x, y) in enumerate(points[:17])
    ]
    return _elbow_angle_deg(keypoints)


# ---------------------------------------------------------------------------
# Watched player / opponent blocks
# ---------------------------------------------------------------------------


def _round_optional(value: Any, digits: int = 2) -> Optional[float]:
    return None if value is None else round(float(value), digits)


def _mean_position(values: List[Tuple[float, float]]) -> Optional[Tuple[float, float]]:
    if not values:
        return None
    return (
        float(np.mean([v[0] for v in values])),
        float(np.mean([v[1] for v in values])),
    )


def _observed_base(
    track: Any,
    fps: float,
    base: Tuple[float, float],
    max_gap: int,
) -> Optional[Tuple[float, float]]:
    """Mean court position across frames the player held near its base."""
    kin = compute_kinematics(list(track.positions or []), fps, base, max_gap)
    held = [
        pos for pos, flag in zip(track.positions or [], kin.at_base)
        if flag and pos is not None
    ]
    return _mean_position(held)


def _watched_player_block(
    match_telemetry: Any,
    player_record: Optional[Dict[str, Any]],
    fps: float,
    base: Tuple[float, float],
    max_gap: int,
    stage3_output: Any,
) -> Tuple[Dict[str, Any], List[Any], str]:
    """Identity + aggregates for the player the feedback is addressed to.

    Returns (block, watched_track, internal_label) — `internal_label` is the
    internal "A"/"B" label used for identity mapping and evidence lookup.
    The block uses semantic labels ("Player"/"Opponent") for coach output.
    """
    player_tracking = match_telemetry.player_tracking
    players = player_tracking.get("players") or {}
    primary_label = player_tracking.get("primary_label") or "A"
    internal_label = "A" if player_record else primary_label
    watched_data = players.get(internal_label)

    # Resolve the merged track matching the watched label.
    watched_track = None
    if stage3_output is not None:
        label_map = stage3_output.track_id_to_label or {}
        candidates = [
            (track_id, track)
            for track_id, track in stage3_output.tracks.items()
            if label_map.get(track_id) == internal_label
            or (label_map.get(track_id) is None
                and track.player_label == internal_label)
        ]
        if candidates:
            watched_track = max(
                (track for _, track in candidates),
                key=lambda track: track.coverage_ratio,
            )

    aggregates: Dict[str, Any] = {}
    if watched_data:
        aggregates = {
            "total_distance_m": watched_data.get("total_distance_m", 0.0),
            "avg_speed_m_s": watched_data.get("avg_speed_m_s", 0.0),
            "max_speed_m_s": watched_data.get("max_speed_m_s", 0.0),
            "time_at_base_ratio": watched_data.get("time_at_base_ratio"),
            "footwork_counts": watched_data.get("footwork_counts"),
            "dominant_footwork": watched_data.get("dominant_footwork"),
            "recovery_count": watched_data.get("recovery_count"),
            "recovery_count_returned": watched_data.get(
                "recovery_count_returned"
            ),
            "avg_recovery_time_s": watched_data.get("avg_recovery_time_s"),
            "strokes_hit": watched_data.get("stroke_counts"),
            "shots_attribution": watched_data.get("shot_attribution"),
        }

    watched: Dict[str, Any] = {
        "label": "Player",
        "picked_from_ui": bool(player_record),
        "selection_note": (
            "Player picked in the UI; telemetry and feedback follow that "
            "player through rallies and court-end swaps."
            if player_record
            else "Watched player auto-selected from the near side (no UI "
            "pick); telemetry and feedback follow the near-side player."
        ),
        "picked_card": {
            "picker_label": (
                "Player" if player_record else None
            ),
            "bbox_norm": (
                player_record.get("bbox_norm") if player_record else None
            ),
            
        },
        "coverage_ratio": _round_optional(
            watched_data.get("coverage_ratio") if watched_data else None, 3
        ),
        "aggregates": aggregates,
        
    }
    if watched_track is not None and any(
        pos is not None for pos in (watched_track.positions or [])
    ):
        observed_base = _observed_base(watched_track, fps, base, max_gap)
        if observed_base is not None:
            watched["observed_base_position"] = [
                round(v, 2) for v in observed_base
            ]

    # Biomechanics trend across rallies, when pose evidence existed.
    elbows = [
        row.avg_elbow_angle
        for row in match_telemetry.rally_breakdown
        if row.avg_elbow_angle and row.avg_elbow_angle > 0
    ]
    if elbows:
        split = max(1, len(elbows) // 2)
        watched["elbow_trend_deg"] = {
            "early_rallies_mean": round(float(np.mean(elbows[:split])), 1),
            "late_rallies_mean": round(float(np.mean(elbows[-split:])), 1),
        }
    return watched, watched_track, internal_label


def _opponent_block(
    match_telemetry: Any,
    internal_watched_label: str,
) -> Optional[Dict[str, Any]]:
    """Light aggregate snapshot of the other labeled player."""
    players = match_telemetry.player_tracking.get("players") or {}
    candidates = {
        label: data for label, data in players.items()
        if label != internal_watched_label
    }
    if not candidates:
        return None
    label, data = next(iter(sorted(candidates.items())))
    return {
        "label": "Opponent",
        "coverage_ratio": _round_optional(data.get("coverage_ratio"), 3),
        "total_distance_m": data.get("total_distance_m", 0.0),
        "avg_speed_m_s": data.get("avg_speed_m_s", 0.0),
        "max_speed_m_s": data.get("max_speed_m_s", 0.0),
        "dominant_footwork": data.get("dominant_footwork"),
        "note": "movement aggregates only; rally rows describe the watched "
                "player",
    }


# ---------------------------------------------------------------------------
# Main builder
# ---------------------------------------------------------------------------


def _rally_row_dict(row: Any, fps: float) -> Dict[str, Any]:
    """One rally row for the MLLM/app: legacy names + new detail."""
    # Map internal labels (A/B) to semantic ones (Player/Opponent)
    player_label = row.player_label
    if player_label == "A":
        player_label = "Player"
    elif player_label == "B":
        player_label = "Opponent"
    return {
        "rally_id": row.rally_id,
        "set_id": row.set_id,
        "start_frame": row.start_frame,
        "end_frame": row.end_frame,
        "duration_sec": row.duration_sec,
        "impact_frame": row.impact_frame,
        "impact_elbow_angle": row.impact_elbow_angle,
        "avg_elbow_angle": row.avg_elbow_angle,
        "avg_torsion_angle": row.avg_torsion_angle,
        "avg_lunge_knee_angle": row.avg_lunge_knee_angle,
        "distance_covered_m": row.distance_covered_m,
        "avg_speed_m_s": row.avg_speed_m_s,
        "max_speed_m_s": row.max_speed_m_s,
        "recovery_time_s": row.recovery_time_s,
        "footwork_pattern": row.footwork_pattern,
        "stroke_type": row.stroke_type,
        "estimated_shots": row.estimated_shots,
        "shuttle_visibility": row.shuttle_visibility,
        "contact_height_vs_head": row.contact_height_vs_head,
        "incoming_speed_m_s": row.incoming_speed_m_s,
        "outgoing_speed_m_s": row.outgoing_speed_m_s,
        "labels_seen_ratio": row.labels_seen_ratio,
        "labels_verified_ratio": row.labels_verified_ratio,
        "player_coverage_ratio": row.player_coverage_ratio,
        "player_track_id": row.player_track_id,
        "player_label": player_label,
        # Seconds are what the coach samples frames with.
        "start_sec": round(row.start_frame / fps, 2) if fps > 0 else None,
        "end_sec": round(row.end_frame / fps, 2) if fps > 0 else None,
        "impact_sec": (
            round(row.impact_frame / fps, 2)
            if row.impact_frame is not None and fps > 0 else None
        ),
        "detail": row.detail,
    }


READING_GUIDE = (
    "HOW TO READ THIS TELEMETRY: court coordinates are metres on the "
    "13.4 m x 6.1 m court (x along the length, net at x=6.7; y across the "
    "width). Times are seconds on the video clock; frames map via fps. "
    "'watched_player' is the person feedback addresses ('you'). "
    "'technique' aggregates the player's form metrics over the whole "
    "session and per early/middle/late third of the analyzed window, "
    "with min/max spread as the consistency signal. 'situational' "
    "compares the same form across short/medium/long exchanges — form "
    "under pressure. 'shot_inventory' lists detected shuttle events "
    "(serve/clear/drop/smash...) with speeds, contact height relative "
    "to the player's head, landing zones, and a best-guess hitter "
    "('likely' within 0.9 m of the shuttle, 'uncertain' up to 1.5 m, "
    "else unattributed). 'key_moments' lists the moments the attached "
    "images come from: shuttle contact, shuttle drops (landed and not "
    "picked up), and near-side play. 'movement' facts (footwork mix, "
    "recovery to base, court coverage) sit in watched_player.aggregates "
    "and macro_statistics. The opponent (label 'Opponent') appears only "
    "in movement aggregates. Trust fields where verification is low as "
    "uncertain; see `honesty_limits`."
)


HONESTY_LIMITS = [
    "No scoreboard: there is no score, no set or game structure, and no "
    "winner — activity boundaries come from stillness/shuttle gaps, not "
    "points.",
    "Stroke types are rule-based classifications from shuttle kinematics "
    "(pose-based fallback without shuttle data), not model predictions.",
    "Shuttle hitter attribution is positional best-guess, never certain.",
    "Positions/speeds outside plausible physical bounds were rejected as "
    "projection noise, so short stretches may have no evidence.",
    "Biomechanics angles come from YOLO keypoint estimates; they can be "
    "noisy when a player is far from the camera.",
]


def _sanitize_shot_row(shot: Dict[str, Any]) -> Dict[str, Any]:
    """Coach-facing copy of a shot-event row (internal ids stripped)."""
    return {key: value for key, value in shot.items() if key != "rally_id"}


def _time_thirds(rows: List[Any]) -> Tuple[List[Any], List[Any], List[Any]]:
    """Chronological rows split into early/middle/late session thirds."""
    ordered = sorted(rows, key=lambda row: row.start_frame)
    count = len(ordered)
    if count == 0:
        return [], [], []
    cut_early = max(1, count // 3)
    cut_late = max(cut_early, count - count // 3)
    return ordered[:cut_early], ordered[cut_early:cut_late], ordered[cut_late:]


def _form_stats(
    rows: List[Any], attribute: str, positive_only: bool = True
) -> Optional[Dict[str, Any]]:
    """Mean + min/max spread for one metric across the given rows."""
    values = [getattr(row, attribute, None) for row in rows]
    if positive_only:
        values = [v for v in values if v is not None and v > 0]
    else:
        values = [v for v in values if v is not None]
    if not values:
        return None
    return {
        "mean": round(float(np.mean(values)), 2),
        "min": round(float(np.min(values)), 2),
        "max": round(float(np.max(values)), 2),
    }


def _technique_block(rows: List[Any]) -> Dict[str, Any]:
    """Session form profile: per metric overall + time thirds + spread."""
    metrics: List[Tuple[str, str, bool]] = [
        ("elbow_angle_deg", "avg_elbow_angle", True),
        ("torsion_angle_deg", "avg_torsion_angle", True),
        ("lunge_knee_angle_deg", "avg_lunge_knee_angle", True),
        ("contact_height_vs_head_m", "contact_height_vs_head", False),
    ]
    early, middle, late = _time_thirds(rows)
    block: Dict[str, Any] = {}
    for name, attribute, positive_only in metrics:
        overall = _form_stats(rows, attribute, positive_only)
        if overall is None:
            continue
        entry: Dict[str, Any] = {"overall": overall}
        for label, part in (
            ("early_third_mean", early),
            ("middle_third_mean", middle),
            ("late_third_mean", late),
        ):
            stats = _form_stats(part, attribute, positive_only)
            if stats is not None:
                entry[label] = stats["mean"]
        block[name] = entry
    return block


def _situational_block(rows: List[Any]) -> Dict[str, Any]:
    """Form and movement by exchange length — form under pressure."""
    def bucket(row: Any) -> str:
        if row.duration_sec < 8.0:
            return "short_exchanges"
        if row.duration_sec <= 20.0:
            return "medium_exchanges"
        return "long_exchanges"

    groups: Dict[str, List[Any]] = {}
    for row in rows:
        groups.setdefault(bucket(row), []).append(row)

    block: Dict[str, Any] = {}
    for name in ("short_exchanges", "medium_exchanges", "long_exchanges"):
        part = groups.get(name) or []
        if not part:
            continue
        entry: Dict[str, Any] = {
            "count": len(part),
            "duration_range_s": (
                round(min(r.duration_sec for r in part), 1),
                round(max(r.duration_sec for r in part), 1),
            ),
        }
        for attribute in (
            "avg_elbow_angle", "avg_lunge_knee_angle",
            "avg_speed_m_s", "max_speed_m_s",
        ):
            stats = _form_stats(part, attribute)
            if stats is not None:
                entry[attribute] = stats["mean"]
        recoveries = [
            r.recovery_time_s for r in part if r.recovery_time_s is not None
        ]
        if recoveries:
            entry["avg_recovery_time_s"] = round(float(np.mean(recoveries)), 2)
        block[name] = entry
    return block


def _shot_inventory_rows(
    rows: List[Any], cap: int = 80
) -> List[Dict[str, Any]]:
    """All detected shuttle events, chronological, coach-facing."""
    inventory: List[Dict[str, Any]] = []
    for row in sorted(rows, key=lambda r: r.start_frame):
        for shot in (row.detail or {}).get("shots") or []:
            inventory.append(_sanitize_shot_row(shot))
    if len(inventory) > cap:
        positions = np.linspace(0, len(inventory) - 1, cap)
        inventory = [
            inventory[int(round(position))] for position in positions
        ]
    return inventory


def _key_moments_block(
    prioritized_block: Optional[Dict[str, Any]], fps: float, cap: int = 30
) -> Optional[Dict[str, Any]]:
    """Coach-readable summary of the frames the attached images show."""
    if not prioritized_block or not prioritized_block.get("frames"):
        return None

    def seconds(indices: List[Any]) -> List[Any]:
        ordered = sorted(int(f) for f in indices or [])
        if len(ordered) > cap:
            positions = np.linspace(0, len(ordered) - 1, cap)
            ordered = [ordered[int(round(p))] for p in positions]
        if fps > 0:
            return [round(f / fps, 2) for f in ordered]
        return ordered

    return {
        "contact_seconds": seconds(prioritized_block.get("contact")),
        "drop_seconds": seconds(prioritized_block.get("drop")),
        "near_side_seconds": seconds(prioritized_block.get("near_side")),
        "note": (
            "The attached images come from these moments: shuttle "
            "contact (the shot and how the shuttle was taken), shuttle "
            "drops (the shuttle landed and was not picked up), and "
            "near-side play. Timestamps are on the video clock."
        ),
    }


def build_coach_telemetry(
    stage4: Stage4Output,
    video_path: Optional[str] = None,
    frame_bounds: Optional[Tuple[int, int]] = None,
    player_record: Optional[Dict[str, Any]] = None,
    opponent_record: Optional[Dict[str, Any]] = None,
) -> Optional[Tuple[Dict[str, Any], List[Dict[str, Any]], Optional[
        Dict[int, Dict[str, Any]]]]]:
    """Package Stage 4 output for the coach MLLM and the app.

    Produces a unified payload with exactly what the coach MLLM needs:
    - Per-rally `detail` (shots, opponent snapshot, court zones)
    - Biometrics for both watched player and opponent (full aggregates)
    - Compact shuttle summary (totals + early/late trends)
    - Macro statistics
    - Legacy keys for app helpers (match_metadata, clip_metadata, rally_breakdown,
      minimal player_tracking for coverage_ratio display)

    Args:
        stage4: Stage 4 output (MatchTelemetry plus the carried Stage 2/3).
        video_path: Source video (name + fps only, no re-decode).
        frame_bounds: The analyzed (start_frame, end_frame) window.
        player_record: Picker snapshot of the chosen player (seeds label A).
        opponent_record: Picker snapshot of the opponent (seeds label B).

    Returns:
        ``(telemetry_dict, rallies, player_frames)`` — the app job fields —
        or None when the run produced no rally rows (nothing to coach on).
        ``player_frames`` is None when no per-frame identity evidence
        exists (no tracker output, or no labeled rows inside any rally).
    """
    match_telemetry = stage4.match_telemetry
    rows = match_telemetry.rally_breakdown
    if not rows:
        return None

    metadata = match_telemetry.match_metadata
    fps = float(metadata.get("fps") or 0.0)
    stage3_output = stage4.stage3_output
    stage2_output = stage4.stage2_output
    if frame_bounds:
        analyzed_start, analyzed_end = int(frame_bounds[0]), int(frame_bounds[1])
        analyzed_frames = analyzed_end - analyzed_start + 1
        # match_metadata.num_frames is the analyzed window's frame count.
        total_frames = max(
            int(metadata.get("num_frames") or 0),
            analyzed_frames,
        ) + analyzed_start
    else:
        total_frames = int(metadata.get("num_frames") or 0)
        analyzed_start, analyzed_end = 0, max(total_frames - 1, 0)
        analyzed_frames = total_frames
    track_start_frame = analyzed_start

    rally_rows = [(row.rally_id, row.start_frame, row.end_frame) for row in rows]

    watched_block, watched_track, internal_label = _watched_player_block(
        match_telemetry, player_record, fps,
        (metadata.get("base_position") or [3.35, 3.05])[:2],
        10,  # interpolation_max_gap default; kinematics smoothing only
        stage3_output,
    )
    watched_label = watched_block["label"]

    # Minimal rally list for reel/chat timestamp mapping
    rallies = [
        {
            "rally_id": row.rally_id,
            "set_id": row.set_id,
            "start_frame": row.start_frame,
            "end_frame": row.end_frame,
            "duration_sec": row.duration_sec,
        }
        for row in rows
    ]

    player_frames: Optional[Dict[int, Dict[str, Any]]] = _build_identity_frames(
        stage3_output, rally_rows, internal_label, track_start_frame
    )

    # --- video / court context ------------------------------------------
    stage2_fps = stage2_output.fps if stage2_output is not None else None
    stage2_fps = stage2_fps or fps

    video_block = {
        "name": video_path,
        "fps": _round_optional(stage2_fps, 3),
        "analyzed_frames": analyzed_frames,
        "analyzed_start_sec": round(analyzed_start / fps, 1) if fps else None,
        "analyzed_end_sec": round(analyzed_end / fps, 1) if fps else None,
    }

    court_block = {
        "length_m": metadata.get("court_length_m"),
        "width_m": metadata.get("court_width_m"),
        "net_x_m": 6.7,
        "base_position": metadata.get("base_position"),
    }

    # --- quality / honesty (compact) -------------------------------------
    labeling = None
    if stage3_output is not None:
        labeling = getattr(stage3_output, "labeling_summary", None)
    quality = {
        "identity_mode": "seeded" if player_record else "auto",
        "tracking": {
            "tracks": match_telemetry.player_tracking.get("tracks"),
            "avg_coverage": match_telemetry.player_tracking.get("avg_coverage"),
        },
        "labeler": labeling,
        "shuttle_available": bool(
            metadata.get("shuttle_available")
        ) or bool(match_telemetry.shuttle_summary.get("available")),
    }

    # --- macro statistics (coach-relevant subset) ------------------------
    macro = dict(match_telemetry.macro_statistics)
    elbows = [
        row.avg_elbow_angle for row in rows
        if row.avg_elbow_angle and row.avg_elbow_angle > 0
    ]
    macro["overall_avg_elbow_angle"] = (
        round(float(np.mean(elbows)), 1) if elbows else 0.0
    )
    mean_early = (
        np.mean(elbows[:3]) if len(elbows) >= 3 else
        (elbows[0] if elbows else None)
    )
    mean_late = (
        np.mean(elbows[-3:]) if len(elbows) >= 3 else
        (elbows[-1] if elbows else None)
    )
    if mean_early is not None and mean_late is not None and len(elbows) > 5:
        macro["fatigue_indicator"] = (
            "Form degradation observed in late rallies"
            if mean_late < mean_early else "Stable form throughout match"
        )
    # Keep only coach-relevant macro keys
    macro_keys = [
        "total_distance_m", "avg_speed_m_s", "max_speed_m_s",
        "total_shots", "avg_shot_speed_m_s", "max_shot_speed_m_s",
        "avg_rally_duration_s", "fastest_shot", "longest_rally",
        "total_rallies", "total_sets",
        "overall_avg_elbow_angle", "fatigue_indicator",
    ]
    macro = {k: macro.get(k) for k in macro_keys if macro.get(k) is not None}

    # --- match / clip metadata (legacy helpers) --------------------------
    match_metadata = {
        "total_duration_min": (
            round((analyzed_end + 1 - analyzed_start) / fps / 60, 2)
            if fps else None
        ),
        "total_rallies_analyzed": len(rows),
        "total_sets_detected": int(macro.get("total_sets", 1)),
        "tracked_player_label": "Player",
        "tracked_player_bbox_norm": (
            player_record.get("bbox_norm") if player_record else None
        ),
        "analyzed_start_sec": video_block["analyzed_start_sec"],
        "analyzed_end_sec": video_block["analyzed_end_sec"],
    }
    clip_metadata = {
        "fps": _round_optional(stage2_fps, 3),
        "total_frames": total_frames,
        "duration_sec": (
            round((total_frames or 0) / stage2_fps, 2) if stage2_fps else None
        ),
        "width": stage2_output.video_width if stage2_output else None,
        "height": stage2_output.video_height if stage2_output else None,
    }

    # --- opponent block (full structure for coach) -----------------------
    opponent_block = _opponent_block(match_telemetry, internal_label)
    # Single-player coach mode tracks only the watched player: emit an
    # explicit note instead of a null so the MLLM never invents opponent
    # play, and pin the mode into quality.
    is_single_player = (
        isinstance(labeling, dict) and labeling.get("mode") == "single_player"
    )
    quality["tracking_mode"] = "single-player" if is_single_player else "dual"
    if opponent_block is None and is_single_player:
        opponent_block = {
            "label": None,
            "note": (
                "single-player tracking was on: only the watched player was "
                "followed, so the opponent's movement was not recorded. Say "
                "nothing about the opponent's positioning or play."
            ),
        }
    honesty_limits = list(HONESTY_LIMITS)
    if is_single_player:
        honesty_limits.append(
            "Single-player tracking: rally rows and "
            "biomechanics describe the Player only; no Opponent "
            "movement was recorded.",
        )

    # --- rally breakdown with full detail for MLLM -----------------------
    rally_breakdown = [_rally_row_dict(row, fps) for row in rows]

    # --- compact shuttle summary -----------------------------------------
    shuttle_summary = _compact_shuttle_summary(match_telemetry.shuttle_summary)

    # --- Stage 4.5 prioritized frames --------------------------------------
    # Frame indices the coach MLLM report sampling and the Stage 5
    # annotation draw from (contact / drop / near-side windows). The
    # report prompt strips this block before its JSON dump — the coach
    # sees the IMAGES, not the indices.
    prioritized = getattr(stage4, "prioritized_frames", None)
    prioritized_block = (
        prioritized.to_dict() if prioritized is not None else None
    )

    # --- minimal player_tracking for app coverage display ----------------
    player_tracking = {
        "coverage_ratio": watched_block.get("coverage_ratio"),
        "set_identity": match_telemetry.player_tracking.get("set_identity", {}),
    }

    telemetry: Dict[str, Any] = {
        "video": video_block,
        "court": court_block,
        "watched_player": watched_block,
        "opponent": opponent_block,
        "quality": quality,
        "match_metadata": match_metadata,
        "clip_metadata": clip_metadata,
        "macro_statistics": macro,
        "rally_breakdown": rally_breakdown,
        "shuttle_summary": shuttle_summary,
        "player_tracking": player_tracking,
        "reading_guide": READING_GUIDE,
        "honesty_limits": honesty_limits,
        "prioritized_frames": prioritized_block,
    }
    return telemetry, rallies, player_frames


# ---------------------------------------------------------------------------
# Compact telemetry for LLM context (drops heavy detail, keeps coach-useful fields)
# ---------------------------------------------------------------------------


def _compact_rally_row(row: Any, fps: float) -> Dict[str, Any]:
    """Minimal rally row for coach LLM — drops `detail` block entirely."""
    player_label = row.player_label
    if player_label == "A":
        player_label = "Player"
    elif player_label == "B":
        player_label = "Opponent"
    return {
        "rally_id": row.rally_id,
        "set_id": row.set_id,
        "start_frame": row.start_frame,
        "end_frame": row.end_frame,
        "duration_sec": row.duration_sec,
        "impact_frame": row.impact_frame,
        "estimated_shots": row.estimated_shots,
        "stroke_type": row.stroke_type,
        "footwork_pattern": row.footwork_pattern,
        "distance_covered_m": row.distance_covered_m,
        "avg_speed_m_s": row.avg_speed_m_s,
        "max_speed_m_s": row.max_speed_m_s,
        "recovery_time_s": row.recovery_time_s,
        "player_label": player_label,
        "labels_verified_ratio": row.labels_verified_ratio,
        "player_coverage_ratio": row.player_coverage_ratio,
        "start_sec": round(row.start_frame / fps, 2) if fps > 0 else None,
        "end_sec": round(row.end_frame / fps, 2) if fps > 0 else None,
        "impact_sec": (
            round(row.impact_frame / fps, 2)
            if row.impact_frame is not None and fps > 0 else None
        ),
    }


def _compact_shuttle_summary(ss: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Slim shuttle summary: totals + early/late trends only (no per-shot list)."""
    if not ss:
        return None
    shots = ss.get("shots") or []
    if not shots:
        return {"available": ss.get("available"), "total_shots": 0}
    # Early = first 25%, late = last 25%
    n = len(shots)
    early_n = max(1, n // 4)
    late_n = max(1, n // 4)
    early = shots[:early_n]
    late = shots[-late_n:]
    def _avg_speed(lst, key):
        vals = [s.get(key) for s in lst if s.get(key) is not None]
        return round(float(np.mean(vals)), 1) if vals else None
    def _avg_height(lst):
        vals = [s.get("contact_height_vs_head") for s in lst if s.get("contact_height_vs_head") is not None]
        return round(float(np.mean(vals)), 2) if vals else None
    # Count by type
    type_counts: Dict[str, int] = {}
    for s in shots:
        t = s.get("type")
        if t:
            type_counts[t] = type_counts.get(t, 0) + 1
    return {
        "available": ss.get("available"),
        "total_shots": len(shots),
        "shots_by_type": type_counts,
        # Shots serialize as speed_out_m_s / speed_in_m_s (tactical raw
        # field names) — the old outgoing_speed_m_s key never existed.
        "early_avg_outgoing_speed_m_s": _avg_speed(early, "speed_out_m_s"),
        "late_avg_outgoing_speed_m_s": _avg_speed(late, "speed_out_m_s"),
        "early_avg_contact_height_vs_head": _avg_height(early),
        "late_avg_contact_height_vs_head": _avg_height(late),
        "fastest_shot_m_s": ss.get("fastest_shot_m_s"),
    }


def build_compact_coach_telemetry(
    stage4: Stage4Output,
    video_path: Optional[str] = None,
    frame_bounds: Optional[Tuple[int, int]] = None,
    player_record: Optional[Dict[str, Any]] = None,
    opponent_record: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Build a compact telemetry payload for the coach LLM.

    Drops: per-rally `detail` (shots/opponent/court_zones),
           `player_tracking`, `dual_tracking`, `quality`, `honesty_limits`,
           `reading_guide`, most of `clip_metadata`.
    Keeps only what the coach prompt and chat context actually consume.
    """
    match_telemetry = stage4.match_telemetry
    rows = match_telemetry.rally_breakdown
    if not rows:
        return None

    metadata = match_telemetry.match_metadata
    fps = float(metadata.get("fps") or 0.0)
    stage3_output = stage4.stage3_output
    stage2_output = stage4.stage2_output
    if frame_bounds:
        analyzed_start, analyzed_end = int(frame_bounds[0]), int(frame_bounds[1])
        analyzed_frames = analyzed_end - analyzed_start + 1
        total_frames = max(
            int(metadata.get("num_frames") or 0),
            analyzed_frames,
        ) + analyzed_start
    else:
        total_frames = int(metadata.get("num_frames") or 0)
        analyzed_start, analyzed_end = 0, max(total_frames - 1, 0)
        analyzed_frames = total_frames

    watched_block, watched_track = _watched_player_block(
        match_telemetry, player_record, fps,
        (metadata.get("base_position") or [3.35, 3.05])[:2],
        10,
        stage3_output,
    )
    watched_label = watched_block["label"]

    # --- video / court context (minimal) ---
    stage2_fps = stage2_output.fps if stage2_output is not None else None
    stage2_fps = stage2_fps or fps

    video_block = {
        "name": video_path,
        "fps": _round_optional(stage2_fps, 3),
        "analyzed_frames": analyzed_frames,
        "analyzed_start_sec": round(analyzed_start / fps, 1) if fps else None,
        "analyzed_end_sec": round(analyzed_end / fps, 1) if fps else None,
    }

    court_block = {
        "length_m": metadata.get("court_length_m"),
        "width_m": metadata.get("court_width_m"),
        "net_x_m": 6.7,
        "base_position": metadata.get("base_position"),
    }

    # --- compact macro ---
    macro = dict(match_telemetry.macro_statistics)
    # Ensure key summary fields present
    macro_keys = [
        "total_distance_m", "avg_speed_m_s", "max_speed_m_s",
        "total_shots", "avg_shot_speed_m_s", "max_shot_speed_m_s",
        "avg_rally_duration_s", "fastest_shot", "longest_rally",
        "total_rallies", "total_sets",
    ]
    compact_macro = {k: macro.get(k) for k in macro_keys if macro.get(k) is not None}

    # --- compact watched player / opponent ---
    # watched_block already has the summary we need
    compact_watched = {
        "label": watched_block.get("label"),
        "distance_covered_m": watched_block.get("distance_covered_m"),
        "avg_speed_m_s": watched_block.get("avg_speed_m_s"),
        "max_speed_m_s": watched_block.get("max_speed_m_s"),
        "stroke_counts": watched_block.get("stroke_counts"),
        "court_zones": watched_block.get("court_zones"),
        "time_at_base_ratio": watched_block.get("time_at_base_ratio"),
        "shots_hit": watched_block.get("shots_hit"),
    }

    opponent_block = _opponent_block(match_telemetry, internal_label)
    if opponent_block is None:
        # Single-player mode (pipeline default) or one-player runs: keep the
        # structure but tell the chat model there is no opponent evidence.
        compact_opponent = {
            "label": "Opponent",
            "note": (
                "no opponent movement was recorded "
                "(single-player tracking mode)"
            ),
        }
    else:
        compact_opponent = {
            "label": opponent_block.get("label"),
            "distance_covered_m": opponent_block.get("distance_covered_m"),
            "avg_speed_m_s": opponent_block.get("avg_speed_m_s"),
            "max_speed_m_s": opponent_block.get("max_speed_m_s"),
            "stroke_counts": opponent_block.get("stroke_counts"),
            "court_zones": opponent_block.get("court_zones"),
            "time_at_base_ratio": opponent_block.get("time_at_base_ratio"),
            "shots_hit": opponent_block.get("shots_hit"),
        }

    # --- match metadata (for set breakdown, timestamps) ---
    match_meta = {
        "total_duration_min": (
            round((analyzed_end + 1 - analyzed_start) / fps / 60, 2)
            if fps else None
        ),
        "total_rallies_analyzed": len(rows),
        "total_sets_detected": int(macro.get("total_sets", 1)),
        "tracked_player_label": "Player",
        "tracked_player_bbox_norm": (
            player_record.get("bbox_norm") if player_record else None
        ),
        "analyzed_start_sec": video_block["analyzed_start_sec"],
        "analyzed_end_sec": video_block["analyzed_end_sec"],
    }

    # --- clip metadata (minimal — only fps for timestamp mapping) ---
    clip_meta = {
        "fps": _round_optional(stage2_fps, 3),
    }

    # --- compact rally breakdown (no detail) ---
    compact_rallies = [_compact_rally_row(row, fps) for row in rows]

    # --- compact shuttle summary ---
    compact_shuttle = _compact_shuttle_summary(match_telemetry.shuttle_summary)

    compact: Dict[str, Any] = {
        "video": video_block,
        "court": court_block,
        "watched_player": compact_watched,
        "opponent": compact_opponent,
        "match_metadata": match_meta,
        "clip_metadata": clip_meta,
        "macro_statistics": compact_macro,
        "rally_breakdown": compact_rallies,
        "shuttle_summary": compact_shuttle,
    }
    return compact
