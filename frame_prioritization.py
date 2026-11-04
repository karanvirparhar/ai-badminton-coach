"""
Frame Prioritization — Stage 4.5 of the coach pipeline.

Selection runs AFTER Stage 4 (it needs the shot events, rally spans and
tracked positions that telemetry produces) and BEFORE anything expensive
is done with individual frames: the MLLM report frame sampling and the
Stage 5 annotated-video render both draw from the selected set, so only
coaching-relevant frames are decoded, encoded, or written.

Prioritized frames, in priority order:
  1. contact   — windows around shuttle-contact events (detected shots
     and each rally's impact frame): the shot itself and how the player
     takes the shuttle.
  2. drop      — windows around shuttle-drop moments: the last visible
     shuttle frame before a long invisibility gap (the shuttle landed
     and was not picked up) and each rally's end frame.
  3. near_side — frames where the chosen player is on the near half of
     the court (the half the camera sits behind), sampled at a stride.

Everything else is discarded from downstream frame work. The three
categories are disjoint; a frame found by a higher-priority rule never
appears twice.
"""

import bisect
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Net position along the court's long axis (mirror of
# tactical_analysis.NET_X_M / player_detection.NET_CENTER_X_M).
NET_CENTER_X_M = 6.7


# ---------------------------------------------------------------------------
# Configuration & output contract
# ---------------------------------------------------------------------------


@dataclass
class FramePrioritizationConfig:
    """Knobs for the Stage 4.5 frame prioritization.

    All windows are in frames (at ~30 fps, 10 frames is ~0.33 s).
    ``shuttle_gap_frames`` mirrors tactical_analysis's rally-split rule:
    a shuttle invisibility gap longer than this ends a play run, so the
    run's last visible frame approximates the shuttle dropping dead.
    """

    contact_window_before: int = 10
    contact_window_after: int = 10
    drop_window_before: int = 15
    drop_window_after: int = 15
    # Near-side stretches can span the whole match; keep one frame every
    # N frames instead of every frame.
    near_side_stride: int = 30
    # Total budget across all categories; contact wins, then drop, then
    # near_side fills the rest. 0 or negative = uncapped.
    max_frames: int = 3000
    shuttle_gap_frames: int = 45
    shuttle_min_visibility: float = 0.4
    # Calibration: the fraction of camera-near (large-bbox) frames that
    # must sit on ONE court half before that half is called "near".
    near_half_confidence: float = 0.7
    near_half_min_samples: int = 10


@dataclass
class PrioritizedFrames:
    """Stage 4.5 output: the disjoint per-category frame sets.

    ``frames`` is the sorted union and the authoritative set; the
    category lists are disjoint subsets of it. ``near_half`` records the
    calibration result ("low_x" / "high_x" when the camera-near half was
    identified from bbox sizes, "bbox_area" for the size-only fallback,
    None when no near-side criterion could run).
    """

    contact_frames: List[int] = field(default_factory=list)
    drop_frames: List[int] = field(default_factory=list)
    near_side_frames: List[int] = field(default_factory=list)
    frames: List[int] = field(default_factory=list)
    near_half: Optional[str] = None

    def __len__(self) -> int:
        return len(self.frames)

    def to_dict(self) -> Dict[str, Any]:
        """JSON-safe block for the coach pack / app job records."""
        return {
            "frames": list(self.frames),
            "contact": list(self.contact_frames),
            "drop": list(self.drop_frames),
            "near_side": list(self.near_side_frames),
            "near_half": self.near_half,
            "total": len(self.frames),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PrioritizedFrames":
        """Rebuild from a ``to_dict`` block (app records, tests)."""
        if not data or not data.get("frames"):
            return cls()
        return cls(
            contact_frames=[int(f) for f in data.get("contact") or []],
            drop_frames=[int(f) for f in data.get("drop") or []],
            near_side_frames=[int(f) for f in data.get("near_side") or []],
            frames=[int(f) for f in data["frames"]],
            near_half=data.get("near_half"),
        )


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _window(anchor: int, before: int, after: int, lo: int, hi: int) -> List[int]:
    """Frames in [anchor - before, anchor + after], clipped to [lo, hi]."""
    start = max(lo, anchor - before)
    end = min(hi, anchor + after)
    return list(range(start, end + 1)) if start <= end else []


def _visible_shuttle_frames(
    stage2_shuttle: Optional[Any], min_visibility: float
) -> List[int]:
    """Sorted frame indices with a shuttle detection above the visibility bar."""
    if stage2_shuttle is None:
        return []
    frames: List[int] = []
    for record in getattr(stage2_shuttle, "raw_detections", None) or []:
        detections = getattr(record, "detections", None) or []
        if not detections:
            continue
        visibility = max((d.visibility or 0.0) for d in detections)
        if visibility >= min_visibility:
            frames.append(int(record.frame_idx))
    return sorted(set(frames))


def _play_run_tails(frame_indices: Sequence[int], gap_frames: int) -> List[int]:
    """Last visible frame of each shuttle play run.

    A run is a stretch of consecutive-ish visible frames; a gap longer
    than ``gap_frames`` between two visible frames means the shuttle
    dropped and was not picked up before the next throw-in, so the
    frame before the gap approximates the drop moment.
    """
    if not frame_indices:
        return []
    tails: List[int] = []
    previous = int(frame_indices[0])
    for frame_index in frame_indices[1:]:
        if int(frame_index) - previous > gap_frames:
            tails.append(previous)
        previous = int(frame_index)
    tails.append(previous)  # the final run always ends somewhere
    return tails


def _watched_track(stage4: Any) -> Tuple[Optional[int], Optional[Any]]:
    """The chosen player's track: label A by map, then by field, then the
    single track of single-player mode."""
    stage3 = getattr(stage4, "stage3_output", None)
    if stage3 is None or not getattr(stage3, "tracks", None):
        return None, None
    label_map = getattr(stage3, "track_id_to_label", None) or {}
    for track_id, label in label_map.items():
        if label == "A" and track_id in stage3.tracks:
            return track_id, stage3.tracks[track_id]
    for track_id, track in stage3.tracks.items():
        if getattr(track, "player_label", None) == "A":
            return track_id, track
    if len(stage3.tracks) == 1:
        return next(iter(stage3.tracks.items()))
    return None, None


def _calibrate_near_half(
    track: Any, config: FramePrioritizationConfig
) -> Optional[str]:
    """Which court half the camera sits behind, or None when undecided.

    A player near the camera renders as a large bounding box, so the
    court half where the large-box frames cluster is the near half. When
    the sample is too small or split (a side-on broadcast camera), the
    calibration returns None and the caller falls back to the pure
    bbox-size test.
    """
    # Lazy import: pipeline imports this module at load time.
    from pipeline import NEAR_BBOX_AREA

    low_x = high_x = 0
    for position, bbox in zip(track.positions or [], track.bboxes_px or []):
        if position is None or bbox is None:
            continue
        if bbox[2] * bbox[3] <= NEAR_BBOX_AREA:
            continue
        if position[0] < NET_CENTER_X_M:
            low_x += 1
        else:
            high_x += 1
    total = low_x + high_x
    if total < config.near_half_min_samples:
        return None
    if max(low_x, high_x) / total < config.near_half_confidence:
        return None
    return "low_x" if low_x > high_x else "high_x"


def _near_side_frames(
    track: Any,
    start_frame: int,
    lo: int,
    hi: int,
    play_spans: Optional[List[Tuple[int, int]]],
    near_half: Optional[str],
    stride: int,
) -> List[int]:
    """Stride-sampled frames where the chosen player is on the near side.

    With a confident calibration the test is the player's court half
    (x < 6.7 m or x >= 6.7 m); without one it is the camera-near bbox
    size. Frames sit inside the play spans whenever the mask pass ran
    (it only cuts proven standing pauses, so rallies and the pickup
    stretches around them survive).
    """
    # Lazy import: pipeline imports this module at load time.
    from pipeline import NEAR_BBOX_AREA

    span_starts = sorted(int(a) for a, _ in (play_spans or []))
    span_ends = {int(a): int(b) for a, b in (play_spans or [])}
    bboxes = list(track.bboxes_px or [])
    stride = max(1, int(stride))

    matches: List[int] = []
    for index, position in enumerate(track.positions or []):
        if position is None:
            continue
        frame = start_frame + index
        if frame < lo or frame > hi:
            continue
        if span_starts:
            position_in_spans = bisect.bisect_right(span_starts, frame) - 1
            if (
                position_in_spans < 0
                or frame > span_ends[span_starts[position_in_spans]]
            ):
                continue
        if near_half == "low_x":
            on_near_side = position[0] < NET_CENTER_X_M
        elif near_half == "high_x":
            on_near_side = position[0] >= NET_CENTER_X_M
        else:
            bbox = bboxes[index] if index < len(bboxes) else None
            on_near_side = (
                bbox is not None and bbox[2] * bbox[3] > NEAR_BBOX_AREA
            )
        if on_near_side:
            matches.append(frame)
    return matches[::stride]


def _thin_to_budget(frames_sorted: List[int], budget: int) -> List[int]:
    """Evenly spread subset of ``frames_sorted`` with at most ``budget`` frames."""
    if budget <= 0:
        return []
    if len(frames_sorted) <= budget:
        return list(frames_sorted)
    positions = np.linspace(0, len(frames_sorted) - 1, budget)
    picked: List[int] = []
    seen = set()
    for position in positions:
        index = int(round(position))
        if index in seen:
            continue
        seen.add(index)
        picked.append(frames_sorted[index])
    return picked


# ---------------------------------------------------------------------------
# Selection entry point
# ---------------------------------------------------------------------------


def select_prioritized_frames(
    stage4: Any,
    stage2_shuttle: Optional[Any] = None,
    frame_bounds: Optional[Tuple[int, int]] = None,
    play_spans: Optional[List[Tuple[int, int]]] = None,
    config: Optional[FramePrioritizationConfig] = None,
) -> Optional[PrioritizedFrames]:
    """Compute the prioritized frame set from Stage 4 telemetry.

    Args:
        stage4: Stage4Output — rally rows (spans, impact frames, shot
            events) and the carried Stage 3 tracks.
        stage2_shuttle: Stage 2B shuttle output — play-run tails come
            from its raw detections (None falls back to rally-end
            windows only).
        frame_bounds: (start_frame, end_frame) analyzed window, the same
            one Stage 3/4 aligned their arrays to.
        play_spans: Stage 1.5 play spans — near-side frames are kept
            inside them when the mask pass ran.
        config: Selection knobs; None uses the defaults.

    Returns:
        PrioritizedFrames, or None when there is no rally telemetry to
        select from (callers fall back to whole-rally behaviour).
    """
    if config is None:
        config = FramePrioritizationConfig()

    match_telemetry = getattr(stage4, "match_telemetry", None)
    rows = getattr(match_telemetry, "rally_breakdown", None) or []
    if not rows:
        return None

    if frame_bounds is not None:
        lo, hi = int(frame_bounds[0]), int(frame_bounds[1])
        start_frame = lo
    else:
        lo = 0
        hi = max(int(row.end_frame) for row in rows)
        start_frame = 0

    # --- contact: shot events + per-rally impact frames -------------------
    contact_anchors = set()
    for row in rows:
        for shot in ((row.detail or {}).get("shots") or []):
            frame_idx = shot.get("frame_idx")
            if frame_idx is not None:
                contact_anchors.add(int(frame_idx))
        if row.impact_frame is not None:
            contact_anchors.add(int(row.impact_frame))
    contact: List[int] = []
    for anchor in sorted(contact_anchors):
        contact.extend(_window(
            anchor, config.contact_window_before,
            config.contact_window_after, lo, hi,
        ))
    contact = sorted(set(contact))

    # --- drop: play-run tails + rally ends --------------------------------
    drop_anchors = {int(row.end_frame) for row in rows}
    visible = _visible_shuttle_frames(
        stage2_shuttle, config.shuttle_min_visibility
    )
    drop_anchors.update(_play_run_tails(visible, config.shuttle_gap_frames))
    drop: List[int] = []
    for anchor in sorted(drop_anchors):
        drop.extend(_window(
            anchor, config.drop_window_before,
            config.drop_window_after, lo, hi,
        ))
    drop = sorted(set(drop) - set(contact))

    # --- near side: the chosen player's near-half stretches ----------------
    near: List[int] = []
    _, track = _watched_track(stage4)
    if track is not None:
        near_half = _calibrate_near_half(track, config)
        near = _near_side_frames(
            track, start_frame, lo, hi, play_spans, near_half,
            config.near_side_stride,
        )
        near = sorted(set(near) - set(contact) - set(drop))
    else:
        near_half = None

    # --- budget: contact wins, then drop, then near side ------------------
    budget = int(config.max_frames)
    if budget > 0:
        if len(contact) > budget:
            contact = _thin_to_budget(contact, budget)
            drop = []
            near = []
        else:
            remaining = budget - len(contact)
            if len(drop) > remaining:
                drop = _thin_to_budget(drop, remaining)
                near = []
            else:
                remaining -= len(drop)
                if len(near) > remaining:
                    near = _thin_to_budget(near, remaining)

    frames = sorted(set(contact) | set(drop) | set(near))
    if not frames:
        return None
    return PrioritizedFrames(
        contact_frames=contact,
        drop_frames=drop,
        near_side_frames=near,
        frames=frames,
        near_half=near_half if track is not None else None,
    )


def runs_from_frames(
    frames: Sequence[int], max_gap: int = 15
) -> List[Tuple[int, int]]:
    """Merge a frame list into (start, end) segment runs.

    Frames at most ``max_gap`` apart belong to one run — the segment
    form the Gemini reel builder and span-based consumers expect.
    """
    ordered = sorted({int(f) for f in frames})
    if not ordered:
        return []
    runs: List[List[int]] = [[ordered[0], ordered[0]]]
    for frame_index in ordered[1:]:
        if frame_index - runs[-1][1] <= max_gap:
            runs[-1][1] = frame_index
        else:
            runs.append([frame_index, frame_index])
    return [(int(a), int(b)) for a, b in runs]
