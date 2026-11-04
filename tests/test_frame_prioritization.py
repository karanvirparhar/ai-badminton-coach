"""
Test Stage 4.5: Frame Prioritization.

Verifies (synthetic telemetry only — no YOLO / TrackNet required):
- Contact windows around shuttle-contact events and rally impact frames
- Drop windows around shuttle play-run tails (missed pickups) and rally ends
- Near-side frame selection with court-half calibration and the
  bbox-size fallback for ambiguous (side-on) cameras
- Play-span restriction of near-side frames
- Budget priority (contact > drop > near side) and even thinning
- Pack serialization (to_dict / from_dict) and segment-run merging
- The coach report sampler's prioritized selection (budget, ordering,
  rally labeling) and the report prompt's exclusion of the block
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline import (
    MatchTelemetry,
    PlayerTrack,
    RallyMetrics,
    Stage2ShuttleOutput,
    Stage3Output,
    Stage4Output,
    ShuttleDetection,
    ShuttleDetectionFrame,
)
from frame_prioritization import (
    FramePrioritizationConfig,
    PrioritizedFrames,
    runs_from_frames,
    select_prioritized_frames,
)
from coach import CoachConsultation

PASS = "PASS"
FAIL = "FAIL"

# A bbox above pipeline.NEAR_BBOX_AREA (15000 px^2) counts as camera-near.
BIG_BBOX = (0.0, 0.0, 200.0, 200.0)     # 40000 px^2
SMALL_BBOX = (0.0, 0.0, 80.0, 80.0)     # 6400 px^2


# ---------------------------------------------------------------------------
# Synthetic data helpers
# ---------------------------------------------------------------------------


def _config(**overrides):
    """Deterministic small-window config; defaults via kwargs only."""
    base = dict(
        contact_window_before=5,
        contact_window_after=5,
        drop_window_before=5,
        drop_window_after=5,
        near_side_stride=1,
        max_frames=0,  # uncapped unless a test sets it
    )
    base.update(overrides)
    return FramePrioritizationConfig(**base)


def _rally(rally_id, start_frame, end_frame, impact_frame=None, shots=()):
    """One RallyMetrics row with optional shot events in its detail."""
    return RallyMetrics(
        rally_id=rally_id,
        set_id=0,
        start_frame=start_frame,
        end_frame=end_frame,
        duration_sec=(end_frame - start_frame) / 30.0,
        impact_frame=impact_frame,
        detail=(
            {"shots": [{"frame_idx": int(s)} for s in shots]}
            if shots
            else None
        ),
    )


def _shuttle_output(visible_frames, visibility=0.9):
    """Stage 2B output with one visible detection per listed frame."""
    records = [
        ShuttleDetectionFrame(
            frame_idx=int(f),
            detections=[
                ShuttleDetection(
                    frame_idx=int(f),
                    x=100.0,
                    y=100.0,
                    visibility=visibility,
                    frame_width=1920,
                    frame_height=1080,
                )
            ],
        )
        for f in visible_frames
    ]
    return Stage2ShuttleOutput(raw_detections=records)


def _stage4(rows, track=None):
    """Stage 4 output with rally rows and an optional label-A track."""
    stage3 = None
    if track is not None:
        stage3 = Stage3Output(
            tracks={1: track},
            track_id_to_label={1: "A"},
        )
    return Stage4Output(
        match_telemetry=MatchTelemetry(rally_breakdown=list(rows)),
        stage3_output=stage3,
    )


def _near_side_track(num_frames):
    """Label-A track: near (low-x, big bbox) for the first half, far after."""
    positions = []
    bboxes = []
    for i in range(num_frames):
        if i < num_frames // 2:
            positions.append((3.0, 1.0))   # near half, low x
            bboxes.append(BIG_BBOX)
        else:
            positions.append((10.0, 1.0))  # far half, high x
            bboxes.append(SMALL_BBOX)
    return PlayerTrack(
        track_id=1,
        positions=positions,
        bboxes_px=bboxes,
        player_label="A",
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_contact_windows():
    """Shot events and impact frames produce clipped contact windows."""
    rows = [_rally(0, 0, 100, impact_frame=60, shots=[50])]
    pf = select_prioritized_frames(
        _stage4(rows), frame_bounds=(0, 100), config=_config()
    )
    expected = set(range(45, 66))  # union of 45-55 and 55-65
    assert set(pf.contact_frames) == expected, (
        f"contact windows wrong: {sorted(pf.contact_frames)}"
    )
    assert 44 not in pf.contact_frames
    assert 66 not in pf.contact_frames
    # Everything selected is inside the analyzed window.
    assert all(0 <= f <= 100 for f in pf.frames)


def test_drop_windows():
    """Play-run tails (gap > shuttle_gap_frames) and rally ends anchor drops."""
    rows = [_rally(0, 0, 150)]
    shuttle = _shuttle_output(list(range(10, 41)) + list(range(100, 121)))
    pf = select_prioritized_frames(
        _stage4(rows),
        stage2_shuttle=shuttle,
        frame_bounds=(0, 150),
        config=_config(),
    )
    # Tails at 40 and 120; rally end at 150 -> clipped at 150.
    drop = set(pf.drop_frames)
    assert set(range(35, 46)) <= drop, "tail window around 40 missing"
    assert set(range(115, 126)) <= drop, "tail window around 120 missing"
    assert set(range(145, 151)) <= drop, "rally-end window missing"
    assert 34 not in drop and 126 not in drop
    # A mid-run frame is never a drop anchor.
    assert 20 not in drop


def test_no_shuttle_data_uses_rally_ends_only():
    """Without Stage 2B output, rally end frames are the only drop anchors."""
    rows = [_rally(0, 200, 260)]
    pf = select_prioritized_frames(
        _stage4(rows), frame_bounds=(200, 260), config=_config()
    )
    assert set(pf.drop_frames) == set(range(255, 261))


def test_near_side_calibration():
    """Big-bbox frames clustering on low x calibrates the near half."""
    rows = [_rally(0, 0, 89)]
    pf = select_prioritized_frames(
        _stage4(rows, track=_near_side_track(90)),
        frame_bounds=(0, 89),
        config=_config(),
    )
    assert pf.near_half == "low_x", f"calibration failed: {pf.near_half}"
    # Rally-end drop window (84-89) removed; near frames are 0-44.
    assert pf.near_side_frames == list(range(45)), (
        f"near-side frames wrong: {pf.near_side_frames}"
    )
    # Near-side frames never overlap contact or drop frames.
    assert not set(pf.near_side_frames) & set(pf.drop_frames)


def test_near_side_ambiguous_falls_back_to_bbox_size():
    """A split large-bbox vote falls back to the pure size test."""
    rows = [_rally(0, 0, 59)]
    positions, bboxes = [], []
    for i in range(60):
        positions.append((3.0, 1.0) if i < 30 else (10.0, 1.0))
        bboxes.append(BIG_BBOX)  # near-camera everywhere
    track = PlayerTrack(
        track_id=1, positions=positions, bboxes_px=bboxes, player_label="A"
    )
    pf = select_prioritized_frames(
        _stage4(rows, track=track), frame_bounds=(0, 59), config=_config()
    )
    assert pf.near_half is None, "ambiguous vote should not calibrate"
    # Fallback keeps every camera-near (big-bbox) frame minus the drop
    # window around the rally end (54-59).
    assert pf.near_side_frames == list(range(54)), (
        f"bbox fallback wrong: {pf.near_side_frames}"
    )


def test_near_side_play_span_restriction():
    """Near-side frames stay inside the Stage 1.5 play spans when given."""
    rows = [_rally(0, 0, 89)]
    pf = select_prioritized_frames(
        _stage4(rows, track=_near_side_track(90)),
        frame_bounds=(0, 89),
        play_spans=[(0, 19)],
        config=_config(),
    )
    assert pf.near_side_frames == list(range(20)), (
        f"play-span restriction wrong: {pf.near_side_frames}"
    )


def test_near_side_stride():
    """Near-side stretches are sampled every near_side_stride frames."""
    rows = [_rally(0, 0, 89)]
    pf = select_prioritized_frames(
        _stage4(rows, track=_near_side_track(90)),
        frame_bounds=(0, 89),
        config=_config(near_side_stride=10),
    )
    assert pf.near_side_frames == [0, 10, 20, 30, 40], (
        f"stride sampling wrong: {pf.near_side_frames}"
    )


def test_budget_priority():
    """Contact wins the budget, then drop, then near side; thinning is even."""
    rows = [_rally(0, 0, 89, impact_frame=50, shots=[50])]
    pf = select_prioritized_frames(
        _stage4(rows, track=_near_side_track(90)),
        frame_bounds=(0, 89),
        config=_config(max_frames=20),
    )
    # Contact window 45-55 (11 frames) is kept whole; the rally-end drop
    # window 84-89 (6 frames, clipped at the window end) fits next; the
    # 45 near-side frames are thinned to fill the remaining 3 slots.
    assert len(pf.contact_frames) == 11, "contact should be kept whole"
    assert len(pf.drop_frames) == 6, "drop should be kept whole here"
    assert len(pf.near_side_frames) == 3, "near side should be thinned last"
    assert len(pf.frames) == 20, f"budget not exactly spent: {len(pf.frames)}"
    assert len(set(pf.frames)) == len(pf.frames)
    # Near-side survivors are spread across the near stretch, all of it
    # below the contact window.
    assert all(f < 45 for f in pf.near_side_frames)
    assert pf.near_side_frames == [0, 22, 44], (
        f"near-side thinning not even: {pf.near_side_frames}"
    )


def test_no_rally_rows_returns_none():
    """No rally telemetry means nothing to select from."""
    pf = select_prioritized_frames(_stage4([]), frame_bounds=(0, 100))
    assert pf is None


def test_pack_roundtrip():
    """to_dict / from_dict preserve the selection."""
    pf = PrioritizedFrames(
        contact_frames=[10, 11],
        drop_frames=[20],
        near_side_frames=[30, 31, 32],
        frames=[10, 11, 20, 30, 31, 32],
        near_half="low_x",
    )
    restored = PrioritizedFrames.from_dict(pf.to_dict())
    assert restored.contact_frames == pf.contact_frames
    assert restored.drop_frames == pf.drop_frames
    assert restored.near_side_frames == pf.near_side_frames
    assert restored.frames == pf.frames
    assert restored.near_half == pf.near_half
    assert len(restored) == 6


def test_runs_from_frames():
    """Frame lists merge into segment runs across small gaps only."""
    assert runs_from_frames([1, 2, 3, 10, 11], max_gap=1) == [
        (1, 3),
        (10, 11),
    ]
    assert runs_from_frames([1, 2, 3, 10, 11], max_gap=7) == [(1, 11)]
    assert runs_from_frames([], max_gap=15) == []
    assert runs_from_frames([5], max_gap=15) == [(5, 5)]


def test_coach_report_selection():
    """The report sampler fills its budget contact > drop > near side."""
    match_telemetry = {
        "rally_breakdown": [
            {"rally_id": 0, "start_frame": 0, "end_frame": 100},
            {"rally_id": 1, "start_frame": 200, "end_frame": 300},
        ]
    }
    prioritized = {
        "frames": [10, 20, 50, 210, 250],
        "contact": [50],
        "drop": [20, 210],
        "near_side": [10, 250],
    }
    wanted = CoachConsultation._select_prioritized_report_frames(
        match_telemetry, prioritized, total_frames=1000, max_frames=4
    )
    assert len(wanted) == 4, f"budget not respected: {wanted}"
    assert wanted[0] == (0, 50), f"contact should come first: {wanted}"
    assert (0, 20) in wanted and (1, 210) in wanted
    assert (0, 10) in wanted  # near-side fills the last slot
    # Frames outside the video are never selected.
    wanted_clipped = CoachConsultation._select_prioritized_report_frames(
        match_telemetry,
        {**prioritized, "contact": [50, 5000]},
        total_frames=1000,
        max_frames=16,
    )
    assert all(frame < 1000 for _, frame in wanted_clipped)


def test_report_prompt_excludes_prioritized_block():
    """The prioritized block rides the pack but never the prompt dump."""
    match_telemetry = {
        "match_metadata": {"total_sets_detected": 1},
        "rally_breakdown": [{"rally_id": 0}],
        "prioritized_frames": {
            "frames": [1, 2, 3],
            "contact": [1],
            "drop": [2],
            "near_side": [3],
        },
    }
    prompt = CoachConsultation.build_match_prompt(match_telemetry)
    assert "prioritized_frames" not in prompt, (
        "the block must not be dumped into the prompt"
    )
    assert "rally_breakdown" in prompt, "the rest of the pack stays"


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def main():
    tests = [
        test_contact_windows,
        test_drop_windows,
        test_no_shuttle_data_uses_rally_ends_only,
        test_near_side_calibration,
        test_near_side_ambiguous_falls_back_to_bbox_size,
        test_near_side_play_span_restriction,
        test_near_side_stride,
        test_budget_priority,
        test_no_rally_rows_returns_none,
        test_pack_roundtrip,
        test_runs_from_frames,
        test_coach_report_selection,
        test_report_prompt_excludes_prioritized_block,
    ]
    passed = failed = 0
    for test in tests:
        try:
            test()
            print(f"{PASS}: {test.__name__}")
            passed += 1
        except AssertionError as error:
            print(f"{FAIL}: {test.__name__}: {error}")
            failed += 1
        except Exception as error:  # noqa: BLE001 — report and continue
            print(f"FAIL: {test.__name__}: unexpected {type(error).__name__}: {error}")
            failed += 1
    print(f"\n{passed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
