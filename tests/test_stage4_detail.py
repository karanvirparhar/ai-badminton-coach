"""
Test Stage 4 detail: MLLM-facing tactical features per rally.

Verifies the enrichment on top of the aggregate RallyMetrics rows:
- Annotated shuttle shot rows: t_sec, rally_id, hitter attribution with an
  honest confidence band, landing zone.
- Per-rally detail block: shots inside the rally, court-zone occupancy,
  opponent snapshot (movement detail is aggregate-only — no per-frame rows).
- Players data: time-at-base ratio, court zones, stroke counts attributed
  via likely_hitter.
- Macro focus points: fastest_shot, longest_rally.
- Unlabeled runs degrade honestly (no opponent, no hitter names).
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline import (
    KeyPoint,
    PipelineConfig,
    PlayerTrack,
    Stage2ShuttleOutput,
    Stage3Output,
    ShuttleDetection,
    ShuttleDetectionFrame,
)
from tactical_analysis import (
    run_tactical_analysis,
)

PASS = "PASS"
FAIL = "FAIL"


class _StubHomography:
    """Deterministic pixel -> court projection: 100 px = 1 m."""

    available = True

    def pixel_to_court(self, x_px: float, y_px: float):
        return (x_px / 100.0, y_px / 100.0)


def _static_track(track_id: int, label, num_frames, court_pos):
    """Constant court position; bboxes/keypoints absent (not needed here)."""
    return PlayerTrack(
        track_id=track_id,
        positions=[court_pos] * num_frames,
        bboxes_px=[None] * num_frames,
        keypoints=[None] * num_frames,
        confs=[0.0] * num_frames,
        player_label=label,
        frames_tracked=num_frames,
        frames_seen=num_frames,
        coverage_ratio=1.0,
    )


def _two_waypoint_track(track_id, label, num_frames, waypoints, as_of):
    """Constant-speed legs between (end_frame, x, y) court waypoints."""
    wp_frames = [wp[0] for wp in waypoints]
    wp_pos = [(wp[1], wp[2]) for wp in waypoints]
    positions = []
    for frame in range(num_frames):
        seg = 0
        for idx, end_frame in enumerate(wp_frames):
            if frame >= end_frame:
                seg = idx
        if seg >= len(wp_frames) - 1:
            positions.append(wp_pos[-1])
            continue
        f0, f1 = wp_frames[seg], wp_frames[seg + 1]
        p0, p1 = wp_pos[seg], wp_pos[seg + 1]
        t = (frame - f0) / max(1, f1 - f0)
        positions.append((
            p0[0] + t * (p1[0] - p0[0]),
            p0[1] + t * (p1[1] - p0[1]),
        ))
    _ = as_of
    return PlayerTrack(
        track_id=track_id,
        positions=positions,
        bboxes_px=[None] * num_frames,
        keypoints=[None] * num_frames,
        confs=[0.9] * num_frames,
        player_label=label,
        frames_tracked=num_frames,
        frames_seen=num_frames,
        coverage_ratio=1.0,
    )


def _shuttle_output(court_legs: list, fps: float = 30.0) -> Stage2ShuttleOutput:
    """Stage 2B output from court-space legs (mirrors test_stage4 helpers)."""
    raw = []
    for start_frame, cx0, cy0, cx1, cy1, end_frame in court_legs:
        for frame in range(start_frame, end_frame + 1, 2):
            t = (frame - start_frame) / max(1, end_frame - start_frame)
            cx = cx0 + t * (cx1 - cx0)
            cy = cy0 + t * (cy1 - cy0)
            raw.append(ShuttleDetectionFrame(
                frame_idx=frame,
                detections=[ShuttleDetection(
                    frame_idx=frame,
                    x=cx * 100.0,
                    y=cy * 100.0,
                    visibility=0.95,
                    frame_width=1600,
                    frame_height=900,
                )],
            ))
    return Stage2ShuttleOutput(
        raw_detections=raw,
        video_width=1600,
        video_height=900,
        fps=fps,
    )


def test_annotated_detail():
    """Two labeled players + shuttle legs -> rally detail with attribution."""
    config = PipelineConfig()
    config.base_position = (6.7, 3.05)
    num_frames = 153

    # Player A stands close to the leg-1 contact point (3.0, 5.0):
    # |3.4-3.0| + |4.6-5.0| = 0.8 m inside the LIKELY radius.
    track_a = _static_track(0, "A", num_frames, (3.4, 4.6))
    # Player B travels toward the leg-3 contact (6.0, 3.0), then to the
    # leg-4 launch point (11.5, 3.0) and onward to the leg-5 contact
    # (4.8, 3.2): shots at those triggers attribute likely to B.
    track_b = _two_waypoint_track(
        1, "B", num_frames,
        waypoints=[(0, 12.0, 5.0), (60, 12.0, 5.0), (92, 6.2, 3.2),
                   (110, 11.5, 3.0), (128, 5.0, 3.2), (152, 5.0, 3.2)],
        as_of=None,
    )
    stage3 = Stage3Output(
        tracks={0: track_a, 1: track_b},
        track_id_to_label={0: "A", 1: "B"},
    )
    shuttle = _shuttle_output(court_legs=[
        (0, 3.0, 5.0, 8.0, 4.5, 18),
        (18, 8.0, 4.5, 4.0, 5.5, 40),
        (92, 6.0, 3.0, 11.5, 3.0, 110),
        (110, 11.5, 3.0, 4.8, 3.2, 130),
        (130, 5.0, 3.2, 8.0, 3.2, 146),
    ])

    stage4 = run_tactical_analysis(
        stage3, _StubHomography(), stage2_shuttle=shuttle,
        frame_bounds=(0, 152), config=config,
    )
    telemetry = stage4.match_telemetry
    rows = telemetry.rally_breakdown
    assert rows, "no rally rows"
    assert len(rows) == 2, f"rallies = {len(rows)}"

    # 1. Every rally row carries a detail block.
    for row in rows:
        assert row.detail is not None, "missing detail"
        assert "fps" in row.detail

    detail_by_rally = {row.rally_id: row.detail for row in rows}

    # 2. Shuttle events: t_sec + rally_id + attribution on every row, and
    # the per-rally slices match the global annotated rows.
    shuttle_shots = telemetry.shuttle_summary["shots"]
    assert len(shuttle_shots) == 3, f"shots = {len(shuttle_shots)}"
    for shot in shuttle_shots:
        assert "t_sec" in shot and shot["t_sec"] is not None
        assert "rally_id" in shot
        assert "likely_hitter" in shot
        assert shot.get("hitter_confidence") in ("likely", "uncertain", "unknown")
        assert shot.get("landing_zone") in (None,) or isinstance(
            shot["landing_zone"], str
        )

    rally1_shots = detail_by_rally[1].get("shots") or []
    rally2_shots = detail_by_rally[2].get("shots") or []
    assert rally1_shots and rally2_shots, (
        f"rally slices {len(rally1_shots)}/{len(rally2_shots)}"
    )
    hitters = set()
    for shot in shuttle_shots:
        if shot.get("likely_hitter"):
            hitters.add((shot["likely_hitter"], shot["hitter_confidence"]))
    # Trigger frames sit on heading reversals, so the hitter named there is
    # whoever stood closest to the shuttle AT the reversal: B walks to both
    # of its contact points; A's original serve is >1.5 m from everyone at
    # the trigger and stays honestly unattributed.
    assert ("B", "likely") in hitters, f"hitters = {hitters}"

    # 3. Movement detail stays aggregate-only: no per-frame timeline rows.
    assert "timeline" not in detail_by_rally[1], (
        "timeline rows should not be extracted"
    )

    # 4. Zones: A sits deep right of its base (3.4,4.6) vs (6.7,3.05).
    zones = detail_by_rally[1]["court_zones"]
    assert zones, "no zones"
    total_zoned = sum(zones.values())
    assert total_zoned > 0

    # 5. Opponent snapshot: primary is A, so detail.opponent describes B.
    opponent = detail_by_rally[1].get("opponent")
    assert opponent is not None and opponent["label"] == "B"
    assert isinstance(opponent["distance_covered_m"], float)
    assert opponent["avg_court_x"] is not None

    # 6. Players data: MLLM extras per player.
    players = telemetry.player_tracking["players"]
    player_a = players["A"]
    assert "time_at_base_ratio" in player_a
    assert player_a["court_zones"], "A zones missing"
    assert player_a.get("shots_hit", 0) == 0, f"shots_hit = {player_a}"
    assert "stroke_counts" not in player_a
    player_b = players["B"]
    assert player_b.get("shots_hit", 0) == 2, (
        f'B shots_hit = {player_b.get("shots_hit")}'
    )

    # 7. Macro focus points.
    macro = telemetry.macro_statistics
    assert "longest_rally" in macro and "rally_id" in macro["longest_rally"]
    assert "fastest_shot" in macro, "fastest_shot missing"
    assert macro["fastest_shot"].get("likely_hitter")

    print("  rally shots:", len(shuttle_shots),
          "hitters:", sorted(hitters))
    print("  zones:", sorted(zones.items())[:3], "...")
    print(f"{PASS} test_annotated_detail")


def test_unlabeled_degrade():
    """No labels: detail stays honest (no opponent, no hitter names)."""
    config = PipelineConfig()
    num_frames = 40
    tracks = {
        0: _static_track(0, None, num_frames, (3.0, 3.0)),
        1: _static_track(1, None, num_frames, (10.0, 3.0)),
    }
    stage3 = Stage3Output(tracks=tracks)
    shuttle = _shuttle_output(court_legs=[
        (0, 3.0, 3.0, 10.0, 3.0, 20),
        (20, 10.0, 3.0, 3.0, 3.0, 39),
    ])
    stage4 = run_tactical_analysis(
        stage3, _StubHomography(), stage2_shuttle=shuttle,
        frame_bounds=(0, 39), config=config,
    )
    telemetry = stage4.match_telemetry
    rows = telemetry.rally_breakdown
    assert rows
    # Fallback span covers the whole window (short shuttle data).
    detail = rows[0].detail
    assert detail is not None and "fps" in detail
    assert "opponent" not in detail, "opponent without labels"
    for shot in telemetry.shuttle_summary["shots"]:
        assert shot.get("likely_hitter") is None
    players = telemetry.player_tracking["players"]
    for label, data in players.items():
        assert data.get("shots_hit", 0) == 0
        assert "stroke_counts" not in data
    assert "timeline" not in rows[0].detail, (
        "timeline rows should not be extracted"
    )

    print(f"{PASS} test_unlabeled_degrade")


if __name__ == "__main__":
    print("=" * 60)
    print("Testing Stage 4 MLLM-facing detail features")
    print("=" * 60)
    try:
        test_annotated_detail()
        test_unlabeled_degrade()
    except AssertionError as error:
        print(f"{FAIL} {error}")
        sys.exit(1)
    print("=" * 60)
    print("ALL TESTS PASSED")
    print("=" * 60)
