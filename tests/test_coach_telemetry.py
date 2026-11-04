"""
Test the coach telemetry bridge (Stage 4 -> MLLM/app packaging).

Verifies for a synthetic two-player + shuttle run:
- watched_player block anchored on the UI-picked player (label A),
- app/MLLM schema: technique + situational + shot_inventory + key_moments
  blocks and internal activity_windows instead of rally rows, quality,
  honesty, reading guide, legacy compat blocks (match_metadata/clip_metadata),
- internal rallies list for reel/frame sampling,
- per-rally annotation identity map (numpy record arrays; chosen_bbox and
  elbow derived from track keypoints),
- JSON-safety: every float finite, loads as JSON (allow_nan=False),
- coach helpers still parse the output (mentioned_timestamps).
"""

import json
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
    Stage2Output,
    ShuttleDetection,
    ShuttleDetectionFrame,
)
from tactical_analysis import run_tactical_analysis
from coach_telemetry import build_coach_telemetry

PASS = "PASS"
FAIL = "FAIL"

NUM = 153
FPS = 30.0


class _StubHomography:
    available = True

    def pixel_to_court(self, x_px: float, y_px: float):
        return (x_px / 100.0, y_px / 100.0)


def _static_keypoints(wrist_y: float = 360.0):
    """Front-facing pose; all 17 joints present (Stage 4 head math reads)."""
    kps = [None] * 17
    kps[0] = KeyPoint(500, 200, 0.9)   # nose
    kps[1] = KeyPoint(490, 195, 0.9)   # left eye
    kps[2] = KeyPoint(510, 195, 0.9)   # right eye
    kps[3] = KeyPoint(485, 210, 0.9)   # left ear
    kps[4] = KeyPoint(515, 210, 0.9)   # right ear
    kps[5] = KeyPoint(450, 260, 0.9)   # left shoulder
    kps[6] = KeyPoint(550, 260, 0.9)   # right shoulder
    kps[7] = KeyPoint(440, 320, 0.9)   # left elbow
    kps[8] = KeyPoint(560, 320, 0.9)   # right elbow
    kps[9] = KeyPoint(480, wrist_y, 0.9)   # left wrist
    kps[10] = KeyPoint(520, wrist_y, 0.9)  # right wrist
    kps[11] = KeyPoint(470, 420, 0.9)  # left hip
    kps[12] = KeyPoint(530, 420, 0.9)  # right hip
    kps[13] = KeyPoint(465, 550, 0.9)  # left knee
    kps[14] = KeyPoint(535, 550, 0.9)  # right knee
    kps[15] = KeyPoint(460, 680, 0.9)  # left ankle
    kps[16] = KeyPoint(540, 680, 0.9)  # right ankle
    return kps


def _track_with_evidence(track_id, label, num_frames, waypoints):
    """Waypoint court track + per-frame bbox/keypoint rows for overlays."""
    wp_frames = [wp[0] for wp in waypoints]
    wp_pos = [(wp[1], wp[2]) for wp in waypoints]
    positions, bboxes, keypoints = [], [], []
    for frame in range(num_frames):
        seg = 0
        for idx, end_frame in enumerate(wp_frames):
            if frame >= end_frame:
                seg = idx
        if seg >= len(wp_frames) - 1:
            positions.append(wp_pos[-1])
        else:
            f0, f1 = wp_frames[seg], wp_frames[seg + 1]
            p0, p1 = wp_pos[seg], wp_pos[seg + 1]
            t = (frame - f0) / max(1, f1 - f0)
            positions.append((
                p0[0] + t * (p1[0] - p0[0]),
                p0[1] + t * (p1[1] - p0[1]),
            ))
        cx, cy = positions[-1]
        bboxes.append((cx * 100 - 60, cy * 100 - 180, 120, 360))
        keypoints.append(_static_keypoints())
    return PlayerTrack(
        track_id=track_id,
        positions=positions,
        bboxes_px=bboxes,
        keypoints=keypoints,
        confs=[0.9] * num_frames,
        player_label=label,
        frames_tracked=num_frames,
        frames_seen=num_frames,
        coverage_ratio=1.0,
    )


def _shuttle_output(court_legs, fps=FPS):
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


def _run_stage4(seeded_labels=True):
    config = PipelineConfig()
    config.base_position = (6.7, 3.05)
    track_a = _track_with_evidence(
        0, "A" if seeded_labels else None, NUM,
        [(0, 3.4, 4.6), (NUM - 1, 3.4, 4.6)],
    )
    track_b = _track_with_evidence(
        1, "B" if seeded_labels else None, NUM,
        [(0, 12.0, 5.0), (60, 12.0, 5.0), (92, 6.2, 3.2),
         (110, 11.5, 3.0), (128, 5.0, 3.2), (NUM - 1, 5.0, 3.2)],
    )
    tracks = {0: track_a, 1: track_b}
    label_map = {0: "A", 1: "B"} if seeded_labels else {}
    stage3 = Stage3Output(tracks=tracks, track_id_to_label=label_map)
    stage2 = Stage2Output(
        frame_detections=[],
        video_width=1600,
        video_height=900,
        fps=FPS,
    )
    shuttle = _shuttle_output(court_legs=[
        (0, 3.0, 5.0, 8.0, 4.5, 18),
        (18, 8.0, 4.5, 4.0, 5.5, 40),
        (92, 6.0, 3.0, 11.5, 3.0, 110),
        (110, 11.5, 3.0, 4.8, 3.2, 130),
        (130, 5.0, 3.2, 8.0, 3.2, 146),
    ])
    return run_tactical_analysis(
        stage3, _StubHomography(), stage2_shuttle=shuttle,
        frame_bounds=(0, NUM - 1), config=config, stage2_output=stage2,
    )


def test_seeded_bridge():
    """Picked player + detail + compat + identity map + JSON safety."""
    player_record = {
        "label": "A",
        "bbox_norm": [0.2, 0.3, 0.1, 0.4],
        "appearance": {"detail": "white shirt"},
    }
    stage4 = _run_stage4(seeded_labels=True)
    pack = build_coach_telemetry(
        stage4,
        video_path="synthetic_match.mp4",
        frame_bounds=(0, NUM - 1),
        player_record=player_record,
        opponent_record={"label": "B"},
    )
    assert pack is not None
    telemetry, rallies, player_frames = pack

    # Watched player anchored to the picked card.
    watched = telemetry["watched_player"]
    assert watched["label"] == "Player"
    assert watched["picked_from_ui"] is True
    assert "picked in the UI" in watched["selection_note"]
    assert watched["picked_card"]["bbox_norm"] == [0.2, 0.3, 0.1, 0.4]
    assert "aggregates" in watched and "max_speed_m_s" in watched["aggregates"]

    # Metadata carries no rally/set counts anymore.
    assert telemetry["match_metadata"]["tracked_player_label"] == "Player"
    assert "total_rallies_analyzed" not in telemetry["match_metadata"]
    assert "total_sets_detected" not in telemetry["match_metadata"]
    assert telemetry["clip_metadata"]["fps"] > 0
    assert telemetry["clip_metadata"]["width"] == 1600

    # Derived fact blocks replace the rally rows (no rally vocabulary).
    assert "rally_breakdown" not in telemetry
    windows = telemetry["activity_windows"]
    assert len(windows) == 2 and all(
        all(key in window for key in
            ("start_frame", "end_frame", "impact_frame", "duration_sec"))
        for window in windows
    )
    technique = telemetry["technique"]
    elbow = technique["elbow_angle_deg"]
    assert {"mean", "min", "max"} <= set(elbow["overall"]), \
        f"technique spread missing: {elbow}"
    assert "early_third_mean" in elbow and "late_third_mean" in elbow
    situational = telemetry["situational"]
    assert situational, "no situational bucket filled"
    assert all("count" in bucket for bucket in situational.values())
    inventory = telemetry["shot_inventory"]
    assert inventory and all(
        "t_sec" in shot and "likely_hitter" in shot for shot in inventory
    )
    assert telemetry["shuttle_summary"]["total_shots"] > 0
    # No Stage 4.5 run in this synthetic setup: key moments absent.
    assert telemetry.get("key_moments") is None

    # Internal rallies list for reel/chat sampling (now with anchors).
    assert len(rallies) == 2 and all(
        all(key in r for key in
            ("start_frame", "end_frame", "impact_frame"))
        for r in rallies
    )

    # Identity map records: shapes + A bbox + elbow from keypoints.
    assert player_frames is not None and set(player_frames) == {1, 2}
    for rally_id, record in player_frames.items():
        import numpy as np
        assert record["frame_idx"].ndim == 1
        assert record["label_bbox"].shape[1:] == (2, 4)
        assert record["keypoints"].shape[1:] == (2, 17, 2)
        chosen = record["chosen_bbox"]
        assert np.isfinite(chosen).sum() == chosen.size, (
            "watched player bbox missing on evidence rows"
        )
        elbows = record["elbow"]
        assert np.isfinite(elbows).all(), "elbow angle rows missing"
        assert (elbows > 0).all() and (elbows < 180).all()

    # JSON safety: no NaN/Infinity, no numpy leftovers.
    payload = json.dumps(telemetry, allow_nan=False)
    loaded = json.loads(payload)
    assert loaded["watched_player"]["label"] == "Player"

    # Reading guide tells the model how to interpret fields.
    assert "HOW TO READ" in telemetry["reading_guide"]
    assert telemetry["honesty_limits"]

    # Coach helper compatibility: time mentions parse without rally ids.
    from coach import CoachConsultation
    stamps = CoachConsultation.mentioned_timestamps(
        "what about 4.5 seconds?", telemetry
    )
    assert stamps == [4.5], f"timestamp parse failed: {stamps}"
    assert CoachConsultation.mentioned_timestamps(
        "rally 1", telemetry
    ) == [], "rally parsing should be gone"

    print("  inventory:", len(inventory),
          "identity records:", sorted(player_frames.keys()))
    print(f"{PASS} test_seeded_bridge")


def test_unseeded_bridge():
    """No seeds: blocks degrade honestly, JSON still safe."""
    stage4 = _run_stage4(seeded_labels=False)
    pack = build_coach_telemetry(stage4, video_path="x.mp4")
    if pack is None:
        return
    telemetry, rallies, player_frames = pack
    assert telemetry["quality"]["identity_mode"] == "auto"
    assert "auto-selected" in telemetry["watched_player"]["selection_note"]
    assert player_frames is None  # no bboxes/keypoints on label-less tracks
    json.dumps(telemetry, allow_nan=False)
    print(f"{PASS} test_unseeded_bridge")


if __name__ == "__main__":
    print("=" * 60)
    print("Testing coach telemetry bridge")
    print("=" * 60)
    try:
        test_seeded_bridge()
        test_unseeded_bridge()
    except AssertionError as error:
        print(f"{FAIL} {error}")
        sys.exit(1)
    print("=" * 60)
    print("ALL TESTS PASSED")
    print("=" * 60)
