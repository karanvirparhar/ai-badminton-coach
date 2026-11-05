"""
Test Stage 4: Tactical Feature Extraction & Action Classification.

Verifies:
- Speed & acceleration computation from court trajectories
- Distance covered calculation
- Recovery event detection (return-to-base time)
- Stroke classification (rule-based from shuttle kinematics)
- Footwork pattern classification
- Pose-based stroke fallback (no shuttle data)
- Rally segmentation and per-rally metrics
- Match telemetry aggregation (players + shuttle analysis)
- End-to-end on real videos (--video-short single-player clip,
  --video-full dual-tracking match window)
"""

import sys
from pathlib import Path

import cv2

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline import (
    DualIdentityMap,
    KeyPoint,
    PipelineConfig,
    PlayerTrack,
    Stage2ShuttleOutput,
    Stage3Output,
    ShuttleDetection,
    ShuttleDetectionFrame,
)
from tactical_analysis import (
    FOOTWORK_LABELS,
    _wrist_speeds_px,
    pose_based_stroke,
    run_tactical_analysis,
)

PASS = "PASS"
FAIL = "FAIL"


# ---------------------------------------------------------------------------
# Synthetic data helpers (no YOLO / TrackNet required)
# ---------------------------------------------------------------------------


class _StubHomography:
    """Deterministic pixel -> court projection: 100 px = 1 m."""

    available = True

    def pixel_to_court(self, x_px: float, y_px: float):
        return (x_px / 100.0, y_px / 100.0)


def _make_keypoint(x: float, y: float, conf: float = 0.9) -> KeyPoint:
    return KeyPoint(x=x, y=y, conf=conf)


def _static_keypoints(wrist_y: float = 300.0, head_y: float = 200.0):
    """A neutral standing pose, front-facing, in pixel coordinates."""
    kps = [None] * 17
    kps[0] = _make_keypoint(500, head_y)            # nose
    kps[3] = _make_keypoint(485, head_y + 10)       # left ear
    kps[4] = _make_keypoint(515, head_y + 10)       # right ear
    kps[5] = _make_keypoint(450, head_y + 60)       # left shoulder
    kps[6] = _make_keypoint(550, head_y + 60)       # right shoulder
    kps[7] = _make_keypoint(440, wrist_y - 40)      # left elbow
    kps[8] = _make_keypoint(560, wrist_y - 40)      # right elbow
    kps[9] = _make_keypoint(480, wrist_y)           # left wrist
    kps[10] = _make_keypoint(520, wrist_y)          # right wrist
    kps[11] = _make_keypoint(470, head_y + 220)     # left hip
    kps[12] = _make_keypoint(530, head_y + 220)     # right hip
    kps[13] = _make_keypoint(465, head_y + 350)     # left knee
    kps[14] = _make_keypoint(535, head_y + 350)     # right knee
    kps[15] = _make_keypoint(460, head_y + 480)     # left ankle
    kps[16] = _make_keypoint(540, head_y + 480)     # right ankle
    return kps


def _moving_player_track(
    label: str,
    num_frames: int,
    waypoints: list,
    base=(3.35, 3.05),
    with_keypoints: bool = False,
) -> PlayerTrack:
    """Build a track following constant-speed legs between waypoints.

    waypoints: list of (end_frame, court_x, court_y); the first waypoint is
    the position at frame 0.
    """
    positions = []
    wp_frames = [wp[0] for wp in waypoints]
    wp_pos = [(wp[1], wp[2]) for wp in waypoints]

    for frame in range(num_frames):
        # Find surrounding waypoints.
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

    keypoints = None
    if with_keypoints:
        keypoints = [_static_keypoints() for _ in range(num_frames)]

    return PlayerTrack(
        track_id=0 if label == "A" else 1,
        positions=positions,
        bboxes_px=[None] * num_frames,
        keypoints=keypoints,
        confs=[0.9] * num_frames,
        player_label=label,
        frames_tracked=num_frames,
        frames_seen=num_frames,
        coverage_ratio=1.0,
    )


def _shuttle_output(court_legs: list, fps: float = 30.0) -> Stage2ShuttleOutput:
    """Build Stage 2B output from court-space legs.

    court_legs: list of (start_frame, court_x, court_y, end_frame) legs with
    constant velocity; detections at every 2nd frame inside each leg.
    """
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


# ---------------------------------------------------------------------------
# Synthetic test 1: player tactical analysis
# ---------------------------------------------------------------------------


def test_synthetic_players():
    """Players: speed/accel/distance/footwork/recovery from court tracks."""
    config = PipelineConfig(enable_stroke_classification=True,
                            enable_footwork_classification=True)
    config.base_position = (3.35, 3.05)  # near-half base

    num_frames = 95
    # Player A: idle 0-9, lunge toward net 10-25 (4 m/s), hold 26-35,
    # return to base 36-55 (3 m/s), idle 56-94.
    track_a = _moving_player_track(
        "A", num_frames,
        waypoints=[
            (0, 3.35, 3.05), (9, 3.35, 3.05),
            (25, 5.35, 3.05), (35, 5.35, 3.05),
            (55, 3.45, 3.05), (94, 3.45, 3.05),
        ],
    )
    # Player B: parked the whole time on the far half.
    track_b = _moving_player_track(
        "B", num_frames,
        waypoints=[(0, 9.05, 3.05), (94, 9.05, 3.05)],
    )

    stage3 = Stage3Output(
        tracks={0: track_a, 1: track_b},
        track_id_to_label={0: "A", 1: "B"},
        dual_identity=DualIdentityMap(),
    )

    stage4 = run_tactical_analysis(
        stage3, None, frame_bounds=(0, 94), config=config
    )
    telemetry = stage4.match_telemetry

    # Required contract keys (test harness contract). Sets are gone:
    # activity windows stay internal, no set vocabulary.
    macro = telemetry.macro_statistics
    for key in ("total_distance_m", "avg_speed_m_s", "max_speed_m_s",
                "total_rallies"):
        assert key in macro, f"macro missing key: {key}"

    pt = telemetry.player_tracking
    for key in ("tracks", "total_frames_tracked", "avg_coverage"):
        assert key in pt, f"player_tracking missing key: {key}"
    assert pt["tracks"] == 2, f"expected 2 tracks, got {pt['tracks']}"
    assert pt["total_frames_tracked"] == 190
    assert abs(pt["avg_coverage"] - 1.0) < 1e-6

    player_a = pt["players"]["A"]
    player_b = pt["players"]["B"]

    # Distance: 2.0 m out + 1.9 m back = 3.9 m (+/- discretisation).
    assert abs(player_a["total_distance_m"] - 3.9) < 0.4, \
        f"distance A = {player_a['total_distance_m']}"
    assert abs(player_b["total_distance_m"]) < 1e-6, "B should not move"
    assert abs(macro["total_distance_m"] - 3.9) < 0.4

    # Speeds: 4 m/s out, 3 m/s back.
    assert abs(player_a["max_speed_m_s"] - 4.0) < 0.6, \
        f"max speed A = {player_a['max_speed_m_s']}"
    assert player_a["avg_speed_m_s"] > 0.5

    # Footwork: lunge out, recovery home, split steps at stops.
    counts = player_a["footwork_counts"]
    print(f"  footwork_counts A: {counts}")
    assert counts["lunge"] >= 8, f"lunge count = {counts['lunge']}"
    assert counts["recovery"] >= 10, f"recovery count = {counts['recovery']}"
    assert counts["split_step"] >= 1, f"split_step count = {counts['split_step']}"
    assert counts["backpedal"] == 0, "return-to-base must not be backpedal"
    assert player_a["dominant_footwork"] in FOOTWORK_LABELS

    # Recovery: one excursion, ~ (return frame - leave frame)/30 s.
    assert player_a["recovery_count"] == 1, \
        f"recovery_count = {player_a['recovery_count']}"
    assert player_a["recovery_count_returned"] == 1
    rec_time = player_a["avg_recovery_time_s"]
    assert rec_time is not None and 0.6 < rec_time < 1.8, f"recovery {rec_time}"

    # Movement shows up in the aggregate kinematics (footwork_counts,
    # distances, recovery), not per-frame rows.
    assert "per_frame" not in player_a, "per_frame rows should be dropped"

    # Rallies: stillness split after idle tail -> exactly 1 activity rally.
    rallies = telemetry.rally_breakdown
    print(f"  rallies: {len(rallies)}")
    assert len(rallies) == 1, f"expected 1 rally, got {len(rallies)}"
    rally = rallies[0]
    assert abs(rally.distance_covered_m - 3.9) < 0.4
    assert abs(rally.max_speed_m_s - 4.0) < 0.6
    assert rally.footwork_pattern in FOOTWORK_LABELS
    assert rally.stroke_type is None, "pose fallback must not classify idle pose"
    assert rally.estimated_shots == 0
    assert abs(rally.recovery_time_s - rec_time) < 0.1
    assert 0.99 <= rally.player_coverage_ratio <= 1.0

    # Dual identity namespace.
    assert telemetry.dual_tracking["track_id_to_label"] == {"0": "A", "1": "B"}

    json_dump = _json_roundtrip(telemetry)
    assert json_dump is not None

    print(f"  {PASS} test_synthetic_players")


def _json_roundtrip(telemetry) -> dict:
    """Ensure the telemetry is JSON-serializable (mirrors app.py export)."""
    import dataclasses
    import json
    payload = dataclasses.asdict(telemetry)
    text = json.dumps(payload, default=str)
    return json.loads(text)


# ---------------------------------------------------------------------------
# Synthetic test 2: shuttle analysis
# ---------------------------------------------------------------------------


def test_synthetic_shuttle():
    """Shuttle: m/s speeds, shot events, landing zones, contact height."""
    config = PipelineConfig()
    num_frames = 153
    track_a = _moving_player_track(
        "A", num_frames,
        waypoints=[(0, 1.0, 1.0), (152, 1.0, 1.0)],
        with_keypoints=True,
    )
    track_b = _moving_player_track(
        "B", num_frames, waypoints=[(0, 12.0, 5.0), (152, 12.0, 5.0)],
    )
    stage3 = Stage3Output(
        tracks={0: track_a, 1: track_b},
        track_id_to_label={0: "A", 1: "B"},
        dual_identity=DualIdentityMap(),
    )

    # Rally 1 (frames 0-40): out 8.37 m/s, reversal, back 5.62 m/s.
    # Rally 2 (frames 92-152): 9.17 m/s out, 10.05 m/s return, 6.43 m/s? see
    # leg E: (5.0,3.2)->(8.0,3.2) over 16 frames = 3 m/8 steps -> 5.62 m/s.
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
    summary = telemetry.shuttle_summary

    assert summary["available"] is True
    assert "m/s" in summary["speed_unit"]
    # 49 detections: 21 in rally 1 (frames 0-40 even) + 28 in rally 2
    # (frames 92-146 even, boundary frames deduped).
    assert summary["detection_count"] == 49, \
        f"detection_count = {summary['detection_count']}"

    # Court-projected speeds in real units. Leg D peaks:
    # 6.708 m over 10 steps of 2 frames -> 0.6708/0.0667 = 10.06 m/s.
    assert summary["max_speed_m_s"] is not None
    assert abs(summary["max_speed_m_s"] - 10.06) < 0.4, \
        f"max shuttle speed = {summary['max_speed_m_s']}"

    # Shots: one reversal per leg pair -> serve, clear, drop.
    print(f"  shots: {summary['total_shots']}")
    print(f"  shot types: {summary['shot_type_counts']}")
    assert summary["total_shots"] == 3, f"shots = {summary['total_shots']}"
    assert summary["shot_type_counts"].get("serve") == 1
    assert summary["shot_type_counts"].get("clear") == 1
    assert summary["shot_type_counts"].get("drop") == 1
    assert summary["shot_type_counts"].get("smash", 0) == 0

    # Contact height vs head, normalised by body pixel height (head 200,
    # ankles 680 -> 480 px; shuttle y 450 and 300).
    shots = summary["shots"]
    assert abs(shots[0]["contact_height_vs_head"] - (200.0 - 450.0) / 480.0) < 0.03, \
        f"contact 1 = {shots[0]['contact_height_vs_head']}"
    assert abs(shots[1]["contact_height_vs_head"] - (200.0 - 300.0) / 480.0) < 0.03, \
        f"contact 2 = {shots[1]['contact_height_vs_head']}"

    # Landing zones from the court-projected landing point. Depth thirds run
    # along x (4.47 m each); width thirds along y (2.03 m each), so y=3.2 is
    # the centre third.
    assert summary["landing_zones"].get("forecourt_third_right_third") == 1, \
        f"landing zones = {summary['landing_zones']}"
    assert summary["landing_zones"].get("midcourt_third_centre_third") == 2
    assert shots[1]["landing_side"] == "near_half"

    # Shuttle telemetry stays aggregate-only; per-frame trajectory rows are
    # not exported to the coach payload.
    assert "per_frame" not in summary, "shuttle per_frame rows should be dropped"

    # Rally metrics join with shuttle events.
    rallies = telemetry.rally_breakdown
    print(f"  rallies: {[ (r.rally_id, r.stroke_type, r.estimated_shots) for r in rallies ]}")
    assert len(rallies) == 2, f"expected 2 rallies, got {len(rallies)}"
    rally1, rally2 = rallies
    assert rally1.estimated_shots == 1 and rally2.estimated_shots == 2
    assert rally1.stroke_type == "serve"
    assert rally2.stroke_type in {"clear", "drop"}
    assert abs(rally2.outgoing_speed_m_s - 10.06) < 0.4, \
        f"rally2 outgoing = {rally2.outgoing_speed_m_s}"
    assert abs(rally1.contact_height_vs_head - (200.0 - 450.0) / 480.0) < 0.03
    assert rally1.shuttle_visibility > 0.9

    json_dump = _json_roundtrip(telemetry)
    assert json_dump is not None

    print(f"  {PASS} test_synthetic_shuttle")


# ---------------------------------------------------------------------------
# Synthetic test 3: pose-based stroke fallback
# ---------------------------------------------------------------------------


def test_pose_stroke_fallback():
    """Fast overhead hand -> smash; moderate overhead -> clear; low -> drop."""
    def sequence(wrist_positions: list) -> str:
        kps = []
        head_y = 200.0
        for wx, wy in wrist_positions:
            frame = _static_keypoints(wrist_y=wy, head_y=head_y)
            frame[9] = _make_keypoint(wx, wy)
            frame[10] = _make_keypoint(wx + 10, wy)
            kps.append(frame)
        speeds = _wrist_speeds_px(kps, 30.0)
        best_i = max(
            (i for i, s in enumerate(speeds) if s is not None),
            key=lambda i: speeds[i], default=-1,
        )
        return pose_based_stroke(kps, speeds, best_i)

    # Fast swing to above head: ~ 158 px over one frame -> ~4750 px/s.
    assert sequence([(480, 300.0), (520, 150.0)]) == "smash"
    # Moderate overhead move across two frames (~1600-1800 px/s per leg).
    assert sequence([(480, 300.0), (500, 250.0), (510, 190.0)]) == "clear", \
        "moderate overhead should be clear"
    # Below-head contact.
    result = sequence([(480, 300.0), (520, 380.0)])
    print(f"  low-contact classification: {result}")
    assert result == "drop", f"below-head contact should be drop, got {result}"

    print(f"  {PASS} test_pose_stroke_fallback")


# ---------------------------------------------------------------------------
# Real-video end-to-end tests (require YOLO weights)
# ---------------------------------------------------------------------------


def _run_video_test(video_path: str, frame_bounds: tuple, expected_tracks: int,
                    single_player_mode: bool):
    from court_homography import build_homography_for_video
    from player_detection import run_player_detection
    from player_tracking import run_player_tracking
    from player_identity import find_player_candidates

    config = PipelineConfig()
    config.yolo_imgsz = 1920
    config.single_player_mode = single_player_mode

    print(f"  video: {Path(video_path).name} frames {frame_bounds[0]}-{frame_bounds[1]}")
    homography = build_homography_for_video(video_path, initialize_tracking=True)
    stage2 = run_player_detection(video_path, homography, frame_bounds=frame_bounds, config=config)

    player_seeds = find_player_candidates(video_path, frame_bounds=frame_bounds)
    player_seed = None
    opponent_seed = None
    for p in player_seeds.get("persons", []):
        if p["label"] == "A":
            player_seed = p
        elif p["label"] == "B":
            opponent_seed = p

    assert player_seed is not None, "Player A seed not found"
    if opponent_seed is None:
        print("  Note: Opponent seed not found (single-player clip)")

    stage3 = run_player_tracking(
        stage2, homography, video_path,
        player_seed=player_seed, opponent_seed=opponent_seed,
        config=config,
    )

    stage4 = run_tactical_analysis(
        stage3, homography, video_path=video_path,
        frame_bounds=frame_bounds, config=config,
    )
    telemetry = stage4.match_telemetry

    tracks_count = telemetry.player_tracking.get("tracks", 0)
    assert tracks_count == expected_tracks, \
        f"Expected {expected_tracks} tracks, got {tracks_count}"

    macro = telemetry.macro_statistics
    for key in ("total_distance_m", "avg_speed_m_s", "max_speed_m_s",
                "total_rallies"):
        assert key in macro, f"macro missing key: {key}"

    for key in ("tracks", "total_frames_tracked", "avg_coverage"):
        assert key in telemetry.player_tracking, \
            f"player_tracking missing key: {key}"

    print(f"  Macro: {macro}")
    for rally in telemetry.rally_breakdown[:3]:
        print(
            f"  Rally {rally.rally_id}: dist={rally.distance_covered_m:.1f}m, "
            f"speed={rally.avg_speed_m_s:.2f}m/s, stroke={rally.stroke_type}, "
            f"footwork={rally.footwork_pattern}"
        )

    json_dump = _json_roundtrip(telemetry)
    assert json_dump is not None
    return stage4


def test_short_video(video_path: str):
    """End-to-end single-track run on a short recording."""
    cap = cv2.VideoCapture(video_path)
    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()
    frame_end = max(0, min(30, total_frames - 1))

    stage4 = _run_video_test(
        video_path, (0, frame_end), expected_tracks=1,
        single_player_mode=True,
    )
    pt = stage4.match_telemetry.player_tracking
    assert pt.get("tracks") == 1, f"Expected 1 track, got {pt.get('tracks')}"
    print(f"  {PASS} test_short_video")


def test_full_video(video_path: str):
    """End-to-end dual-tracking run over an opening match window."""
    cap = cv2.VideoCapture(video_path)
    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()
    frame_end = max(0, min(300, total_frames - 1))

    stage4 = _run_video_test(
        video_path, (0, frame_end), expected_tracks=2,
        single_player_mode=False,
    )
    print(f"  {PASS} test_full_video")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Stage 4 tactical analysis tests")
    parser.add_argument(
        "--video-short", action="store_true",
        help="run the single-track end-to-end test; VIDEO must follow",
    )
    parser.add_argument(
        "--video-full", action="store_true",
        help="run the dual-track end-to-end test; VIDEO must follow",
    )
    parser.add_argument("video", nargs="?", help="recording for the video tests")
    args = parser.parse_args()

    if (args.video_short or args.video_full) and not args.video:
        print("Usage: python3 tests/test_stage4_tactical.py [VIDEO [--video-short] [--video-full]]")
        sys.exit(2)

    print("=" * 60)
    print("STAGE 4 TACTICAL ANALYSIS TESTS")
    print("=" * 60)

    failures = []

    for test_fn in (test_synthetic_players, test_synthetic_shuttle,
                    test_pose_stroke_fallback):
        try:
            test_fn()
        except Exception as error:
            failures.append(test_fn.__name__)
            print(f"  {FAIL} {test_fn.__name__}: {error}")
            import traceback
            traceback.print_exc()

    video_tests = []
    if args.video:
        if args.video_short:
            video_tests.append((test_short_video, args.video, args.video_short))
        if args.video_full:
            video_tests.append((test_full_video, args.video, args.video_full))
        if not args.video_short and not args.video_full:
            video_tests.append((test_short_video, args.video, args.video_short))

    for test_fn, video_path, *_ in video_tests:
        try:
            test_fn(video_path)
        except Exception as error:
            failures.append(test_fn.__name__)
            print(f"  {FAIL} {test_fn.__name__}: {error}")
            import traceback
            traceback.print_exc()

    print("=" * 60)
    if failures:
        print(f"FAILED: {', '.join(failures)}")
        sys.exit(1)
    print("ALL TESTS PASSED")
    print("=" * 60)
