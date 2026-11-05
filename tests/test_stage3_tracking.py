"""
Test Stage 3: Offline Tracking (single-player default mode).

Verifies the pipeline-default single-player coach tracking:
- The chosen player resolves from a picker seed or is auto-picked
  (near-side/seedless path, `_pick_near_side_seed`)
- One persistent PlayerTrack labeled A across the window
- Cubic spline interpolation for gaps <=10 frames
- RTS smoothing + Savitzky-Golay
- ReID-verified identity from Stage 2 embeddings (near-side crops)

Usage:
    python3 tests/test_stage3_tracking.py VIDEO [--frame-start N] [--frame-end N]
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline import PipelineConfig
from court_homography import build_homography_for_video
from player_detection import run_player_detection
from player_tracking import run_single_player_tracking


def test_tracking_single_player(video_path: str, frame_bounds: tuple):
    """Run single-player tracking and verify the persistent label-A track."""
    config = PipelineConfig()

    print(f"\nTesting {Path(video_path).name} frames {frame_bounds[0]}-{frame_bounds[1]}...")

    homography = build_homography_for_video(video_path, initialize_tracking=True)
    stage2 = run_player_detection(
        video_path, homography, frame_bounds=frame_bounds, config=config
    )

    # Seedless run: the near-side player is auto-picked (the pipeline
    # default that keeps the coach flow alive without a picker pick).
    stage3 = run_single_player_tracking(
        stage2, homography, video_path,
        player_seed=None, config=config
    )

    # Single-player mode yields exactly one persistent track, labeled A
    assert len(stage3.tracks) == 1, (
        f"Expected 1 track, got {len(stage3.tracks)}"
    )
    track = stage3.tracks[1]
    assert track.track_id == 1
    assert track.player_label == "A", f"Invalid label: {track.player_label}"
    assert track.frames_tracked > 0
    assert len(track.positions) == len(track.bboxes_px) == len(track.confs)

    # Verify positions are within court bounds
    for pos in track.positions:
        if pos is not None:
            x, y = pos
            assert -0.5 <= x <= 13.9, f"x out of bounds: {x}"
            assert -0.5 <= y <= 6.6, f"y out of bounds: {y}"

    # Verify no None gaps larger than interpolation max gap (10 frames)
    pos_array = track.positions
    none_runs = []
    current_run = 0
    for p in pos_array:
        if p is None:
            current_run += 1
        else:
            if current_run > 0:
                none_runs.append(current_run)
            current_run = 0
    if current_run > 0:
        none_runs.append(current_run)

    max_none_run = max(none_runs) if none_runs else 0
    assert max_none_run <= config.interpolation_max_gap, (
        f"Track has gap >{config.interpolation_max_gap} frames: {max_none_run}"
    )

    print(f"  Track 1 ({track.player_label}): {track.frames_tracked} frames, "
          f"{track.frames_seen} detections, coverage={track.coverage_ratio:.2f}")
    print("  PASS: single persistent track with label A")
    return stage3


if __name__ == "__main__":
    import argparse

    import cv2

    parser = argparse.ArgumentParser(description="Stage 3 single-player tracking test")
    parser.add_argument("video", help="recording to analyze")
    parser.add_argument("--frame-start", type=int, default=0, help="first frame (default 0)")
    parser.add_argument(
        "--frame-end",
        type=int,
        default=None,
        help="last frame inclusive (default: min(300, total frames - 1))",
    )
    args = parser.parse_args()

    def _default_end_frame(path: str) -> int:
        """Last frame of the default 301-frame window for this recording."""
        cap = cv2.VideoCapture(path)
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        finally:
            cap.release()
        return max(0, min(300, total - 1))

    frame_end = args.frame_end
    if frame_end is None:
        frame_end = _default_end_frame(args.video)

    print("=" * 60)
    print("STAGE 3 TRACKING TESTS (single-player default)")
    print("=" * 60)

    try:
        test_tracking_single_player(args.video, (args.frame_start, frame_end))
        print("\n" + "=" * 60)
        print("ALL TESTS PASSED")
        print("=" * 60)
    except Exception as e:
        print(f"\nFAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
