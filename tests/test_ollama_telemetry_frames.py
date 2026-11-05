"""Test: Full pipeline -> telemetry + frames -> Ollama for coaching feedback.

Runs the full extraction pipeline, builds the coach telemetry pack, samples
prioritized frames, and sends BOTH telemetry + frames to Ollama.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from coach import CoachConsultation
from coach_telemetry import build_coach_telemetry
from pipeline import perform_match_analysis, PipelineConfig, ShuttleConfig


def progress_callback(msg: str):
    print(f"  [progress] {msg}")


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 tests/test_ollama_telemetry_frames.py VIDEO [--model MODEL]")
        sys.exit(2)

    video_path = sys.argv[1]
    model_name = "gemma4:31b"
    if "--model" in sys.argv:
        idx = sys.argv.index("--model")
        if idx + 1 < len(sys.argv):
            model_name = sys.argv[idx + 1]

    print("=" * 60)
    print("Test: Full Pipeline -> Telemetry + Frames -> Ollama")
    print("=" * 60)
    print(f"Video: {video_path}")
    print(f"Model: {model_name}")
    print()

    # Phase 1: Run full extraction pipeline
    print("Phase 1: Running full extraction pipeline...")
    start = time.time()

    config = PipelineConfig(
        player_stride=10,
        player_target_imgsz=320,
        player_max_workers=4,
        player_batch_size=16,
        homography_precompute=False,
        play_span_stride=16,
        shuttle_config=ShuttleConfig(max_tracked_frames=0),
    )

    result = perform_match_analysis(
        video_path,
        frame_bounds=None,
        config=config,
        progress=progress_callback,
    )

    pipeline_elapsed = time.time() - start
    print(f"  Pipeline completed in {pipeline_elapsed:.1f}s")
    print(f"  Rallies: {len(result.match_telemetry.rally_breakdown)}")
    print(f"  Players: {result.match_telemetry.player_tracking.get('tracks', 0)}")
    print()

    # Phase 2: Build coach telemetry pack
    print("Phase 2: Building coach telemetry...")
    start = time.time()

    telemetry_tuple = build_coach_telemetry(
        result,
        video_path=video_path,
        frame_bounds=None,
    )

    if telemetry_tuple is None:
        print("  Failed to build coach telemetry")
        sys.exit(1)

    match_telemetry, _, _ = telemetry_tuple
    telemetry_elapsed = time.time() - start
    print(f"  Telemetry built in {telemetry_elapsed:.1f}s")
    print()

    # Phase 3: Send telemetry + frames to Ollama
    print("Phase 3: Sending telemetry + frames to Ollama...")
    start = time.time()

    consultation = CoachConsultation(
        backend="ollama",
        model_name=model_name,
    )

    stream = consultation.stream_match_feedback(
        video_path=video_path,
        match_telemetry=match_telemetry,
        progress_callback=progress_callback,
    )

    print("\n" + "=" * 60)
    print("FEEDBACK FROM OLLAMA (Telemetry + Frames):")
    print("=" * 60)

    full_text = ""
    for chunk in stream:
        print(chunk, end="", flush=True)
        full_text += chunk

    ollama_elapsed = time.time() - start
    print("\n" + "=" * 60)
    print(f"Ollama response completed in {ollama_elapsed:.1f}s")
    print(f"Total chars: {len(full_text)}")
    print("=" * 60)

    # Save for reference
    output_dir = Path("outputs") / Path(video_path).stem
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "ollama_telemetry_frames_report.md").write_text(full_text)
    print(f"Report saved to: {output_dir / 'ollama_telemetry_frames_report.md'}")


if __name__ == "__main__":
    main()