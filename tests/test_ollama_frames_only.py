"""Test: Frames only (no telemetry) -> Ollama for coaching feedback.

Samples prioritized frames from the video and sends ONLY the images to
Ollama (no telemetry JSON). Useful for checking what the model sees.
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
        print("Usage: python3 tests/test_ollama_frames_only.py VIDEO [--model MODEL]")
        sys.exit(2)

    video_path = sys.argv[1]
    model_name = "gemma4:31b"
    if "--model" in sys.argv:
        idx = sys.argv.index("--model")
        if idx + 1 < len(sys.argv):
            model_name = sys.argv[idx + 1]

    print("=" * 60)
    print("Test: Frames Only (No Telemetry) -> Ollama")
    print("=" * 60)
    print(f"Video: {video_path}")
    print(f"Model: {model_name}")
    print()

    # Phase 1: Run lightweight extraction just to get prioritized frames
    print("Phase 1: Running extraction for frame sampling...")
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
        progress_callback=progress_callback,
    )

    pipeline_elapsed = time.time() - start
    print(f"  Pipeline completed in {pipeline_elapsed:.1f}s")

    # Build telemetry to get prioritized frames (but we won't send it)
    telemetry_tuple = build_coach_telemetry(
        result,
        video_path=video_path,
        frame_bounds=None,
    )

    if telemetry_tuple is None:
        print("  Failed to build telemetry for frame sampling")
        sys.exit(1)

    match_telemetry, _, _ = telemetry_tuple
    print(f"  Prioritized frames available: {len(match_telemetry.get('prioritized_frames', {}).get('frames', []))}")
    print()

    # Phase 2: Send ONLY frames to Ollama (no telemetry)
    print("Phase 2: Sending frames only to Ollama...")
    start = time.time()

    consultation = CoachConsultation(
        backend="ollama",
        model_name=model_name,
    )

    # Sample frames using the same logic but construct messages manually
    frames = consultation.sample_match_frames(video_path, match_telemetry, max_frames=16)
    frame_notes = ", ".join(f"{f['timestamp_sec']}s" for f in frames)

    prompt = (
        "You are a badminton coach. The student wants feedback on their "
        "technique from the attached frames only — no telemetry data is "
        "provided. Each frame shows a key coaching moment: shuttle contact, "
        "a missed shuttle drop, or near-side play. "
        f"Frame timestamps: {frame_notes}. "
        "Describe what you see in each frame: posture, racket position, "
        "footwork, contact point, and any technical observations. "
        "Keep it concise and actionable."
    )

    messages = [
        {"role": "system", "content": "You are a badminton technique coach. Analyze the attached frames and give specific, physical feedback."},
        {
            "role": "user",
            "content": prompt,
            "images": [f["image"] for f in frames],
        },
    ]

    stream = consultation._stream_ollama(messages)

    print("\n" + "=" * 60)
    print("FEEDBACK FROM OLLAMA (Frames Only, No Telemetry):")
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
    (output_dir / "ollama_frames_only_report.md").write_text(full_text)
    print(f"Report saved to: {output_dir / 'ollama_frames_only_report.md'}")


if __name__ == "__main__":
    main()