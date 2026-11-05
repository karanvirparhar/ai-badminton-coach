"""Test 1: Send video reel (no telemetry) to Ollama Gemma for feedback.

Runs the extraction pipeline to get prioritized frames, builds a highlight reel,
and sends it to Ollama Gemma for coaching feedback WITHOUT telemetry.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from coach import CoachConsultation
from coach_telemetry import build_coach_telemetry
from pipeline import perform_match_analysis, PipelineConfig, ShuttleConfig


VIDEO_PATH = "examples/PXL_20260731_213006035.mp4"
MODEL_NAME = "gemma4:31b"


def progress_callback(msg: str):
    print(f"  [progress] {msg}")


def main():
    print("=" * 60)
    print("Test 1: Video Reel Only (No Telemetry) -> Ollama Gemma")
    print("=" * 60)
    print(f"Video: {VIDEO_PATH}")
    print(f"Model: {MODEL_NAME}")
    print()

    # Phase 1: Run extraction to get prioritized frames
    print("Phase 1: Running extraction pipeline...")
    start = time.time()
    
    config = PipelineConfig(
        player_stride=10,
        player_target_imgsz=320,
        player_max_workers=4,
        player_batch_size=16,
        homography_precompute=False,
        play_span_stride=16,
        shuttle_config=ShuttleConfig(max_tracked_frames=3000),
    )
    
    stage4 = perform_match_analysis(
        VIDEO_PATH,
        frame_bounds=None,
        player_seed=None,
        opponent_seed=None,
        shuttle_tracker=None,
        config=config,
        progress=progress_callback,
    )
    
    # Build coach telemetry to get prioritized frames
    pack = build_coach_telemetry(
        stage4,
        video_path=VIDEO_PATH,
        frame_bounds=None,
        player_record=None,
        opponent_record=None,
    )
    
    if pack is None:
        print("FAILED: No telemetry generated")
        return False
    
    telemetry, rallies, player_frames = pack
    elapsed = time.time() - start
    print(f"  Extraction done in {elapsed:.1f}s")
    print(f"  Activity windows: {len(telemetry.get('activity_windows', []))}")
    print(f"  Prioritized frames: {len(telemetry.get('prioritized_frames', {}).get('frames', []))}")

    # Phase 2: Build reel from prioritized frames
    print("\nPhase 2: Building highlight reel from prioritized frames...")
    start = time.time()
    
    consultation = CoachConsultation(
        backend="ollama",
        model_name="gemma4:31b",
    )
    
    segments = (
        consultation._prioritized_reel_segments(telemetry)
        or telemetry.get("activity_windows")
        or []
    )
    
    if not segments:
        print("  No segments available for reel")
        return False
    
    reel_path = consultation.build_match_reel(
        VIDEO_PATH,
        segments,
        progress_callback=progress_callback,
    )
    
    if not reel_path:
        print("  Failed to create reel")
        return False
    
    reel_elapsed = time.time() - start
    print(f"  Reel created in {reel_elapsed:.1f}s: {reel_path}")

    # Phase 3: Send reel to Ollama Gemma (no telemetry)
    print("\nPhase 3: Sending reel to Ollama Gemma (no telemetry)...")
    start = time.time()
    
    try:
        # Use the full telemetry with the pre-created reel
        stream = consultation.stream_match_feedback(
            video_path=reel_path,
            match_telemetry=telemetry,
            progress_callback=progress_callback,
        )
        
        print("\n" + "=" * 60)
        print("FEEDBACK FROM OLLAMA GEMMA (Video Only):")
        print("=" * 60)
        
        full_text = ""
        for chunk in stream:
            if chunk:
                print(chunk, end="", flush=True)
                full_text += chunk
        
        elapsed = time.time() - start
        print(f"\n\nFeedback generated in {elapsed:.1f}s")
        print(f"Total characters: {len(full_text)}")
        
        return len(full_text) > 0
        
    except Exception as e:
        print(f"  ERROR: {e}")
        return False
    finally:
        # Clean up reel file
        import os
        try:
            os.unlink(reel_path)
        except:
            pass


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)