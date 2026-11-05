"""Test 2: Full pipeline -> telemetry + reel -> Ollama Gemma for feedback.

Runs the full extraction pipeline, builds a highlight reel from prioritized frames,
and sends BOTH telemetry + reel to Ollama Gemma for comprehensive coaching feedback.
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
    print("Test 2: Full Pipeline -> Telemetry + Reel -> Ollama Gemma")
    print("=" * 60)
    print(f"Video: {VIDEO_PATH}")
    print(f"Model: {MODEL_NAME}")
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
    print(f"  Technique metrics: {list(telemetry.get('technique', {}).keys())}")
    print(f"  Situational buckets: {list(telemetry.get('situational', {}).keys())}")
    print(f"  Shot inventory: {len(telemetry.get('shot_inventory', []))} shots")
    print(f"  Macro stats: {telemetry.get('macro_statistics', {})}")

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

    # Phase 3: Send telemetry + reel to Ollama for feedback
    print("\nPhase 3: Sending telemetry + reel to Ollama Gemma...")
    start = time.time()
    
    try:
        # Use the full telemetry with the pre-created reel
        stream = consultation._stream_gemini(
            video_path=reel_path,
            prompt=consultation.build_match_prompt(telemetry),
            system_instruction=consultation.MATCH_SYSTEM_INSTRUCTION,
            progress_callback=progress_callback,
            reel_path=reel_path,  # Use pre-created reel
        )
        
        print("\n" + "=" * 60)
        print("FEEDBACK FROM OLLAMA GEMMA (Telemetry + Reel):")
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
        import traceback
        traceback.print_exc()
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