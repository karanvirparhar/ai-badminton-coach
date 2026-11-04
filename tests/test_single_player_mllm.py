"""
Single-Player MLLM Pipeline Test.

Runs the complete single-player pipeline with shuttle tracking, biomechanics,
and ReID verification on the full match video.

Usage:
    python3 tests/test_single_player_mllm.py [run_id] [--annotate]

Example:
    python3 tests/test_single_player_mllm.py 025 --annotate
"""

import sys
import time
import json
import shutil
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline import PipelineConfig, perform_match_analysis, render_match_annotation


VIDEO_PATH = "examples/PXL_20260731_213006035.mp4"


def run_single_player_mllm(
    run_id: str = "025",
    annotate: bool = False,
    frame_bounds: tuple = None,
) -> dict:
    """
    Run single-player MLLM pipeline on full match video.
    
    Args:
        run_id: Run identifier (e.g., "025" -> examples/run025/)
        annotate: Whether to render annotated video
        frame_bounds: Optional (start, end) frame range
        
    Returns:
        Dictionary with timing and output paths
    """
    output_dir = Path(f"examples/run{run_id}")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print(f"SINGLE-PLAYER MLLM PIPELINE RUN {run_id}")
    print("=" * 60)
    print(f"Video: {VIDEO_PATH}")
    print(f"Output: {output_dir}")
    if frame_bounds:
        print(f"Frame bounds: {frame_bounds}")
    print()
    
    # MLLM-optimized single-player config
    config = PipelineConfig(
        single_player_mode=True,
        use_reid=True,
        player_stride=8,
        player_target_imgsz=320,
        reid_seed_frames=20,
        reid_match_threshold=0.40,
        reid_confirm_frames=2,
        reid_cooldown_frames=30,
        max_track_jump_m=5.0,
        enable_stroke_classification=True,
        enable_footwork_classification=True,
        homography_precompute=False,
    )
    
    # Player seed (chosen player)
    player_seed = {"bbox_px": (400, 400, 200, 400), "frame_number": 100}
    
    print("[PIPELINE] Running single-player analysis...")
    pipeline_start = time.time()
    result = perform_match_analysis(
        VIDEO_PATH,
        player_seed=player_seed,
        config=config,
        frame_bounds=frame_bounds,
    )
    pipeline_time = time.time() - pipeline_start
    print(f"[PIPELINE] Completed in {pipeline_time:.1f}s")
    print()
    
    # Save telemetry JSON
    telemetry_path = output_dir / "telemetry.json"
    telemetry_data = {
        "run_id": run_id,
        "video": VIDEO_PATH,
        "frame_bounds": frame_bounds,
        "config": {
            "single_player_mode": True,
            "player_stride": config.player_stride,
            "player_target_imgsz": config.player_target_imgsz,
            "reid_enabled": config.use_reid,
            "reid_threshold": config.reid_match_threshold,
            "stroke_classification": config.enable_stroke_classification,
            "footwork_classification": config.enable_footwork_classification,
        },
        "timing": {
            "pipeline_seconds": round(pipeline_time, 1),
        },
        "match_metadata": result.match_telemetry.match_metadata,
        "macro_statistics": result.match_telemetry.macro_statistics,
        "rally_breakdown": [
            {
                "rally_id": r.rally_id,
                "duration_sec": r.duration_sec,
                "player_label": r.player_label,
                "distance_covered_m": r.distance_covered_m,
                "avg_speed_m_s": r.avg_speed_m_s,
                "max_speed_m_s": r.max_speed_m_s,
                "recovery_time_s": r.recovery_time_s,
                "footwork_pattern": r.footwork_pattern,
                "stroke_type": r.stroke_type,
                "incoming_speed_m_s": r.incoming_speed_m_s,
                "outgoing_speed_m_s": r.outgoing_speed_m_s,
                "detail": {
                    "shots": [
                        {
                            "type": s.get("type"),
                            "speed_out_m_s": s.get("speed_out_m_s"),
                            "landing_zone": s.get("landing_zone"),
                            "contact_height_vs_head": s.get("contact_height_vs_head"),
                            "likely_hitter": s.get("likely_hitter"),
                        }
                        for s in r.detail.get("shots", [])[:10]
                    ] if r.detail else [],
                    "opponent_at": r.detail.get("opponent", {}),
                    "court_zones": r.detail.get("court_zones", {}),
                }
            }
            for r in result.match_telemetry.rally_breakdown
        ],
        "player_tracking": {
            k: {
                "total_distance_m": v.get("total_distance_m"),
                "max_speed_m_s": v.get("max_speed_m_s"),
                "coverage_ratio": v.get("coverage_ratio"),
                "stroke_counts": v.get("stroke_counts"),
                "shots_hit": v.get("shots_hit"),
            }
            for k, v in result.match_telemetry.player_tracking.get("players", {}).items()
        },
        "shuttle_summary": {
            "available": result.match_telemetry.shuttle_summary.get("available"),
            "total_shots": result.match_telemetry.shuttle_summary.get("total_shots"),
            "shot_type_counts": result.match_telemetry.shuttle_summary.get("shot_type_counts"),
        },
    }
    
    with open(telemetry_path, "w") as f:
        json.dump(telemetry_data, f, indent=2)
    print(f"[SAVE] Telemetry -> {telemetry_path}")
    print()
    
    # Stage 5: Annotation (optional)
    annotated_path = None
    annotate_time = 0.0
    
    if annotate:
        print("[STAGE 5] Rendering annotated video...")
        annotate_start = time.time()
        stage5 = render_match_annotation(result, VIDEO_PATH, player_seed=player_seed)
        annotate_time = time.time() - annotate_start
        print(f"[STAGE 5] Completed in {annotate_time:.1f}s")
        print()
        
        if stage5.annotated_video_path:
            annotated_path = output_dir / "annotated.mp4"
            shutil.copy2(stage5.annotated_video_path, annotated_path)
            print(f"[SAVE] Annotated video -> {annotated_path}")
        
        # Update telemetry with annotation timing
        telemetry_data["timing"]["annotation_seconds"] = round(annotate_time, 1)
        telemetry_data["timing"]["total_seconds"] = round(pipeline_time + annotate_time, 1)
        with open(telemetry_path, "w") as f:
            json.dump(telemetry_data, f, indent=2)
    else:
        print("[STAGE 5] Skipped (use --annotate to enable)")
        print()
    
    total_time = pipeline_time + annotate_time
    
    # Summary
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Pipeline time: {pipeline_time:.1f}s")
    if annotate:
        print(f"Annotation time: {annotate_time:.1f}s")
    print(f"Total time: {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"Rallies analyzed: {len(result.match_telemetry.rally_breakdown)}")
    players = result.match_telemetry.player_tracking.get('players', {})
    print(f"Players tracked: {len(players)}")
    for label, data in players.items():
        print(f"  {label}: distance={data.get('total_distance_m', 0):.1f}m, max_speed={data.get('max_speed_m_s', 0):.2f}m/s")
    print(f"Total distance: {result.match_telemetry.macro_statistics.get('total_distance_m_all_players', 0):.1f} m")
    print(f"Max speed: {result.match_telemetry.macro_statistics.get('max_speed_m_s', 0):.2f} m/s")
    print(f"Total shots: {result.match_telemetry.macro_statistics.get('total_shots', 0)}")
    if annotated_path:
        print(f"Annotated video: {annotated_path}")
    print(f"Telemetry: {telemetry_path}")
    
    return {
        "run_id": run_id,
        "pipeline_time": pipeline_time,
        "annotate_time": annotate_time,
        "total_time": total_time,
        "annotated_video": str(annotated_path) if annotated_path else None,
        "telemetry": str(telemetry_path),
        "rally_count": len(result.match_telemetry.rally_breakdown),
        "player_count": len(players),
    }


def main():
    parser = argparse.ArgumentParser(description="Single-player MLLM pipeline test")
    parser.add_argument("run_id", nargs="?", default="025", help="Run ID (default: 025)")
    parser.add_argument("--annotate", action="store_true", help="Run Stage 5 annotation")
    parser.add_argument("--frame-start", type=int, help="Start frame")
    parser.add_argument("--frame-end", type=int, help="End frame")
    args = parser.parse_args()
    
    frame_bounds = None
    if args.frame_start is not None and args.frame_end is not None:
        frame_bounds = (args.frame_start, args.frame_end)
    
    result = run_single_player_mllm(
        run_id=args.run_id,
        annotate=args.annotate,
        frame_bounds=frame_bounds,
    )
    
    # Exit code based on success
    if result["rally_count"] > 0:
        print(f"\nPASS: Single-player MLLM pipeline completed successfully")
        sys.exit(0)
    else:
        print(f"\nFAIL: No rallies detected")
        sys.exit(1)


if __name__ == "__main__":
    main()