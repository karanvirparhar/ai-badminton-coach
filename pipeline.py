"""
Badminton Analysis Pipeline — Stage-based orchestrator.

This module provides a clean, typed interface for the end-to-end match analysis:
  STAGE 1: Court Mapping & Homography
  STAGE 2: Player Detection & Keypoint Estimation
  STAGE 3: Offline Multi-Object Tracking & Interpolation
  STAGE 4: Tactical Feature Extraction & Action Classification
  STAGE 5: Visualization & Data Export (separate, on-demand)

Each stage has a well-defined input/output contract via dataclasses.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Any, Callable
import threading

import numpy as np

from frame_prioritization import (
    FramePrioritizationConfig,
    PrioritizedFrames,
)

# ---------------------------------------------------------------------------
# GPU Access Serialization
# ---------------------------------------------------------------------------
# torch's Apple MPS backend exposes ONE shared Metal device command stream
# per process. Stage 2 (YOLO batches) and Stage 2B (TrackNet batches) run
# in separate threads; concurrent first-touch or concurrent commits on
# that stream can deadlock the device — observed in a live UI run as an
# all-threads-idle hang seconds after both threads started, repeating on
# the next run. Every MPS inference touchpoint therefore takes this lock;
# decode, OSNet (CPU), and pose pre-processing still overlap across
# threads.
MPS_INFERENCE_LOCK = threading.RLock()

# ---------------------------------------------------------------------------
# Core Data Structures (Stage I/O Contracts)
# ---------------------------------------------------------------------------


@dataclass
class CourtHomographyState:
    """State from Stage 1: Court homography with per-frame update capability."""
    homography: Any  # CourtHomography instance (avoid circular import)
    tracking_quality: Dict[str, Any] = field(default_factory=dict)


@dataclass
class KeyPoint:
    """Single keypoint in pixel coordinates with confidence."""
    x: float
    y: float
    conf: float


@dataclass
class ShuttleDetection:
    """One shuttle detection in a single frame."""
    frame_idx: int
    x: float
    y: float
    visibility: float
    frame_width: int
    frame_height: int
    # Court-plane position (metres) when the detector knows it directly
    # (court-plane blob path); None on the TrackNet pixel path.
    court_x: Optional[float] = None
    court_y: Optional[float] = None


@dataclass
class ShuttleDetectionFrame:
    """Shuttle detections for one frame."""
    frame_idx: int
    detections: List[ShuttleDetection] = field(default_factory=list)


@dataclass
class Stage2ShuttleOutput:
    """Output from Stage 2: per-frame shuttle detections."""
    frame_detections: List[ShuttleDetectionFrame] = field(default_factory=list)
    raw_detections: List[ShuttleDetectionFrame] = field(default_factory=list)
    video_width: int = 0
    video_height: int = 0
    fps: float = 30.0


@dataclass
class PlayerDetection:
    """One player detection in a single frame."""
    track_id: Optional[int] = None          # ByteTrack ID (Stage 3)
    bbox_px: Tuple[float, float, float, float] = (0, 0, 0, 0)  # x, y, w, h
    conf: float = 0.0
    keypoints: List[KeyPoint] = field(default_factory=list)    # 17 COCO keypoints
    # Court-space position (ankle midpoint) — filled by Stage 2
    court_pos: Optional[Tuple[float, float]] = None  # (x_m, y_m)
    # OSNet person embedding (512-d, L2-normalized) — single-player coach
    # flow only: Stage 2 embeds the near-side candidate in its own decoded
    # pass so Stage 3 tracks identity without decoding the video again.
    embedding: Optional[Any] = None


@dataclass
class FrameDetections:
    """All detections for one frame."""
    frame_idx: int
    detections: List[PlayerDetection] = field(default_factory=list)


@dataclass
class Stage2Output:
    """Output from Stage 2: per-frame player detections with court positions."""
    frame_detections: List[FrameDetections] = field(default_factory=list)
    video_width: int = 0
    video_height: int = 0
    fps: float = 30.0

@dataclass
class Stage2ShuttleOutput:
    """Output from Stage 2: per-frame shuttle detections."""
    frame_detections: List[ShuttleDetectionFrame] = field(default_factory=list)
    raw_detections: List[ShuttleDetectionFrame] = field(default_factory=list)
    video_width: int = 0
    video_height: int = 0
    fps: float = 30.0


@dataclass
class PlayerTrack:
    """Smoothed track for one player across frames (Stage 3 output)."""
    track_id: int
    # Per-frame court positions (interpolated where missing)
    positions: List[Optional[Tuple[float, float]]] = field(default_factory=list)
    # Per-frame raw data (for visualization)
    bboxes_px: List[Optional[Tuple[float, float, float, float]]] = field(default_factory=list)
    keypoints: List[Optional[List[KeyPoint]]] = field(default_factory=list)
    confs: List[float] = field(default_factory=list)
    # Identity
    player_label: Optional[str] = None  # "A" or "B" from dual-identity labeling
    # Quality metrics
    frames_tracked: int = 0
    frames_seen: int = 0
    coverage_ratio: float = 0.0


@dataclass
class DualIdentityMap:
    """Player A/B label per frame for both players."""
    # frame_idx -> {"A": bbox, "B": bbox, "A_verified": bool, "B_verified": bool}
    labels: Dict[int, Dict[str, Any]] = field(default_factory=dict)


@dataclass
class Stage3Output:
    """Output from Stage 3: smoothed tracks + dual identity."""
    tracks: Dict[int, PlayerTrack] = field(default_factory=dict)  # track_id -> PlayerTrack
    dual_identity: DualIdentityMap = field(default_factory=DualIdentityMap)
    # Mapping from global track_id to Player A/B
    track_id_to_label: Dict[int, str] = field(default_factory=dict)
    # DualIdentityLabeler honesty summary when seeding allowed labelling
    # ({frames_with_detections, frames_all_verified, verified_ratio}); None
    # when no labeler ran (no picker seeds) or it never saw a frame.
    labeling_summary: Optional[Dict[str, Any]] = None


@dataclass
class RallyMetrics:
    """Per-rally biomechanical and tactical metrics (Stage 4 output)."""
    rally_id: int
    set_id: int
    start_frame: int
    end_frame: int
    duration_sec: float

    # Player attribution: the physical player this row is computed from.
    player_track_id: Optional[int] = None   # Stage 3 track id of that player
    player_label: Optional[str] = None      # "A"/"B" (or fallback) label

    # Biomechanics (from chosen player)
    avg_elbow_angle: float = 0.0
    avg_torsion_angle: float = 0.0
    avg_lunge_knee_angle: float = 0.0
    impact_frame: Optional[int] = None
    impact_elbow_angle: Optional[float] = None
    
    # Tactical (from court trajectories)
    distance_covered_m: float = 0.0
    avg_speed_m_s: float = 0.0
    max_speed_m_s: float = 0.0
    recovery_time_s: Optional[float] = None  # Time to return to base after shot
    
    # Footwork / stroke classification
    footwork_pattern: Optional[str] = None  # "lunge", "backcourt", "sidestep"
    stroke_type: Optional[str] = None       # "smash", "drop", "clear", "drive"
    
    # Shuttle metrics (if available)
    shuttle_visibility: float = 0.0
    estimated_shots: int = 0
    contact_height_vs_head: Optional[float] = None
    incoming_speed_m_s: Optional[float] = None
    outgoing_speed_m_s: Optional[float] = None
    
    # Tracking quality
    labels_seen_ratio: float = 0.0
    labels_verified_ratio: float = 0.0
    player_coverage_ratio: float = 0.0

    # MLLM-facing rally detail: per-shot shuttle events with hitter
    # attribution, the watched player's movement timeline, opponent
    # snapshot, court-zone occupancy, honesty notes.
    detail: Optional[Dict[str, Any]] = None


@dataclass
class ShuttleTrajectory:
    """Reconstructed shuttle trajectory with interpolation."""
    frame_indices: List[int] = field(default_factory=list)  # Frame indices
    positions: List[Tuple[float, float]] = field(default_factory=list)  # (x, y) in pixels
    visibilities: List[float] = field(default_factory=list)  # Visibility scores
    interpolated: List[bool] = field(default_factory=list)  # True if interpolated


@dataclass
class Stage3ShuttleOutput:
    """Output from Stage 3: Shuttle trajectory reconstruction."""
    trajectory: ShuttleTrajectory = field(default_factory=ShuttleTrajectory)
    raw_detections: List[ShuttleDetectionFrame] = field(default_factory=list)
    video_width: int = 0
    video_height: int = 0
    fps: float = 30.0


@dataclass
class MatchTelemetry:
    """Complete match telemetry (Stage 4 output) — ready for coach LLM."""
    match_metadata: Dict[str, Any] = field(default_factory=dict)
    macro_statistics: Dict[str, Any] = field(default_factory=dict)
    rally_breakdown: List[RallyMetrics] = field(default_factory=list)
    shuttle_summary: Optional[Dict[str, Any]] = None
    player_tracking: Dict[str, Any] = field(default_factory=dict)
    dual_tracking: Optional[Dict[str, Any]] = None


@dataclass
class Stage4Output:
    """Output from Stage 4: complete match telemetry."""
    match_telemetry: MatchTelemetry
    # Stage inputs carried for consumers that need per-frame detections or
    # raw tracks (the app bridge builds annotation overlays from these).
    stage3_output: Optional["Stage3Output"] = None
    stage2_output: Optional["Stage2Output"] = None
    # Stage 4.5 output: the prioritized frame set (shuttle-contact
    # windows, shuttle-drop windows, near-side frames) the coach MLLM
    # report sampler and the Stage 5 annotation render draw from. None
    # when prioritization is disabled or found nothing — consumers then
    # keep the legacy whole-rally behaviour.
    prioritized_frames: Optional["PrioritizedFrames"] = None


@dataclass
class Stage5Output:
    """Output from Stage 5: annotated video rendering."""
    annotated_video_path: Optional[str] = None
    rally_segments: List[Dict[str, Any]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Pipeline Configuration
# ---------------------------------------------------------------------------


# A bounding box larger than this area (px^2) belongs to a player near the
# camera; smaller boxes are far-side candidates (note: depends on the frame
# being 1080p — the court-plane projection stays metric).
NEAR_BBOX_AREA = 15000


@dataclass
class ShuttleConfig:
    """Configuration for shuttle tracking.

    ``max_tracked_frames`` is the total frame budget across prioritized
    ranges (0 or negative = track everything the pipeline passes). The
    default is 0: the offline coach flow wants whole-match shuttle data, and
    TrackNet on MPS sustains well over 100 fps, so a 30k-frame match costs
    ~4 minutes. Standalone ShuttleTracker instances (the app's probe/practice
    paths) keep their own smaller default budget.
    """
    checkpoint_path: str = "models/TrackNet_best.pt"
    device: Optional[str] = None
    batch_size: int = 16
    max_tracked_frames: int = 0
    median_sample_frames: int = 150


@dataclass
class PipelineConfig:
    """Configuration for the full pipeline."""
    # Stage 1
    max_probe_frames: int = 30
    
    # Stage 2
    yolo_model_path: str = "yolov8n-pose.pt"
    yolo_imgsz: int = 1280  # Base imgsz (will use max of this and native resolution)
    yolo_conf: float = 0.25
    yolo_iou: float = 0.7
    court_margin_m: float = 0.5  # Extra margin for court ROI filter
    min_detection_conf: float = 0.25  # Minimum detection confidence
    ankle_conf_threshold: float = 0.3  # Minimum ankle confidence for court projection
    drop_dead_frames: bool = True  # Skip frames with no rally in progress: \
        # every confirmed player on one half of the court (need 2+ confirmed
        # players: a lone one is ambiguous at low detection res)
    max_imgsz: int = 1920  # Cap on native resolution for memory
    
    # Stage 2 Shuttle
    # Stage 2B: shuttle detection & tracking. TrackNet stays the default
    # (coach quality); the court-plane blob path (shuttle_use_blob=True) is
    # an opt-in fast path that trades detection quality for speed.
    shuttle_config: Optional[ShuttleConfig] = field(default_factory=ShuttleConfig)
    
    # Stage 3
    track_buffer_frames: int = 30
    max_track_jump_m: float = 5.0
    min_reacquire_similarity: float = 0.35
    interpolation_max_gap: int = 10  # Max frames to interpolate
    # OSNet re-id verifies the near-side player against the chosen-player
    # seed (absent weights degrade single-player tracking to position-only,
    # dual tracking to continuity-only).
    use_reid: bool = True
    
    # Single-player tracking (coach mode) — the pipeline DEFAULT.
    # Stage 2 keeps only the near-camera detection each frame; Stage 3 tracks
    # just the chosen player (seeded from the picker, or auto-picked from the
    # near side when no seed is given), verifying identity with ReID when
    # near and interpolating through the far side. The single rich
    # PlayerTrack feeds Stage 4 telemetry and the coach MLLM.
    # Opt out with single_player_mode=False for dual-identity tracking.
    single_player_mode: bool = True
    reid_seed_frames: int = 20  # Frames around seed to build reference embedding
    reid_match_threshold: float = 0.78  # Cosine similarity for near-side confirmation (was 0.40; 0.78 strongly rejects cross-side confusion)
    reid_confirm_frames: int = 2  # Consecutive matches to confirm near
    reid_cooldown_frames: int = 30  # Frames to stay confirmed after match
    
    # Fast/sampled analysis (coach flow)
    # When use_play_spans is on, a cheap warped-plane motion pass finds the
    # frames that contain actual play first; Stage 2 / 2B then process only
    # those spans (Stage 2 additionally samples every `player_stride`-th
    # in-span frame). Recall-first: only proven standing pauses get cut, so
    # the coach never loses visibility into real play.
    use_play_spans: bool = True
    player_stride: int = 10
    player_target_imgsz: Optional[int] = 320  # None = native/cfg resolution
    # Stage 2 chunk workers. None keeps the legacy rule (1 worker when
    # imgsz <= 320, else scaled to the window length); low-resolution
    # inference still parallelizes decode + ReID embedding across workers.
    player_max_workers: Optional[int] = 4
    # Frames per YOLO batch per chunk worker: bigger batches cut per-call
    # overhead at low resolutions (results are per-frame; no quality change).
    player_batch_size: int = 16
    # Stage 1.5 sampling stride: one warped-plane sample every Nth frame.
    # Larger strides cut the scan's decode/warp cost; stillness blocks are
    # seconds-long, so 16 stays well inside the cut accuracy at half cost.
    play_span_stride: int = 16
    # Court-plane blob shuttle detector instead of TrackNet. TrackNet remains
    # the default: blob keeps the coach's jitter noise and standing-ghost
    # misreads, so this trades shuttle quality for speed when the caller
    # opts in.
    shuttle_use_blob: bool = False
    # Stage 1: Homography pre-computation (disable for speed runs)
    homography_precompute: bool = True
    homography_stride: Optional[int] = None  # None = player_stride
    
    # Stage 4
    enable_stroke_classification: bool = True   # Rule-based; no ML model
    enable_footwork_classification: bool = True
    base_position: Tuple[float, float] = (6.7, 3.05)  # Court center

    # Stage 4.5: prioritized frame selection. Telemetry-only (no decode,
    # no inference): picks the frames the coach MLLM report sampling and
    # the Stage 5 annotated-video render draw from — windows around
    # shuttle contact, windows around shuttle drops (missed pickups),
    # and near-side frames of the chosen player. Everything else is
    # skipped by those frame consumers. None disables selection and
    # restores the legacy whole-rally behaviour.
    frame_prioritization: Optional[FramePrioritizationConfig] = field(
        default_factory=FramePrioritizationConfig
    )

    # Stage 5 (export)
    export_csv: bool = True
    export_json: bool = True
    export_heatmaps: bool = True


# ---------------------------------------------------------------------------
# High-Level Orchestrator
# ---------------------------------------------------------------------------


def _preload_tracknet_async(config: PipelineConfig) -> None:
    """Warm the TrackNet checkpoint on a thread while Stage 1 still runs.

    The cold load (weights read + Metal device upload) costs ~10-15 s and
    otherwise lands inside the user-visible Stage 2B. Stage 1 and 1.5 are
    CPU-only, so the upload overlaps them under the shared MPS lock; Stage
    2/2B start against a warm cache. Failures are logged, never fatal —
    the real tracking load raises them visibly if truly broken.
    """
    shuttle_cfg = getattr(config, "shuttle_config", None)
    if shuttle_cfg is None:
        return

    def _preload() -> None:
        try:
            from shuttle_tracking import preload_tracknet
            spent = preload_tracknet(
                checkpoint_path=shuttle_cfg.checkpoint_path,
                device=shuttle_cfg.device,
            )
            if spent > 0.0:
                print(
                    f"[PIPELINE] TrackNet preloaded in {spent:.1f}s "
                    "(hidden behind court mapping)"
                )
        except Exception as error:
            print(f"[PIPELINE] WARNING TrackNet preload skipped: {error}")

    threading.Thread(
        target=_preload, name="tracknet-preload", daemon=True
    ).start()


def perform_match_analysis(
    video_path: str,
    frame_bounds: Optional[Tuple[int, int]] = None,
    player_seed: Optional[Dict[str, Any]] = None,
    opponent_seed: Optional[Dict[str, Any]] = None,
    shuttle_tracker: Optional[Any] = None,
    config: Optional[PipelineConfig] = None,
    progress: Optional[Callable[[str], None]] = None,
) -> Stage4Output:
    """
    End-to-end match analysis pipeline.
    
    Args:
        video_path: Path to match video
        frame_bounds: (start_frame, end_frame) match window from cleanup
        player_seed: Picker snapshot for chosen player (bbox, appearance, embedding)
        opponent_seed: Picker snapshot for opponent
        shuttle_tracker: ShuttleTracker instance (optional)
        config: Pipeline configuration
        progress: Optional progress callback, called with short human text
            at stage boundaries (the app surfaces it while the run goes)
    
    Returns:
        Stage4Output with complete MatchTelemetry
    """
    if config is None:
        config = PipelineConfig()
    
    def _announce(text: str) -> None:
        """Report stage progress to the caller (app) if it asked for it."""
        if progress is None:
            return
        try:
            progress(text)
        except Exception:
            pass  # progress must never take the analysis down
    
    # Lazy imports to avoid circular dependencies
    from court_homography import build_homography_for_video

    print("=" * 60)
    print("PIPELINE: Starting match analysis")
    print("=" * 60)
    _preload_tracknet_async(config)

    
    # ═══════════════════════════════════════════════════════════════
    # STAGE 1: Court Mapping & Homography
    # ═══════════════════════════════════════════════════════════════
    _announce("Finding the court")
    print("\n[STAGE 1] Court Mapping & Homography...")
    homography = build_homography_for_video(
        video_path,
        frame_bounds=frame_bounds,
        initialize_tracking=True,
        max_probe_frames=config.max_probe_frames,
        precompute_homographies=config.homography_precompute,
        homography_stride=config.homography_stride or config.player_stride,
    )
    
    if not homography.available:
        raise RuntimeError("Failed to compute court homography")
    
    stage1 = CourtHomographyState(
        homography=homography,
        tracking_quality=homography.get_tracking_quality(),
    )
    print(f"  Homography available: {homography.available}")
    print(f"  Tracked features: {stage1.tracking_quality.get('num_tracked_points', 0)}")
    
    # ═══════════════════════════════════════════════════════════════
    # STAGE 1.5: Play-span detection (dead-time trimming)
    # ═══════════════════════════════════════════════════════════════
    play_spans: Optional[List[Tuple[int, int]]] = None
    if config.use_play_spans:
        _announce("Trimming the dead time between rallies")
        print("\n[STAGE 1.5] Play Span Detection (warped-plane mask pass)...")
        from play_frames import PlaySpanConfig, detect_play_spans
        
        span_summary = detect_play_spans(
            video_path,
            homography=homography,
            frame_bounds=frame_bounds,
            config=PlaySpanConfig(sample_stride=config.play_span_stride),
        )
        if span_summary.method != "full-window-fallback" and span_summary.spans:
            play_spans = span_summary.spans
        else:
            play_spans = None  # Full-window fallback: treat everything as play
    
    # ═══════════════════════════════════════════════════════════════
    # STAGE 2/2B: Player Detection & Shuttle Detection (parallel)
    # ═══════════════════════════════════════════════════════════════
    import threading
    
    _announce("Detecting players and the shuttle")
    print("\n[STAGE 2] Player Detection & Keypoint Estimation...")
    from player_detection import run_player_detection
    from shuttle_tracking import CourtPlaneShuttleDetector
    
    # The dual-identity labeler is observed inside Stage 2's decode loop so
    # Stage 3 needs no second video pass; the map then rides to Stage 3.
    identity_labeler = None
    dual_identity_map = None
    if player_seed or opponent_seed:
        from player_identity import DualIdentityLabeler
        
        identity_labeler = DualIdentityLabeler(player_seed, opponent_seed)
        dual_identity_map = DualIdentityMap()
    
    stage2 = None
    stage2_shuttle = None
    stage2_error: List[str] = []
    
    def _stage2_worker():
        """Player detection over the play spans at the sampling stride."""
        nonlocal stage2
        try:
            stage2 = run_player_detection(
                video_path=video_path,
                homography=homography,
                frame_bounds=frame_bounds,
                config=config,
                play_spans=play_spans,
                frame_stride=config.player_stride,
                imgsz=config.player_target_imgsz,
                identity_labeler=identity_labeler,
                dual_identity_out=dual_identity_map,
                max_workers=config.player_max_workers,
                batch_size=config.player_batch_size,
            )
        except Exception as exc:  # keep the parallel run alive for reporting
            stage2_error.append(f"stage2: {exc}")
    
    def _stage2b_worker():
        """Shuttle detection over the same spans (blob court-plane path)."""
        nonlocal stage2_shuttle
        try:
            if config.shuttle_use_blob:
                detector = CourtPlaneShuttleDetector(homography=homography)
                stage2_shuttle_dict = detector.track(
                    video_path=video_path,
                    frame_bounds=frame_bounds,
                )
            elif config.shuttle_config is not None:
                from shuttle_tracking import ShuttleTracker, _clone_homography

                shuttle_cfg = config.shuttle_config
                # Stage 2 runs in the sibling thread and mutates homography
                # every batch; TrackNet must warp through its own frozen
                # checkpoint of Stage 1's matrix or the two threads race.
                shuttle_homography = _clone_homography(homography)
                tracker = ShuttleTracker(
                    checkpoint_path=shuttle_cfg.checkpoint_path,
                    device=shuttle_cfg.device,
                    batch_size=shuttle_cfg.batch_size,
                    max_tracked_frames=shuttle_cfg.max_tracked_frames,
                    homography=shuttle_homography,
                )
                if not tracker.available:
                    return
                segments = [
                    {"start_frame": a, "end_frame": b}
                    for a, b in (play_spans or [])
                ]
                # TrackNet drives the shared MPS device; hold the lock for
                # the whole session so Stage 2's YOLO batches queue behind
                # it instead of racing it deadlocked (see MPS_INFERENCE_LOCK).
                from pipeline import MPS_INFERENCE_LOCK
                with MPS_INFERENCE_LOCK:
                    stage2_shuttle_dict = tracker.track(
                        video_path=video_path,
                        segments=segments or None,
                        frame_bounds=frame_bounds,
                    )
            else:
                return
            
            if stage2_shuttle_dict and stage2_shuttle_dict.get("ranges"):
                total_shuttle_frames = sum(
                    len(r.get("frames", [])) for r in stage2_shuttle_dict["ranges"]
                )
                print(f"  Shuttle detections: {total_shuttle_frames} frames")
                
                output = Stage2ShuttleOutput(
                    frame_detections=[],
                    video_width=stage2.video_width if stage2 else 0,
                    video_height=stage2.video_height if stage2 else 0,
                    fps=stage2.fps if stage2 else 30.0,
                )
                for rally in stage2_shuttle_dict.get("ranges", []):
                    for f in rally.get("frames", []):
                        court_x = f.get("court_x")
                        court_y = f.get("court_y")
                        output.raw_detections.append(
                            ShuttleDetectionFrame(
                                frame_idx=f["frame_idx"],
                                detections=[ShuttleDetection(
                                    frame_idx=f["frame_idx"],
                                    x=f["x"],
                                    y=f["y"],
                                    visibility=f["visibility"],
                                    frame_width=output.video_width,
                                    frame_height=output.video_height,
                                    court_x=court_x,
                                    court_y=court_y,
                                )]
                            )
                        )
                output.raw_detections.sort(key=lambda frame: frame.frame_idx)
                stage2_shuttle = output
            else:
                print("  Warning: No shuttle detections found")
        except Exception as exc:  # keep the parallel run alive for reporting
            stage2_error.append(f"stage2b: {exc}")
    
    threads = [
        threading.Thread(target=_stage2_worker, name="stage2-players"),
        threading.Thread(target=_stage2b_worker, name="stage2b-shuttle"),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for error in stage2_error:
        print(f"  WARNING stage error: {error}")
    if stage2 is None:
        raise RuntimeError("Stage 2 failed: " + ("; ".join(stage2_error) or "unknown"))
    
    print(f"  Processed {len(stage2.frame_detections)} frames")
    total_dets = sum(len(fd.detections) for fd in stage2.frame_detections)
    print(f"  Total detections: {total_dets}")
    
    # ═══════════════════════════════════════════════════════════════
    # STAGE 3: Offline Multi-Object Tracking & Interpolation
    # ═══════════════════════════════════════════════════════════════
    _announce("Tracking your movement through the rallies")
    print("\n[STAGE 3] Offline Tracking & Interpolation...")
    from player_tracking import run_player_tracking, run_single_player_tracking
    
    if config.single_player_mode:
        stage3 = run_single_player_tracking(
            stage2_output=stage2,
            homography=homography,
            video_path=video_path,
            player_seed=player_seed,
            config=config,
            play_spans=play_spans,
        )
    else:
        stage3 = run_player_tracking(
            stage2_output=stage2,
            homography=homography,
            video_path=video_path,
            player_seed=player_seed,
            opponent_seed=opponent_seed,
            config=config,
            precomputed_dual_identity=dual_identity_map,
            identity_labeler=identity_labeler,
        )
    print(f"  Tracks found: {len(stage3.tracks)}")
    for tid, track in stage3.tracks.items():
        print(f"    Track {tid} ({track.player_label}): {track.frames_tracked}/{track.frames_seen} frames")
    
    # ═══════════════════════════════════════════════════════════════
    # STAGE 4: Tactical Feature Extraction & Action Classification
    # ═══════════════════════════════════════════════════════════════
    _announce("Analyzing rallies and movement")
    print("\n[STAGE 4] Tactical Feature Extraction...")
    from tactical_analysis import run_tactical_analysis
    
    stage4 = run_tactical_analysis(
        stage3_output=stage3,
        homography=homography,
        stage2_shuttle=stage2_shuttle,  # Pass shuttle detections
        shuttle_tracker=shuttle_tracker,  # legacy fallback source
        video_path=video_path,
        frame_bounds=frame_bounds,
        config=config,
        stage2_output=stage2,
        play_spans=play_spans,
    )
    print(f"  Match telemetry complete")
    print(f"  Rallies analyzed: {len(stage4.match_telemetry.rally_breakdown)}")

    # ═══════════════════════════════════════════════════════════════
    # STAGE 4.5: Frame Prioritization (coach-frame / annotation filter)
    # ═══════════════════════════════════════════════════════════════
    if config.frame_prioritization is not None:
        _announce("Picking the key coaching moments")
        print("\n[STAGE 4.5] Frame Prioritization...")
        from frame_prioritization import select_prioritized_frames

        try:
            prioritized = select_prioritized_frames(
                stage4,
                stage2_shuttle=stage2_shuttle,
                frame_bounds=frame_bounds,
                play_spans=play_spans,
                config=config.frame_prioritization,
            )
        except Exception as error:
            print(f"  WARNING frame prioritization failed: {error}")
            prioritized = None
        if prioritized is None:
            print("  No prioritized frames; downstream uses whole rally spans")
        else:
            stage4.prioritized_frames = prioritized
            print(
                f"  Contact windows: {len(prioritized.contact_frames)} frames"
            )
            print(f"  Drop windows: {len(prioritized.drop_frames)} frames")
            print(
                f"  Near-side frames: {len(prioritized.near_side_frames)} frames"
            )
            print(f"  Prioritized total: {len(prioritized.frames)} frames")

    print("\n" + "=" * 60)
    print("PIPELINE: Analysis complete")
    print("=" * 60)
    _announce("Analysis complete")
    
    return stage4


# ---------------------------------------------------------------------------
# STAGE 5: Visualization & Export (on-demand)
# ---------------------------------------------------------------------------


def render_match_annotation(
    stage4: Stage4Output,
    video_path: str,
    frame_bounds: Optional[Tuple[int, int]] = None,
    player_seed: Optional[Dict[str, Any]] = None,
    opponent_seed: Optional[Dict[str, Any]] = None,
) -> Stage5Output:
    """
    Render the annotated match video from pipeline output (Stage 5).

    This is an on-demand visualization step that uses the identity records
    captured during Stages 2-3 to draw Player A/B boxes, chips, the chosen
    player's skeleton, and elbow angles — with NO second inference pass.

    Args:
        stage4: Output from perform_match_analysis (contains match_telemetry,
                stage3_output, stage2_output).
        video_path: Source video path.
        frame_bounds: (start_frame, end_frame) match window.
        player_seed: Picker snapshot for chosen player (seeds label A).
        opponent_seed: Picker snapshot for opponent (seeds label B).

    Returns:
        Stage5Output with annotated_video_path and rally_segments.
    """
    match_telemetry = stage4.match_telemetry
    rows = match_telemetry.rally_breakdown
    if not rows:
        return Stage5Output()

    stage3_output = stage4.stage3_output
    if stage3_output is None:
        print("[STAGE 5] No stage3_output available; cannot render annotation")
        return Stage5Output()

    # Build rally rows for identity frame construction
    rally_rows = [(row.rally_id, row.start_frame, row.end_frame) for row in rows]

    # Determine watched label (seeded A or auto primary)
    watched_label = "A" if player_seed else (
        match_telemetry.player_tracking.get("primary_label") or "A"
    )

    # Build identity frames from stage3 output (same as coach_telemetry does)
    from coach_telemetry import _build_identity_frames
    track_start_frame = frame_bounds[0] if frame_bounds else 0
    identity_frames = _build_identity_frames(
        stage3_output, rally_rows, watched_label, track_start_frame
    )

    if identity_frames is None:
        print("[STAGE 5] No identity frames recorded; cannot render annotation")
        return Stage5Output()

    # Render annotated video using existing match_analysis function.
    # Stage 4.5's prioritized set (when present) filters which frames
    # are rendered: only the coaching-relevant moments are written.
    from match_analysis import annotate_match_video

    prioritized = getattr(stage4, "prioritized_frames", None)
    print("\n[STAGE 5] Rendering Annotated Video...")
    annotated_path = annotate_match_video(
        video_path=video_path,
        rallies=[{"rally_id": r.rally_id, "start_frame": r.start_frame, "end_frame": r.end_frame} for r in rows],
        identity_frames=identity_frames,
        label_carry_frames=0,  # Disable label carry to prevent stale labels
        skeleton_carry_frames=0,
        prioritized_frames=(
            prioritized.frames if prioritized is not None else None
        ),
    )

    if annotated_path is None:
        print("[STAGE 5] Annotation rendering returned None")
        return Stage5Output()

    print(f"[STAGE 5] Annotated video saved: {annotated_path}")
    return Stage5Output(
        annotated_video_path=annotated_path,
        rally_segments=[{"rally_id": r.rally_id, "start_frame": r.start_frame, "end_frame": r.end_frame} for r in rows],
    )


