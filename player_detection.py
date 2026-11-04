"""
STAGE 2: Player Detection & Keypoint Estimation

Responsibilities (per design spec):
1. Pose Inference: Run top-down pose detector (YOLOv8x-Pose/HRNet) at native resolution
2. Ankle Ground Pointing: Midpoint between left/right ankle keypoints (not bbox center)
3. Court Polygon Filtering: ROI mask; filter detections outside outer court polygon boundary
"""

import cv2
import numpy as np
import torch
import queue
import threading
from typing import Any, List, Optional, Tuple, Dict, Set
from dataclasses import dataclass
from ultralytics import YOLO

from pipeline import (
    Stage2Output, FrameDetections, PlayerDetection, KeyPoint,
    PipelineConfig, NEAR_BBOX_AREA
)
from court_homography import project_ankles_to_court, CourtHomography
from yolo_tracker import (
    KEYPOINT_NOSE as KP_NOSE,
    KEYPOINT_LEFT_SHOULDER as KP_L_SHOULDER,
    KEYPOINT_RIGHT_SHOULDER as KP_R_SHOULDER,
    KEYPOINT_LEFT_ELBOW as KP_L_ELBOW,
    KEYPOINT_RIGHT_ELBOW as KP_R_ELBOW,
    KEYPOINT_LEFT_WRIST as KP_L_WRIST,
    KEYPOINT_RIGHT_WRIST as KP_R_WRIST,
    KEYPOINT_LEFT_HIP as KP_L_HIP,
    KEYPOINT_RIGHT_HIP as KP_R_HIP,
    KEYPOINT_LEFT_KNEE as KP_L_KNEE,
    KEYPOINT_RIGHT_KNEE as KP_R_KNEE,
    KEYPOINT_LEFT_ANKLE as KP_L_ANKLE,
    KEYPOINT_RIGHT_ANKLE as KP_R_ANKLE,
)

# COCO keypoint indices (YOLOv8-Pose)
KP_NOSE = 0
KP_L_SHOULDER = 5
KP_R_SHOULDER = 6
KP_L_ELBOW = 7
KP_R_ELBOW = 8
KP_L_WRIST = 9
KP_R_WRIST = 10
KP_L_HIP = 11
KP_R_HIP = 12
KP_L_KNEE = 13
KP_R_KNEE = 14
KP_L_ANKLE = 15
KP_R_ANKLE = 16

# Minimum ankle confidence to consider for court projection
# Now configurable via PipelineConfig.ankle_conf_threshold

# Court-space x of the net (13.4 m court midline). Play frames have players
# on BOTH sides; frames where every player sits on one half (shuttle
# collection, serve setup, handshakes) are dead play time and carry no
# coaching evidence.
NET_CENTER_X_M = 6.7

# Minimum detection confidence
# Now configurable via PipelineConfig.min_detection_conf


@dataclass
class DetectionQuality:
    """Quality metrics for a detection frame."""
    num_detections: int = 0
    num_in_court: int = 0
    avg_detection_conf: float = 0.0
    avg_ankle_conf: float = 0.0


def is_point_in_court(
    court_pos: Tuple[float, float],
    court_length: float = 13.4,
    court_width: float = 6.1,
    margin: float = 0.5
) -> bool:
    """Check if a court-space point is within court bounds + margin."""
    x, y = court_pos
    return (-margin <= x <= court_length + margin and
            -margin <= y <= court_width + margin)


def get_ankle_midpoint(
    keypoints: List[KeyPoint],
    conf_threshold: float,
) -> Optional[Tuple[float, float]]:
    """
    Compute midpoint between left and right ankles.
    
    Returns midpoint if at least one ankle has sufficient confidence,
    otherwise returns the single available ankle position.
    Returns None if no ankles are reliable.
    """
    left = keypoints[KP_L_ANKLE]
    right = keypoints[KP_R_ANKLE]
    
    has_left = left.conf >= conf_threshold
    has_right = right.conf >= conf_threshold
    
    if has_left and has_right:
        return ((left.x + right.x) / 2.0, (left.y + right.y) / 2.0)
    elif has_left:
        return (left.x, left.y)
    elif has_right:
        return (right.x, right.y)
    return None


def compute_detection_quality(detections: List[PlayerDetection]) -> DetectionQuality:
    """Compute quality metrics for a frame's detections."""
    quality = DetectionQuality()
    quality.num_detections = len(detections)
    quality.num_in_court = sum(1 for d in detections if d.court_pos is not None)
    
    if detections:
        quality.avg_detection_conf = float(np.mean([d.conf for d in detections]))
        ankle_confs = []
        for d in detections:
            if d.keypoints:
                left = d.keypoints[KP_L_ANKLE]
                right = d.keypoints[KP_R_ANKLE]
                if left.conf > 0:
                    ankle_confs.append(left.conf)
                if right.conf > 0:
                    ankle_confs.append(right.conf)
        if ankle_confs:
            quality.avg_ankle_conf = float(np.mean(ankle_confs))
    return quality


def run_player_detection(
    video_path: str,
    homography: CourtHomography,
    frame_bounds: Optional[Tuple[int, int]] = None,
    config: Optional[PipelineConfig] = None,
    batch_size: int = 8,
    use_half: bool = True,
    play_spans: Optional[List[Tuple[int, int]]] = None,
    frame_stride: int = 1,
    imgsz: Optional[int] = None,
    identity_labeler: Optional[Any] = None,
    dual_identity_out: Optional[Any] = None,
    must_process_frames: Optional[Set[int]] = None,
    max_workers: Optional[int] = None,
) -> Stage2Output:
    """
    Run player detection on the frames of the match window using multi-threaded decode.
    
    Per design spec:
    - Run pose detector at native resolution (1080p/4K)
    - Use ankle midpoint for ground pointing
    - Filter by court polygon ROI
    - Drop dead play-time frames: when EVERY confirmed court player sits in
      the same half of the court (no rally in progress), the frame emits no
      detections so tracking, ReID, and kinematics stay silent instead of
      inventing movement; a lone confirmed player is kept because the far
      player is often simply below detection threshold

    When `play_spans` is given, only frames inside the spans are decoded and
    processed (dead time is grabbed over cheaply), and every
    `frame_stride`-th in-span frame goes through the detector. Detections on
    skipped frames are empty, so downstream stages still see a dense list
    aligned to the window; Stage 3 interpolation bridges the stride gaps.
    
    Frames in `must_process_frames` are ALWAYS processed regardless of stride,
    ensuring shuttle contact frames are never dropped.
    
    Uses multi-threaded chunk workers (like play_frames) for parallel video
    decode + inference, avoiding the single-threaded OpenCV bottleneck.
    
    Args:
        video_path: Path to video file
        homography: CourtHomography with per-frame update capability
        frame_bounds: (start_frame, end_frame) to process
        config: Pipeline configuration
        batch_size: Number of frames per worker batch (default 8)
        use_half: Use FP16 half precision for faster inference
        play_spans: Inclusive (start, end) spans of actual play (optional)
        frame_stride: Process every Nth frame inside spans (1 = every frame)
        imgsz: Explicit YOLO input size (None = native/cfg resolution)
        identity_labeler: Optional DualIdentityLabeler observed on each
            processed frame (the pipeline observes identity inside this
            decode loop so Stage 3 needs no second video pass)
        dual_identity_out: Optional DualIdentityMap the labeler's per-frame
            A/B assignment is written into (mutated in place)
        must_process_frames: Set of frame indices that MUST be processed
            regardless of stride (e.g., shuttle impact frames)
    
    Returns:
        Stage2Output with per-frame detections and court positions
    """
    if config is None:
        from pipeline import PipelineConfig
        config = PipelineConfig()
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    
    # Use native resolution for pose estimation (capped at max_imgsz for memory)
    native_imgsz = min(max(width, height), config.max_imgsz)
    imgsz_final = imgsz if imgsz is not None else max(config.yolo_imgsz, native_imgsz)
    
    if frame_bounds:
        start_frame = max(0, min(frame_bounds[0], total_frames - 1))
        end_frame = min(max(start_frame, frame_bounds[1]), total_frames - 1)
    else:
        start_frame, end_frame = 0, total_frames - 1

    # Frame filter: inside play spans (when given) and on the stride phase.
    if play_spans:
        ordered = sorted((int(a), int(b)) for a, b in play_spans)
        # Filter spans to window
        filtered_spans = []
        for a, b in ordered:
            if b < start_frame or a > end_frame:
                continue
            filtered_spans.append((max(a, start_frame), min(b, end_frame)))
        ordered = filtered_spans
    else:
        ordered = [(start_frame, end_frame)]

    if not ordered:
        # No frames to process
        return Stage2Output(
            frame_detections=[],
            video_width=width,
            video_height=height,
            fps=fps,
        )

    # Device selection
    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    if play_spans:
        in_span_frames = sum(b - a + 1 for a, b in ordered if a <= end_frame and b >= start_frame)
        sampled = in_span_frames // max(1, frame_stride)
    else:
        in_span_frames = end_frame - start_frame + 1
        sampled = in_span_frames // max(1, frame_stride)
    print(
        f"  Processing {sampled}/{in_span_frames} in-span frames "
        f"of {start_frame}-{end_frame} (stride {frame_stride}, "
        f"spans {'on' if play_spans else 'off'})"
    )
    print(f"  YOLO input size: {imgsz_final}px (native: {native_imgsz}px)")
    print(f"  Device: {device}, batch_size: {batch_size}, half: {use_half}")

    # Bound torch's intra-op CPU pool: four chunk workers each running
    # full-width ops oversubscribe the machine (solo run 38 s vs 126 s
    # when Stage 2B's decode skeleton runs alongside). OSNet/pose numpy
    # stay fast; the MPS inference cost is unaffected.
    if device == "mps" and max_workers is not None and max_workers > 1:
        try:
            import torch as _torch
            _torch.set_num_threads(2)
        except Exception:
            pass

    # Worker count: a config-provided count wins so low-resolution
    # inference still parallelizes decode + ReID embedding; None keeps
    # the legacy rule (single worker for small imgsz, else window-scaled).
    if max_workers is None:
        if imgsz_final <= 320:
            num_workers = 1
        else:
            num_workers = min(4, max(1, (end_frame - start_frame + 1) // 2000))
    else:
        num_workers = max(1, min(int(max_workers), 8))
    chunk_size = (end_frame - start_frame + 1) // num_workers
    
    chunks = []
    for i in range(num_workers):
        chunk_start = start_frame + i * chunk_size
        chunk_end = end_frame if i == num_workers - 1 else chunk_start + chunk_size - 1
        chunks.append((chunk_start, chunk_end))

    # Dispatch workers
    result_queue: "queue.Queue" = queue.Queue()
    workers = []
    
    for i, (chunk_start, chunk_end) in enumerate(chunks):
        # Filter must_process_frames to only those in this chunk
        chunk_must_process = {f for f in (must_process_frames or set()) if chunk_start <= f <= chunk_end}
        worker = _PlayerChunkWorker(
            video_path=video_path,
            start_frame=chunk_start,
            end_frame=chunk_end,
            stride_offset=start_frame,
            frame_stride=frame_stride,
            base_homography=homography,
            config=config,
            imgsz=imgsz_final,
            device=device,
            batch_size=batch_size,
            use_half=use_half,
            identity_labeler=identity_labeler,
            queue_out=result_queue,
            must_process_frames=chunk_must_process,
            homography_per_frame=getattr(homography, "homography_per_frame", {}),
            single_player_mode=config.single_player_mode if config else False,
        )
        workers.append(worker)
        worker.start()

    # Collect results
    all_results: List[FrameDetections] = []
    all_qualities: List[DetectionQuality] = []
    all_identity_labels: Dict[int, Dict[str, Any]] = {}
    
    completed = 0
    dead_play_frames_dropped = 0
    while completed < num_workers:
        chunk_start, results, qualities, labels, chunk_dead = result_queue.get()
        all_results.extend(results)
        all_qualities.extend(qualities)
        all_identity_labels.update(labels)
        dead_play_frames_dropped += chunk_dead
        completed += 1

    for worker in workers:
        worker.join()

    # Sort by frame index
    all_results.sort(key=lambda fd: fd.frame_idx)
    
    # Fill missing frames for dense alignment
    processed_indices = {fd.frame_idx for fd in all_results}
    if all_results:
        highest = max(processed_indices)
    else:
        highest = start_frame - 1
    for frame_idx in range(highest + 1, end_frame + 1):
        all_results.append(FrameDetections(frame_idx=frame_idx, detections=[]))
    
    # Pad qualities
    while len(all_qualities) < len(all_results):
        all_qualities.append(DetectionQuality())

    # Write identity labels to dual_identity_out if provided
    if dual_identity_out is not None and all_identity_labels:
        dual_identity_out.labels.update(all_identity_labels)

    # Summary statistics
    total_quality = DetectionQuality()
    for q in all_qualities:
        total_quality.num_detections += q.num_detections
        total_quality.num_in_court += q.num_in_court
    
    print(f"  Total detections: {total_quality.num_detections}")
    print(f"  In-court: {total_quality.num_in_court}")
    if dead_play_frames_dropped:
        print(
            "  Dead play-time frames skipped: "
            f"{dead_play_frames_dropped}/{len(all_results)} "
            "(all confirmed players on one half of the court)"
        )
    
    return Stage2Output(
        frame_detections=all_results,
        video_width=width,
        video_height=height,
        fps=fps,
    )


class _PlayerChunkWorker(threading.Thread):
    """Decode one contiguous chunk and run player detection.

    Each worker owns its own VideoCapture, YOLO model, and homography clone
    so nothing touches pipeline-shared mutable state. Results are collected
    into a queue for the main thread to assemble.
    """

    def __init__(
        self,
        video_path: str,
        start_frame: int,
        end_frame: int,
        stride_offset: int,
        frame_stride: int,
        base_homography,
        config: PipelineConfig,
        imgsz: int,
        device: str,
        batch_size: int,
        use_half: bool,
        identity_labeler: Optional[Any],
        queue_out: "queue.Queue",
        must_process_frames: Optional[Set[int]] = None,
        homography_per_frame: Optional[Dict[int, np.ndarray]] = None,
        single_player_mode: bool = False,
    ):
        super().__init__(daemon=True)
        self.video_path = video_path
        self.start_frame = start_frame
        self.end_frame = end_frame
        self.stride_offset = stride_offset
        self.frame_stride = frame_stride
        self.base_homography = base_homography
        self.config = config
        self.imgsz = imgsz
        self.device = device
        self.batch_size = batch_size
        self.use_half = use_half
        self.identity_labeler = identity_labeler
        self.queue_out = queue_out
        self.must_process = must_process_frames or set()
        self.homography_per_frame = homography_per_frame or {}
        self.single_player_mode = single_player_mode
        self.results: List[FrameDetections] = []
        self.qualities: List[DetectionQuality] = []
        self.identity_labels: Dict[int, Dict[str, Any]] = {}
        self.dead_play_frames: int = 0

    def run(self):
        try:
            self._run()
        except Exception as exc:
            print(f"[PLAYER CHUNK] WARNING chunk {self.start_frame}-{self.end_frame} failed: {exc}")
        finally:
            self.queue_out.put((
                self.start_frame,
                self.results,
                self.qualities,
                self.identity_labels,
                self.dead_play_frames,
            ))

    def _run(self):
        from court_homography import _clone_homography

        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            return
        cap.set(cv2.CAP_PROP_POS_FRAMES, self.start_frame)
        # Use pre-computed homographies if available, else clone Stage 1 homography
        homography = None
        if self.homography_per_frame:
            # We have pre-computed homographies; no need for live tracking
            # Create a minimal homography object for pixel_to_court fallback
            homography = _clone_homography(self.base_homography)
        else:
            # Fallback: try to clone and use live tracking (original behavior)
            if self.base_homography is not None and getattr(self.base_homography, "available", False):
                homography = _clone_homography(self.base_homography)
            else:
                return

        if not homography.available:
            return

        # Initialize YOLO model for this worker
        model = YOLO(self.config.yolo_model_path)
        # MPS device allocation is a touchpoint of the shared Metal stream.
        from pipeline import MPS_INFERENCE_LOCK
        with MPS_INFERENCE_LOCK:
            model.to(self.device)
            if self.use_half and self.device != "cpu":
                model.half()

        # Single-player coach flow: this worker embeds the near-side
        # candidate for every sampled frame it decodes, so Stage 3 tracks
        # identity with zero second video pass. One OSNet instance per
        # worker (the shared singleton would serialize on its lock).
        reid = None
        if self.single_player_mode:
            from reid import PersonReIdentifier
            probe = PersonReIdentifier()
            reid = probe if probe.available else None

        def _embed_near_det(frame, det):
            """OSNet embedding of one near-side crop (or None)."""
            frame_h, frame_w = frame.shape[:2]
            dx, dy, dw, dh = det.bbox_px
            x0, y0 = max(0, int(dx)), max(0, int(dy))
            x1, y1 = min(int(dx + dw), frame_w), min(int(dy + dh), frame_h)
            if x1 - x0 < 10 or y1 - y0 < 10:
                return None
            crop = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
            return reid.embed_crop(crop)

        batch_frames = []
        batch_indices = []

        def flush_batch():
            if not batch_frames:
                return

            # Use pre-computed homography for the last frame in batch
            explicit_H = None
            if self.homography_per_frame:
                # Find nearest pre-computed homography for the last frame
                last_frame = batch_indices[-1]
                # Exact match or nearest neighbor
                if last_frame in self.homography_per_frame:
                    explicit_H = self.homography_per_frame[last_frame]
                else:
                    # Find nearest (should not happen with stride=1 precompute)
                    nearest = min(self.homography_per_frame.keys(), key=lambda k: abs(k - last_frame))
                    explicit_H = self.homography_per_frame[nearest]
            else:
                # Fallback: live update (should be rare now)
                homography.update_homography(batch_frames[-1])

            # YOLO drives the shared MPS device: hold the lock for the
            # batch inference AND the GPU->CPU tensor syncs (they complete
            # on the same Metal stream the next thread would commit to).
            with MPS_INFERENCE_LOCK:
                results = model(
                    batch_frames,
                    conf=self.config.yolo_conf,
                    iou=self.config.yolo_iou,
                    imgsz=self.imgsz,
                    verbose=False,
                    device=self.device,
                )
                gpu_results: list = []
                for result in results:
                    if result.boxes is None or result.keypoints is None:
                        gpu_results.append(None)
                        continue
                    gpu_results.append((
                        result.boxes.xyxy.cpu().numpy(),
                        result.boxes.conf.cpu().numpy(),
                        result.keypoints.xy.cpu().numpy(),
                        result.keypoints.conf.cpu().numpy(),
                    ))

            for batch_frame, frame_idx_inner, gpu_result in zip(
                    batch_frames, batch_indices, gpu_results):
                detections: List[PlayerDetection] = []

                if gpu_result is None:
                    self.results.append(FrameDetections(frame_idx=frame_idx_inner, detections=[]))
                    self.qualities.append(DetectionQuality())
                    continue

                boxes, confs, kpts_xy, kpts_conf = gpu_result

                frame_detections = []

                for i in range(len(boxes)):
                    x1, y1, x2, y2 = boxes[i]
                    bbox = (float(x1), float(y1), float(x2 - x1), float(y2 - y1))
                    conf = float(confs[i])

                    if conf < self.config.min_detection_conf:
                        continue

                    keypoints = []
                    kpt_conf = kpts_conf[i] if i < len(kpts_conf) else np.zeros(17)

                    for k in range(17):
                        if k < len(kpts_xy[i]):
                            keypoints.append(KeyPoint(
                                x=float(kpts_xy[i, k, 0]),
                                y=float(kpts_xy[i, k, 1]),
                                conf=float(kpt_conf[k]) if k < len(kpt_conf) else 0.0
                            ))
                        else:
                            keypoints.append(KeyPoint(x=0, y=0, conf=0))

                    ankle_midpoint = get_ankle_midpoint(keypoints, self.config.ankle_conf_threshold)

                    court_pos = None
                    if ankle_midpoint is not None:
                        left_ankle = keypoints[KP_L_ANKLE]
                        right_ankle = keypoints[KP_R_ANKLE]
                        left_ankle_px = (left_ankle.x, left_ankle.y) if left_ankle.conf >= self.config.ankle_conf_threshold else None
                        right_ankle_px = (right_ankle.x, right_ankle.y) if right_ankle.conf >= self.config.ankle_conf_threshold else None
                        # Use explicit homography if available
                        court_pos = project_ankles_to_court(
                            homography, left_ankle_px, right_ankle_px,
                            explicit_H=explicit_H
                        )

                    if court_pos is not None and not is_point_in_court(
                        court_pos, margin=self.config.court_margin_m
                    ):
                        continue

                    frame_detections.append(PlayerDetection(
                        bbox_px=bbox,
                        conf=conf,
                        keypoints=keypoints,
                        court_pos=court_pos,
                    ))

                # Dead play-time gate: when the frame CONFIRMS at least two
                # court players and ALL of them sit in ONE half of the court
                # (shuttle collection, serve setup, dead time), no rally is
                # in progress. Such frames carry no coaching evidence, so
                # they emit nothing — tracking, ReID, and kinematics stay
                # silent instead of inventing movement. A lone confirmed
                # player or a candidate without ankle projection stays
                # ambiguous: in the tuned low-res pass the far player is
                # often below detection threshold, so a one-person frame
                # would look dead mid-rally and gut the near side's data.
                confirmed_players = [
                    det for det in frame_detections
                    if det.court_pos is not None
                ]
                if (self.config.drop_dead_frames
                        and len(confirmed_players) >= 2
                        and len(confirmed_players) == len(frame_detections)):
                    both_sides = {
                        det.court_pos[0] < NET_CENTER_X_M
                        for det in confirmed_players
                    }
                    if len(both_sides) < 2:
                        self.results.append(FrameDetections(
                            frame_idx=frame_idx_inner, detections=[]))
                        self.qualities.append(DetectionQuality())
                        self.dead_play_frames += 1
                        continue

                # Single-player mode: keep only the detection nearest to camera (largest bbox area)
                if self.single_player_mode and frame_detections:
                    # Choose detection with largest bbox area (closest to camera)
                    best_det = max(frame_detections, key=lambda d: d.bbox_px[2] * d.bbox_px[3])
                    detections = [best_det]
                    # Near-side candidate carries its OSNet identity for
                    # Stage 3's ReID confirmation — no second video pass.
                    if (reid is not None
                            and best_det.bbox_px[2] * best_det.bbox_px[3] > NEAR_BBOX_AREA
                            and batch_frame is not None):
                        best_det.embedding = _embed_near_det(batch_frame, best_det)
                else:
                    detections = frame_detections

                quality = compute_detection_quality(detections)
                self.qualities.append(quality)

                self.results.append(FrameDetections(
                    frame_idx=frame_idx_inner,
                    detections=detections,
                ))

                if self.identity_labeler is not None:
                    players_spec = [
                        {
                            "bbox_px": det.bbox_px,
                            "conf": det.conf,
                            "keypoints_px": [(kp.x, kp.y) for kp in det.keypoints],
                            "keypoint_conf": [kp.conf for kp in det.keypoints],
                        }
                        for det in detections
                    ]
                    labels = self.identity_labeler.observe(players_spec, batch_frame)
                    if labels:
                        self.identity_labels[frame_idx_inner] = labels

            batch_frames.clear()
            batch_indices.clear()

        processed_frames: Set[int] = set()

        def consume_frame(consume_idx, frame):
            """Accumulate one decoded frame into the current batch."""
            nonlocal homography
            if homography is None:
                # Use cloned Stage 1 homography (no per-chunk re-anchor)
                if self.base_homography is not None and getattr(self.base_homography, "available", False):
                    homography = _clone_homography(self.base_homography)
                else:
                    return
            if not homography.available:
                return
            processed_frames.add(consume_idx)
            batch_frames.append(frame)
            batch_indices.append(consume_idx)
            if len(batch_frames) >= self.batch_size:
                flush_batch()

        frame_idx = self.start_frame
        while frame_idx <= self.end_frame:
            ret = cap.grab()
            if not ret:
                break
            # cv2 POS_FRAMES seeks drift on this VFR capture (lands at
            # target + ~target/400), so decode forward WITHOUT re-seeking;
            # chunk anchoring matches the legacy labeling scheme exactly
            # and only sampled / must-process frames pay retrieve().
            if frame_idx in self.must_process or (frame_idx - self.stride_offset) % self.frame_stride == 0:
                ret, frame = cap.retrieve()
                if not ret:
                    break
                consume_frame(frame_idx, frame)
            frame_idx += 1

        flush_batch()
        cap.release()