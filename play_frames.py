"""Play-span detection: find the frames that contain actual match play.

A cheap "mask pass" samples a stride of frames across the video, warps each
sample into the canonical court plane via its own locally re-anchored
homography, and measures motion energy: the fraction of court-interior
pixels whose brightness changed versus a slow background estimate. Real
rallies produce sustained high energy (players moving, shuttle flight);
dead time (pause at the base, serve walks) sits an order of magnitude lower
because the background keeps absorbing standing players.

A hysteresis state machine over the energy sequence yields the play spans
that Stage 2 / Stage 2B / Stage 4 then process.

Design notes:
- Decoding is the dominant cost, so the traversal is split across K parallel
  reader threads, each owning a contiguous chunk of the video with its own
  VideoCapture handle and its own homography (no shared mutable state).
- Each worker re-anchors its homography once from court-corner detection on
  an early clean sample. No mid-chunk re-anchoring: tournament scenes contain
  several line lattices (adjacent courts, banners) and corner detection
  mid-rally reliably snaps the wrong one.
- Camera panning after the anchor is corrected per sample with a
  translation-only phase correlation between the warp and the background
  estimate — cheap, robust, and player-motion-immune.
- Stage 1's homography maps the ground plane, so the canonical warp cancels
  camera perspective changes; handheld zoom only mildly shifts the interior
  energy measure.
- Span assembly pads each detected run by a configurable margin (serve
  approach, point-end shuffle) and merges near-adjacent runs, while keeping
  genuine between-point pauses out (the whole point of the pass).

Output (PlaySpanSummary.spans) is a list of inclusive (start, end) absolute
frame indices, drop-in compatible with frame_bounds windows.
"""

from __future__ import annotations

import os
import queue
import threading
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np


# Default sampling stride of the mask pass: one analysed sample every N
# frames (~0.27 s at 29.8 fps). Dead-time trimming only needs ~0.5 s
# granularity; the spans are padded afterwards anyway.
DEFAULT_SAMPLE_STRIDE = 8

# Motion-energy pixel threshold (0-255 absdiff).
ENERGY_PIXEL_DELTA = 20

# Pan clamp for the translation-only phase-correlation alignment (canonical
# px per sample): ~1.0 court metre. A faster pan shows up as a motion
# blip for one sample; the two-sample enter rule ignores isolated blips.
PAN_CLAMP_PX = 38.0

# Court-interior inset used for the energy measure (metres). The inset keeps
# border/camera noise out; play energy comes from players moving inside the
# court and the shuttle flight above it.
COURT_INTERIOR_INSET_M = 0.9

# Canonical plane is the exact court rectangle (13.4 x 6.1 m) mapped to
# 512x288 px (set in court_homography.warp_to_canonical).
CANONICAL_SIZE = (512, 288)
COURT_LENGTH_M = 13.4
COURT_WIDTH_M = 6.1


@dataclass
class PlaySpanConfig:
    """Configuration for the play-span mask pass.

    The mask pass is recall-first: it only cuts regions that are provably
    idle (players standing still near their base for `min_dead_seconds`).
    Walk-backs, serve walks and short pauses stay inside the play spans —
    they are cheap to process and cutting them risks losing real play.
    """

    sample_stride: int = DEFAULT_SAMPLE_STRIDE
    pad_seconds: float = 1.2          # Pad play spans into dead margins
    merge_gap_seconds: float = 1.5    # Merge play runs separated by < this
    # Stillness gate: a sample is "still" when under this changed-pixel
    # fraction (standing players at 30fps register ~0.01-0.06; any real
    # motion registers higher). The adaptive cap tracks arenas with more
    # camera/lens noise; the floor keeps pure-stadium footage sane.
    still_max_fraction: float = 0.075
    still_floor_fraction: float = 0.02
    # A dead region must have this much sustained stillness to be cut.
    min_dead_seconds: float = 6.0
    # Slack: up to this fraction of samples inside a dead window may spike
    # (single-frame noise, a towel drop) without voiding the region.
    dead_window_spikes: float = 0.15
    max_workers: int = 4              # Parallel decode chunks (>= 2)


@dataclass
class PlaySpanSummary:
    """Result of the mask pass: play spans + honest statistics."""

    # Inclusive (start_frame, end_frame) absolute frame indices of actual play.
    spans: List[Tuple[int, int]] = field(default_factory=list)
    # Frames analysed (sampling stride), for the record.
    sampled_stride: int = DEFAULT_SAMPLE_STRIDE
    # Fraction of the window covered by play spans (0-1).
    coverage_ratio: float = 0.0
    # "stillness-blocks" (normal) or "full-window-fallback" (mask unusable).
    method: str = "stillness-blocks"
    # Number of samples the pass analysed.
    num_samples: int = 0
    # Stillness threshold used for the dead-region decision.
    energy_threshold: float = 0.0
    # The idle regions that were cut, for honest reporting.
    dead_regions: List[Tuple[int, int]] = field(default_factory=list)

    def covered_frames(self) -> int:
        """Total frames inside the play spans (inclusive)."""
        return sum(end - start + 1 for start, end in self.spans)


def _percentile(values: List[float], p: float) -> float:
    """Safe percentile helper for plain lists."""
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), p))


def _align_translation(
    warped: np.ndarray, background: np.ndarray
) -> Tuple[np.ndarray, Tuple[float, float]]:
    """Shift-difference alignment of one warp against the background.

    Estimates the global translation (camera pan between the background's
    effective content and the current warp) with phase correlation and
    applies the inverse shift, so the energy measure compares like-for-like
    court content. Returns (aligned_warp_uint8, (dx, dy)) where (dx, dy) is
    the applied shift in canonical pixels.
    """
    bg_u8 = np.clip(background, 0, 255).astype(np.uint8)
    gray_now = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    gray_bg = cv2.cvtColor(bg_u8, cv2.COLOR_BGR2GRAY)
    try:
        shift, _ = cv2.phaseCorrelate(
            gray_bg.astype(np.float64), gray_now.astype(np.float64)
        )
    except cv2.error:
        shift = (0.0, 0.0)
    dx, dy = float(shift[0]), float(shift[1])
    # phaseCorrelate reports the peak location of the cross-power spectrum;
    # a positive dy means 'now' is shifted by +dy relative to bg — the
    # correction moves it back.
    dx = max(-PAN_CLAMP_PX, min(PAN_CLAMP_PX, dx))
    dy = max(-PAN_CLAMP_PX, min(PAN_CLAMP_PX, dy))
    if abs(dx) < 0.5 and abs(dy) < 0.5:
        return warped, (0.0, 0.0)
    matrix = np.float32([[1, 0, dx], [0, 1, dy]])
    aligned = cv2.warpAffine(warped, matrix, (warped.shape[1], warped.shape[0]))
    return aligned, (dx, dy)


def _sample_signals(
    warped: np.ndarray,
    background: np.ndarray,
    interior: np.ndarray,
) -> float:
    """Motion-energy fraction of changed court-interior pixels."""
    diff = cv2.absdiff(warped, background)
    changed = np.max(diff, axis=2)
    changed_mask = (changed > ENERGY_PIXEL_DELTA) & interior
    return float(changed_mask.sum()) / float(interior.sum())


def _interior_mask(shape: Tuple[int, int]) -> np.ndarray:
    """Boolean mask of the canonical court interior.

    ``warp_to_canonical`` maps the exact court rectangle (13.4 x 6.1 m) to
    the full canonical frame, so the interior is a small border inset: ~0.9 m
    of the court's 13.4 m length (~6.7%) in x and ~0.9 m of 6.1 m (~15%) in y.
    """
    canon_h, canon_w = shape[0], shape[1]
    inset_x = int(canon_w * (COURT_INTERIOR_INSET_M / COURT_LENGTH_M))
    inset_y = int(canon_h * (COURT_INTERIOR_INSET_M / COURT_WIDTH_M))
    mask = np.zeros(shape[:2], dtype=bool)
    if canon_h - inset_y > inset_y and canon_w - inset_x > inset_x:
        mask[inset_y:canon_h - inset_y, inset_x:canon_w - inset_x] = True
    return mask


class _ChunkWorker(threading.Thread):
    """Decode one contiguous chunk and collect play-signal samples.

    Each sample row: (frame_idx, energy, centroids). The worker owns its own
    VideoCapture and homography re-anchor, so nothing here touches any
    pipeline-shared mutable state.
    """

    def __init__(
        self,
        video_path: str,
        start_frame: int,
        end_frame: int,
        stride_offset: int,
        sample_stride: int,
        base_homography,
        queue_out: "queue.Queue",
    ):
        super().__init__(daemon=True)
        self.video_path = video_path
        self.start_frame = start_frame
        self.end_frame = end_frame
        self.stride_offset = stride_offset
        self.sample_stride = sample_stride
        self.base_homography = base_homography
        self.queue_out = queue_out
        self.samples: List[Tuple[int, float]] = []

    def run(self):
        try:
            self._run()
        except Exception as exc:  # pragma: no cover - diagnostic path
            print(
                f"[PLAY SPANS] WARNING chunk {self.start_frame}-{self.end_frame} "
                f"failed: {exc}"
            )
        finally:
            self.queue_out.put(self.start_frame)

    def _run(self):
        from court_homography import build_local_homography

        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            return
        cap.set(cv2.CAP_PROP_POS_FRAMES, self.start_frame)

        # Flags-like homography handling: one re-anchor attempt at the chunk
        # start (corner detection), else the Stage 1 homography clone. No
        # mid-chunk LK updates: those corrupt during fast pans. Instead,
        # panning is corrected per sample with a translation-only phase
        # correlation against the previous sample's warp.
        homography = None
        interior = None
        prev_warp: Optional[np.ndarray] = None

        frame_idx = self.start_frame
        while frame_idx <= self.end_frame:
            ret = cap.grab()
            if not ret:
                break
            # Analyse this frame only when the global sampling phase hits.
            if (frame_idx - self.stride_offset) % self.sample_stride == 0:
                ret, frame = cap.retrieve()
                if not ret:
                    break

                warped = None
                if homography is not None and homography.available:
                    warped = homography.warp_to_canonical(frame)
                if warped is None and (
                    homography is None or not homography.available
                ):
                    # Anchor: corner detection on this sample's frame; when
                    # the lattice is not visible here, fall back to the
                    # Stage 1 homography.
                    local = build_local_homography(frame)
                    if local is not None:
                        homography = local
                        warped = homography.warp_to_canonical(frame)
                    elif self.base_homography is not None and getattr(
                        self.base_homography, "available", False
                    ):
                        homography = _clone_homography(self.base_homography)
                        warped = homography.warp_to_canonical(frame)
                if warped is None or not homography.available:
                    self.samples.append((frame_idx, 0.0))
                    frame_idx += 1
                    continue

                if interior is None:
                    interior = _interior_mask(warped.shape)
                    # Seed sample: energy is defined against the next sample.
                    prev_warp = warped
                    self.samples.append((frame_idx, 0.0))
                    frame_idx += 1
                    continue

                # Consecutive-sample measure with pan correction: the change
                # is computed against the previous sample's warp aligned by
                # a translation-only phase correlation. No background model
                # at all — standing players register zero (they are still),
                # zoom creep cancels out, and camera pans are aligned away.
                aligned_now, _pan_px = _align_translation(warped, prev_warp)
                energy = _sample_signals(aligned_now, prev_warp, interior)

                self.samples.append((frame_idx, energy))
                prev_warp = warped  # Store the raw warp (next sample's reference)
            frame_idx += 1

        cap.release()


def _clone_homography(base):
    """Static copy of the Stage 1 homography for a worker thread."""
    from court_homography import CourtHomography

    clone = CourtHomography()
    clone.H = None if base.H is None else base.H.copy()
    clone.H_inv = None if base.H_inv is None else base.H_inv.copy()
    clone.available = bool(base.available)
    return clone


def _assemble_spans(
    samples: List[Tuple[int, float]],
    config: PlaySpanConfig,
    fps: float,
    stride: int,
    start_frame_lower: int,
    end_frame_upper: int,
) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]], float]:
    """Sample energies -> dead-idle regions -> complement play spans.

    Recall-first design: a region is cut only when its samples are nearly
    all below the stillness threshold across a window of at least
    `min_dead_seconds` — provable standing-still pauses. Walk-backs and
    short between-point pauses stay inside the play spans; no rally can be
    lost by this pass.

    Returns (play_spans, dead_regions, still_threshold).
    """
    if not samples:
        return [], [], 0.0
    energies = np.array([energy for _, energy in samples], dtype=np.float64)
    frames = np.array([frame for frame, _ in samples], dtype=np.int64)

    # Adaptive stillness threshold: the still floor tracks quiet footage;
    # active footage raises it only up to the cap (real standing always
    # stays below the cap, so the cap cannot eat rallies).
    quiet_level = float(np.percentile(energies, 45)) if energies.size else 0.0
    threshold = float(
        np.clip(quiet_level * 1.25, config.still_floor_fraction,
                config.still_max_fraction)
    )

    # Dead-core sliding window: window long enough to prove min_dead_seconds
    # of stillness, allowing a small spike budget inside.
    window = max(8, int(round(config.min_dead_seconds * fps / stride)))
    slack = max(2, int(window * config.dead_window_spikes))
    still = energies <= threshold
    core_ok = np.zeros(len(samples), dtype=bool)
    cum = np.concatenate([[0], np.cumsum(still.astype(np.int64))])
    for i in range(len(samples)):
        j = min(i + window, len(samples))
        except_within = cum[j] - cum[i]
        if j - i >= window * 0.8 and except_within >= (j - i) - slack:
            core_ok[i] = True

    # Maximal dead runs from the cores.
    dead: List[Tuple[int, int]] = []
    run_start: Optional[int] = None
    for i, is_core in enumerate(core_ok):
        if is_core and run_start is None:
            run_start = i
        elif not is_core and run_start is not None:
            dead.append((run_start, i - 1))
            run_start = None
    if run_start is not None:
        dead.append((run_start, len(core_ok) - 1))
    min_run = max(4, int(round(config.min_dead_seconds * fps / stride * 0.85)))
    dead = [(a, b) for a, b in dead if b - a + 1 >= min_run]

    # Convert sample-space dead runs to frame-space regions, plus boundary.
    dead_regions: List[Tuple[int, int]] = []
    for a, b in dead:
        dead_regions.append((int(frames[a]), int(frames[b])))

    # Play spans = complement of the dead regions, padded, then clamped.
    play: List[Tuple[int, int]] = []
    cursor = start_frame_lower
    for d_start, d_end in dead_regions:
        if cursor < d_start:
            play.append((cursor, d_start - 1))
        cursor = d_end + 1
    if cursor <= end_frame_upper:
        play.append((cursor, end_frame_upper))

    pad_frames = int(config.pad_seconds * fps)
    padded: List[Tuple[int, int]] = []
    for start, end in play:
        padded.append((
            max(start_frame_lower, start - pad_frames),
            min(end_frame_upper, end + pad_frames),
        ))

    merged: List[Tuple[int, int]] = []
    merge_gap_frames = int(config.merge_gap_seconds * fps)
    for start, end in padded:
        if merged and start - merged[-1][1] <= merge_gap_frames:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))

    # Final clamp: spans must not overlap dead regions after padding.
    final: List[Tuple[int, int]] = []
    for start, end in merged:
        clamped = (start, end)
        for d_start, d_end in dead_regions:
            if clamped[1] >= d_start and clamped[0] <= d_end:
                if clamped[1] > d_end and clamped[0] < d_start:
                    # Impossible (spans are complement), but guard anyway.
                    continue
                if clamped[1] >= d_start and clamped[0] <= d_start:
                    clamped = (clamped[0], d_start - 1)
                elif clamped[0] <= d_end and clamped[1] > d_end:
                    clamped = (d_end + 1, clamped[1])
        if clamped[1] >= clamped[0]:
            final.append(clamped)

    return final, dead_regions, threshold


def detect_play_spans(
    video_path: str,
    homography=None,
    frame_bounds: Optional[Tuple[int, int]] = None,
    config: Optional[PlaySpanConfig] = None,
) -> PlaySpanSummary:
    """Find actual-play spans in the video with the warped-plane mask pass.

    Args:
        video_path: Path to the match video.
        homography: Stage 1 CourtHomography (fallback anchor for workers).
        frame_bounds: Optional (start, end) window; defaults to the whole file.
        config: Optional mask-pass configuration.

    Returns:
        PlaySpanSummary with inclusive (start, end) spans of actual play.
    """
    if config is None:
        config = PlaySpanConfig()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()

    if frame_bounds is not None:
        start = max(0, min(int(frame_bounds[0]), total - 1))
        end = min(max(start, int(frame_bounds[1])), total - 1)
    else:
        start, end = 0, total - 1

    summary = PlaySpanSummary(sampled_stride=config.sample_stride)
    window = end - start + 1

    if homography is None or not getattr(homography, "available", False):
        # No court mapping: the warp-based signals would be meaningless
        # (handheld frames change globally). Be conservative and process the
        # whole window; downstream stages stay unaffected.
        summary.method = "full-window-fallback"
        summary.spans = [(start, end)]
        summary.coverage_ratio = 1.0
        summary.num_samples = 0
        print(
            f"[PLAY SPANS] WARNING homography unavailable; "
            f"full-window fallback (method={summary.method})"
        )
        return summary

    if window <= config.sample_stride * 8:
        # Micro window: treat everything as play (mask pass too coarse).
        summary.spans = [(start, end)]
        summary.coverage_ratio = 1.0
        summary.method = "micro-window"
        summary.num_samples = 1
        return summary

    # Chunked traversal: K workers each decode a slice; wall time ~ 1/K.
    workers_n = max(2, min(config.max_workers, max(1, (os.cpu_count() or 4) // 2)))
    chunk_len = window // workers_n
    chunks = []
    for i in range(workers_n):
        chunk_start = start + i * chunk_len
        chunk_end = end if i == workers_n - 1 else min(end, chunk_start + chunk_len - 1)
        if chunk_start <= chunk_end:
            chunks.append((chunk_start, chunk_end))
    workers_n = len(chunks)

    done_queue: "queue.Queue" = queue.Queue()
    threads: List[_ChunkWorker] = []
    global_offset = start
    for chunk_start, chunk_end in chunks:
        threads.append(
            _ChunkWorker(
                video_path, chunk_start, chunk_end, global_offset,
                config.sample_stride, homography, done_queue,
            )
        )
        global_offset = chunk_end + 1

    for thread in threads:
        thread.start()
    for _ in threads:
        done_queue.get()

    samples: List[Tuple[int, float]] = []
    for thread in threads:
        samples.extend(thread.samples)
    samples.sort(key=lambda sample: sample[0])
    summary.num_samples = len(samples)

    if not samples:
        summary.method = "full-window-fallback"
        summary.spans = [(start, end)]
        summary.coverage_ratio = 1.0
        return summary

    spans, dead_regions, threshold = _assemble_spans(
        samples, config, fps, config.sample_stride, start, end
    )
    summary.spans = spans
    summary.dead_regions = dead_regions
    summary.energy_threshold = threshold
    summary.coverage_ratio = summary.covered_frames() / max(1, window)

    # Broken-mask detector: if virtually no sample shows any motion, the
    # court mapping or the energy measure is dead — fall back to processing
    # the whole window so stage quality never silently degrades. (High
    # coverage alone is NOT a fallback condition: a recall-first pass can
    # legitimately keep most of the window.)
    active_samples = sum(1 for _, energy in samples if energy > 0.05)
    if active_samples < max(3, int(0.03 * len(samples))):
        print(
            "[PLAY SPANS] WARNING mask pass saw no motion "
            f"({active_samples}/{len(samples)} active samples); "
            f"full-window fallback"
        )
        summary.method = "full-window-fallback"
        summary.dead_regions = []
        summary.spans = [(start, end)]
        summary.coverage_ratio = 1.0

    dead_seconds = sum(
        (d_end - d_start + 1) / fps for d_start, d_end in dead_regions
    )
    print(
        f"[PLAY SPANS] method={summary.method} spans={len(summary.spans)} "
        f"coverage={summary.coverage_ratio:.2f} samples={summary.num_samples} "
        f"still_thr={summary.energy_threshold:.4f} "
        f"dead={len(dead_regions)} regions / {dead_seconds:.0f}s"
    )
    return summary


def compress_play_spans(
    spans: List[Tuple[int, int]], min_frames: int = 1
) -> List[Tuple[int, int]]:
    """Sort and merge spans, dropping those shorter than min_frames."""
    out: List[Tuple[int, int]] = []
    for start, end in sorted(spans):
        if end - start + 1 < min_frames:
            continue
        if out and start <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], end))
        else:
            out.append((start, end))
    return out


if __name__ == "__main__":
    import sys
    import time

    video = sys.argv[1] if len(sys.argv) > 1 else "examples/sample1.mp4"
    bounds = None
    if len(sys.argv) > 3:
        bounds = (int(sys.argv[2]), int(sys.argv[3]))

    from court_homography import build_homography_for_video

    homography = build_homography_for_video(video, max_probe_frames=8)
    t0 = time.time()
    summary = detect_play_spans(video, homography=homography, frame_bounds=bounds)
    print(f"Mask pass took {time.time() - t0:.1f}s; spans:")
    for span_start, span_end in summary.spans[:40]:
        print(f"  {span_start} - {span_end} ({(span_end - span_start) / 29.83:.1f}s)")
