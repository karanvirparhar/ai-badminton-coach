#!/usr/bin/env python3
"""
Test script for Stage 1: Video Pre-processing & Court Mapping (Homography)

Tests:
1. Homography computation from video
2. Per-frame homography update (camera motion compensation)
3. Court line feature detection with adaptive color calibration
4. Projection accuracy validation
"""

import cv2
import numpy as np
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from court_homography import (
    CourtHomography,
    build_homography_for_video,
    detect_court_line_features,
    CourtLineColors,
    project_ankles_to_court,
    COURT_LENGTH_M,
    COURT_WIDTH_M,
)


def test_homography_computation(video_path: str):
    """Test 1: Build homography from video."""
    print("\n=== Test 1: Homography Computation ===")
    
    homography = build_homography_for_video(video_path, initialize_tracking=False)
    
    if not homography.available:
        print("FAILED: No valid homography found")
        return False
    
    print("Homography computed successfully")
    print(f"   Reprojection error: {homography.reprojection_error_px:.2f} px")
    print(f"   Line score: {homography.line_score_m:.3f} m")
    print(f"   Snap fraction: {homography.snap_fraction:.2f}")
    print(f"   Detected corners: {len(homography.corners_pixel)}")
    
    # Test corner projections
    print("\n   Court corner projections (pixel -> court -> pixel):")
    for i, (cx_m, cy_m) in enumerate([(0,0), (13.4,0), (13.4,6.1), (0,6.1)]):
        px = homography.court_to_pixel(cx_m, cy_m)
        if px:
            back = homography.pixel_to_court(px[0], px[1])
            err = np.hypot(back[0] - cx_m, back[1] - cy_m) if back else float('inf')
            print(f"     Corner {i}: ({cx_m}, {cy_m})m -> {px}px -> {back}m (err: {err:.3f}m)")
    
    return True


def test_per_frame_update(video_path: str, max_frames: int = 100):
    """Test 2: Per-frame homography update with camera motion compensation."""
    print("\n=== Test 2: Per-Frame Homography Update ===")
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("FAILED: Could not open video")
        return False
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"   Video: {total_frames} frames @ {fps:.1f} fps")
    
    # Build homography with tracking initialized
    homography = build_homography_for_video(video_path, initialize_tracking=True)
    
    if not homography.available:
        print("FAILED: No valid homography found")
        cap.release()
        return False
    
    print("Initial homography + tracking initialized")
    print(f"   Initial tracked points: {homography.get_tracking_quality()['num_tracked_points']}")
    
    # Process frames and track homography stability
    h_changes = []
    prev_H = homography.H.copy()
    
    frame_idx = 0
    while frame_idx < min(max_frames, total_frames):
        ret, frame = cap.read()
        if not ret:
            break
        
        # Update homography
        updated = homography.update_homography(frame)
        
        # Measure H change (Frobenius norm of difference)
        if updated:
            diff = np.linalg.norm(homography.H - prev_H, 'fro')
            h_changes.append(diff)
            prev_H = homography.H.copy()
        
        frame_idx += 1
    
    cap.release()
    
    quality = homography.get_tracking_quality()
    print(f"\n   Frames processed: {frame_idx}")
    print(f"   Tracking quality: {quality}")
    print(f"   H updates: {len(h_changes)}")
    
    if h_changes:
        print(f"   H change stats: mean={np.mean(h_changes):.4f}, max={np.max(h_changes):.4f}, std={np.std(h_changes):.4f}")
    
    if quality['consecutive_failures'] > 3:
        print("WARNING: Multiple consecutive tracking failures")
        return False
    
    print("Per-frame update working")
    return True


def test_court_line_features(video_path: str):
    """Test 3: Court line feature detection with adaptive colors.
    
    Tests the feature detection on the auto-selected best frame (not just frame 0),
    which is what the production pipeline actually uses.
    """
    print("\n=== Test 3: Court Line Feature Detection ===")
    
    # Build homography WITH tracking initialization (auto-selects best frame)
    homography = build_homography_for_video(video_path, initialize_tracking=True)
    
    if not homography.available:
        print("FAILED: No homography found")
        return False
    
    # The homography's prev_pts ARE the detected features on the selected frame
    if homography.prev_pts is None:
        print("FAILED: No tracking features initialized")
        return False
    
    features = homography.prev_pts.reshape(-1, 2)
    num_features = len(features)
    print("Adaptive color calibration + feature detection on selected frame")
    print(f"   Tracked features: {num_features}")
    
    if homography.line_colors:
        print(f"   White HSV range: {homography.line_colors.white_lower} - {homography.line_colors.white_upper}")
        print(f"   Yellow HSV range: {homography.line_colors.yellow_lower} - {homography.line_colors.yellow_upper}")
    
    if num_features < 8:
        print("WARNING: Few features detected, may affect tracking")
        return False
    
    # Also test that we can re-detect features on a new frame (simulating ORB re-detect)
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 100)  # Some frame after init
    ret, frame = cap.read()
    cap.release()
    
    if ret and homography.line_colors:
        # Re-detect features on this frame
        re_detected = detect_court_line_features(frame, homography.line_colors, homography.corners_pixel)
        print(f"   Re-detection test (frame 100): {len(re_detected)} features")
    
    return True


def test_projection_accuracy(video_path: str):
    """Test 4: Projection accuracy - known court points should map correctly."""
    print("\n=== Test 4: Projection Accuracy ===")
    
    homography = build_homography_for_video(video_path, initialize_tracking=False)
    
    if not homography.available:
        print("FAILED: No valid homography")
        return False
    
    # Test known court positions
    test_points = [
        (0.0, 0.0, "Bottom-left corner"),
        (13.4, 0.0, "Bottom-right corner"),
        (13.4, 6.1, "Top-right corner"),
        (0.0, 6.1, "Top-left corner"),
        (6.7, 3.05, "Center (net line)"),
        (1.98, 3.05, "Short service line center"),
        (13.4 - 1.98, 3.05, "Far short service line center"),
        (6.7, 0.0, "Net center bottom"),
        (6.7, 6.1, "Net center top"),
    ]
    
    max_error = 0.0
    for cx_m, cy_m, name in test_points:
        px = homography.court_to_pixel(cx_m, cy_m)
        if px is None:
            print(f"   FAIL {name}: projection failed")
            return False
        
        back = homography.pixel_to_court(px[0], px[1])
        if back is None:
            print(f"   FAIL {name}: back-projection failed")
            return False
        
        error_m = np.hypot(back[0] - cx_m, back[1] - cy_m)
        max_error = max(max_error, error_m)
        status = "✅" if error_m < 0.15 else "⚠️"
        print(f"   {status} {name}: ({cx_m}, {cy_m})m → {px}px → ({back[0]:.3f}, {back[1]:.3f})m (err: {error_m:.3f}m)")
    
    if max_error < 0.15:  # 15cm tolerance
        print(f"\nProjection accuracy: max error = {max_error:.3f}m (< 0.15m)")
        return True
    else:
        print(f"\n❌ Projection accuracy: max error = {max_error:.3f}m (> 0.15m)")
        return False


def test_ankle_projection(video_path: str):
    """Test 5: Ankle projection to court space."""
    print("\n=== Test 5: Ankle Projection ===")
    
    homography = build_homography_for_video(video_path, initialize_tracking=True)
    
    if not homography.available:
        print("FAILED: No valid homography")
        return False
    
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        print("FAILED: Could not read frame")
        return False
    
    # Simulate ankle positions (bottom of frame, roughly where player feet would be)
    h, w = frame.shape[:2]
    left_ankle = (w * 0.3, h * 0.85)
    right_ankle = (w * 0.35, h * 0.85)
    
    court_pos = project_ankles_to_court(homography, left_ankle, right_ankle)
    
    if court_pos is None:
        print("FAILED: Ankle projection returned None")
        return False
    
    x_m, y_m = court_pos
    print(f"Ankle projection: pixel({left_ankle[0]:.0f},{left_ankle[1]:.0f})/({right_ankle[0]:.0f},{right_ankle[1]:.0f}) → court({x_m:.2f}, {y_m:.2f})m")
    
    # Check if position is within reasonable court bounds
    if 0 <= x_m <= COURT_LENGTH_M and 0 <= y_m <= COURT_WIDTH_M:
        print(f"   Position within court bounds: PASS")
        return True
    else:
        print(f"   WARN  Position outside court bounds: ({x_m:.2f}, {y_m:.2f})m")
        return False


def run_all_tests(video_path: str):
    """Run all Stage 1 tests."""
    print("=" * 60)
    print("STAGE 1 TEST SUITE: Court Homography & Motion Compensation")
    print("=" * 60)
    print(f"Video: {video_path}")
    
    if not os.path.exists(video_path):
        print(f"❌ Video file not found: {video_path}")
        return False
    
    tests = [
        ("Homography Computation", test_homography_computation),
        ("Per-Frame Update", test_per_frame_update),
        ("Court Line Features", test_court_line_features),
        ("Projection Accuracy", test_projection_accuracy),
        ("Ankle Projection", test_ankle_projection),
    ]
    
    results = []
    for name, test_fn in tests:
        try:
            result = test_fn(video_path)
            results.append((name, result))
        except Exception as e:
            print(f"❌ {name} crashed: {e}")
            import traceback
            traceback.print_exc()
            results.append((name, False))
    
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    all_passed = True
    for name, passed in results:
        status = "PASS" if passed else "FAIL"
        print(f"  {status}: {name}")
        if not passed:
            all_passed = False
    
    print("=" * 60)
    return all_passed


if __name__ == "__main__":
    # Use example video
    video_path = "examples/sample1.mp4"
    
    if len(sys.argv) > 1:
        video_path = sys.argv[1]
    
    success = run_all_tests(video_path)
    sys.exit(0 if success else 1)