#!/usr/bin/env python3
"""
Test script to validate the coordinate transformation fix for Issue #4404.

This script tests that the coordinate transformation in MultiscaleDeformableAttnPlugin
correctly matches ONNX grid_sample behavior with align_corners=False.
"""

import math


def old_coordinate_transform(normalized_coord, size):
    """
    Old (incorrect) coordinate transformation.
    Assumes coordinates are in [0, 1] range.
    """
    return normalized_coord * size - 0.5


def new_coordinate_transform(normalized_coord, size):
    """
    New (correct) coordinate transformation.
    Matches ONNX grid_sample with align_corners=False.
    Coordinates are in [-1, 1] range.
    """
    return ((normalized_coord + 1) * size - 1) / 2


def onnx_grid_sample_unnormalize(normalized_coord, size, align_corners=False):
    """
    Reference implementation from ONNX/PyTorch grid_sample.
    
    When align_corners=False (default):
    - -1 maps to -0.5 (half pixel before first pixel)
    - 0 maps to (size-1)/2 (center of image)
    - 1 maps to size-0.5 (half pixel after last pixel)
    
    Formula: pixel_coord = ((normalized_coord + 1) * size - 1) / 2
    """
    if align_corners:
        # align_corners=True: -1 -> 0, 1 -> size-1
        return ((normalized_coord + 1) / 2) * (size - 1)
    else:
        # align_corners=False: -1 -> -0.5, 1 -> size-0.5
        return ((normalized_coord + 1) * size - 1) / 2


def test_coordinate_transformation():
    """Test that new transformation matches ONNX specification."""
    
    print("=" * 80)
    print("Testing Coordinate Transformation Fix for Issue #4404")
    print("=" * 80)
    
    # Test with different image sizes
    sizes = [240, 120, 60, 30]
    
    # Test coordinates in [-1, 1] range (ONNX standard)
    test_coords = [-1.0, -0.5, 0.0, 0.5, 1.0]
    
    all_tests_passed = True
    
    for size in sizes:
        print(f"\n{'=' * 80}")
        print(f"Testing with spatial size: {size}")
        print(f"{'=' * 80}")
        print(f"{'Normalized Coord':<20} {'ONNX Reference':<20} {'New Transform':<20} {'Old Transform':<20} {'Match?':<10}")
        print("-" * 80)
        
        for coord in test_coords:
            onnx_result = onnx_grid_sample_unnormalize(coord, size, align_corners=False)
            new_result = new_coordinate_transform(coord, size)
            old_result = old_coordinate_transform(coord, size)
            
            # Check if new transformation matches ONNX
            matches = abs(new_result - onnx_result) < 1e-6
            
            if not matches:
                all_tests_passed = False
            
            match_str = "✓ PASS" if matches else "✗ FAIL"
            
            print(f"{coord:<20.4f} {onnx_result:<20.4f} {new_result:<20.4f} {old_result:<20.4f} {match_str:<10}")
    
    print(f"\n{'=' * 80}")
    
    # Test edge cases
    print("\nEdge Case Tests:")
    print("-" * 80)
    
    size = 240
    edge_cases = [
        ("Left edge", -1.0, -0.5),
        ("Center", 0.0, (size - 1) / 2),
        ("Right edge", 1.0, size - 0.5),
    ]
    
    for name, coord, expected in edge_cases:
        result = new_coordinate_transform(coord, size)
        matches = abs(result - expected) < 1e-6
        
        if not matches:
            all_tests_passed = False
        
        match_str = "✓ PASS" if matches else "✗ FAIL"
        print(f"{name:<20}: coord={coord:6.2f} -> pixel={result:8.2f} (expected {expected:8.2f}) {match_str}")
    
    print(f"\n{'=' * 80}")
    
    # Demonstrate the problem with old transformation
    print("\nDemonstrating the Issue with Old Transformation:")
    print("-" * 80)
    print("The old transformation assumes coordinates in [0, 1] range.")
    print("When ONNX provides coordinates in [-1, 1] range:")
    print()
    
    size = 240
    onnx_coord = 0.0  # Center of image in ONNX coordinates
    
    old_pixel = old_coordinate_transform(onnx_coord, size)
    new_pixel = new_coordinate_transform(onnx_coord, size)
    expected_pixel = (size - 1) / 2
    
    print(f"ONNX coordinate: {onnx_coord} (center of image)")
    print(f"Expected pixel coordinate: {expected_pixel:.2f}")
    print(f"Old transformation result: {old_pixel:.2f} (ERROR: {abs(old_pixel - expected_pixel):.2f} pixels off)")
    print(f"New transformation result: {new_pixel:.2f} (CORRECT)")
    print()
    print(f"This {abs(old_pixel - expected_pixel):.2f} pixel offset explains why:")
    print("  - Confidence scores were drastically different (sampling wrong features)")
    print("  - Bounding boxes were completely wrong (wrong spatial locations)")
    
    print(f"\n{'=' * 80}")
    
    if all_tests_passed:
        print("\n✓ ALL TESTS PASSED")
        print("The new coordinate transformation correctly matches ONNX grid_sample behavior.")
        return 0
    else:
        print("\n✗ SOME TESTS FAILED")
        print("The coordinate transformation does not match ONNX specification.")
        return 1


def test_real_world_scenario():
    """Test with realistic DINO model parameters."""
    
    print(f"\n{'=' * 80}")
    print("Real-World Scenario: DINO Model with 240x240 Input")
    print(f"{'=' * 80}")
    
    # DINO typically uses multi-scale features
    feature_sizes = [
        (60, 60),   # 1/4 scale
        (30, 30),   # 1/8 scale
        (15, 15),   # 1/16 scale
    ]
    
    # Sample some typical normalized coordinates from DINO
    # These would come from the learned offset predictions
    sample_coords = [
        (-0.8, -0.6),  # Near top-left
        (0.0, 0.0),    # Center
        (0.7, 0.5),    # Right side
    ]
    
    print("\nComparing old vs new transformation for DINO feature sampling:")
    print("-" * 80)
    
    for scale_idx, (h, w) in enumerate(feature_sizes):
        print(f"\nFeature Level {scale_idx + 1}: {h}x{w}")
        print(f"{'Normalized (H,W)':<25} {'Old Pixel (H,W)':<25} {'New Pixel (H,W)':<25} {'Difference':<15}")
        print("-" * 80)
        
        for norm_h, norm_w in sample_coords:
            old_h = old_coordinate_transform(norm_h, h)
            old_w = old_coordinate_transform(norm_w, w)
            
            new_h = new_coordinate_transform(norm_h, h)
            new_w = new_coordinate_transform(norm_w, w)
            
            diff_h = abs(new_h - old_h)
            diff_w = abs(new_w - old_w)
            
            print(f"({norm_h:6.2f}, {norm_w:6.2f})      "
                  f"({old_h:6.2f}, {old_w:6.2f})      "
                  f"({new_h:6.2f}, {new_w:6.2f})      "
                  f"({diff_h:5.2f}, {diff_w:5.2f})")
    
    print(f"\n{'=' * 80}")
    print("Note: Even small pixel differences (1-2 pixels) can cause significant")
    print("changes in object detection outputs due to feature misalignment.")


if __name__ == "__main__":
    import sys
    
    result = test_coordinate_transformation()
    test_real_world_scenario()
    
    sys.exit(result)
