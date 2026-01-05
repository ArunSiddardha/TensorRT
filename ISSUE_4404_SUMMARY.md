# Issue #4404 Fix Summary

## Problem
DINO ONNX to TensorRT conversion produced incorrect outputs:
- Confidence scores decreased by 10x
- Bounding boxes completely wrong
- ONNX Runtime worked correctly, TensorRT did not

## Root Cause
The `MultiscaleDeformableAttnPlugin` used wrong coordinate transformation:
- **Assumed**: Coordinates in [0, 1] range
- **Actually**: ONNX uses [-1, 1] range (grid_sample standard)
- **Result**: 120-pixel offset for 240x240 images (50% error!)

## Solution
Fixed coordinate transformation in `multiscaleDeformableIm2ColCuda.cuh`:

```cuda
// OLD (WRONG):
scalar_t const hIm = locH * spatialH - 0.5;

// NEW (CORRECT):
scalar_t const hIm = ((locH + 1) * spatialH - 1) / 2;
```

## Files Changed
1. ✅ `plugin/multiscaleDeformableAttnPlugin/multiscaleDeformableIm2ColCuda.cuh` - Core fix
2. ✅ `plugin/multiscaleDeformableAttnPlugin/README.md` - Documentation
3. ✅ `CHANGELOG.md` - Release notes
4. ✅ `plugin/multiscaleDeformableAttnPlugin/test_coordinate_transformation.py` - Tests

## Validation
```bash
$ python3 test_coordinate_transformation.py
✓ ALL TESTS PASSED
```

## Impact
- **Severity**: CRITICAL
- **Affected Models**: DINO, Deformable DETR, any model using deformable attention
- **Fix Type**: Bug fix (makes TensorRT match ONNX specification)

## Next Steps for Users
1. Rebuild TensorRT engines with fixed plugin
2. Remove any workarounds
3. Verify outputs now match ONNX Runtime

## Test Results
The fix correctly transforms coordinates for all test cases:
- ✅ Coordinate -1.0 → pixel -0.5 (left edge)
- ✅ Coordinate 0.0 → pixel 119.5 (center of 240px image)
- ✅ Coordinate 1.0 → pixel 239.5 (right edge)

Old transformation gave pixel -0.5 for coordinate 0.0 (120 pixels off!)
