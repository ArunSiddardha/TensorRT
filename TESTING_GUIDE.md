# Testing Guide for GridSample Opset 20 Fix

## Overview
This guide provides comprehensive testing instructions for verifying the GridSample opset 20 fix.

## Quick Verification

### 1. Verify Code Changes
Run the verification script to confirm all changes are in place:

```bash
cd /vercel/sandbox
chmod +x verify_fix.sh
./verify_fix.sh
```

**Expected Output:**
```
================================================================================
GridSample Opset 20 Fix Verification
================================================================================
...
All checks passed! ✓
================================================================================
```

## Building TensorRT with the Fix

### Prerequisites
- CUDA 12.9 or 13.0
- CMake >= 3.31
- Python >= 3.10
- TensorRT GA build (10.14.1.48)

### Build Steps

```bash
cd /vercel/sandbox
mkdir -p build && cd build

# Configure
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=`pwd`/out

# Build
make -j$(nproc)
```

## Testing the Fix

### Test 1: ONNX Export Verification

This test verifies that PyTorch exports GridSample correctly with different opset versions.

**Prerequisites:**
```bash
pip install torch onnx numpy
```

**Run Test:**
```bash
cd /vercel/sandbox
python3 test_gridsample_opset20.py
```

**Expected Output:**
```
================================================================================
Testing GridSample with different ONNX opset versions
================================================================================

[TEST 1] Exporting with opset 16 (mode='bilinear')...
✓ Opset 16 exported successfully
  Mode attribute: 'bilinear' (expected: 'bilinear')

[TEST 2] Exporting with opset 18 (mode='bilinear')...
✓ Opset 18 exported successfully
  Mode attribute: 'bilinear' (expected: 'bilinear')

[TEST 3] Exporting with opset 20 (mode='linear')...
✓ Opset 20 exported successfully
  Mode attribute: 'linear' (expected: 'linear')
  ✓ CORRECT: Opset 20 uses 'linear' mode name

[TEST 4] Testing original issue scenario (large batch, opset 20)...
✓ Large batch model exported successfully
  Mode attribute: 'linear'
  Input shape: torch.Size([45056, 1, 1, 256])
  Grid shape: torch.Size([45056, 1, 9, 2])
```

### Test 2: TensorRT Parsing and Inference

This test verifies that TensorRT correctly parses and executes GridSample with opset 20.

**Prerequisites:**
```bash
pip install polygraphy onnxruntime tensorrt
```

**Create Test Model:**
```python
import torch
from torch.nn import functional as F

class GridSampleTest(torch.nn.Module):
    def __init__(self, mode="bilinear", padding_mode="zeros", align_corners=False):
        super().__init__()
        self.mode = mode
        self.padding_mode = padding_mode
        self.align_corners = align_corners

    def forward(self, x, grid):
        return F.grid_sample(
            x, grid,
            mode=self.mode,
            padding_mode=self.padding_mode,
            align_corners=self.align_corners
        )

# Test with opset 20
model = GridSampleTest().eval().cuda()
x = torch.randn(1, 1, 4, 4, device='cuda')
grid = torch.randn(1, 2, 2, 2, device='cuda')

torch.onnx.export(
    model, (x, grid), "grid_sample_opset20_test.onnx",
    input_names=["x", "grid"], output_names=["y"],
    opset_version=20,
    dynamic_axes={"x": {0: "B"}, "grid": {0: "B"}, "y": {0: "B"}}
)
```

**Run Polygraphy Comparison:**
```bash
polygraphy run grid_sample_opset20_test.onnx \
    --onnxrt \
    --trt \
    --verbose \
    --onnx-outputs mark all \
    --trt-outputs mark all
```

**Expected Output (After Fix):**
```
[I] Accuracy Comparison | onnxrt-runner vs. trt-runner
[I]     Comparing Output: 'y' (dtype=float32, shape=(1, 1, 2, 2))
[I]         Tolerance: [abs=1e-05, rel=1e-05] | Checking elemwise error
[I]         PASSED | Output: 'y' | Difference within tolerance
[I] Accuracy Summary | Passed: 1/1 iterations | Pass Rate: 100.0%
```

**Before Fix (Failure):**
```
[E] FAILED | Output: 'y' | Difference exceeds tolerance (rel=1e-05, abs=1e-05)
[E] Minimum Required Tolerance: elemwise error | [abs=0.26891] OR [rel=0.40182]
```

### Test 3: Original Issue Scenario

This test reproduces the exact scenario from GitHub issue #4646.

**Create Test Model:**
```python
import torch
from torch.nn import functional as F

class GridSampleTest(torch.nn.Module):
    def __init__(self, mode="bilinear", padding_mode="zeros", align_corners=False):
        super().__init__()
        self.mode = mode
        self.padding_mode = padding_mode
        self.align_corners = align_corners

    def forward(self, x, grid):
        return F.grid_sample(
            x, grid,
            mode=self.mode,
            padding_mode=self.padding_mode,
            align_corners=self.align_corners
        )

model = GridSampleTest().eval().cuda()
x = torch.randn(45056, 1, 1, 256, device='cuda')
g = torch.randn(45056, 1, 9, 2, device='cuda')

torch.onnx.export(
    model, (x, g), "grid_sample_issue_4646.onnx",
    input_names=["x", "grid"], output_names=["y"],
    opset_version=20,
    dynamic_axes={"x": {0: "B"}, "grid": {0: "B"}, "y": {0: "B"}}
)
```

**Run Polygraphy:**
```bash
polygraphy run grid_sample_issue_4646.onnx \
    --onnxrt \
    --trt \
    --verbose \
    --onnx-outputs mark all \
    --trt-outputs mark all
```

**Expected Result:** Accuracy comparison should pass with minimal differences.

### Test 4: Backward Compatibility

Verify that opset 16 and 18 models still work correctly.

**Test Opset 16:**
```python
torch.onnx.export(
    model, (x, grid), "grid_sample_opset16.onnx",
    input_names=["x", "grid"], output_names=["y"],
    opset_version=16
)
```

```bash
polygraphy run grid_sample_opset16.onnx --onnxrt --trt
```

**Test Opset 18:**
```python
torch.onnx.export(
    model, (x, grid), "grid_sample_opset18.onnx",
    input_names=["x", "grid"], output_names=["y"],
    opset_version=18
)
```

```bash
polygraphy run grid_sample_opset18.onnx --onnxrt --trt
```

**Expected Result:** Both should pass accuracy comparison.

## Test Matrix

| Test Case | Opset | Mode Attribute | Expected Result |
|-----------|-------|----------------|-----------------|
| Legacy bilinear | 16 | `"bilinear"` | ✅ Pass |
| Legacy bilinear | 18 | `"bilinear"` | ✅ Pass |
| New linear | 20 | `"linear"` | ✅ Pass (Fixed) |
| Legacy bicubic | 16 | `"bicubic"` | ✅ Pass |
| New cubic | 20 | `"cubic"` | ✅ Pass (Fixed) |
| Nearest | 16-20 | `"nearest"` | ✅ Pass |
| Large batch | 20 | `"linear"` | ✅ Pass (Fixed) |

## Troubleshooting

### Issue: "No module named 'torch'"
**Solution:** Install PyTorch:
```bash
pip install torch
```

### Issue: "No module named 'onnx'"
**Solution:** Install ONNX:
```bash
pip install onnx
```

### Issue: "polygraphy: command not found"
**Solution:** Install Polygraphy:
```bash
pip install polygraphy
```

### Issue: Build fails with "TRT_LIB_DIR not set"
**Solution:** Set the TensorRT library path:
```bash
export TRT_LIBPATH=/path/to/TensorRT-10.14.1.48
```

### Issue: Accuracy still fails after fix
**Possible Causes:**
1. TensorRT not rebuilt with the fix
2. Using old TensorRT library
3. Different issue (not related to opset 20)

**Solution:**
1. Verify the fix is applied: `./verify_fix.sh`
2. Rebuild TensorRT completely
3. Check TensorRT version matches

## Success Criteria

The fix is successful if:
1. ✅ Verification script passes all checks
2. ✅ Opset 20 models parse without errors
3. ✅ Polygraphy accuracy comparison passes for opset 20
4. ✅ Backward compatibility maintained (opset 16-19 still work)
5. ✅ Original issue scenario (45056 batch) passes

## Additional Resources

- **Fix Documentation:** `GRIDSAMPLE_OPSET20_FIX.md`
- **Solution Details:** `ISSUE_4646_SOLUTION.md`
- **Fix Summary:** `FIX_SUMMARY.md`
- **ONNX Spec:** https://onnx.ai/onnx/operators/onnx__GridSample.html
- **GitHub Issue:** https://github.com/NVIDIA/TensorRT/issues/4646
