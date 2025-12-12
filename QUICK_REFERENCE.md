# Quick Reference: GridSample 5D Fix

## Problem
```
Error: addGridsample: Error Code 3: API Usage Error
Cause: TensorRT only supports 4D GridSample, but ONNX model has 5D
```

## Solution
Reshape 5D tensors to 4D, apply GridSample, reshape back to 5D.

## Files Changed

| File | Change |
|------|--------|
| `parsers/onnx/onnxOpImporters.cpp` | Added 5D tensor handling in GridSample importer |
| `parsers/onnx/docs/operators.md` | Updated documentation to mention 5D support |

## Quick Test

```bash
# Test ONNX export
python test_gridsample_5d_simple.py

# Test TensorRT conversion (requires TensorRT)
python test_gridsample_5d.py
```

## Build Commands

```bash
# Initialize submodules
git submodule update --init --recursive parsers/onnx

# Build
mkdir -p build && cd build
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=`pwd`/out
make -j$(nproc)
```

## Code Example

### Before (Fails)
```python
import torch

# 5D tensors
img = torch.ones((1, 1, 512, 32, 32))
grid = torch.zeros((1, 512, 32, 32, 3))

# Export to ONNX
torch.onnx.export(model, (img, grid), "model.onnx", opset_version=20)

# Convert to TensorRT → FAILS with Error Code 3
```

### After (Works)
```python
# Same code, but with updated TensorRT-OSS parser
# Conversion now succeeds!
```

## Technical Summary

### Input Transformation
```
5D: (N, C, D, H, W) → 4D: (N, C*D, H, W)
```

### Grid Transformation
```
5D: (N, D_out, H_out, W_out, 3) → 4D: (N*D_out, H_out, W_out, 2)
                                       Extract [h,w] coords only
```

### Output Transformation
```
4D: (N, C*D, H_out, W_out) → 5D: (N, C, D, H_out, W_out)
```

## Key Functions Used

| Function | Purpose |
|----------|---------|
| `shapeOf()` | Get tensor shape |
| `gather()` | Extract specific dimensions |
| `mul()` | Multiply dimensions (C*D) |
| `concat()` | Concatenate shape tensors |
| `reshape()` | Reshape tensor |
| `addSlice()` | Extract grid coordinates |

## Verification

### Expected Output
```
✓ ONNX export successful
✓ TensorRT ONNX parsing successful!
✓ TensorRT engine built successfully!
```

### If It Fails
1. Check TensorRT version (10.6+)
2. Verify ONNX opset version (20+)
3. Ensure parser library is updated
4. Check LD_LIBRARY_PATH points to new build

## Documentation

- **Detailed Fix:** `GRIDSAMPLE_5D_FIX.md`
- **Solution Summary:** `SOLUTION_SUMMARY.md`
- **Implementation Diagram:** `IMPLEMENTATION_DIAGRAM.txt`
- **This File:** `QUICK_REFERENCE.md`

## Related Issues

- GitHub Issue #4618 (this fix)
- ONNX Issue #4779 (5D GridSample spec)
- PyTorch Issue #92209 (ONNX export)

## Support

For issues:
1. Check test scripts run successfully
2. Verify build completed without errors
3. Review error logs for specific failures
4. Submit issue to TensorRT-OSS GitHub

## License

Apache 2.0 (same as TensorRT-OSS)
