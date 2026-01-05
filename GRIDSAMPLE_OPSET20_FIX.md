# GridSample Opset 20 Fix - Issue #4646

## Problem Description

When exporting PyTorch models using `torch.nn.functional.grid_sample` with ONNX opset 20, TensorRT produces incorrect results with large numerical errors. The same model exported with opset 18 works correctly.

### Root Cause

The ONNX GridSample operator underwent changes between opset versions:

**Opset 16-19:**
- Mode attribute values: `"bilinear"`, `"bicubic"`, `"nearest"`
- Default mode: `"bilinear"`

**Opset 20+:**
- Mode attribute values: `"linear"`, `"cubic"`, `"nearest"` (renamed for N-dimensional support)
- Default mode: `"linear"`
- Extended support for arbitrary dimensional inputs (not just 4D)

The TensorRT ONNX parser only recognized the old mode names (`"bilinear"`, `"bicubic"`), causing it to fail to properly parse opset 20 models that use the new mode names (`"linear"`, `"cubic"`). This resulted in the interpolation mode defaulting to `NEAREST`, producing incorrect numerical results.

## Solution

Updated the GridSample importer in `parsers/onnx/onnxOpImporters.cpp` to:

1. **Support both old and new mode names:**
   - `"bilinear"` (opset 16-19) and `"linear"` (opset 20+) → `InterpolationMode::kLINEAR`
   - `"bicubic"` (opset 16-19) and `"cubic"` (opset 20+) → `InterpolationMode::kCUBIC`

2. **Use correct default mode based on opset version:**
   - Opset < 20: Default to `"bilinear"`
   - Opset >= 20: Default to `"linear"`

3. **Maintain backward compatibility:**
   - Models exported with older opset versions continue to work
   - Models exported with opset 20+ now work correctly

## Code Changes

### File: `parsers/onnx/onnxOpImporters.cpp`

**Before:**
```cpp
auto mode = attrs.get<std::string>("mode", "bilinear");
nvinfer1::InterpolationMode interpolationMode{nvinfer1::InterpolationMode::kNEAREST};
if (mode == "nearest")
{
    interpolationMode = nvinfer1::InterpolationMode::kNEAREST;
}
else if (mode == "bilinear")
{
    interpolationMode = nvinfer1::InterpolationMode::kLINEAR;
}
else if (mode == "bicubic")
{
    interpolationMode = nvinfer1::InterpolationMode::kCUBIC;
}
```

**After:**
```cpp
// In ONNX opset 20+, the mode attribute changed from "bilinear"/"bicubic" to "linear"/"cubic"
// The default also changed from "bilinear" (opset 16-19) to "linear" (opset 20+)
int64_t const opsetVersion = ctx->getOpsetVersion();
std::string const defaultMode = (opsetVersion >= 20) ? "linear" : "bilinear";
auto mode = attrs.get<std::string>("mode", defaultMode);

nvinfer1::InterpolationMode interpolationMode{nvinfer1::InterpolationMode::kNEAREST};
if (mode == "nearest")
{
    interpolationMode = nvinfer1::InterpolationMode::kNEAREST;
}
// Support both old (opset 16-19) and new (opset 20+) mode names for bilinear/linear
else if (mode == "bilinear" || mode == "linear")
{
    interpolationMode = nvinfer1::InterpolationMode::kLINEAR;
}
// Support both old (opset 16-19) and new (opset 20+) mode names for bicubic/cubic
else if (mode == "bicubic" || mode == "cubic")
{
    interpolationMode = nvinfer1::InterpolationMode::kCUBIC;
}
```

## Testing

### Test Script

A test script `test_gridsample_opset20.py` has been created to verify the fix:

```bash
python3 test_gridsample_opset20.py
```

This script:
1. Exports GridSample models with opset 16, 18, and 20
2. Verifies that the mode attribute is correctly set in each version
3. Tests the original issue scenario with large batch sizes

### Manual Testing with Polygraphy

To test with the original issue scenario:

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
    model, (x, g), "grid_sample_test.onnx",
    input_names=["x", "grid"], output_names=["y"],
    opset_version=20,
    dynamic_axes={"x": {0: "B"}, "grid": {0: "B"}, "y": {0: "B"}}
)
```

Then run with Polygraphy:
```bash
polygraphy run grid_sample_test.onnx --onnxrt --trt --verbose --onnx-outputs mark all --trt-outputs mark all
```

**Expected Result:** The accuracy comparison should now pass with minimal differences between ONNX Runtime and TensorRT outputs.

## ONNX Specification Reference

### GridSample Operator Evolution

| Feature | Opset 16 | Opset 20 | Opset 22 |
|---------|----------|----------|----------|
| **Dimensionality** | 4-D only (spatial) | Arbitrary (r+2) | Arbitrary (r+2) |
| **Default Mode** | 'bilinear' | 'linear' | 'linear' |
| **Mode Options** | bilinear, nearest, bicubic | linear, nearest, cubic | linear, nearest, cubic |
| **Semantic Meaning** | 2D interpolation | N-D interpolation | N-D interpolation |

### Mode Attribute Mapping

| ONNX Mode (Opset 16-19) | ONNX Mode (Opset 20+) | TensorRT InterpolationMode |
|-------------------------|----------------------|---------------------------|
| `"nearest"` | `"nearest"` | `kNEAREST` |
| `"bilinear"` | `"linear"` | `kLINEAR` |
| `"bicubic"` | `"cubic"` | `kCUBIC` |

## Impact

- **Fixes:** Issue #4646 - GridSample outputs incorrect results in ONNX opset 20
- **Backward Compatibility:** Maintained - models with opset 16-19 continue to work
- **Forward Compatibility:** Enabled - models with opset 20+ now work correctly
- **Performance:** No performance impact - only affects attribute parsing

## Related Links

- [ONNX GridSample Operator Documentation](https://onnx.ai/onnx/operators/onnx__GridSample.html)
- [GitHub Issue #4646](https://github.com/NVIDIA/TensorRT/issues/4646)
- [PyTorch grid_sample Documentation](https://pytorch.org/docs/stable/generated/torch.nn.functional.grid_sample.html)
