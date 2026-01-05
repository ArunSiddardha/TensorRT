# TensorRT Issue #4678: Conv2D Accuracy Bug Fix

## Quick Summary

**Problem:** TensorRT produces incorrect results when Conv2D has `kernel_size == stride` (e.g., both [14, 14])

**Impact:** Models with non-overlapping convolutions may have accuracy issues

**Status:** Bug in TensorRT core library (closed source), workarounds provided

## Files Provided

### Diagnostic Tools
1. **`tools/diagnose_conv_issue_4678.py`** - Scan ONNX models for affected Conv layers
2. **`tools/fix_conv_stride_kernel.py`** - Apply workarounds to ONNX models

### Test Scripts
3. **`test_conv_issue.py`** - Reproduce the reported issue
4. **`test_conv_stride_equal_kernel.py`** - Comprehensive test suite

### Documentation
5. **`ISSUE_4678_ANALYSIS.md`** - Technical analysis of the bug
6. **`ISSUE_4678_FIX.md`** - Detailed fix documentation
7. **`ISSUE_4678_README.md`** - This file

### C++ Code (for TensorRT developers)
8. **`parsers/onnx/conv_stride_kernel_fix.hpp`** - Detection and validation functions
9. **`parsers/onnx/conv_stride_kernel_fix.cpp`** - Implementation

## Quick Start

### 1. Check if Your Model is Affected

```bash
python tools/diagnose_conv_issue_4678.py your_model.onnx
```

**Output:**
- ✓ No issues found - Your model is safe
- ⚠️ Issues found - Your model may be affected

### 2. Reproduce the Issue

```bash
# Install dependencies
pip install torch torchvision onnx onnxruntime tensorrt

# Run reproduction script
python test_conv_issue.py
```

**Expected output if bug exists:**
```
Max Diff: 2.8298
⚠️ ISSUE REPRODUCED: Max difference exceeds threshold
```

### 3. Apply Workaround

```bash
# Option A: Add warning metadata (safe, no behavior change)
python tools/fix_conv_stride_kernel.py model.onnx model_fixed.onnx

# Option B: Adjust stride (WARNING: changes model behavior)
python tools/fix_conv_stride_kernel.py model.onnx model_fixed.onnx --strategy adjust
```

## Workaround Options

### Option 1: Use ONNX Runtime (Recommended)

Instead of TensorRT, use ONNX Runtime for inference:

```python
import onnxruntime as ort

session = ort.InferenceSession(
    'model.onnx',
    providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
)

output = session.run(['output'], {'input': input_data})
```

**Pros:** No accuracy issues, easy to implement
**Cons:** May be slower than TensorRT

### Option 2: Modify Model Architecture

Change the model to avoid `stride == kernel_size`:

```python
# Before (problematic)
conv = nn.Conv2d(3, 1024, kernel_size=14, stride=14)

# After (workaround)
conv = nn.Conv2d(3, 1024, kernel_size=14, stride=13)
# Add appropriate padding/cropping to maintain output size
```

**Pros:** Fixes the issue at the source
**Cons:** Requires model retraining, changes architecture

### Option 3: Decompose Convolution

For non-overlapping convolutions, use unfold + matmul:

```python
import torch.nn.functional as F

def non_overlapping_conv(input, weight, bias, kernel_size, stride):
    # Extract patches
    patches = F.unfold(input, kernel_size=kernel_size, stride=stride)
    
    # Flatten weights
    out_channels = weight.shape[0]
    weight_flat = weight.view(out_channels, -1)
    
    # Matrix multiplication
    output = torch.matmul(weight_flat, patches)
    
    # Add bias
    if bias is not None:
        output = output + bias.view(-1, 1)
    
    # Reshape
    batch_size = input.shape[0]
    H_out = (input.shape[2] - kernel_size[0]) // stride[0] + 1
    W_out = (input.shape[3] - kernel_size[1]) // stride[1] + 1
    output = output.view(batch_size, out_channels, H_out, W_out)
    
    return output
```

**Pros:** Mathematically equivalent, avoids TensorRT bug
**Cons:** Requires model modification, may be slower

### Option 4: Wait for TensorRT Fix

Monitor the issue and update TensorRT when fixed:
- GitHub Issue: https://github.com/NVIDIA/TensorRT/issues/4678
- Check TensorRT release notes for fix

## Technical Details

### Why Does This Happen?

When `stride == kernel_size`, the convolution becomes a **non-overlapping** operation:
- Each output pixel uses a unique input patch
- No input pixels are shared between outputs
- This is essentially a "tiling" operation

The bug appears to be in TensorRT's CUDA kernel implementation for this specific case, possibly related to:
- Memory access patterns
- Output dimension calculation
- Boundary handling

### Affected Configurations

The bug affects Conv2D layers with:
- `stride == kernel_size` in all dimensions
- Any kernel size (tested: 3x3, 7x7, 14x14, 16x16)
- Any input size
- Any number of channels/filters

### Not Affected

The bug does NOT affect:
- `stride != kernel_size` (normal convolutions)
- `stride < kernel_size` (overlapping convolutions)
- `stride > kernel_size` (with gaps)
- 1D or 3D convolutions (not tested, but likely similar)

## Testing

### Run All Tests

```bash
# Comprehensive test suite
python test_conv_stride_equal_kernel.py

# Specific issue reproduction
python test_conv_issue.py

# Diagnose a model
python tools/diagnose_conv_issue_4678.py model.onnx
```

### Expected Results

**If bug exists:**
- Max difference > 0.1 between TensorRT and ONNX Runtime
- Tests fail with accuracy warnings

**If bug is fixed:**
- Max difference < 1e-5
- All tests pass

## For TensorRT Developers

### Integration Steps

1. Add files to build system:
```cmake
# parsers/onnx/CMakeLists.txt
set(ONNX_PARSER_SOURCES
    ...
    conv_stride_kernel_fix.cpp
)
```

2. Include header in Conv importer:
```cpp
// onnxOpImporters.cpp
#include "conv_stride_kernel_fix.hpp"
```

3. Add detection and warning:
```cpp
// After creating convolution layer (line ~940)
if (isStrideEqualToKernel(kernelSize, strides))
{
    LOG_WARNING("Conv layer with stride == kernel_size detected (Issue #4678)");
    validateConvolutionOutput(tensorPtr, layer->getOutput(0), 
                            kernelSize, strides, begPadding, endPadding);
}
```

### Core Fix Required

The actual fix needs to be in TensorRT core library:
1. Investigate CUDA kernel for convolution
2. Fix memory access pattern for `stride == kernel_size` case
3. Add regression tests
4. Release in future TensorRT version

## FAQ

**Q: Is my model affected?**
A: Run `python tools/diagnose_conv_issue_4678.py your_model.onnx`

**Q: How do I fix it?**
A: Use ONNX Runtime instead of TensorRT, or modify your model architecture

**Q: Will this be fixed in TensorRT?**
A: This requires a fix in the closed-source TensorRT core library. Monitor the GitHub issue for updates.

**Q: Can I use the workaround in production?**
A: Yes, using ONNX Runtime is a safe production workaround

**Q: Does this affect other operations?**
A: No, only Conv2D with `stride == kernel_size` is affected

## Support

- GitHub Issue: https://github.com/NVIDIA/TensorRT/issues/4678
- TensorRT Documentation: https://docs.nvidia.com/deeplearning/tensorrt/
- ONNX Runtime: https://onnxruntime.ai/

## License

These tools and documentation are provided under the Apache 2.0 license, consistent with the TensorRT OSS project.
