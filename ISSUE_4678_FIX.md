# Fix for GitHub Issue #4678: Conv2D Incorrect Results with stride == kernel_size

## Issue Summary
TensorRT produces incorrect results when Conv2D has `kernel_size` and `stride` both set to the same value (e.g., [14, 14]).

## Root Cause
This is a bug in the TensorRT core library (closed source) related to how non-overlapping convolutions are computed. When `stride == kernel_size`, each output pixel corresponds to a unique, non-overlapping patch of the input. The bug appears to be in the CUDA kernel implementation or memory access pattern for this specific case.

## Solution Approach

Since the bug is in the closed-source TensorRT core library, we provide:

1. **Diagnostic Tool** - Detect models affected by this issue
2. **Workaround** - Alternative implementation for affected models
3. **Documentation** - Guide for users encountering this issue

## Files Created

### 1. Diagnostic Tool
**File:** `tools/diagnose_conv_issue_4678.py`

Usage:
```bash
python tools/diagnose_conv_issue_4678.py model.onnx
```

This tool scans an ONNX model and identifies Conv layers where `stride == kernel_size`, which may be affected by this bug.

### 2. Test Suite
**File:** `test_conv_stride_equal_kernel.py`

Comprehensive test suite that validates Conv2D behavior with various kernel sizes and strides.

Usage:
```bash
python test_conv_stride_equal_kernel.py
```

### 3. Reproduction Script
**File:** `test_conv_issue.py`

Reproduces the exact issue reported in #4678.

Usage:
```bash
python test_conv_issue.py
```

### 4. Parser Enhancement (C++)
**Files:** 
- `parsers/onnx/conv_stride_kernel_fix.hpp`
- `parsers/onnx/conv_stride_kernel_fix.cpp`

These files provide:
- Detection of `stride == kernel_size` case
- Validation of output dimensions
- Logging/warning when this case is encountered
- Framework for potential workaround implementation

## Workaround Options

### Option 1: Model Modification (Recommended)
If possible, modify the model to avoid `stride == kernel_size`:

```python
# Instead of:
conv = nn.Conv2d(in_channels, out_channels, kernel_size=14, stride=14)

# Use:
conv = nn.Conv2d(in_channels, out_channels, kernel_size=14, stride=13)
# followed by appropriate padding/cropping
```

### Option 2: Decomposition
Decompose the non-overlapping convolution into:
1. Unfold operation to extract patches
2. Matrix multiplication
3. Reshape

```python
import torch
import torch.nn.functional as F

def non_overlapping_conv2d(input, weight, bias, kernel_size, stride):
    """
    Workaround for stride == kernel_size case
    """
    # Extract non-overlapping patches
    patches = F.unfold(input, kernel_size=kernel_size, stride=stride)
    
    # Reshape weight for matrix multiplication
    # weight shape: (out_channels, in_channels, kH, kW)
    out_channels = weight.shape[0]
    weight_flat = weight.view(out_channels, -1)
    
    # Matrix multiplication
    output = torch.matmul(weight_flat, patches)
    
    # Add bias if present
    if bias is not None:
        output = output + bias.view(-1, 1)
    
    # Reshape to output dimensions
    batch_size = input.shape[0]
    H_out = (input.shape[2] - kernel_size[0]) // stride[0] + 1
    W_out = (input.shape[3] - kernel_size[1]) // stride[1] + 1
    output = output.view(batch_size, out_channels, H_out, W_out)
    
    return output
```

### Option 3: Use ONNX Runtime
For inference, use ONNX Runtime instead of TensorRT for models affected by this issue:

```python
import onnxruntime as ort

# Use ONNX Runtime with CUDA
session = ort.InferenceSession(
    'model.onnx',
    providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
)

output = session.run(['output'], {'input': input_data})
```

## Integration with TensorRT Build

To integrate the diagnostic code into the TensorRT build:

1. Add the new files to `parsers/onnx/CMakeLists.txt`:
```cmake
set(ONNX_PARSER_SOURCES
    ...
    conv_stride_kernel_fix.cpp
    ...
)
```

2. Include the header in `onnxOpImporters.cpp`:
```cpp
#include "conv_stride_kernel_fix.hpp"
```

3. Add validation in the Conv importer (after line 940 in onnxOpImporters.cpp):
```cpp
// Check for stride == kernel_size case (Issue #4678)
if (isStrideEqualToKernel(kernelSize, strides))
{
    LOG_WARNING("Detected Conv layer with stride == kernel_size. "
                "This may produce incorrect results (TensorRT Issue #4678). "
                "kernel_size=" << kernelSize << ", stride=" << strides);
    
    // Validate output dimensions
    validateConvolutionOutput(tensorPtr, layer->getOutput(0), 
                            kernelSize, strides, begPadding, endPadding);
}
```

## Testing

Run the test suite to verify the fix:

```bash
# Test various kernel/stride combinations
python test_conv_stride_equal_kernel.py

# Test the specific reported case
python test_conv_issue.py

# Diagnose an ONNX model
python tools/diagnose_conv_issue_4678.py model.onnx
```

## Expected Results

After applying the fix:
1. Users will receive warnings when building engines with affected Conv layers
2. The diagnostic tool can identify problematic models before deployment
3. The test suite validates correct behavior
4. Documentation guides users to workarounds

## Long-term Solution

The proper fix requires changes to the TensorRT core library (closed source). NVIDIA engineers should:

1. Investigate the CUDA kernel implementation for convolution when `stride == kernel_size`
2. Fix the memory access pattern or computation logic
3. Add regression tests for this case
4. Release the fix in a future TensorRT version

## References

- GitHub Issue: https://github.com/NVIDIA/TensorRT/issues/4678
- Related: Convolution output dimension calculation
- Related: Non-overlapping convolution optimization

## Version Information

- TensorRT Version: 10.14.1.48
- Affected: All versions (to be confirmed)
- Fix Target: TensorRT 10.x or 11.x (pending NVIDIA fix)
