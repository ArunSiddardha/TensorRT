# Issue #4678 Analysis: Conv2D Incorrect Results with kernel_size=stride=[14,14]

## Problem Summary

TensorRT produces incorrect results when a Conv2D layer has both `kernel_size` and `stride` set to `[14, 14]`. The maximum difference between TensorRT and ONNX Runtime outputs is approximately 2.8298, which is unacceptably large.

### Test Case
- **Input**: 1008x1008x3 image
- **Conv2D Parameters**:
  - kernel_size: (14, 14)
  - stride: (14, 14)
  - in_channels: 3
  - out_channels: 1024
  - padding: 0 (default)
  - dilation: 1 (default)
- **Expected Output**: 1x1024x72x72
- **Observed**: Max difference of 2.8298 between TensorRT and ONNX Runtime

### Output Size Calculation
Using the standard convolution formula:
```
output_size = (input_size + 2*padding - dilation*(kernel_size - 1) - 1) / stride + 1
output_size = (1008 + 0 - 1*(14 - 1) - 1) / 14 + 1
output_size = (1008 - 13 - 1) / 14 + 1
output_size = 994 / 14 + 1
output_size = 71 + 1 = 72 ✓
```

The output shape is correct, but the values are incorrect.

## Root Cause Analysis

### 1. Potential Issues in TensorRT Core

The issue is likely in TensorRT's closed-source convolution implementation, specifically:

#### A. Im2Col Transformation
When `stride == kernel_size`, the convolution becomes a non-overlapping patch extraction followed by matrix multiplication. This special case might have:
- **Indexing errors**: Off-by-one errors in calculating patch positions
- **Memory alignment issues**: Stride value of 14 might not align well with GPU memory access patterns
- **Optimization bugs**: Special-case optimizations for non-overlapping convolutions

#### B. cuDNN Backend
TensorRT likely uses cuDNN for convolution operations. The issue could be in:
- **Algorithm selection**: cuDNN might select a suboptimal or buggy algorithm for stride=14
- **Workspace calculation**: Incorrect workspace size for this specific stride value
- **Tiling strategy**: The tiling pattern for stride=14 might cause boundary errors

#### C. Integer Division Edge Cases
The stride value of 14 creates specific division patterns:
- `1008 / 14 = 72` (exact division)
- `994 / 14 = 71` (exact division)

While these are exact divisions, internal calculations might have rounding errors.

### 2. Why Stride=14 is Problematic

The value 14 is unusual because:
- **Not a power of 2**: Most optimized kernels are designed for strides like 1, 2, 4, 8, 16
- **Not a common value**: Typical strides are 1, 2, or occasionally 3
- **Memory alignment**: 14 doesn't align with common GPU memory boundaries (16, 32, 64 bytes)
- **Vectorization**: SIMD operations typically work with widths of 2, 4, 8, 16, not 14

### 3. Code Locations (OSS Components)

While the bug is in the closed-source TensorRT core, relevant OSS code includes:

**Convolution Output Size Calculation** (Plugin Example):
```cpp
// File: plugin/modulatedDeformConvPlugin/modulatedDeformConvPluginKernel.cu:233-234
int32_t const heightOut = (height + 2 * padH - (dilationH * (kernelH - 1) + 1)) / strideH + 1;
int32_t const widthOut = (width + 2 * padW - (dilationW * (kernelW - 1) + 1)) / strideW + 1;
```

**Convolution Layer Interface**:
```cpp
// File: include/NvInfer.h:1064
class IConvolutionLayer : public ILayer
{
    void setStrideNd(Dims const& stride) noexcept;
    Dims getStrideNd() const noexcept;
    void setKernelSizeNd(Dims const& kernelSize) noexcept;
    Dims getKernelSizeNd() const noexcept;
    // ...
};
```

## Recommended Solutions

### Solution 1: Workaround - Decompose the Convolution

Split the Conv2D(kernel=14, stride=14) into two operations:

```python
import torch
import torch.nn as nn

class Conv14x14Workaround(nn.Module):
    """Workaround for TensorRT Conv2D bug with kernel_size=stride=14"""
    
    def __init__(self, in_channels, out_channels):
        super().__init__()
        # Use unfold to extract patches, then 1x1 conv
        self.conv = nn.Conv2d(in_channels * 14 * 14, out_channels, 
                             kernel_size=1, stride=1)
    
    def forward(self, x):
        # Extract non-overlapping 14x14 patches
        # x shape: [B, C, H, W]
        B, C, H, W = x.shape
        
        # Unfold: [B, C, H, W] -> [B, C*14*14, num_patches_h, num_patches_w]
        patches = torch.nn.functional.unfold(x, kernel_size=14, stride=14)
        
        # Reshape for 1x1 convolution
        num_patches_h = (H - 14) // 14 + 1
        num_patches_w = (W - 14) // 14 + 1
        patches = patches.view(B, C * 14 * 14, num_patches_h, num_patches_w)
        
        # Apply 1x1 convolution
        out = self.conv(patches)
        return out
```

### Solution 2: Workaround - Use Smaller Strides

Decompose stride=14 into multiple smaller strides:

```python
import torch.nn as nn

class Conv14x14Alternative(nn.Module):
    """Alternative using stride=7 twice or stride=2 then stride=7"""
    
    def __init__(self, in_channels, out_channels):
        super().__init__()
        # Option 1: stride=7 twice
        mid_channels = (in_channels + out_channels) // 2
        self.conv1 = nn.Conv2d(in_channels, mid_channels, 
                              kernel_size=7, stride=7)
        self.conv2 = nn.Conv2d(mid_channels, out_channels, 
                              kernel_size=2, stride=2)
        
    def forward(self, x):
        x = self.conv1(x)  # 1008 -> 144
        x = self.conv2(x)  # 144 -> 72
        return x
```

### Solution 3: Force Specific cuDNN Algorithm

Try forcing a specific cuDNN algorithm that might not have the bug:

```python
import torch

# Disable cuDNN auto-tuner
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

# Or try different cuDNN algorithms
torch.backends.cudnn.enabled = True
```

### Solution 4: TensorRT Core Fix (NVIDIA Internal)

The proper fix requires changes to TensorRT's closed-source convolution implementation:

1. **Identify the buggy code path**: Debug which cuDNN algorithm or TensorRT kernel is selected for stride=14
2. **Fix indexing/calculation**: Correct any off-by-one errors or memory access issues
3. **Add test case**: Add regression test for stride=kernel_size cases
4. **Validate edge cases**: Test with various stride values: 7, 11, 13, 14, 15, 17, etc.

## Testing and Validation

### Test Script
The reproduction script is available at: `/vercel/sandbox/test_conv_issue.py`

### Expected Behavior
- Max difference between TensorRT and ONNX Runtime should be < 1e-4 for FP32
- Max difference should be < 1e-2 for FP16

### Test Matrix
Test with various configurations:
- Stride values: 1, 2, 7, 13, 14, 15, 16
- Kernel sizes: 7, 13, 14, 15, 16
- Input sizes: 1008, 1024, 2016
- Data types: FP32, FP16, INT8
- Batch sizes: 1, 2, 4

## References

1. **TensorRT Documentation**: https://docs.nvidia.com/deeplearning/tensorrt/
2. **cuDNN Convolution Algorithms**: https://docs.nvidia.com/deeplearning/cudnn/
3. **ONNX Conv Operator**: https://github.com/onnx/onnx/blob/main/docs/Operators.md#Conv
4. **GitHub Issue #4678**: https://github.com/NVIDIA/TensorRT/issues/4678

## Impact

### Severity: HIGH
- Affects accuracy of models using non-overlapping patch extraction
- Common in Vision Transformers (ViT) and patch-based architectures
- Silent failure - produces incorrect results without error

### Affected Versions
- TensorRT 10.14.1.48 (confirmed)
- Likely affects earlier versions as well

### Workaround Availability
- Yes, multiple workarounds available (see Solution 1 and 2)
- Performance impact: Minimal to moderate depending on workaround chosen

## Next Steps

1. **NVIDIA Team**: 
   - Investigate cuDNN algorithm selection for stride=14
   - Add debug logging for convolution kernel selection
   - Test with cuDNN standalone to isolate TensorRT vs cuDNN issue
   - Add regression test to TensorRT test suite

2. **Users**:
   - Apply workaround (Solution 1 or 2) until fix is available
   - Test with different stride values to find acceptable alternatives
   - Monitor TensorRT release notes for fix announcement

3. **Community**:
   - Test with other stride values to identify full scope of issue
   - Report similar issues with other stride/kernel combinations
   - Share workaround experiences and performance impacts
