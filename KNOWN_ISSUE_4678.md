# Known Issue #4678: Conv2D Accuracy with kernel_size == stride

## Issue Description

TensorRT may produce inaccurate results when using Conv2D operations where the kernel size equals the stride (non-overlapping convolution), particularly with large kernel sizes (≥14).

**Affected Configuration:**
- Conv2D with `kernel_size == stride`
- Large kernel sizes (e.g., 14×14, 16×16)
- Typical use case: Patch extraction or non-overlapping convolutions

**Example:**
```python
# This configuration may produce inaccurate results
conv = torch.nn.Conv2d(3, 1024, kernel_size=(14, 14), stride=(14, 14))
```

## Symptoms

- Maximum difference between TensorRT and ONNX Runtime outputs can exceed 2.0
- The issue is reproducible with specific input dimensions
- Affects TensorRT version 10.14.1.48 and potentially earlier versions

## Root Cause

The issue appears to be in TensorRT's core convolution implementation when handling non-overlapping convolutions with large kernel sizes. The ONNX parser correctly sets up the layer parameters, but the underlying CUDA kernel may have boundary condition or memory access issues for this specific configuration.

## Workarounds

### Workaround 1: Use Unfold + Linear Transformation

Replace the Conv2D operation with an equivalent unfold + linear transformation:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class NonOverlappingConv2D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.kernel_size = kernel_size
        patch_size = kernel_size * kernel_size * in_channels
        self.linear = nn.Linear(patch_size, out_channels)
    
    def forward(self, x):
        # Extract non-overlapping patches
        patches = F.unfold(x, kernel_size=self.kernel_size, stride=self.kernel_size)
        patches = patches.transpose(1, 2)  # [B, num_patches, C*kH*kW]
        
        # Apply linear transformation
        output = self.linear(patches)  # [B, num_patches, out_channels]
        output = output.transpose(1, 2)  # [B, out_channels, num_patches]
        
        # Reshape to spatial dimensions
        B, C, H, W = x.shape
        out_h = (H - self.kernel_size) // self.kernel_size + 1
        out_w = (W - self.kernel_size) // self.kernel_size + 1
        output = output.view(B, -1, out_h, out_w)
        
        return output
```

### Workaround 2: Use Reshape + Grouped Convolution

For cases where kernel_size == stride, you can reshape the input and use a 1×1 convolution:

```python
def non_overlapping_conv_reshape(x, conv_layer):
    """
    Alternative implementation using reshape for non-overlapping convolution.
    
    Args:
        x: Input tensor [B, C, H, W]
        conv_layer: Conv2D layer with kernel_size == stride
    
    Returns:
        Output tensor
    """
    B, C, H, W = x.shape
    k = conv_layer.kernel_size[0]  # Assuming square kernel
    
    # Reshape to extract patches
    # [B, C, H, W] -> [B, C, H//k, k, W//k, k]
    x = x.view(B, C, H // k, k, W // k, k)
    
    # Permute to group patches
    # [B, C, H//k, k, W//k, k] -> [B, H//k, W//k, C, k, k]
    x = x.permute(0, 2, 4, 1, 3, 5)
    
    # Reshape to apply convolution
    # [B, H//k, W//k, C, k, k] -> [B*H//k*W//k, C, k, k]
    x = x.reshape(-1, C, k, k)
    
    # Apply convolution
    out = conv_layer(x)
    
    # Reshape back
    # [B*H//k*W//k, out_C, 1, 1] -> [B, H//k, W//k, out_C]
    out = out.view(B, H // k, W // k, -1)
    
    # Permute to standard format
    # [B, H//k, W//k, out_C] -> [B, out_C, H//k, W//k]
    out = out.permute(0, 3, 1, 2)
    
    return out
```

### Workaround 3: Use Smaller Kernel Sizes

If possible, decompose the large non-overlapping convolution into multiple smaller operations:

```python
# Instead of Conv2d(3, 1024, kernel_size=14, stride=14)
# Use a sequence of smaller convolutions
model = nn.Sequential(
    nn.Conv2d(3, 64, kernel_size=7, stride=7),
    nn.Conv2d(64, 1024, kernel_size=2, stride=2)
)
```

### Workaround 4: Add Explicit Padding

Sometimes adding explicit padding can help avoid edge cases:

```python
# Add small padding to change the dimensions slightly
conv = nn.Conv2d(3, 1024, kernel_size=14, stride=14, padding=1)
```

## Detection

The ONNX parser now includes diagnostic logging (as of this fix) that will warn when this configuration is detected:

```
WARNING: Detected non-overlapping convolution with large kernel size (stride == kernel_size >= 14).
This configuration may produce inaccurate results in some TensorRT versions.
Kernel size: [14, 14], Stride: [14, 14].
Consider using an alternative implementation if accuracy issues are observed.
See GitHub issue #4678 for more details.
```

## Testing

A comprehensive test suite is provided in `test_conv_stride_kernel_equal.py` that tests various configurations of non-overlapping convolutions.

To run the tests:

```bash
python test_conv_stride_kernel_equal.py
```

## Reproduction

To reproduce the original issue:

```bash
python test_conv_issue.py
```

This will create a Conv2D model with kernel_size=stride=[14,14], export it to ONNX, run it through TensorRT, and compare the results with ONNX Runtime.

## Status

- **Reported:** GitHub Issue #4678
- **Affected Versions:** TensorRT 10.14.1.48 (and potentially earlier)
- **Fix Status:** Under investigation by NVIDIA
- **Workaround Available:** Yes (see above)

## References

- GitHub Issue: https://github.com/NVIDIA/TensorRT/issues/4678
- ONNX Conv Operator Spec: https://github.com/onnx/onnx/blob/master/docs/Operators.md#Conv
- TensorRT Developer Guide: https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/

## Related Issues

- Similar issues may affect other operations with stride == kernel_size
- Pooling operations with large kernel sizes may have similar issues

## Recommendations

1. **For Development:** Use the workarounds provided above
2. **For Production:** Test thoroughly with your specific input dimensions
3. **For New Models:** Avoid using very large kernel sizes with stride == kernel_size
4. **For Existing Models:** Consider retraining with alternative architectures

## Contact

For questions or additional information:
- Open an issue on the TensorRT GitHub repository
- Contact NVIDIA Developer Support
- Join the TensorRT community forums
