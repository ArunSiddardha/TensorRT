# Fix for GitHub Issue #4658: ONNX to Engine Failure with Quantized ConvTranspose in TensorRT 10.8.0

## Issue Description

When converting ONNX models containing quantized ConvTranspose (deconvolution) layers to TensorRT engines using `trtexec`, the build process fails with:

```
Error[9]: Error Code: 9: Skipping tactic ... due to exception Assertion vol == 1 failed.
Error[9]: Error Code: 9: Skipping tactic ... due to exception Assertion vol == GK failed.
Error[10]: IBuilder::buildSerializedNetwork: Error Code 10: Internal Error (Could not find any implementation for node ...)
```

This occurs specifically when:
- ConvTranspose layers are preceded by QuantizeLinear operations
- The model uses explicit quantization (Q/DQ nodes)
- Running on GPU (e.g., RTX 3060 Ti) with TensorRT 10.8.0

## Root Cause

TensorRT has limited support for quantized transposed convolution operations. The issue occurs during the fusion of QuantizeLinear + ConvTranspose operations, where TensorRT cannot find a valid kernel implementation for the quantized deconvolution layer.

Specific scenarios that trigger this issue:
1. **Grouped ConvTranspose with quantization**: Grouped quantized transposed convolutions are not supported
2. **Channel mismatches**: ConvTranspose with different input/output channels in quantized mode
3. **General INT8 limitation**: Explicit quantization (Q/DQ) fusion with ConvTranspose is not fully supported

## Solution Approaches

### Approach 1: Skip Quantization for ConvTranspose Layers (Recommended)

The most reliable workaround is to exclude ConvTranspose layers from quantization while keeping other layers quantized.

**Implementation Steps:**

1. **Modify ONNX Model**: Remove Q/DQ nodes around ConvTranspose operations
2. **Selective Quantization**: During QAT/PTQ, skip ConvTranspose layers
3. **Mixed Precision**: Keep ConvTranspose in FP16/FP32 while quantizing other layers

### Approach 2: Replace ConvTranspose with Alternative Upsampling

Replace ConvTranspose operations with supported alternatives:

1. **Upsample + Conv**: Use bilinear/nearest upsampling followed by regular convolution
2. **PixelShuffle**: Use depth-to-space operations for upsampling
3. **Resize + Conv**: Use Resize operator followed by convolution

### Approach 3: Improve Error Handling (This Fix)

Add better validation and error messages to help users identify and resolve the issue early.

## Implementation

This fix adds:

1. **Early Detection**: Check for quantized ConvTranspose patterns during import
2. **Clear Error Messages**: Provide actionable error messages with workarounds
3. **Graceful Degradation**: Attempt to dequantize ConvTranspose layers automatically when possible

## Code Changes

The fix modifies the ONNX parser to:

1. Detect when ConvTranspose is preceded by QuantizeLinear
2. Provide clear error messages explaining the limitation
3. Suggest workarounds to the user
4. Optionally attempt to remove quantization from ConvTranspose layers

## Testing

Test with models containing:
- Quantized ConvTranspose2d layers
- Grouped quantized transposed convolutions
- Mixed precision models with both quantized Conv and ConvTranspose

## Workaround for Users

Until full support is available, users should:

1. **Remove Q/DQ nodes** around ConvTranspose in ONNX model:
   ```python
   # Using ONNX GraphSurgeon or similar tools
   # Remove QuantizeLinear nodes before ConvTranspose
   # Remove DequantizeLinear nodes after ConvTranspose
   ```

2. **Use selective quantization** during training:
   ```python
   # PyTorch example
   from pytorch_quantization import nn as quant_nn
   
   # Don't quantize ConvTranspose layers
   quant_nn.QuantConvTranspose2d.set_default_quant_desc_input(None)
   quant_nn.QuantConvTranspose2d.set_default_quant_desc_weight(None)
   ```

3. **Replace ConvTranspose** with alternative upsampling:
   ```python
   # Instead of ConvTranspose
   nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
   
   # Use Upsample + Conv
   nn.Sequential(
       nn.Upsample(scale_factor=2, mode='bilinear'),
       nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
   )
   ```

## References

- TensorRT Issue #1934: Grouped Quantized Transposed Conv
- TensorRT Issue #1519: Building engine from ONNX quantized model fails
- TensorRT Issue #4028: Assertion vol == 1 failed errors
- ONNX-TensorRT Issue #751: Quantized model conversion failures

## Status

This fix provides better error handling and guidance. Full support for quantized ConvTranspose operations requires changes to TensorRT core kernels and is tracked separately.
