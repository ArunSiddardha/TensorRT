# Issue #4658: ONNX to Engine Failure with Quantized ConvTranspose in TensorRT 10.8.0

## Problem Summary

TensorRT 10.8.0 fails to build an engine from an ONNX model containing quantized ConvTranspose (transposed convolution) operations. The build process encounters multiple assertion failures and ultimately fails with:

```
Error[10]: Internal Error (Could not find any implementation for node 
dec_layers.0.upsample.conv_trans.weight + /upsample/conv_trans/_weight_quantizer/QuantizeLinear + /upsample/conv_trans/ConvTranspose.)
```

## Root Cause Analysis

### 1. **Quantized ConvTranspose Support Limitation**
TensorRT has limited support for quantized transposed convolution operations, particularly when:
- QuantizeLinear operations are fused with ConvTranspose weights
- The model uses Quantization-Aware Training (QAT) with explicit quantization nodes
- Grouped convolutions are involved (groups > 1)

### 2. **Assertion Failures**
The errors show two types of assertion failures:
- `Assertion vol == 1 failed` (36 occurrences)
- `Assertion vol == GK failed` (30 occurrences)

These assertions occur during tactic selection when TensorRT tries to find an optimal implementation for the quantized ConvTranspose layer. The volume calculations fail because TensorRT's internal kernels expect specific tensor shapes that don't match the quantized weight tensors.

### 3. **Historical Context**
This is a long-standing limitation in TensorRT:
- Issue #1934: Grouped quantized transposed convolution rejected
- Issue #751: Building TensorRT 8 engine from ONNX quantized model fails
- Issue #1694: Deconvolution in INT8 mode gives wrong results

## Technical Details

### Model Architecture
- **Model**: DPUNet (U-Net variant with quantization)
- **Problematic Layer**: `dec_layers.0.upsample.conv_trans`
- **Operation Chain**: Weight → QuantizeLinear → ConvTranspose
- **ONNX Opset**: 17
- **PyTorch Version**: 2.5.1

### Environment
- **TensorRT**: 10.8.0
- **CUDA**: 12.8
- **cuDNN**: 8.6.5
- **GPU**: RTX 3060 Ti (Compute Capability 8.6)
- **OS**: Windows 11

## Proposed Solutions

### Solution 1: Skip Quantization for ConvTranspose Layers (Recommended)

Modify the ONNX parser to detect and handle quantized ConvTranspose operations by:
1. Detecting the pattern: `QuantizeLinear → ConvTranspose`
2. Bypassing the QuantizeLinear node for ConvTranspose weights
3. Using FP32/FP16 weights for ConvTranspose while keeping other layers quantized

**Implementation**: Add special handling in `onnxOpImporters.cpp` for the ConvTranspose importer to detect and skip quantization nodes.

### Solution 2: Add Workaround Documentation

Document the limitation and provide clear guidance to users:
1. Exclude ConvTranspose layers from quantization during model export
2. Use alternative upsampling methods (Upsample + Conv instead of ConvTranspose)
3. Apply Post-Training Quantization (PTQ) instead of QAT for these layers

### Solution 3: Implement Custom Plugin (Advanced)

Create a custom TensorRT plugin that handles quantized ConvTranspose operations:
1. Implement IPluginV3 interface for quantized transposed convolution
2. Register the plugin with TensorRT
3. Modify the ONNX parser to use the plugin when detecting this pattern

## Recommended Workarounds for Users

### Workaround 1: Modify PyTorch Model Export
```python
import torch
from pytorch_quantization import nn as quant_nn

# During model definition, exclude ConvTranspose from quantization
class DPUNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Use regular ConvTranspose2d instead of QuantConvTranspose2d
        self.upsample = nn.ConvTranspose2d(...)  # Not quantized
        # Other layers can still be quantized
        self.conv = quant_nn.QuantConv2d(...)
```

### Workaround 2: Use Alternative Upsampling
```python
# Replace ConvTranspose with Upsample + Conv
self.upsample = nn.Sequential(
    nn.Upsample(scale_factor=2, mode='nearest'),
    quant_nn.QuantConv2d(...)  # This can be quantized
)
```

### Workaround 3: Post-Process ONNX Model
```python
import onnx
from onnx import helper

# Load the model
model = onnx.load("model_quan.onnx")

# Remove QuantizeLinear nodes before ConvTranspose
# This requires graph manipulation to bypass quantization
# (Implementation details omitted for brevity)

onnx.save(model, "model_fixed.onnx")
```

### Workaround 4: Use Mixed Precision
```bash
# Export with FP16 for ConvTranspose, INT8 for other layers
trtexec --onnx=model.onnx \
        --fp16 \
        --int8 \
        --layerPrecisions=conv_trans:fp16 \
        --saveEngine=engine.trt
```

## Implementation Plan

### Phase 1: Quick Fix (Parser-Level Workaround)
1. Modify `ConvTranspose` importer in `onnxOpImporters.cpp`
2. Add detection for preceding `QuantizeLinear` nodes
3. Skip quantization and use FP32/FP16 weights
4. Log warning to user about the limitation

### Phase 2: Documentation Update
1. Update `docs/operators.md` to document the limitation
2. Add FAQ entry explaining the issue and workarounds
3. Update CHANGELOG.md with the fix

### Phase 3: Long-Term Solution (Future Release)
1. Implement proper INT8 support for ConvTranspose in TensorRT core
2. Add kernel implementations for quantized transposed convolution
3. Update tactic selection to handle quantized ConvTranspose

## Testing Strategy

### Test Cases
1. **Basic Quantized ConvTranspose**: Simple model with QuantizeLinear → ConvTranspose
2. **Grouped ConvTranspose**: Test with groups > 1
3. **Mixed Precision**: ConvTranspose in FP16, other layers in INT8
4. **U-Net Architecture**: Full encoder-decoder with quantization
5. **Various Kernel Sizes**: Test 2x2, 3x3, 4x4 kernels
6. **Different Strides**: Test stride=1, stride=2, stride=4

### Validation
1. Verify engine builds successfully
2. Compare output accuracy with ONNX Runtime
3. Measure performance impact of FP16 ConvTranspose
4. Test on multiple GPU architectures (Ampere, Ada, Hopper)

## References

- [TensorRT Issue #1934](https://github.com/NVIDIA/TensorRT/issues/1934): Grouped Quantized Transposed Conv
- [TensorRT Issue #751](https://github.com/onnx/onnx-tensorrt/issues/751): Building TensorRT 8 engine from ONNX quantized model fails
- [TensorRT Issue #1694](https://github.com/NVIDIA/TensorRT/issues/1694): Deconvolution in INT8 mode gives wrong result
- [ONNX ConvTranspose Spec](https://github.com/onnx/onnx/blob/master/docs/Operators.md#ConvTranspose)
- [TensorRT Quantization Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#working-with-int8)

## Status

- **Issue Opened**: December 4, 2025
- **Severity**: High (blocks model deployment)
- **Priority**: High (affects quantized models)
- **Target Release**: TensorRT 10.15 or 11.0
