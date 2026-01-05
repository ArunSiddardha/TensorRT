# GitHub Issue #4658 Fix: Quantized ConvTranspose Support in TensorRT

## Summary

This fix addresses the issue where TensorRT 10.8.0 (and other versions) fails to build engines from ONNX models containing quantized ConvTranspose (deconvolution) layers, resulting in errors like:

```
Error[9]: Skipping tactic ... due to exception Assertion vol == 1 failed.
Error[10]: Could not find any implementation for node ...
```

## Changes Made

### 1. Enhanced Error Detection (`parsers/onnx/onnxOpImporters.cpp`)

Added validation in the `ConvTranspose` importer to detect and warn about quantized inputs:

- **Early Warning**: Detects when ConvTranspose receives quantized inputs (INT8, INT4, FP8, UINT8)
- **Grouped Convolution Check**: Specifically identifies grouped quantized ConvTranspose which is completely unsupported
- **Actionable Messages**: Provides clear workarounds and references to related GitHub issues

**Code Changes:**
- Lines ~1007-1019: Added quantized input type detection with LOG_WARNING
- Lines ~1063-1074: Added grouped quantized ConvTranspose detection with LOG_ERROR

### 2. User-Facing Tools

#### Python Fix Script (`tools/fix_quantized_convtranspose.py`)

A utility script to automatically fix ONNX models by removing Q/DQ nodes around ConvTranspose layers.

**Features:**
- Analyze models to identify quantized ConvTranspose patterns
- Automatically remove QuantizeLinear/DequantizeLinear nodes around ConvTranspose
- Validate fixed models
- Verbose output for debugging

**Usage:**
```bash
# Analyze a model
python tools/fix_quantized_convtranspose.py model.onnx --analyze

# Fix a model
python tools/fix_quantized_convtranspose.py input.onnx output.onnx

# Fix with verbose output
python tools/fix_quantized_convtranspose.py input.onnx output.onnx --verbose
```

**Requirements:**
```bash
pip install onnx onnx-graphsurgeon
```

### 3. Documentation

- **ISSUE_4658_FIX.md**: Comprehensive documentation of the issue, root causes, and solutions
- **test_quantized_convtranspose.cpp**: Test case demonstrating the validation logic

## Problem Description

### Root Cause

TensorRT has limited kernel implementations for quantized transposed convolution operations. When the ONNX parser encounters a ConvTranspose layer with quantized inputs (from QuantizeLinear nodes), TensorRT attempts to find a suitable kernel but fails because:

1. **Quantized ConvTranspose kernels are incomplete**: Not all combinations of parameters are supported
2. **Grouped quantized ConvTranspose is unsupported**: Any grouped transposed convolution with quantization will fail
3. **Fusion limitations**: The Q/DQ fusion with ConvTranspose doesn't work reliably

### Affected Scenarios

1. Models exported from PyTorch with `pytorch-quantization` that include ConvTranspose layers
2. Post-training quantization (PTQ) applied to models with upsampling via ConvTranspose
3. Quantization-aware training (QAT) models with decoder/upsampling paths
4. Any model with explicit Q/DQ nodes around ConvTranspose operations

## Solutions and Workarounds

### Solution 1: Remove Quantization from ConvTranspose (Recommended)

Use the provided Python script to automatically remove Q/DQ nodes:

```bash
python tools/fix_quantized_convtranspose.py model.onnx fixed_model.onnx
```

Or manually edit the ONNX graph using ONNX GraphSurgeon:

```python
import onnx
import onnx_graphsurgeon as gs

model = onnx.load("model.onnx")
graph = gs.import_onnx(model)

# Find and remove Q/DQ nodes around ConvTranspose
for node in graph.nodes:
    if node.op == "ConvTranspose":
        # Remove QuantizeLinear before ConvTranspose
        if node.inputs[0].inputs[0].op == "QuantizeLinear":
            q_node = node.inputs[0].inputs[0]
            node.inputs[0] = q_node.inputs[0]
        
        # Remove DequantizeLinear after ConvTranspose
        if node.outputs[0].outputs[0].op == "DequantizeLinear":
            dq_node = node.outputs[0].outputs[0]
            for consumer in dq_node.outputs[0].outputs:
                consumer.inputs[0] = node.outputs[0]

graph.cleanup()
fixed_model = gs.export_onnx(graph)
onnx.save(fixed_model, "fixed_model.onnx")
```

### Solution 2: Selective Quantization During Training

Exclude ConvTranspose layers from quantization during QAT:

```python
from pytorch_quantization import nn as quant_nn

# Disable quantization for ConvTranspose layers
quant_nn.QuantConvTranspose2d.set_default_quant_desc_input(None)
quant_nn.QuantConvTranspose2d.set_default_quant_desc_weight(None)

# Or use regular ConvTranspose instead of QuantConvTranspose
model.decoder.upsample = nn.ConvTranspose2d(...)  # Not quantized
```

### Solution 3: Replace ConvTranspose with Alternatives

Replace transposed convolutions with supported upsampling methods:

```python
# Instead of ConvTranspose
nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)

# Option 1: Upsample + Conv
nn.Sequential(
    nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
    nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
)

# Option 2: PixelShuffle
nn.Sequential(
    nn.Conv2d(in_channels, out_channels * 4, kernel_size=3, padding=1),
    nn.PixelShuffle(upscale_factor=2)
)

# Option 3: Resize + Conv (ONNX)
# Use Resize operator followed by Conv in ONNX graph
```

### Solution 4: Mixed Precision

Keep ConvTranspose in FP16/FP32 while quantizing other layers:

```python
# During model export, specify per-layer precision
# This requires custom export logic to mark ConvTranspose as FP16/FP32
```

## Testing the Fix

### Build TensorRT OSS with the Fix

```bash
cd /path/to/TensorRT
git submodule update --init --recursive

mkdir -p build && cd build
cmake .. -DTRT_LIB_DIR=/path/to/TensorRT-10.x.x -DTRT_OUT_DIR=`pwd`/out
make -j$(nproc)
```

### Test with Your Model

```bash
# Before fix - will show generic error
trtexec --onnx=model_with_quantized_convtranspose.onnx --saveEngine=engine.trt

# After fix - will show helpful warning
trtexec --onnx=model_with_quantized_convtranspose.onnx --saveEngine=engine.trt
# Output will include:
# [W] ConvTranspose layer 'decoder/upsample' has quantized input type INT8.
#     Quantized ConvTranspose operations have limited support...

# With fixed model - should succeed
python tools/fix_quantized_convtranspose.py model.onnx fixed_model.onnx
trtexec --onnx=fixed_model.onnx --saveEngine=engine.trt --fp16
```

### Run Test Suite

```bash
# Compile and run the test
cd parsers/onnx
g++ -std=c++14 -DBUILD_STANDALONE_TEST test_quantized_convtranspose.cpp -o test_quantized_convtranspose -I../../include
./test_quantized_convtranspose
```

## Impact

### Benefits

1. **Early Detection**: Users get clear warnings during ONNX parsing instead of cryptic errors during engine build
2. **Actionable Guidance**: Error messages include specific workarounds and references
3. **Automated Fix**: Python script automates the most common fix
4. **Better Debugging**: Identifies grouped quantized ConvTranspose which is completely unsupported

### Limitations

This fix provides **detection and guidance** but does not add full support for quantized ConvTranspose operations. Full support would require:

1. New TensorRT kernel implementations for quantized transposed convolutions
2. Updates to the tactic selection logic
3. Support for all parameter combinations (groups, strides, padding, etc.)

These changes are beyond the scope of the ONNX parser and require core TensorRT engine modifications.

## Related Issues

- [#1934](https://github.com/NVIDIA/TensorRT/issues/1934): Grouped Quantized Transposed Conv is rejected
- [#1519](https://github.com/NVIDIA/TensorRT/issues/1519): Building engine from ONNX quantized model fails
- [#4028](https://github.com/NVIDIA/TensorRT/issues/4028): Assertion vol == 1 failed errors
- [#3129](https://github.com/NVIDIA/TensorRT/issues/3129): pytorch_quantization fails with ConvTranspose2d
- [onnx-tensorrt#751](https://github.com/onnx/onnx-tensorrt/issues/751): Quantized model conversion failures

## Contributing

If you encounter issues with this fix or have suggestions for improvements:

1. Test with your specific model and report results
2. Provide ONNX model samples that demonstrate the issue
3. Suggest additional workarounds or detection patterns
4. Contribute kernel implementations for quantized ConvTranspose (core TensorRT)

## License

This fix is provided under the same Apache 2.0 license as TensorRT OSS.

## Support

For questions or issues:
- Open a GitHub issue with the `quantization` and `onnx-parser` labels
- Include your TensorRT version, CUDA version, and GPU model
- Attach a minimal ONNX model that reproduces the issue
- Describe your quantization workflow (QAT/PTQ, framework, etc.)
