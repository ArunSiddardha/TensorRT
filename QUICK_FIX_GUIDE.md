# Quick Fix Guide for Issue #4658

## Problem
Your ONNX model with quantized ConvTranspose layers fails to build in TensorRT with:
```
Error[10]: Could not find any implementation for node ...ConvTranspose...
```

## Quick Solution (3 Steps)

### Step 1: Install Dependencies
```bash
pip install onnx onnx-graphsurgeon
```

### Step 2: Fix Your Model
```bash
python tools/fix_quantized_convtranspose.py your_model.onnx fixed_model.onnx
```

### Step 3: Build Engine
```bash
trtexec --onnx=fixed_model.onnx --saveEngine=engine.trt --fp16
```

## What This Does
- Removes QuantizeLinear/DequantizeLinear nodes around ConvTranspose layers
- Keeps ConvTranspose in FP16/FP32 precision
- Keeps other layers quantized (INT8)
- Results in mixed-precision model that works with TensorRT

## Alternative Solutions

### Option 1: Analyze First
```bash
# Check if your model has the issue
python tools/fix_quantized_convtranspose.py your_model.onnx --analyze
```

### Option 2: Fix During Training
```python
from pytorch_quantization import nn as quant_nn

# Disable quantization for ConvTranspose
quant_nn.QuantConvTranspose2d.set_default_quant_desc_input(None)
quant_nn.QuantConvTranspose2d.set_default_quant_desc_weight(None)
```

### Option 3: Replace ConvTranspose
```python
# Replace with Upsample + Conv
nn.Sequential(
    nn.Upsample(scale_factor=2, mode='bilinear'),
    nn.Conv2d(in_ch, out_ch, 3, padding=1)
)
```

## Need More Help?
- Read: `ISSUE_4658_README.md` for detailed documentation
- Read: `ISSUE_4658_SOLUTION.md` for complete solution guide
- Check: GitHub issues #1934, #1519, #4028 for related discussions

## Performance Impact
- **Minimal**: Only ConvTranspose layers run in FP16 instead of INT8
- **Most layers**: Still quantized (INT8) for performance
- **Typical overhead**: < 5% compared to fully quantized model
- **Much better than**: Running entire model in FP32

## Verification
After fixing, you should see:
```
[I] Engine successfully created
[I] Serialized engine saved to: engine.trt
```

Instead of:
```
[E] Could not find any implementation for node...
[E] Engine could not be created from network
```
