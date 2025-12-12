# Safe FP16 Conversion Tool for TensorRT

## Overview

This tool addresses GitHub Issue #4662: "Is there any way to make safe TRT FP16 conversion according to the PyTorch AMP training process?"

When converting ONNX FP32 models (trained with PyTorch Automatic Mixed Precision) to TensorRT FP16 engines, numerical overflow can occur during inference. This tool helps identify which layers should remain in FP32 precision to maintain numerical stability while still benefiting from FP16 acceleration.

## Problem Statement

- **Issue**: After converting an ONNX FP32 model to TensorRT FP16, numerical overflow occurs during inference
- **Root Cause**: PyTorch AMP training keeps certain operations in FP32 for numerical stability, but naive FP16 conversion in TensorRT converts all layers to FP16
- **Challenge**: Manually keeping classical layers (Softmax, LayerNorm, Sigmoid) in FP32 didn't resolve the issue

## Solution Approach

This tool provides a systematic approach to:

1. **Analyze ONNX Model**: Extract operator types and identify numerically sensitive operations
2. **Map PyTorch AMP Behavior**: Identify which operations PyTorch AMP typically keeps in FP32
3. **Generate Precision Configuration**: Create a layer-wise precision configuration for TensorRT
4. **Build Safe FP16 Engine**: Build TensorRT engine with selective FP32 precision for sensitive layers

## Key Features

- **Automatic Layer Analysis**: Scans ONNX model to identify all layer types
- **AMP-Aware Precision Mapping**: Uses PyTorch AMP's default behavior to determine safe FP16 layers
- **Flexible Configuration**: Allows manual override of layer precision decisions
- **TensorRT Integration**: Seamlessly integrates with TensorRT builder API
- **Validation Support**: Provides tools to compare FP32 vs FP16 outputs

## Installation

```bash
# Navigate to the tool directory
cd /path/to/TensorRT/tools/safe_fp16_conversion

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### Step 1: Analyze Your ONNX Model

```bash
python analyze_onnx_model.py \
    --model path/to/your/model.onnx \
    --output precision_config.json
```

This generates a JSON file with recommended precision settings for each layer.

### Step 2: Build TensorRT Engine with Precision Control

```bash
python build_safe_fp16_engine.py \
    --model path/to/your/model.onnx \
    --precision-config precision_config.json \
    --output model_fp16_safe.engine
```

### Step 3: Validate the Engine

```bash
python validate_engine.py \
    --fp32-model path/to/your/model.onnx \
    --fp16-engine model_fp16_safe.engine \
    --test-data path/to/test_data.npy
```

## Detailed Usage

### 1. ONNX Model Analysis

The `analyze_onnx_model.py` script analyzes your ONNX model and generates a precision configuration:

```python
python analyze_onnx_model.py \
    --model model.onnx \
    --output precision_config.json \
    --amp-mode conservative  # Options: conservative, balanced, aggressive
```

**AMP Modes:**
- `conservative`: Keeps more layers in FP32 (safest, slower)
- `balanced`: Default PyTorch AMP behavior (recommended)
- `aggressive`: Converts more layers to FP16 (fastest, may have accuracy issues)

### 2. Custom Precision Configuration

You can manually edit the generated `precision_config.json`:

```json
{
  "default_precision": "fp16",
  "layer_precisions": {
    "Softmax_10": "fp32",
    "LayerNormalization_15": "fp32",
    "Reduce_20": "fp32"
  },
  "operator_type_rules": {
    "Softmax": "fp32",
    "LayerNormalization": "fp32",
    "ReduceSum": "fp32",
    "ReduceMean": "fp32",
    "Exp": "fp32",
    "Log": "fp32",
    "Pow": "fp32"
  }
}
```

### 3. Building the Engine

```python
python build_safe_fp16_engine.py \
    --model model.onnx \
    --precision-config precision_config.json \
    --output model_safe_fp16.engine \
    --workspace 4096  # Workspace size in MB
```

### 4. Advanced Options

**Iterative Precision Debugging:**

If you still encounter accuracy issues, use the iterative debugging mode:

```bash
python debug_precision.py \
    --model model.onnx \
    --reference-output reference.npy \
    --test-input test_input.npy \
    --mode bisect  # Binary search for problematic layers
```

This will automatically identify which additional layers need FP32 precision.

## PyTorch AMP to TensorRT Mapping

### Operations Typically Kept in FP32 by PyTorch AMP

The following operations are typically kept in FP32 by PyTorch AMP for numerical stability:

1. **Normalization Operations**:
   - LayerNorm / BatchNorm / InstanceNorm / GroupNorm
   - Softmax / LogSoftmax

2. **Reduction Operations**:
   - ReduceSum / ReduceMean / ReduceMax / ReduceMin
   - Global pooling operations

3. **Mathematical Operations**:
   - Exp / Log / Sqrt / Pow
   - Reciprocal / Div (when denominator is small)

4. **Loss-Related Operations**:
   - CrossEntropy / NLLLoss
   - MSE / L1Loss

5. **Attention Mechanisms**:
   - Softmax in attention
   - Score normalization

### Operations Safe for FP16

The following operations are generally safe for FP16:

1. **Convolution and Linear Layers**:
   - Conv1d / Conv2d / Conv3d
   - Linear / Gemm / MatMul

2. **Activation Functions**:
   - ReLU / LeakyReLU / PReLU
   - GELU / SiLU / Swish
   - Sigmoid / Tanh (when not used in critical paths)

3. **Pooling Operations**:
   - MaxPool / AvgPool
   - AdaptiveAvgPool

4. **Element-wise Operations**:
   - Add / Sub / Mul
   - Clip / Pad

## Best Practices

1. **Start Conservative**: Begin with the `conservative` AMP mode and gradually move to `balanced` or `aggressive`

2. **Validate Thoroughly**: Always validate FP16 engine outputs against FP32 baseline with representative test data

3. **Monitor Numerical Ranges**: Use the validation tool to check for:
   - NaN or Inf values
   - Excessive output differences (>1% relative error)
   - Activation saturation

4. **Layer-Specific Tuning**: If specific layers cause issues:
   ```python
   # Add to precision_config.json
   "layer_precisions": {
       "problematic_layer_name": "fp32"
   }
   ```

5. **Use Precision Constraints**: Enable TensorRT's precision constraint flags:
   ```python
   config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
   ```

6. **Consider Mixed Precision Patterns**:
   - Keep normalization layers in FP32
   - Keep reduction operations in FP32
   - Keep exponential/logarithmic operations in FP32
   - Allow convolutions and linear layers in FP16

## Troubleshooting

### Issue: Still Getting NaN/Inf After Applying Recommended Settings

**Solution**: Use iterative debugging mode:
```bash
python debug_precision.py --model model.onnx --mode bisect
```

### Issue: Performance Not Improved with FP16

**Solution**: Check if too many layers are in FP32:
```bash
python analyze_onnx_model.py --model model.onnx --amp-mode aggressive
```

### Issue: Accuracy Degradation Without Overflow

**Solution**: This might be quantization error, not overflow. Consider:
- Using higher precision for critical layers
- Adjusting input/output scales
- Using INT8 quantization with calibration instead

## Examples

See the `examples/` directory for complete workflows:

- `examples/bert_fp16_conversion.py`: BERT model conversion
- `examples/resnet_fp16_conversion.py`: ResNet model conversion
- `examples/custom_model_fp16.py`: Custom model with manual precision control

## API Reference

### analyze_onnx_model.py

```
Arguments:
  --model PATH              Path to ONNX model
  --output PATH            Output JSON configuration file
  --amp-mode MODE          AMP mode: conservative, balanced, aggressive
  --verbose                Enable verbose logging
```

### build_safe_fp16_engine.py

```
Arguments:
  --model PATH              Path to ONNX model
  --precision-config PATH   Path to precision configuration JSON
  --output PATH            Output TensorRT engine file
  --workspace SIZE         Workspace size in MB (default: 4096)
  --verbose                Enable verbose logging
```

### validate_engine.py

```
Arguments:
  --fp32-model PATH        Path to FP32 ONNX model
  --fp16-engine PATH       Path to FP16 TensorRT engine
  --test-data PATH         Path to test input data (.npy)
  --tolerance FLOAT        Relative error tolerance (default: 0.01)
```

## Contributing

Contributions are welcome! Please see the main TensorRT CONTRIBUTING.md for guidelines.

## License

Apache License 2.0 - See LICENSE file for details.

## References

- [PyTorch Automatic Mixed Precision](https://pytorch.org/docs/stable/amp.html)
- [TensorRT Developer Guide - Mixed Precision](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#mixed-precision)
- [TensorRT Layer Precision API](https://docs.nvidia.com/deeplearning/tensorrt/api/c_api/classnvinfer1_1_1_i_layer.html#a84f0bc6222e323c5e1f8e4e9e7e1e3e3)
- [GitHub Issue #4662](https://github.com/NVIDIA/TensorRT/issues/4662)
