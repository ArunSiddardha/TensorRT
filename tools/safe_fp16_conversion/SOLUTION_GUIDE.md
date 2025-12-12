# Solution Guide for GitHub Issue #4662

## Issue Summary

**Problem**: After converting an ONNX FP32 model (trained with PyTorch AMP) to TensorRT FP16, numerical overflow occurs during inference. The FP32 ONNX model works correctly, but naive FP16 conversion causes issues.

**Root Cause**: PyTorch's Automatic Mixed Precision (AMP) training keeps certain operations in FP32 for numerical stability. When converting to TensorRT FP16 without considering this, all operations are converted to FP16, leading to overflow in numerically sensitive layers.

## Solution Overview

This tool provides a systematic approach to identify and preserve FP32 precision for numerically sensitive operations during TensorRT FP16 conversion, based on PyTorch AMP's behavior.

## Technical Background

### PyTorch AMP Behavior

PyTorch AMP automatically determines which operations should run in FP32 vs FP16:

**FP32 Operations (for numerical stability)**:
- Normalization: BatchNorm, LayerNorm, InstanceNorm, GroupNorm
- Softmax and LogSoftmax
- Reductions: ReduceSum, ReduceMean, ReduceMax, etc.
- Mathematical: Exp, Log, Sqrt, Pow, Reciprocal
- Loss functions: CrossEntropy, NLLLoss, MSE

**FP16 Operations (safe for acceleration)**:
- Convolutions and Linear layers
- Activation functions: ReLU, GELU, SiLU, etc.
- Pooling operations
- Element-wise operations: Add, Sub, Mul

### Why Manual Layer Selection Failed

Simply keeping classical layers (Softmax, LayerNorm, Sigmoid) in FP32 may not be sufficient because:

1. **Context Matters**: Some operations (like Sigmoid) are safe in FP16 in certain contexts but not others
2. **Accumulation Effects**: Reduction operations can accumulate errors even if individual values are in range
3. **Model-Specific Patterns**: Different models have different numerical characteristics
4. **Intermediate Tensors**: Output tensor types must also be set to FP32, not just layer precision

## Solution Architecture

### 1. ONNX Model Analysis (`analyze_onnx_model.py`)

**Purpose**: Analyze ONNX model and generate precision configuration based on PyTorch AMP rules.

**Key Features**:
- Scans all operations in the ONNX graph
- Categorizes operations based on PyTorch AMP behavior
- Generates layer-specific precision recommendations
- Supports three modes: conservative, balanced, aggressive

**Algorithm**:
```python
for each layer in model:
    if layer.op_type in AMP_FP32_OPS:
        precision = FP32  # Known numerically sensitive
    elif layer.op_type in AMP_FP16_OPS:
        precision = FP16  # Known safe for FP16
    elif layer.op_type in AMP_CONDITIONAL_OPS:
        precision = FP32 if mode != aggressive else FP16
    else:
        precision = FP32  # Unknown ops default to safe
```

### 2. TensorRT Engine Builder (`build_safe_fp16_engine.py`)

**Purpose**: Build TensorRT engine with layer-specific precision constraints.

**Key Features**:
- Parses ONNX model using TensorRT ONNX parser
- Applies precision constraints to each layer
- Sets both layer precision AND output tensor types
- Uses `PREFER_PRECISION_CONSTRAINTS` flag

**Critical Implementation Details**:

```python
# For each FP32 layer:
layer.precision = trt.float32

# IMPORTANT: Also set output types
for output_idx in range(layer.num_outputs):
    output_tensor = layer.get_output(output_idx)
    if output_tensor.is_execution_tensor:
        layer.set_output_type(output_idx, trt.float32)

# Enable precision constraints
config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
```

**Why Both Are Needed**:
- `layer.precision`: Controls computation precision
- `layer.set_output_type()`: Controls intermediate tensor storage precision
- Without setting output types, intermediate results may be stored in FP16 even if computed in FP32

### 3. Validation Tool (`validate_engine.py`)

**Purpose**: Compare FP16 engine outputs with FP32 baseline to verify numerical stability.

**Metrics**:
- NaN/Inf detection
- Maximum absolute difference
- Mean absolute difference  
- Maximum relative error
- Mean relative error

## Usage Workflow

### Step 1: Analyze Your Model

```bash
python analyze_onnx_model.py \
    --model your_model.onnx \
    --output precision_config.json \
    --amp-mode balanced \
    --verbose
```

**Output**: `precision_config.json` containing:
- Layer-specific precision recommendations
- Operator type rules
- Statistics (FP32/FP16 layer counts)
- Warnings for conditional operations

### Step 2: Review and Customize Configuration

Edit `precision_config.json` if needed:

```json
{
  "layer_precisions": {
    "specific_layer_name": {
      "precision": "fp32",
      "op_type": "Softmax",
      "reason": "Numerical stability"
    }
  },
  "operator_type_rules": {
    "Softmax": {"precision": "fp32", "reason": "..."},
    "Conv": {"precision": "fp16", "reason": "..."}
  }
}
```

### Step 3: Build TensorRT Engine

```bash
python build_safe_fp16_engine.py \
    --model your_model.onnx \
    --precision-config precision_config.json \
    --output model_fp16_safe.engine \
    --workspace 4096 \
    --verbose
```

### Step 4: Validate (Optional but Recommended)

```bash
python validate_engine.py \
    --fp32-model your_model.onnx \
    --fp16-engine model_fp16_safe.engine \
    --test-data test_input.npy \
    --tolerance 0.01
```

### Quick Workflow (All Steps)

```bash
python example_workflow.py \
    --model your_model.onnx \
    --amp-mode balanced \
    --output-dir ./output \
    --verbose
```

## AMP Modes Explained

### Conservative Mode
- **Use When**: Maximum accuracy is critical, performance is secondary
- **Behavior**: Keeps more layers in FP32, including conditional operations
- **Trade-off**: Slower but safest

### Balanced Mode (Recommended)
- **Use When**: Good balance between accuracy and performance needed
- **Behavior**: Follows PyTorch AMP defaults closely
- **Trade-off**: Good accuracy with significant speedup

### Aggressive Mode
- **Use When**: Maximum performance needed, can tolerate some accuracy loss
- **Behavior**: Converts more layers to FP16, including some conditional ops
- **Trade-off**: Fastest but may have accuracy issues

## Troubleshooting

### Issue: Still Getting NaN/Inf After Conversion

**Diagnosis**:
```bash
python validate_engine.py --fp32-model model.onnx --fp16-engine model.engine --test-data input.npy
```

**Solutions**:
1. Try conservative mode:
   ```bash
   python analyze_onnx_model.py --model model.onnx --amp-mode conservative -o config.json
   ```

2. Manually add problematic layers to config:
   ```json
   "layer_precisions": {
       "problematic_layer_42": {
           "precision": "fp32",
           "op_type": "Mul",
           "reason": "Manual override - causes overflow"
       }
   }
   ```

3. Check for extreme value ranges in your model

### Issue: No Performance Improvement

**Diagnosis**: Too many layers in FP32

**Solution**:
```bash
# Check statistics in config
cat precision_config.json | grep "fp32_layers"

# Try aggressive mode
python analyze_onnx_model.py --model model.onnx --amp-mode aggressive -o config.json
```

### Issue: Accuracy Degradation Without Overflow

**Diagnosis**: Quantization error, not overflow

**Solutions**:
1. This is expected with FP16 - validate if within acceptable range
2. Consider INT8 quantization with calibration instead
3. Use mixed precision more selectively

## Advanced Topics

### Custom Precision Rules

You can add custom rules for specific operation types:

```python
# In analyze_onnx_model.py, modify:
CUSTOM_FP32_OPS = {
    "YourCustomOp",
    "AnotherSensitiveOp"
}

AMP_FP32_OPS.update(CUSTOM_FP32_OPS)
```

### Integration with Existing Pipelines

```python
import json
from build_safe_fp16_engine import SafeFP16EngineBuilder

# Load your precision config
with open('config.json') as f:
    config = json.load(f)

# Build engine
builder = SafeFP16EngineBuilder(
    model_path='model.onnx',
    precision_config_path='config.json',
    output_path='model.engine',
    workspace_mb=4096
)
builder.build()
```

### Debugging Specific Layers

To identify which specific layer causes issues:

1. Start with all layers in FP32
2. Gradually convert layers to FP16 using binary search
3. Use TensorRT's layer profiling to identify problematic layers

```python
# Enable layer profiling
config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
```

## Performance Expectations

Typical results with this approach:

- **Speedup**: 1.5x - 3x compared to FP32 (depends on GPU and model)
- **Accuracy**: <1% difference from FP32 baseline
- **Memory**: ~50% reduction compared to FP32

## Comparison with Alternatives

### vs. Naive FP16 Conversion
- **Naive**: Convert everything to FP16
- **This Tool**: Selective FP32 for sensitive ops
- **Result**: This tool prevents overflow while maintaining speedup

### vs. Manual Layer Selection
- **Manual**: Trial and error, time-consuming
- **This Tool**: Automated based on PyTorch AMP rules
- **Result**: Faster development, more reliable

### vs. INT8 Quantization
- **INT8**: Requires calibration, more complex
- **FP16**: Simpler, no calibration needed
- **Use Case**: FP16 for quick wins, INT8 for maximum performance

## References

1. [PyTorch Automatic Mixed Precision Documentation](https://pytorch.org/docs/stable/amp.html)
2. [TensorRT Mixed Precision Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#mixed-precision)
3. [TensorRT Layer Precision API](https://docs.nvidia.com/deeplearning/tensorrt/api/c_api/classnvinfer1_1_1_i_layer.html)
4. [NVIDIA Deep Learning Performance Guide](https://docs.nvidia.com/deeplearning/performance/index.html)

## Contributing

Found an operation that should be in FP32 but isn't? Please contribute:

1. Add the operation to `AMP_FP32_OPS` in `analyze_onnx_model.py`
2. Document why it needs FP32
3. Submit a pull request

## License

Apache License 2.0 - See LICENSE file for details.
