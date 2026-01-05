# Safe FP16 Conversion from PyTorch AMP Training

## Introduction

This example addresses GitHub Issue #4662: How to safely convert ONNX FP32 models to TensorRT FP16 models when the original model was trained using PyTorch Automatic Mixed Precision (AMP).

### The Problem

When converting an ONNX FP32 model to TensorRT FP16, numerical overflow can occur during inference, even though:
- The model was trained using PyTorch AMP (automatic mixed precision)
- The ONNX FP32 model inference works normally
- Common layers like Softmax, LayerNorm, and Sigmoid have been kept in FP32

### The Solution

This example provides tools to:
1. **Extract AMP precision information** from PyTorch models during training
2. **Apply those precision constraints** to TensorRT engine building
3. **Automatically identify sensitive layers** that should remain in FP32

## Files in This Example

- `extract_amp_precision.py` - Utility to extract layer precision information from PyTorch AMP training
- `apply_amp_constraints.py` - TensorRT network postprocessing script to apply AMP-based precision constraints
- `amp_precision_analyzer.py` - Standalone tool to analyze ONNX models and recommend FP32 layers
- `README.md` - This file

## Workflow

### Step 1: Extract Precision Information During PyTorch Training

During or after PyTorch AMP training, use the provided utility to extract which operations were executed in FP32 vs FP16:

```python
import torch
from extract_amp_precision import AMPPrecisionTracker

# Initialize the tracker
tracker = AMPPrecisionTracker()

# During training with AMP
model = YourModel()
scaler = torch.cuda.amp.GradScaler()

for epoch in range(num_epochs):
    for batch in dataloader:
        with torch.cuda.amp.autocast():
            # Track operations during forward pass
            with tracker.track():
                outputs = model(inputs)
                loss = criterion(outputs, targets)
        
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

# Save precision information
tracker.save_precision_map("amp_precision_map.json")
```

### Step 2: Convert PyTorch Model to ONNX

Export your PyTorch model to ONNX format:

```python
import torch

model = YourModel()
model.load_state_dict(torch.load("model.pth"))
model.eval()

dummy_input = torch.randn(1, 3, 224, 224).cuda()
torch.onnx.export(
    model,
    dummy_input,
    "model.onnx",
    opset_version=17,
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}}
)
```

### Step 3: Analyze ONNX Model (Optional)

Use the analyzer to get recommendations on which layers should remain in FP32:

```bash
python amp_precision_analyzer.py model.onnx --amp-map amp_precision_map.json --output recommended_fp32_layers.json
```

This will analyze:
- Operations that were FP32 during AMP training
- Numerically sensitive operations (Softmax, LayerNorm, Exp, Log, etc.)
- Operations with large dynamic ranges
- Operations that produce outputs used by FP32 operations

### Step 4: Build TensorRT Engine with Precision Constraints

Use Polygraphy with the postprocessing script to build a TensorRT engine that respects AMP precision constraints:

```bash
polygraphy run model.onnx \
    --trt --fp16 \
    --precision-constraints obey \
    --trt-network-postprocess-script apply_amp_constraints.py \
    --trt-npps-args amp_map:amp_precision_map.json \
    --save-engine model_fp16_safe.engine
```

Or use the recommended layers file:

```bash
polygraphy run model.onnx \
    --trt --fp16 \
    --precision-constraints obey \
    --trt-network-postprocess-script apply_amp_constraints.py \
    --trt-npps-args fp32_layers:recommended_fp32_layers.json \
    --save-engine model_fp16_safe.engine
```

### Step 5: Validate the Engine

Compare the TensorRT FP16 engine against the ONNX FP32 model:

```bash
polygraphy run model.onnx \
    --onnxrt \
    --trt --load-engine model_fp16_safe.engine \
    --atol 1e-2 --rtol 1e-2
```

## Advanced Usage

### Manual Layer Specification

If you know specific layers that need FP32 precision, create a JSON file:

```json
{
    "fp32_layers": [
        "LayerNorm_0",
        "Softmax_5",
        "Add_10",
        "Mul_15"
    ]
}
```

Then use it with the postprocessing script:

```bash
polygraphy run model.onnx \
    --trt --fp16 \
    --precision-constraints obey \
    --trt-network-postprocess-script apply_amp_constraints.py \
    --trt-npps-args fp32_layers:manual_fp32_layers.json \
    --save-engine model_fp16_safe.engine
```

### Iterative Debugging

If you still encounter numerical issues:

1. **Identify problematic layers** using Polygraphy's layer-by-layer comparison:

```bash
polygraphy run model.onnx \
    --onnxrt --trt --fp16 \
    --precision-constraints prefer \
    --validate \
    --atol 1e-2 --rtol 1e-2 \
    --check-error-stat median
```

2. **Add problematic layers to FP32 list** and rebuild

3. **Use precision constraints "prefer" mode** to allow TensorRT flexibility:

```bash
polygraphy run model.onnx \
    --trt --fp16 \
    --precision-constraints prefer \
    --trt-network-postprocess-script apply_amp_constraints.py \
    --trt-npps-args fp32_layers:updated_fp32_layers.json \
    --save-engine model_fp16_safe.engine
```

## Common Layers That Need FP32

Based on PyTorch AMP best practices and numerical stability, these operation types commonly need FP32:

- **Normalization**: LayerNorm, BatchNorm, InstanceNorm, GroupNorm
- **Activation Functions**: Softmax, LogSoftmax, Sigmoid (in some cases)
- **Mathematical Operations**: Exp, Log, Sqrt, Pow, Reciprocal
- **Loss-related Operations**: CrossEntropy, NLLLoss, MSELoss
- **Reduction Operations**: Sum, Mean (when used for loss computation)
- **Large Accumulations**: Matrix multiplications with large reduction dimensions

## Troubleshooting

### Issue: Still getting NaN or Inf values

**Solution**: 
1. Check input data ranges - ensure they're within FP16 representable range (-65504 to 65504)
2. Add more layers to FP32 list, especially those before the NaN/Inf appears
3. Use `--precision-constraints prefer` instead of `obey` to give TensorRT more flexibility

### Issue: Performance degradation with too many FP32 layers

**Solution**:
1. Start with minimal FP32 layers and add only as needed
2. Use the analyzer to identify truly critical layers
3. Consider using FP16 for early layers and FP32 for later layers
4. Profile the engine to identify bottlenecks

### Issue: AMP precision map doesn't match ONNX layer names

**Solution**:
1. Use the analyzer's name mapping feature
2. Export ONNX with verbose naming: `torch.onnx.export(..., verbose=True)`
3. Manually map PyTorch operation names to ONNX node names

## See Also

- [Adding Precision Constraints](../08_adding_precision_constraints/README.md)
- [Working with Reduced Precision](../../../../how-to/work_with_reduced_precision.md)
- [PyTorch AMP Documentation](https://pytorch.org/docs/stable/amp.html)
- [TensorRT Best Practices Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#reduced-precision)
