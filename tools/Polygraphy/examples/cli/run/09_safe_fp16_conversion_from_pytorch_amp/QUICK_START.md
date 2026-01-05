# Quick Start Guide: Safe FP16 Conversion from PyTorch AMP

## Problem
Your PyTorch model trained with AMP works fine in FP32, but when you convert to TensorRT FP16, you get numerical overflow (NaN/Inf values).

## Solution in 5 Minutes

### Prerequisites
```bash
pip install torch onnx tensorrt polygraphy
```

### Step 1: During Training - Track Precision (30 seconds)
Add this to your training code:

```python
from extract_amp_precision import AMPPrecisionTracker

tracker = AMPPrecisionTracker()

# In your training loop
for epoch in range(num_epochs):
    for batch in dataloader:
        with torch.cuda.amp.autocast():
            with tracker.track():  # Add this line
                outputs = model(inputs)
                loss = criterion(outputs, targets)
        # ... rest of training ...

# After training
tracker.save_precision_map("amp_precision_map.json")
```

### Step 2: Export to ONNX (30 seconds)
```python
torch.onnx.export(
    model,
    dummy_input,
    "model.onnx",
    opset_version=17
)
```

### Step 3: Analyze Model (1 minute)
```bash
python amp_precision_analyzer.py model.onnx \
    --amp-map amp_precision_map.json \
    --output recommended_fp32_layers.json
```

This will print a report showing which layers should be FP32.

### Step 4: Build TensorRT Engine (2 minutes)
```bash
polygraphy run model.onnx \
    --trt --fp16 \
    --precision-constraints obey \
    --trt-network-postprocess-script apply_amp_constraints.py \
    --trt-npps-args amp_map:amp_precision_map.json \
    --save-engine model_fp16_safe.engine
```

### Step 5: Validate (1 minute)
```bash
polygraphy run model.onnx \
    --onnxrt \
    --trt --load-engine model_fp16_safe.engine \
    --atol 1e-2 --rtol 1e-2
```

If this passes, you're done! ✅

## Alternative: Without AMP Tracking

If you can't modify your training code, use the analyzer alone:

```bash
# Analyze with conservative settings
python amp_precision_analyzer.py model.onnx \
    --include-potentially-sensitive \
    --output recommended_fp32_layers.json

# Build engine with recommendations
polygraphy run model.onnx \
    --trt --fp16 \
    --precision-constraints obey \
    --trt-network-postprocess-script apply_amp_constraints.py \
    --trt-npps-args fp32_layers:recommended_fp32_layers.json \
    --save-engine model_fp16_safe.engine
```

## Troubleshooting

### Still getting NaN/Inf?

1. **Use conservative analysis**:
   ```bash
   python amp_precision_analyzer.py model.onnx \
       --include-potentially-sensitive \
       --output conservative_fp32_layers.json
   ```

2. **Use "prefer" instead of "obey"**:
   ```bash
   polygraphy run model.onnx --trt --fp16 \
       --precision-constraints prefer \
       --trt-network-postprocess-script apply_amp_constraints.py \
       --trt-npps-args fp32_layers:conservative_fp32_layers.json \
       --save-engine model_fp16_safe.engine
   ```

3. **Check input ranges**: Ensure inputs are within FP16 range (-65504 to 65504)

### Performance too slow?

1. **Start with minimal FP32 layers**: Don't use `--include-potentially-sensitive`
2. **Profile the engine**: Identify actual bottlenecks
3. **Use "prefer" mode**: Gives TensorRT more flexibility

## What's Happening?

1. **extract_amp_precision.py**: Records which operations PyTorch AMP kept in FP32
2. **amp_precision_analyzer.py**: Analyzes your ONNX model and recommends FP32 layers
3. **apply_amp_constraints.py**: Tells TensorRT to keep those layers in FP32
4. **Result**: TensorRT uses the same precision decisions as PyTorch AMP

## Default FP32 Operations

Even without AMP tracking, these operations are automatically kept in FP32:
- Softmax, LogSoftmax
- LayerNormalization
- Exp, Log, Sqrt, Pow
- Div (division)

## Manual Override

If you know specific layers need FP32, create a JSON file:

```json
{
    "fp32_layers": [
        "LayerNorm_0",
        "Softmax_5",
        "Add_10"
    ]
}
```

Then use it:
```bash
polygraphy run model.onnx --trt --fp16 \
    --precision-constraints obey \
    --trt-network-postprocess-script apply_amp_constraints.py \
    --trt-npps-args fp32_layers:my_fp32_layers.json \
    --save-engine model_fp16_safe.engine
```

## Example Output

When you run the analyzer, you'll see:

```
================================================================================
ONNX Model FP16 Conversion Analysis Report
================================================================================

Model Statistics:
  Total nodes: 200
  Recommended FP32 nodes: 25
  Percentage: 12.50%

Operation Type Distribution (FP32 recommendations):
  LayerNormalization: 8
  Softmax: 4
  Exp: 3
  ...

Top 10 Recommended FP32 Layers:
  1. LayerNorm_0 (LayerNormalization)
     - Numerically sensitive operation: LayerNormalization
  2. Softmax_5 (Softmax)
     - Numerically sensitive operation: Softmax
  ...
```

## Need More Help?

- **Full documentation**: See [README.md](./README.md)
- **Detailed explanation**: See [ISSUE_4662_SOLUTION.md](../../../../ISSUE_4662_SOLUTION.md)
- **Example code**: See [example_workflow.py](./example_workflow.py)
- **Test it**: Run `python3 test_example.py`

## Summary

✅ **Problem**: TensorRT FP16 causes numerical overflow  
✅ **Root Cause**: TensorRT precision decisions differ from PyTorch AMP  
✅ **Solution**: Align TensorRT precision with PyTorch AMP decisions  
✅ **Time**: 5 minutes to implement  
✅ **Result**: Accurate FP16 inference with 2-3x speedup  

That's it! You now have a safe TensorRT FP16 engine that respects your PyTorch AMP training decisions.
