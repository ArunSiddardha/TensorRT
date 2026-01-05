# FP16 NaN Debugging Quick Reference

## Quick Start

```bash
# Automated debugging (recommended)
./debug_fp16.sh model.onnx loader.py

# Manual detection
polygraphy run model.onnx --trt --fp16 --validate -vv
```

## Common Commands

### 1. Detect NaN Issues
```bash
polygraphy run model.onnx --trt --fp16 \
    --data-loader-script loader.py --validate --fail-fast -vv
```

### 2. Verify FP16 Compatibility
```bash
polygraphy surgeon sanitize model.onnx -o model_fp16.onnx --convert-to-fp16
polygraphy run model_fp16.onnx --onnxrt --validate
```

### 3. Generate FP32 Baseline
```bash
polygraphy run model.onnx --onnxrt \
    --save-inputs inputs.json --save-outputs golden_outputs.json
```

### 4. Reduce to Minimal Failing Case
```bash
# Sanitize first
polygraphy surgeon sanitize model.onnx -o folded.onnx --fold-constants

# Reduce (bisect mode)
polygraphy debug reduce folded.onnx -o reduced.onnx \
    --mode=bisect --load-inputs inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
        --load-inputs inputs.json --load-outputs golden_outputs.json

# Refine (linear mode)
polygraphy debug reduce reduced.onnx -o minimal.onnx \
    --mode=linear --load-inputs inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
        --load-inputs inputs.json --load-outputs golden_outputs.json
```

### 5. Inspect Problematic Layers
```bash
polygraphy inspect model minimal.onnx --show layers
```

### 6. Apply Precision Constraints

**Quick Fix:**
```bash
polygraphy run model.onnx --trt --fp16 \
    --precision-constraints prefer --validate
```

**Custom Layer Constraints:**
```bash
polygraphy run model.onnx --trt --fp16 \
    --trt-network-postprocess-script layer_precisions.py \
    --precision-constraints obey --validate
```

## Common Issues & Solutions

### Issue: Myelin Optimizer Error
```
Error Code 2: Internal Error (Operation is not supported by Myelin)
```

**Solution**: Don't use `--trt-outputs mark all`. Use `debug reduce` instead.

### Issue: NaN in Exponential Operations

**Solution**: Constrain exp/log layers to FP32 in `layer_precisions.py`:
```python
if layer.type == trt.LayerType.UNARY:
    if layer.op == trt.UnaryOperation.EXP:
        layer.precision = trt.DataType.FLOAT
```

### Issue: Large Input Values

**Solution**: Clip or normalize in `loader.py`:
```python
data = np.clip(data, -65000, 65000)  # FP16 safe range
```

### Issue: Division by Small Numbers

**Solution**: Constrain division layers to FP32:
```python
if layer.type == trt.LayerType.ELEMENTWISE:
    if layer.op == trt.ElementWiseOperation.DIV:
        layer.precision = trt.DataType.FLOAT
```

## Do's and Don'ts

### ✅ DO
- Use `polygraphy debug reduce` for automated debugging
- Compare against FP32 baseline
- Test with ONNX-Runtime FP16 first
- Apply precision constraints to problematic layers
- Validate input data ranges

### ❌ DON'T
- Use `--trt-outputs mark all` if it causes Myelin errors
- Assume all models work in FP16 without testing
- Skip FP32 baseline comparison
- Ignore input data statistics

## File Templates

### layer_precisions.py
```python
def load_network(builder, network):
    for layer in network:
        if layer.name in ["problematic_layer_1"]:
            layer.precision = trt.DataType.FLOAT
            layer.set_output_type(0, trt.DataType.FLOAT)
    return network
```

### loader.py
```python
def load_data():
    data = np.random.randn(1, 3, 224, 224).astype(np.float32)
    data = np.clip(data, -65000, 65000)  # FP16 safe
    return {"input": data}
```

## Debugging Workflow

```
1. Detect → polygraphy run --trt --fp16 --validate
2. Verify → Test with ONNX-Runtime FP16
3. Baseline → Generate FP32 golden outputs
4. Reduce → Use debug reduce to find minimal case
5. Inspect → Identify problematic layers
6. Fix → Apply precision constraints
7. Validate → Confirm fix works
```

## Resources

- **Full Guide**: `how-to/debug_fp16_nan_issues.md`
- **Tutorial**: `examples/cli/debug/03_debugging_fp16_nan_issues/README.md`
- **Automation**: `debug_fp16.sh`
- **Examples**: `layer_precisions.py`, `example_loader.py`

## Getting Help

If you're still stuck:
1. Check the full tutorial in README.md
2. Review the how-to guide
3. Examine the example scripts
4. Report issues with minimal failing case from `debug reduce`
