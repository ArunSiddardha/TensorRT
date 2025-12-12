# FP16 NaN Debugging Quick Reference

## Problem: NaN outputs in FP16 + Myelin error with `--trt-outputs mark all`

## Quick Solutions

### 1. Use Debug Tensors (Fastest)
```bash
# Inspect model
polygraphy inspect model model.onnx --show layers

# Mark specific tensors
polygraphy run model.onnx --trt --fp16 \
    --mark-debug tensor1 tensor2 \
    --data-loader-script loader.py \
    --validate --fail-fast -v
```

### 2. Auto-Find Problematic Layers
```bash
polygraphy debug precision model.onnx --fp16 \
    --precision-constraints obey \
    --data-loader-script loader.py \
    --check polygraphy run polygraphy_debug.engine --trt \
        --data-loader-script loader.py --validate --fail-fast
```

### 3. Compare with ONNX Runtime FP16
```bash
polygraphy convert model.onnx --convert-to fp16 -o model_fp16.onnx
polygraphy run model_fp16.onnx --trt --onnxrt \
    --data-loader-script loader.py --validate -v
```

### 4. Selective Output Marking
```bash
polygraphy run model.onnx --trt --fp16 \
    --trt-outputs output1 intermediate1 \
    --onnxrt --onnx-outputs mark all \
    --data-loader-script loader.py --validate -v
```

### 5. Apply Precision Fix
```python
# precision_fix.py
import tensorrt as trt
def postprocess(network):
    fp32_layers = ["layer1", "layer2"]
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        if layer.name in fp32_layers:
            layer.precision = trt.float32
    return network
```

```bash
polygraphy run model.onnx --trt --fp16 \
    --precision-constraints obey \
    --trt-network-postprocess-script precision_fix.py \
    --data-loader-script loader.py --validate -v
```

## Common Options

- `-v`: Verbose output
- `-vv`: Extra verbose (shows NaN locations)
- `--fail-fast`: Stop at first failure
- `--validate`: Enable output validation
- `--precision-constraints obey`: Enforce layer precision settings
- `--precision-constraints none`: Allow TensorRT to override precision

## Workflow

1. Confirm issue: `polygraphy run model.onnx --trt --fp16 --validate -vv`
2. Check if general FP16 issue: Solution 3
3. Auto-debug: Solution 2
4. Manual debug: Solution 1 or 4
5. Apply fix: Solution 5

## Why Not `--trt-outputs mark all`?

- Disables layer fusion → Myelin errors
- Changes engine behavior → may hide original issue
- Use `--mark-debug` instead

## Full Documentation

See `debug_fp16_nan_issues.md` for detailed guide.
