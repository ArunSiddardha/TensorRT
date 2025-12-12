# Debugging FP16 NaN Issues

## Introduction

This example demonstrates how to debug NaN (Not a Number) outputs when running models in FP16 precision with TensorRT, especially when the standard `--trt-outputs mark all` approach fails due to Myelin optimizer errors.

## The Problem

When running a model in FP16, you might encounter:

1. NaN values in the output:
```bash
polygraphy run model.onnx --trt --fp16 --precision-constraints none \
    --data-loader-script loader.py --validate --fail-fast
```

Output:
```
[E] NaN Detected | One or more NaNs were encountered in this output
```

2. Attempting to use `--trt-outputs mark all` for layer-wise debugging fails:
```bash
polygraphy run model.onnx --trt --fp16 --precision-constraints none \
    --trt-outputs mark all --validate --fail-fast
```

Output:
```
[E] Error Code 2: Internal Error ([ShapeHostToDeviceCopy 0] requires bool or uint8 I/O 
    but node can not be handled by Myelin. Operation is not supported.)
```

## Solution Approaches

### Approach 1: Use Debug Tensors (Recommended)

Instead of marking all outputs, use `--mark-debug` to selectively inspect tensors without affecting layer fusion:

```bash
# Step 1: Inspect the model to identify tensor names
polygraphy inspect model model.onnx --show layers

# Step 2: Mark specific tensors as debug tensors
polygraphy run model.onnx --trt --fp16 \
    --precision-constraints none \
    --data-loader-script loader.py \
    --mark-debug suspicious_tensor_1 suspicious_tensor_2 \
    --validate --fail-fast -v
```

**Advantages:**
- Preserves TensorRT optimizations
- Avoids Myelin errors
- Allows progressive narrowing of the problem

### Approach 2: Use the Debug Precision Tool

Automatically find which layers need FP32 precision:

```bash
polygraphy debug precision model.onnx \
    --fp16 \
    --precision-constraints obey \
    --data-loader-script loader.py \
    --check polygraphy run polygraphy_debug.engine \
        --trt \
        --data-loader-script loader.py \
        --validate \
        --fail-fast
```

This will iteratively test different layer precision configurations and report which layers need FP32.

**Options:**
- `--mode bisect`: Use binary search (faster, default)
- `--mode linear`: Test one layer at a time (slower but thorough)
- `--dir forward`: Start from input layers (default)
- `--dir reverse`: Start from output layers

### Approach 3: Compare with ONNX Runtime FP16

Determine if the issue is TensorRT-specific or a general FP16 limitation:

```bash
# Convert model to FP16
polygraphy surgeon sanitize model.onnx --fold-constants -o model_folded.onnx
polygraphy convert model_folded.onnx --convert-to fp16 -o model_fp16.onnx

# Compare TensorRT with ONNX Runtime
polygraphy run model_fp16.onnx --trt --onnxrt \
    --data-loader-script loader.py \
    --validate --fail-fast -v
```

If ONNX Runtime also produces NaNs, the issue is a model limitation with FP16, not a TensorRT bug.

### Approach 4: Selective Output Marking

Mark only specific intermediate outputs instead of all:

```bash
# Inspect to find intermediate tensor names
polygraphy inspect model model.onnx --show layers --mode full

# Compare specific outputs with ONNX Runtime
polygraphy run model.onnx \
    --trt --fp16 \
    --trt-outputs final_output intermediate_1 intermediate_2 \
    --onnxrt \
    --onnx-outputs mark all \
    --data-loader-script loader.py \
    --validate --fail-fast -v
```

### Approach 5: Apply Precision Constraints

Once you've identified problematic layers, create a post-processing script:

```python
# precision_fix.py
import tensorrt as trt

def postprocess(network):
    """Set specific layers to run in FP32"""
    fp32_layers = ["problematic_layer_1", "problematic_layer_2"]
    
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        if layer.name in fp32_layers:
            layer.precision = trt.float32
            for j in range(layer.num_outputs):
                layer.set_output_type(j, trt.float32)
            print(f"Set {layer.name} to FP32")
    
    return network
```

Use it:
```bash
polygraphy run model.onnx --trt --fp16 \
    --precision-constraints obey \
    --trt-network-postprocess-script precision_fix.py \
    --data-loader-script loader.py \
    --validate --fail-fast -v
```

## Recommended Workflow

1. **Confirm the issue:**
   ```bash
   polygraphy run model.onnx --trt --fp16 \
       --data-loader-script loader.py --validate -vv
   ```

2. **Check if it's a general FP16 issue** (Approach 3)

3. **Use automated precision debugging** (Approach 2):
   ```bash
   polygraphy debug precision model.onnx --fp16 \
       --precision-constraints obey \
       --data-loader-script loader.py \
       --check polygraphy run polygraphy_debug.engine --trt \
           --data-loader-script loader.py --validate --fail-fast
   ```

4. **If automated approach fails, use selective debugging** (Approach 1 or 4)

5. **Apply the fix** (Approach 5)

## Common Causes of FP16 NaN

- **Exponential operations** with large values
- **Division by very small numbers**
- **Values exceeding FP16 range** (±65504)
- **Unstable operations** like `sqrt()` of negative numbers
- **Long chains of operations** where errors accumulate

## Tips

1. **Use extra verbosity** to see NaN locations:
   ```bash
   polygraphy run model.onnx --trt --fp16 --validate -vv
   ```

2. **Save outputs for offline analysis**:
   ```bash
   polygraphy run model.onnx --trt --fp16 \
       --save-outputs outputs.json \
       --data-loader-script loader.py
   ```

3. **Inspect saved outputs**:
   ```bash
   polygraphy inspect data outputs.json
   ```

4. **Check input data range** - ensure inputs are properly normalized for FP16

## Further Reading

- [Debugging TensorRT Accuracy Issues](../../../../how-to/debug_accuracy.md)
- [Working With Reduced Precision](../../../../how-to/work_with_reduced_precision.md)
- [Debugging FP16 NaN Issues (Detailed Guide)](../../../../how-to/debug_fp16_nan_issues.md)
- [Using Debug Subtools Effectively](../../../../how-to/use_debug_subtools_effectively.md)
