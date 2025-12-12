# Solution for GitHub Issue #4502: How to debug TRT FP16 NaN output with Polygraphy?

## Issue Summary

The user encountered NaN outputs when running an ONNX model in FP16 with TensorRT using Polygraphy. When attempting to use `--trt-outputs mark all` for layer-wise debugging, they received a Myelin optimizer error:

```
[E] 2: [myelinBuilderUtils.cpp::operator()::751] Error Code 2: Internal Error 
([ShapeHostToDeviceCopy 0] requires bool or uint8 I/O but node can not be handled by Myelin. 
Operation is not supported.)
```

## Root Cause

The `--trt-outputs mark all` option can disable TensorRT's layer fusion and optimization, which may:
1. Cause Myelin optimizer errors for certain operations
2. Change the engine behavior, potentially hiding the original failure
3. Prevent the engine from building successfully

## Solutions

### Solution 1: Use Debug Tensors (Recommended)

Instead of `--trt-outputs mark all`, use `--mark-debug` to selectively inspect tensors without affecting layer fusion:

```bash
# Step 1: Inspect the model to identify tensor names
polygraphy inspect model model.onnx --show layers

# Step 2: Mark specific tensors as debug tensors
polygraphy run model.onnx --trt --fp16 \
    --precision-constraints none \
    --data-loader-script loader.py \
    --mark-debug pred_multipath path_prob \
    --validate --fail-fast -v
```

**Why this works:**
- `--mark-debug` preserves TensorRT optimizations and layer fusion
- Avoids Myelin optimizer errors
- Allows progressive narrowing of the problem by marking additional tensors

### Solution 2: Use the Debug Precision Tool

Automatically identify which layers need FP32 precision:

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

**How it works:**
- Iteratively marks layers to run in FP32 while keeping others in FP16
- Uses binary search (bisect mode) to efficiently find problematic layers
- Generates `polygraphy_debug.engine` for each iteration

**Options:**
- `--mode bisect`: Binary search (faster, default)
- `--mode linear`: Linear search (slower but more thorough)
- `--dir forward`: Start from input layers (default)
- `--dir reverse`: Start from output layers

### Solution 3: Selective Output Marking

Mark only specific intermediate outputs instead of all:

```bash
# Step 1: Inspect to find intermediate tensor names
polygraphy inspect model model.onnx --show layers --mode full

# Step 2: Compare specific outputs with ONNX Runtime
polygraphy run model.onnx \
    --trt --fp16 \
    --precision-constraints none \
    --trt-outputs pred_multipath path_prob intermediate_tensor_1 \
    --onnxrt \
    --onnx-outputs mark all \
    --data-loader-script loader.py \
    --validate --fail-fast -v
```

**Why this works:**
- Compares specific TensorRT outputs with ONNX Runtime
- Avoids the issues caused by `--trt-outputs mark all`
- Allows progressive narrowing down of the problematic layer

### Solution 4: Apply Precision Constraints

Once you've identified problematic layers, create a post-processing script:

```python
# precision_fix.py
import tensorrt as trt

def postprocess(network):
    """Set specific layers to run in FP32"""
    # Replace with actual layer names identified from debugging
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

### Solution 5: Compare with ONNX Runtime FP16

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

## Recommended Workflow

1. **Confirm the issue:**
   ```bash
   polygraphy run model.onnx --trt --fp16 \
       --precision-constraints none \
       --data-loader-script loader.py \
       --validate -vv
   ```

2. **Check if it's a general FP16 issue** (Solution 5)

3. **Use automated precision debugging** (Solution 2):
   ```bash
   polygraphy debug precision model.onnx --fp16 \
       --precision-constraints obey \
       --data-loader-script loader.py \
       --check polygraphy run polygraphy_debug.engine --trt \
           --data-loader-script loader.py --validate --fail-fast
   ```

4. **If automated approach fails, use selective debugging** (Solution 1 or 3)

5. **Apply the fix** (Solution 4)

## Why `--trt-outputs mark all` Fails

The Myelin optimizer error occurs because:

1. **Layer Fusion Disabled**: Marking all tensors as outputs prevents TensorRT from fusing layers, which can expose operations that Myelin cannot handle independently.

2. **Type Constraints**: Some operations (like ShapeHostToDeviceCopy) have strict type requirements (bool or uint8) that may not be satisfied when layer fusion is disabled.

3. **Optimization Conflicts**: The Myelin optimizer expects certain patterns that are broken when all tensors are marked as outputs.

## Additional Resources

- **Comprehensive Guide**: See `tools/Polygraphy/how-to/debug_fp16_nan_issues.md` for detailed strategies
- **Example**: See `tools/Polygraphy/examples/cli/debug/03_debugging_fp16_nan_issues/` for working examples
- **Precision Fix Script**: See `tools/Polygraphy/examples/cli/debug/03_debugging_fp16_nan_issues/precision_fix.py`
- **Data Loader Example**: See `tools/Polygraphy/examples/cli/debug/03_debugging_fp16_nan_issues/example_data_loader.py`

## Key Takeaways

1. **Don't use `--trt-outputs mark all`** for FP16 debugging - it can cause Myelin errors
2. **Use `--mark-debug`** for selective tensor inspection without affecting optimizations
3. **Use `polygraphy debug precision`** for automated layer precision tuning
4. **Compare with ONNX Runtime FP16** to determine if it's a TensorRT-specific issue
5. **Apply targeted precision constraints** once problematic layers are identified

These approaches provide multiple paths to debug FP16 NaN issues without relying on the problematic `--trt-outputs mark all` method.
