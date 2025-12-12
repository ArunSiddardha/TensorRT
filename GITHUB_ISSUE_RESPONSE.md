# Response to GitHub Issue #4502

## Question

> I used `polygraphy run model.onnx --trt --fp16 --precision-constraints none --data-loader-script loader.py -v --validate --fail-fast` to check fp16 onnx' outputs and got NaN errors.
>
> I used `polygraphy run model.onnx --trt --fp16 --precision-constraints none --data-loader-script loader.py -v --validate --fail-fast --trt-outputs mark all --save-outputs outputs.json` to get layerwise outputs but got the following error:
>
> ```
> [E] 2: [myelinBuilderUtils.cpp::operator()::751] Error Code 2: Internal Error 
> ([ShapeHostToDeviceCopy 0] requires bool or uint8 I/O but node can not be handled by Myelin. 
> Operation is not supported.)
> ```
>
> Can I get the layerwise outputs from trt model? How can I debug this Nan issue?

## Answer

Yes, you can get layer-wise outputs and debug NaN issues, but **don't use `--trt-outputs mark all`** as it disables layer fusion and causes Myelin optimizer errors. Here are the recommended approaches:

### Solution 1: Use `--mark-debug` (Recommended)

Instead of `--trt-outputs mark all`, use `--mark-debug` to inspect specific tensors without affecting optimizations:

```bash
# Step 1: Inspect your model to find tensor names
polygraphy inspect model model.onnx --show layers

# Step 2: Mark specific tensors as debug tensors
polygraphy run model.onnx --trt --fp16 \
    --precision-constraints none \
    --data-loader-script loader.py \
    --mark-debug pred_multipath path_prob \
    --validate --fail-fast -v
```

**Why this works:**
- Preserves TensorRT optimizations and layer fusion
- Avoids Myelin optimizer errors
- You can progressively add more tensors to narrow down the problem

### Solution 2: Use `polygraphy debug precision` (Automated)

Let Polygraphy automatically find which layers need FP32:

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

This tool:
- Uses binary search to efficiently find problematic layers
- Automatically marks layers to run in FP32 while keeping others in FP16
- Reports which layers need higher precision

Options:
- `--mode bisect`: Binary search (default, faster)
- `--mode linear`: Linear search (slower but thorough)
- `--dir forward`: Start from inputs (default)
- `--dir reverse`: Start from outputs

### Solution 3: Selective Output Marking

Mark only specific outputs instead of all:

```bash
# Find intermediate tensor names
polygraphy inspect model model.onnx --show layers --mode full

# Compare specific TensorRT outputs with ONNX Runtime
polygraphy run model.onnx \
    --trt --fp16 \
    --precision-constraints none \
    --trt-outputs pred_multipath path_prob intermediate_tensor_1 \
    --onnxrt \
    --onnx-outputs mark all \
    --data-loader-script loader.py \
    --validate --fail-fast -v
```

This compares specific TensorRT intermediate outputs with ONNX Runtime without the issues of `--trt-outputs mark all`.

### Solution 4: Apply Precision Constraints

Once you identify problematic layers, create a script to fix them:

```python
# precision_fix.py
import tensorrt as trt

def postprocess(network):
    """Set specific layers to run in FP32"""
    # Replace with actual layer names from your debugging
    fp32_layers = ["layer_name_1", "layer_name_2"]
    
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

### Why `--trt-outputs mark all` Fails

The Myelin optimizer error occurs because:

1. **Layer Fusion Disabled**: Marking all tensors as outputs prevents TensorRT from fusing layers
2. **Optimization Conflicts**: Exposes operations that Myelin cannot handle independently
3. **Type Constraints**: Some operations (like ShapeHostToDeviceCopy) have strict type requirements that break when fusion is disabled

### Recommended Workflow

1. **Confirm the issue** with extra verbosity:
   ```bash
   polygraphy run model.onnx --trt --fp16 \
       --precision-constraints none \
       --data-loader-script loader.py \
       --validate -vv
   ```

2. **Use automated debugging** (Solution 2):
   ```bash
   polygraphy debug precision model.onnx --fp16 \
       --precision-constraints obey \
       --data-loader-script loader.py \
       --check polygraphy run polygraphy_debug.engine --trt \
           --data-loader-script loader.py --validate --fail-fast
   ```

3. **If automated fails, use selective debugging** (Solution 1 or 3)

4. **Apply the fix** (Solution 4)

### Additional Resources

For more detailed information, see:
- **Comprehensive Guide**: `tools/Polygraphy/how-to/debug_fp16_nan_issues.md`
- **Quick Reference**: `tools/Polygraphy/how-to/debug_fp16_nan_quick_reference.md`
- **Example Tutorial**: `tools/Polygraphy/examples/cli/debug/03_debugging_fp16_nan_issues/README.md`
- **Example Scripts**: 
  - `tools/Polygraphy/examples/cli/debug/03_debugging_fp16_nan_issues/precision_fix.py`
  - `tools/Polygraphy/examples/cli/debug/03_debugging_fp16_nan_issues/example_data_loader.py`

### Summary

To answer your questions directly:

1. **Can I get layerwise outputs?** Yes, but use `--mark-debug` or selective output marking instead of `--trt-outputs mark all`

2. **How to debug NaN issues?** Use `polygraphy debug precision` for automated debugging, or `--mark-debug` for manual inspection

These approaches avoid the Myelin optimizer error while still allowing you to debug layer-wise outputs and identify which layers are causing NaN values.
