# Debugging TensorRT FP16 NaN Output Issues

## Introduction

When running models with FP16 precision in TensorRT, you may encounter NaN (Not a Number) values in the outputs. This guide provides a systematic approach to debugging such issues using Polygraphy.

## Understanding the Problem

FP16 has a smaller dynamic range compared to FP32, which can lead to:
- **Overflow**: Values exceeding FP16's maximum representable value (~65,504) become infinity or NaN
- **Underflow**: Very small values become zero or denormalized numbers
- **Precision Loss**: Accumulated rounding errors in long computation chains

## Initial Detection

When you run a model with FP16 and validation enabled:

```bash
polygraphy run model.onnx --trt --fp16 --precision-constraints none \
    --data-loader-script loader.py -v --validate --fail-fast
```

You might see output like:
```
[E] NaN Detected | One or more NaNs were encountered in this output
[E] Inf Detected | One or more non-finite values were encountered in this output
```

To see detailed locations of NaNs, increase verbosity:

```bash
polygraphy run model.onnx --trt --fp16 --precision-constraints none \
    --data-loader-script loader.py -vv --validate --fail-fast
```

## Debugging Approach

### Step 1: Verify FP16 Compatibility

First, check if the issue is specific to TensorRT or a general FP16 limitation:

1. **Convert the ONNX model to FP16** and test with ONNX-Runtime:

   ```bash
   polygraphy surgeon sanitize model.onnx -o model_fp16.onnx \
       --fold-constants --convert-to-fp16
   ```

2. **Run with ONNX-Runtime**:

   ```bash
   polygraphy run model_fp16.onnx --onnxrt \
       --data-loader-script loader.py -v --validate
   ```

3. **Compare results**:
   - If ONNX-Runtime also produces NaNs → Model has inherent FP16 limitations
   - If ONNX-Runtime works fine → TensorRT-specific issue

### Step 2: Compare Against FP32 Baseline

Generate golden outputs using FP32 precision:

```bash
# Run with ONNX-Runtime (FP32) and save outputs
polygraphy run model.onnx --onnxrt \
    --data-loader-script loader.py \
    --save-inputs inputs.json \
    --save-outputs golden_outputs.json
```

Then compare TensorRT FP16 against these golden values:

```bash
polygraphy run model.onnx --trt --fp16 --precision-constraints none \
    --load-inputs inputs.json \
    --load-outputs golden_outputs.json \
    --atol 1e-2 --rtol 1e-2
```

### Step 3: Identify Problematic Layers (Without `--trt-outputs mark all`)

The `--trt-outputs mark all` option can cause issues because:
- It disables TensorRT's layer fusion optimizations
- It can trigger Myelin optimizer errors for certain operations
- It changes the engine building process, potentially masking or altering the failure

**Alternative Approach: Iterative Binary Search**

Instead of marking all outputs at once, use a binary search approach to identify the problematic layer:

1. **Inspect the model** to understand its structure:

   ```bash
   polygraphy inspect model model.onnx --show layers > model_layers.txt
   ```

2. **Identify intermediate tensors** from the layer list.

3. **Test specific intermediate outputs** one at a time or in groups:

   ```bash
   # Test first half of the network
   polygraphy run model.onnx --trt --fp16 \
       --trt-outputs output1 output2 output3 \
       --onnx-outputs output1 output2 output3 \
       --onnxrt --data-loader-script loader.py
   ```

4. **Narrow down** the problematic region by testing different output combinations.

### Step 4: Use Debug Reduce for Automated Reduction

When you can't use `--trt-outputs mark all`, use `debug reduce` to automatically find the minimal failing subgraph:

1. **Sanitize the model** (freeze shapes and fold constants):

   ```bash
   polygraphy surgeon sanitize model.onnx -o folded.onnx \
       --fold-constants \
       --override-input-shapes input0:[1,3,224,224]
   ```

2. **Generate golden outputs** for comparison:

   ```bash
   polygraphy run folded.onnx --onnxrt \
       --data-loader-script loader.py \
       --save-inputs inputs.json \
       --save-outputs golden_outputs.json
   ```

3. **Run debug reduce** in bisect mode:

   ```bash
   polygraphy debug reduce folded.onnx -o reduced.onnx \
       --mode=bisect \
       --load-inputs inputs.json \
       --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
           --load-inputs inputs.json \
           --load-outputs golden_outputs.json \
           --atol 1e-2 --rtol 1e-2
   ```

4. **Further refine** with linear mode:

   ```bash
   polygraphy debug reduce reduced.onnx -o minimal.onnx \
       --mode=linear \
       --load-inputs inputs.json \
       --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
           --load-inputs inputs.json \
           --load-outputs golden_outputs.json \
           --atol 1e-2 --rtol 1e-2
   ```

### Step 5: Extract and Test Specific Subgraphs

Once you've identified a problematic region, extract it manually:

```bash
# Extract a subgraph from input_tensor to output_tensor
polygraphy surgeon extract model.onnx -o subgraph.onnx \
    --inputs input_tensor \
    --outputs output_tensor
```

Test the subgraph in isolation:

```bash
polygraphy run subgraph.onnx --trt --fp16 --onnxrt \
    --data-loader-script loader.py --validate
```

### Step 6: Apply Precision Constraints

Once you've identified the problematic layers, constrain them to FP32:

1. **Create a layer precision script** (`layer_precisions.py`):

   ```python
   from polygraphy.backend.trt import CreateConfig
   import tensorrt as trt
   
   def set_layer_precisions(network):
       """Set specific layers to FP32 precision"""
       for layer in network:
           # Constrain problematic layers to FP32
           if layer.name in ["problematic_layer_1", "problematic_layer_2"]:
               layer.precision = trt.DataType.FLOAT
               layer.set_output_type(0, trt.DataType.FLOAT)
       return network
   
   # Use with --trt-network-func-script
   ```

2. **Run with precision constraints**:

   ```bash
   polygraphy run model.onnx --trt --fp16 \
       --precision-constraints obey \
       --layer-precisions-script layer_precisions.py \
       --data-loader-script loader.py --validate
   ```

Alternatively, use the `--precision-constraints` option:

```bash
# Prefer FP16 but allow FP32 where needed
polygraphy run model.onnx --trt --fp16 \
    --precision-constraints prefer \
    --data-loader-script loader.py --validate
```

### Step 7: Analyze Input Data Range

Check if input data is within reasonable bounds for FP16:

```python
# In your loader.py
import numpy as np

def load_data():
    data = ...  # Your data loading logic
    
    # Check data statistics
    print(f"Min: {np.min(data)}, Max: {np.max(data)}")
    print(f"Mean: {np.mean(data)}, Std: {np.std(data)}")
    
    # Clip extreme values if necessary
    data = np.clip(data, -65000, 65000)
    
    return {"input": data}
```

## Common Causes and Solutions

### 1. Large Activation Values

**Symptom**: NaNs appear in layers with large intermediate values.

**Solution**: 
- Add normalization layers in the model
- Scale input data appropriately
- Use precision constraints to keep specific layers in FP32

### 2. Exponential Operations

**Symptom**: NaNs in layers with exp, pow, or similar operations.

**Solution**:
- Constrain these layers to FP32
- Clip inputs to these operations
- Use more numerically stable alternatives (e.g., log-softmax instead of softmax)

### 3. Division by Small Numbers

**Symptom**: NaNs or Infs in division operations.

**Solution**:
- Add epsilon values to denominators
- Constrain division layers to FP32
- Check for zero or near-zero values in the denominator

### 4. Accumulation Errors

**Symptom**: NaNs appear after long chains of operations.

**Solution**:
- Break the chain by constraining intermediate layers to FP32
- Use mixed precision strategically
- Consider model architecture changes

## Workarounds for Myelin Optimizer Errors

If you encounter errors like:
```
Error Code 2: Internal Error ([ShapeHostToDeviceCopy 0] requires bool or uint8 I/O 
but node can not be handled by Myelin. Operation is not supported.)
```

This typically occurs when:
- Using `--trt-outputs mark all` with certain operations
- The model contains shape operations or boolean tensors
- Myelin optimizer cannot handle the modified graph

**Workarounds**:

1. **Disable Myelin optimizer**:
   ```bash
   polygraphy run model.onnx --trt --fp16 \
       --trt-config-script disable_myelin.py
   ```
   
   Where `disable_myelin.py` contains:
   ```python
   from polygraphy.backend.trt import CreateConfig
   import tensorrt as trt
   
   def create_config(builder, network):
       config = builder.create_builder_config()
       config.set_flag(trt.BuilderFlag.FP16)
       # Disable Myelin
       config.set_flag(trt.BuilderFlag.DISABLE_TIMING_CACHE)
       return config
   ```

2. **Use the binary search approach** instead of `mark all` (see Step 3 above).

3. **Use debug reduce** which handles these issues automatically (see Step 4 above).

## Complete Example Workflow

Here's a complete workflow for debugging FP16 NaN issues:

```bash
# 1. Initial detection
polygraphy run model.onnx --trt --fp16 \
    --data-loader-script loader.py -vv --validate --fail-fast

# 2. Verify with ONNX-Runtime FP16
polygraphy surgeon sanitize model.onnx -o model_fp16.onnx --convert-to-fp16
polygraphy run model_fp16.onnx --onnxrt \
    --data-loader-script loader.py --validate

# 3. Generate golden outputs (FP32)
polygraphy run model.onnx --onnxrt \
    --data-loader-script loader.py \
    --save-inputs inputs.json \
    --save-outputs golden_outputs.json

# 4. Sanitize and fold constants
polygraphy surgeon sanitize model.onnx -o folded.onnx \
    --fold-constants --override-input-shapes input:[1,3,224,224]

# 5. Reduce to minimal failing case
polygraphy debug reduce folded.onnx -o reduced.onnx \
    --mode=bisect --load-inputs inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
        --load-inputs inputs.json \
        --load-outputs golden_outputs.json \
        --atol 1e-2 --rtol 1e-2

# 6. Inspect the reduced model
polygraphy inspect model reduced.onnx --show layers

# 7. Apply precision constraints and verify
polygraphy run model.onnx --trt --fp16 \
    --precision-constraints prefer \
    --data-loader-script loader.py --validate
```

## Additional Resources

- [Working With Reduced Precision](./work_with_reduced_precision.md)
- [Debugging TensorRT Accuracy Issues](./debug_accuracy.md)
- [Reducing Failing ONNX Models](../examples/cli/debug/02_reducing_failing_onnx_models/)
- [Comparing Frameworks](../examples/cli/run/01_comparing_frameworks/)
- [TensorRT Developer Guide - Working with FP16](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#working-with-fp16)

## Summary

When debugging FP16 NaN issues:

1. ✅ **DO**: Use `debug reduce` for automated minimal case generation
2. ✅ **DO**: Use binary search with specific `--trt-outputs` selections
3. ✅ **DO**: Compare against FP32 baseline and ONNX-Runtime FP16
4. ✅ **DO**: Apply precision constraints to problematic layers
5. ❌ **AVOID**: Using `--trt-outputs mark all` if it causes Myelin errors
6. ❌ **AVOID**: Assuming all models work well in FP16 without validation

The key is to use iterative approaches that don't perturb the engine building process while still allowing you to narrow down the source of NaN values.
