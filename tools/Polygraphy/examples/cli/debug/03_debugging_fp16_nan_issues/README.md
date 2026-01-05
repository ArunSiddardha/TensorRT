# Debugging FP16 NaN Issues

## Introduction

This example demonstrates how to debug NaN (Not a Number) outputs when running models with FP16 precision in TensorRT. We'll walk through a systematic approach to identify and resolve FP16-related numerical issues.

## The Problem

When running models with FP16 precision, you might encounter NaN values in outputs due to:
- Numerical overflow (values exceeding FP16's range of ~±65,504)
- Numerical underflow (very small values becoming zero)
- Accumulated precision loss in long computation chains
- Operations that are numerically unstable in reduced precision

## Prerequisites

For this example, you'll need:
- An ONNX model that exhibits NaN issues in FP16
- A data loader script (if using custom input data)
- TensorRT and ONNX-Runtime installed

## Step-by-Step Debugging Process

### Step 1: Detect the Issue

First, run your model with FP16 and validation enabled:

```bash
polygraphy run model.onnx --trt --fp16 \
    --validate --fail-fast -v
```

If you're using custom input data:

```bash
polygraphy run model.onnx --trt --fp16 \
    --data-loader-script loader.py \
    --validate --fail-fast -v
```

**Expected Output (if NaN detected):**
```
[E] NaN Detected | One or more NaNs were encountered in this output
[E] Inf Detected | One or more non-finite values were encountered in this output
[E] FAILED | Errors detected in output: <output_name>
```

To see detailed locations of NaNs, increase verbosity:

```bash
polygraphy run model.onnx --trt --fp16 \
    --validate --fail-fast -vv
```

### Step 2: Verify FP16 Compatibility

Check if the issue is TensorRT-specific or a general FP16 limitation:

```bash
# Convert model to FP16
polygraphy surgeon sanitize model.onnx -o model_fp16.onnx \
    --fold-constants --convert-to-fp16

# Test with ONNX-Runtime
polygraphy run model_fp16.onnx --onnxrt \
    --validate -v
```

**Interpretation:**
- If ONNX-Runtime also produces NaNs → Model has inherent FP16 limitations
- If ONNX-Runtime works fine → TensorRT-specific issue

### Step 3: Generate FP32 Baseline

Create golden outputs using FP32 precision for comparison:

```bash
polygraphy run model.onnx --onnxrt \
    --save-inputs inputs.json \
    --save-outputs golden_outputs.json
```

Compare TensorRT FP16 against the baseline:

```bash
polygraphy run model.onnx --trt --fp16 \
    --load-inputs inputs.json \
    --load-outputs golden_outputs.json \
    --atol 1e-2 --rtol 1e-2
```

### Step 4: Identify Problematic Layers

**Important Note:** Using `--trt-outputs mark all` can cause Myelin optimizer errors:
```
Error Code 2: Internal Error ([ShapeHostToDeviceCopy 0] requires bool or uint8 I/O 
but node can not be handled by Myelin. Operation is not supported.)
```

Instead, use the automated `debug reduce` approach:

#### Option A: Using Debug Reduce (Recommended)

```bash
# 1. Sanitize the model
polygraphy surgeon sanitize model.onnx -o folded.onnx \
    --fold-constants \
    --override-input-shapes input0:[1,3,224,224]

# 2. Generate golden outputs
polygraphy run folded.onnx --onnxrt \
    --save-inputs inputs.json \
    --save-outputs golden_outputs.json

# 3. Run debug reduce in bisect mode
polygraphy debug reduce folded.onnx -o reduced.onnx \
    --mode=bisect \
    --load-inputs inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
        --load-inputs inputs.json \
        --load-outputs golden_outputs.json \
        --atol 1e-2 --rtol 1e-2

# 4. Further refine with linear mode
polygraphy debug reduce reduced.onnx -o minimal.onnx \
    --mode=linear \
    --load-inputs inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
        --load-inputs inputs.json \
        --load-outputs golden_outputs.json \
        --atol 1e-2 --rtol 1e-2

# 5. Inspect the minimal failing model
polygraphy inspect model minimal.onnx --show layers
```

#### Option B: Manual Binary Search

If you prefer manual control, use a binary search approach:

```bash
# 1. Inspect model structure
polygraphy inspect model model.onnx --show layers > layers.txt

# 2. Test specific intermediate outputs
# Test first half of network
polygraphy run model.onnx --trt --fp16 --onnxrt \
    --trt-outputs tensor1 tensor2 tensor3 \
    --onnx-outputs tensor1 tensor2 tensor3

# 3. Narrow down by testing different combinations
# Test second half if first half passes
polygraphy run model.onnx --trt --fp16 --onnxrt \
    --trt-outputs tensor4 tensor5 tensor6 \
    --onnx-outputs tensor4 tensor5 tensor6
```

### Step 5: Extract and Test Subgraph

Once you've identified the problematic region:

```bash
# Extract the problematic subgraph
polygraphy surgeon extract model.onnx -o subgraph.onnx \
    --inputs input_tensor \
    --outputs problematic_output_tensor

# Test the subgraph in isolation
polygraphy run subgraph.onnx --trt --fp16 --onnxrt \
    --validate --fail-fast
```

### Step 6: Apply Precision Constraints

After identifying problematic layers, constrain them to FP32:

#### Option A: Using Precision Constraints Flag

```bash
# Use 'prefer' mode - allows TensorRT to use FP32 where needed
polygraphy run model.onnx --trt --fp16 \
    --precision-constraints prefer \
    --validate
```

#### Option B: Using Layer Precision Script

Create `layer_precisions.py`:

```python
from polygraphy.backend.trt import CreateConfig
import tensorrt as trt

def load_network(builder, network):
    """Constrain specific layers to FP32 precision"""
    for layer in network:
        # List problematic layers identified in previous steps
        if layer.name in ["problematic_layer_1", "problematic_layer_2"]:
            print(f"Constraining {layer.name} to FP32")
            layer.precision = trt.DataType.FLOAT
            # Constrain outputs to FP32 as well
            for i in range(layer.num_outputs):
                layer.set_output_type(i, trt.DataType.FLOAT)
    return network
```

Run with the script:

```bash
polygraphy run model.onnx --trt --fp16 \
    --trt-network-postprocess-script layer_precisions.py \
    --precision-constraints obey \
    --validate
```

### Step 7: Verify the Fix

Run the final validation:

```bash
# Compare against FP32 baseline
polygraphy run model.onnx --trt --fp16 \
    --precision-constraints prefer \
    --load-inputs inputs.json \
    --load-outputs golden_outputs.json \
    --atol 1e-2 --rtol 1e-2

# Or compare against ONNX-Runtime
polygraphy run model.onnx --trt --fp16 --onnxrt \
    --precision-constraints prefer \
    --atol 1e-2 --rtol 1e-2
```

## Common Patterns and Solutions

### Pattern 1: Exponential Operations

**Symptom:** NaNs in layers with exp, pow, or softmax operations.

**Solution:**
```python
# In layer_precisions.py
def load_network(builder, network):
    for layer in network:
        if layer.type in [trt.LayerType.UNARY, trt.LayerType.SOFTMAX]:
            if layer.type == trt.LayerType.UNARY:
                # Check if it's an exponential operation
                if hasattr(layer, 'op') and layer.op == trt.UnaryOperation.EXP:
                    layer.precision = trt.DataType.FLOAT
                    layer.set_output_type(0, trt.DataType.FLOAT)
    return network
```

### Pattern 2: Large Activation Values

**Symptom:** NaNs appear after certain layers with large intermediate values.

**Solution:** Check input data range and normalize:

```python
# In loader.py
import numpy as np

def load_data():
    data = load_your_data()
    
    # Check statistics
    print(f"Data range: [{np.min(data)}, {np.max(data)}]")
    print(f"Mean: {np.mean(data)}, Std: {np.std(data)}")
    
    # Clip to FP16 safe range if needed
    data = np.clip(data, -65000, 65000)
    
    # Or normalize
    data = (data - np.mean(data)) / (np.std(data) + 1e-8)
    
    return {"input": data}
```

### Pattern 3: Division Operations

**Symptom:** NaNs or Infs in division or normalization layers.

**Solution:**
```python
# Constrain division layers to FP32
def load_network(builder, network):
    for layer in network:
        if layer.type == trt.LayerType.ELEMENTWISE:
            if hasattr(layer, 'op') and layer.op == trt.ElementWiseOperation.DIV:
                layer.precision = trt.DataType.FLOAT
                layer.set_output_type(0, trt.DataType.FLOAT)
    return network
```

## Troubleshooting

### Issue: Myelin Optimizer Errors

If you see:
```
Error Code 2: Internal Error (Operation is not supported by Myelin)
```

**Solutions:**
1. Don't use `--trt-outputs mark all`
2. Use `debug reduce` instead (handles this automatically)
3. Disable Myelin optimizer (may impact performance):

```python
# disable_myelin.py
def create_config(builder, network):
    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.FP16)
    config.set_flag(trt.BuilderFlag.DISABLE_TIMING_CACHE)
    return config
```

```bash
polygraphy run model.onnx --trt --fp16 \
    --trt-config-script disable_myelin.py
```

### Issue: Marking Outputs Changes Behavior

If marking outputs as intermediate tensors changes the failure behavior:

**Solution:** This indicates the issue is sensitive to optimization choices. Use `debug reduce` which handles this automatically, or use the manual binary search approach with smaller groups of outputs.

## Complete Example Script

Here's a complete bash script that automates the debugging process:

```bash
#!/bin/bash

MODEL="model.onnx"
LOADER="loader.py"

echo "Step 1: Initial detection"
polygraphy run $MODEL --trt --fp16 \
    --data-loader-script $LOADER \
    --validate --fail-fast -vv

echo "Step 2: Verify with ONNX-Runtime FP16"
polygraphy surgeon sanitize $MODEL -o model_fp16.onnx --convert-to-fp16
polygraphy run model_fp16.onnx --onnxrt \
    --data-loader-script $LOADER --validate

echo "Step 3: Generate FP32 baseline"
polygraphy run $MODEL --onnxrt \
    --data-loader-script $LOADER \
    --save-inputs inputs.json \
    --save-outputs golden_outputs.json

echo "Step 4: Sanitize model"
polygraphy surgeon sanitize $MODEL -o folded.onnx \
    --fold-constants --override-input-shapes input:[1,3,224,224]

echo "Step 5: Reduce to minimal failing case"
polygraphy debug reduce folded.onnx -o reduced.onnx \
    --mode=bisect --load-inputs inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
        --load-inputs inputs.json \
        --load-outputs golden_outputs.json \
        --atol 1e-2 --rtol 1e-2

echo "Step 6: Inspect reduced model"
polygraphy inspect model reduced.onnx --show layers

echo "Step 7: Test with precision constraints"
polygraphy run $MODEL --trt --fp16 \
    --precision-constraints prefer \
    --data-loader-script $LOADER --validate

echo "Debugging complete!"
```

## Further Reading

- [Debugging TensorRT Accuracy Issues](../../../../how-to/debug_accuracy.md)
- [Working With Reduced Precision](../../../../how-to/work_with_reduced_precision.md)
- [Reducing Failing ONNX Models](../02_reducing_failing_onnx_models/)
- [Comparing Frameworks](../../run/01_comparing_frameworks/)
- [TensorRT Developer Guide - FP16](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#working-with-fp16)

## Summary

Key takeaways for debugging FP16 NaN issues:

1. ✅ Use `debug reduce` for automated minimal case generation
2. ✅ Compare against FP32 baseline and ONNX-Runtime FP16
3. ✅ Use binary search with specific outputs instead of `mark all`
4. ✅ Apply precision constraints to problematic layers
5. ✅ Check input data ranges and normalize if needed
6. ❌ Avoid `--trt-outputs mark all` if it causes Myelin errors
7. ❌ Don't assume all models work in FP16 without validation
