# Solution for GitHub Issue #4502: How to debug TRT FP16 NaN output with Polygraphy

## Issue Summary

The user encountered NaN outputs when running a model with FP16 precision in TensorRT using Polygraphy. When attempting to use `--trt-outputs mark all` to get layer-wise outputs for debugging, they encountered a Myelin optimizer error:

```
Error Code 2: Internal Error ([ShapeHostToDeviceCopy 0] requires bool or uint8 I/O 
but node can not be handled by Myelin. Operation is not supported.)
```

## Root Cause

1. **FP16 NaN Issues**: FP16 has a limited dynamic range (~±65,504) compared to FP32, which can lead to overflow, underflow, or accumulated precision loss, resulting in NaN values.

2. **Myelin Optimizer Error**: Using `--trt-outputs mark all` disables TensorRT's layer fusion optimizations and can trigger errors with the Myelin optimizer for certain operations (especially shape operations, boolean tensors, or specific layer types).

## Solution

We've created comprehensive documentation and tools to address this issue:

### 1. New How-To Guide

**Location**: `tools/Polygraphy/how-to/debug_fp16_nan_issues.md`

This guide provides:
- Systematic approach to debugging FP16 NaN issues
- Alternative methods to identify problematic layers WITHOUT using `--trt-outputs mark all`
- Workarounds for Myelin optimizer errors
- Complete workflow examples

**Key Recommendations**:

✅ **DO**:
- Use `polygraphy debug reduce` for automated minimal case generation
- Use binary search with specific `--trt-outputs` selections
- Compare against FP32 baseline and ONNX-Runtime FP16
- Apply precision constraints to problematic layers

❌ **AVOID**:
- Using `--trt-outputs mark all` if it causes Myelin errors
- Assuming all models work well in FP16 without validation

### 2. New Example with Scripts

**Location**: `tools/Polygraphy/examples/cli/debug/03_debugging_fp16_nan_issues/`

Includes:
- **README.md**: Detailed step-by-step tutorial
- **debug_fp16.sh**: Automated bash script for the complete debugging workflow
- **layer_precisions.py**: Example script for constraining layers to FP32
- **example_loader.py**: Example data loader with FP16 safety checks

### 3. Recommended Debugging Workflow

Instead of using `--trt-outputs mark all`, follow this approach:

#### Step 1: Verify FP16 Compatibility
```bash
# Convert model to FP16 and test with ONNX-Runtime
polygraphy surgeon sanitize model.onnx -o model_fp16.onnx --convert-to-fp16
polygraphy run model_fp16.onnx --onnxrt --data-loader-script loader.py --validate
```

#### Step 2: Generate FP32 Baseline
```bash
polygraphy run model.onnx --onnxrt \
    --data-loader-script loader.py \
    --save-inputs inputs.json \
    --save-outputs golden_outputs.json
```

#### Step 3: Use Debug Reduce (Recommended)
```bash
# Sanitize model
polygraphy surgeon sanitize model.onnx -o folded.onnx \
    --fold-constants --override-input-shapes input0:[1,3,224,224]

# Reduce to minimal failing case
polygraphy debug reduce folded.onnx -o reduced.onnx \
    --mode=bisect --load-inputs inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
        --load-inputs inputs.json \
        --load-outputs golden_outputs.json \
        --atol 1e-2 --rtol 1e-2

# Further refine
polygraphy debug reduce reduced.onnx -o minimal.onnx \
    --mode=linear --load-inputs inputs.json \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
        --load-inputs inputs.json \
        --load-outputs golden_outputs.json \
        --atol 1e-2 --rtol 1e-2
```

#### Step 4: Inspect Minimal Model
```bash
polygraphy inspect model minimal.onnx --show layers
```

#### Step 5: Apply Precision Constraints
```bash
# Quick fix: Use 'prefer' mode
polygraphy run model.onnx --trt --fp16 \
    --precision-constraints prefer \
    --data-loader-script loader.py --validate

# Or use custom layer precision script
polygraphy run model.onnx --trt --fp16 \
    --trt-network-postprocess-script layer_precisions.py \
    --precision-constraints obey \
    --data-loader-script loader.py --validate
```

### 4. Alternative: Manual Binary Search

If you prefer manual control instead of automated reduction:

```bash
# 1. Inspect model
polygraphy inspect model model.onnx --show layers > layers.txt

# 2. Test specific intermediate outputs (not all at once)
polygraphy run model.onnx --trt --fp16 --onnxrt \
    --trt-outputs tensor1 tensor2 tensor3 \
    --onnx-outputs tensor1 tensor2 tensor3 \
    --data-loader-script loader.py

# 3. Narrow down by testing different combinations
```

### 5. Quick Start: Automated Script

Use the provided automation script:

```bash
cd tools/Polygraphy/examples/cli/debug/03_debugging_fp16_nan_issues
./debug_fp16.sh /path/to/model.onnx /path/to/loader.py
```

This script automates the entire debugging workflow and generates a report.

## Why This Approach Works

1. **Avoids Myelin Errors**: By not using `--trt-outputs mark all`, we avoid perturbing the engine building process and triggering Myelin optimizer errors.

2. **Automated Reduction**: `polygraphy debug reduce` automatically finds the minimal failing subgraph without requiring manual layer-by-layer testing.

3. **Preserves Engine Behavior**: The debugging process doesn't change how TensorRT builds the engine, so the failure mode remains consistent.

4. **Systematic**: Follows a proven workflow from detection → isolation → resolution.

## Additional Resources

- **How-To Guide**: `tools/Polygraphy/how-to/debug_fp16_nan_issues.md`
- **Example Tutorial**: `tools/Polygraphy/examples/cli/debug/03_debugging_fp16_nan_issues/README.md`
- **Working with Reduced Precision**: `tools/Polygraphy/how-to/work_with_reduced_precision.md`
- **General Accuracy Debugging**: `tools/Polygraphy/how-to/debug_accuracy.md`

## Summary

The key insight is that **`--trt-outputs mark all` should be avoided when it causes Myelin errors**. Instead:

1. Use `polygraphy debug reduce` for automated minimal case generation
2. Use manual binary search with specific output selections
3. Compare against FP32 baseline and ONNX-Runtime FP16
4. Apply precision constraints to identified problematic layers

This approach provides a robust workflow for debugging FP16 NaN issues without encountering Myelin optimizer errors.
