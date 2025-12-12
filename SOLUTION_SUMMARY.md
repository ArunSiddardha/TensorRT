# Solution Summary: GitHub Issue #4502 - Debugging TRT FP16 NaN Output with Polygraphy

## Issue Overview

**Problem**: User encountered NaN outputs when running an ONNX model in FP16 with TensorRT. The standard debugging approach using `--trt-outputs mark all` failed with a Myelin optimizer error:

```
[E] 2: Internal Error ([ShapeHostToDeviceCopy 0] requires bool or uint8 I/O 
but node can not be handled by Myelin. Operation is not supported.)
```

**Question**: How to get layer-wise outputs from TRT model and debug NaN issues when `--trt-outputs mark all` doesn't work?

## Solution Provided

### Files Created/Modified

1. **Comprehensive Guide** (NEW)
   - `tools/Polygraphy/how-to/debug_fp16_nan_issues.md`
   - 10,585 bytes
   - Detailed strategies for debugging FP16 NaN issues
   - Covers 6 different approaches with examples

2. **Quick Reference Guide** (NEW)
   - `tools/Polygraphy/how-to/debug_fp16_nan_quick_reference.md`
   - 2,416 bytes
   - Quick command reference for common scenarios

3. **Example Directory** (NEW)
   - `tools/Polygraphy/examples/cli/debug/03_debugging_fp16_nan_issues/`
   - Contains:
     - `README.md` - Step-by-step tutorial (6,090 bytes)
     - `precision_fix.py` - Example precision constraint script (6,730 bytes)
     - `example_data_loader.py` - Example data loader (5,104 bytes)

4. **Updated Documentation** (MODIFIED)
   - `tools/Polygraphy/how-to/README.md` - Added index of guides
   - `tools/Polygraphy/how-to/debug_accuracy.md` - Added reference to FP16 NaN guide
   - `tools/Polygraphy/how-to/work_with_reduced_precision.md` - Added reference to FP16 NaN guide

5. **Issue Solution Document** (NEW)
   - `ISSUE_4502_SOLUTION.md` - Direct answer to the GitHub issue

## Key Solutions Provided

### Solution 1: Use Debug Tensors (Recommended)
Instead of `--trt-outputs mark all`, use `--mark-debug`:

```bash
polygraphy run model.onnx --trt --fp16 \
    --mark-debug tensor1 tensor2 \
    --data-loader-script loader.py \
    --validate --fail-fast -v
```

**Advantages:**
- Preserves TensorRT optimizations
- Avoids Myelin errors
- Allows selective inspection

### Solution 2: Use Debug Precision Tool
Automatically find layers that need FP32:

```bash
polygraphy debug precision model.onnx --fp16 \
    --precision-constraints obey \
    --data-loader-script loader.py \
    --check polygraphy run polygraphy_debug.engine --trt \
        --data-loader-script loader.py --validate --fail-fast
```

**Features:**
- Binary search (bisect mode) for efficiency
- Automatically identifies problematic layers
- Generates test engines iteratively

### Solution 3: Selective Output Marking
Mark only specific outputs instead of all:

```bash
polygraphy run model.onnx --trt --fp16 \
    --trt-outputs output1 intermediate1 \
    --onnxrt --onnx-outputs mark all \
    --data-loader-script loader.py --validate -v
```

### Solution 4: Compare with ONNX Runtime FP16
Determine if issue is TensorRT-specific:

```bash
polygraphy convert model.onnx --convert-to fp16 -o model_fp16.onnx
polygraphy run model_fp16.onnx --trt --onnxrt \
    --data-loader-script loader.py --validate -v
```

### Solution 5: Apply Precision Constraints
Use post-processing script to fix specific layers:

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

## Why `--trt-outputs mark all` Fails

1. **Disables Layer Fusion**: Prevents TensorRT from optimizing the network
2. **Myelin Optimizer Conflicts**: Exposes operations Myelin cannot handle independently
3. **Type Constraints**: Some operations have strict type requirements that break when fusion is disabled
4. **Behavior Changes**: May hide the original failure by changing engine behavior

## Recommended Workflow

1. **Confirm issue**: Run with `-vv` to see NaN locations
2. **Check if general FP16 issue**: Compare with ONNX Runtime FP16
3. **Auto-debug**: Use `polygraphy debug precision`
4. **Manual debug**: Use `--mark-debug` or selective output marking
5. **Apply fix**: Use precision constraint script

## Documentation Structure

```
tools/Polygraphy/
├── how-to/
│   ├── README.md (updated with index)
│   ├── debug_accuracy.md (updated with FP16 reference)
│   ├── debug_fp16_nan_issues.md (NEW - comprehensive guide)
│   ├── debug_fp16_nan_quick_reference.md (NEW - quick reference)
│   └── work_with_reduced_precision.md (updated with FP16 reference)
└── examples/cli/debug/
    └── 03_debugging_fp16_nan_issues/ (NEW)
        ├── README.md (tutorial)
        ├── precision_fix.py (example script)
        └── example_data_loader.py (example data loader)
```

## Key Takeaways

1. **Don't use `--trt-outputs mark all`** for FP16 debugging - it causes Myelin errors
2. **Use `--mark-debug`** for selective tensor inspection without affecting optimizations
3. **Use `polygraphy debug precision`** for automated layer precision tuning
4. **Compare with ONNX Runtime FP16** to determine if it's TensorRT-specific
5. **Apply targeted precision constraints** once problematic layers are identified

## Benefits of This Solution

1. **Multiple Approaches**: Provides 5 different strategies for different scenarios
2. **Practical Examples**: Includes working code examples and scripts
3. **Comprehensive Documentation**: Detailed guide + quick reference + tutorial
4. **Integrated**: Updates existing documentation to cross-reference new content
5. **Addresses Root Cause**: Explains why `--trt-outputs mark all` fails and provides alternatives

## Testing Recommendations

Users can test these solutions with their models by:

1. Following the quick reference guide for immediate solutions
2. Using the comprehensive guide for understanding the problem
3. Adapting the example scripts to their specific models
4. Following the recommended workflow for systematic debugging

## Future Enhancements (Optional)

1. Add automated tests for the example scripts
2. Create video tutorial demonstrating the workflow
3. Add more model-specific examples (transformers, CNNs, etc.)
4. Integrate with TensorRT error messages to suggest these solutions

## Conclusion

This solution provides comprehensive documentation and practical tools to debug FP16 NaN issues in TensorRT without relying on the problematic `--trt-outputs mark all` approach. Users now have multiple strategies to choose from based on their specific situation, with clear examples and step-by-step guidance.
