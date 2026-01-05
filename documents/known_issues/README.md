# TensorRT Known Issues and Workarounds

This directory contains documentation and tools for known issues in TensorRT.

## Issue #4641: Cask Convolution isConsistent Check Failed with Dynamic Shapes

### Quick Summary

When building TensorRT engines with dynamic input shapes, convolution layers with `kernel_size=stride` and `padding=0` (especially with stride≥4) may fail with:

```
Error Code 2: Internal Error (Assertion isOpConsistent(convolution.get()) failed. 
Cask convolution isConsistent check failed.)
```

### Files

- **[issue_4641_cask_convolution_dynamic_shapes.md](issue_4641_cask_convolution_dynamic_shapes.md)** - Detailed documentation of the issue, root cause, and all workarounds
- **[issue_4641_workaround_examples.py](issue_4641_workaround_examples.py)** - Python code examples demonstrating each workaround
- **[issue_4641_diagnostic_tool.py](issue_4641_diagnostic_tool.py)** - Automated diagnostic and fix generation tool

### Quick Start

#### 1. Diagnose Your Model

```bash
python issue_4641_diagnostic_tool.py --onnx your_model.onnx
```

This will:
- Analyze your ONNX model for problematic convolution patterns
- Check for dynamic dimensions
- Provide specific recommendations

#### 2. Test with Polygraphy (Optional)

```bash
python issue_4641_diagnostic_tool.py --onnx your_model.onnx --test
```

This will test both static and dynamic shapes to confirm if the issue is present.

#### 3. Generate Fixed Build Script

```bash
python issue_4641_diagnostic_tool.py --onnx your_model.onnx \
    --generate-build-script output.engine
```

This creates a Python script that builds your TensorRT engine with workarounds applied.

### Recommended Workarounds

#### Option 1: Multiple Optimization Profiles (Easiest)

No model changes required. Use multiple narrower dynamic ranges instead of one wide range:

```python
# Profile 1: Small inputs (32-256)
profile1.set_shape("input", (1,3,32,320), (1,3,128,320), (1,3,256,320))

# Profile 2: Large inputs (256-480)
profile2.set_shape("input", (1,3,256,320), (1,3,320,320), (1,3,480,640))
```

**Pros:** No model modification, maintains accuracy
**Cons:** Slightly larger engine size

#### Option 2: Modify Convolution Architecture

Replace problematic convolutions in your PyTorch/TensorFlow model:

```python
# Original (problematic)
self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=4, stride=4, padding=0)

# Fixed: Two stride-2 convolutions
self.conv = nn.Sequential(
    nn.Conv2d(in_ch, mid_ch, kernel_size=3, stride=2, padding=1),
    nn.Conv2d(mid_ch, out_ch, kernel_size=3, stride=2, padding=1)
)
```

**Pros:** Permanent fix, often better feature extraction
**Cons:** Requires model retraining

#### Option 3: Disable Cask Tactics

Force TensorRT to use alternative convolution implementations:

```python
config.set_tactic_sources(
    1 << int(trt.TacticSource.CUBLAS) |
    1 << int(trt.TacticSource.CUBLAS_LT) |
    1 << int(trt.TacticSource.CUDNN)
)
```

**Pros:** No model changes
**Cons:** May be slower, not guaranteed to work

### Testing Your Fix

After applying a workaround, verify it works:

```bash
# Test with polygraphy
polygraphy run model.onnx --trt \
    --trt-min-shapes input:[1,3,32,320] \
    --trt-opt-shapes input:[1,3,320,320] \
    --trt-max-shapes input:[1,3,480,640]

# Test multiple sizes
for size in 32 64 128 256 320 384 480; do
    polygraphy run model.onnx --trt \
        --input-shapes input:[1,3,${size},320]
done
```

### Additional Resources

- [TensorRT Developer Guide - Dynamic Shapes](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#work_dynamic_shapes)
- [TensorRT Best Practices](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#best-practices)
- [Polygraphy Documentation](https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy)

### Getting Help

If the workarounds don't resolve your issue:

1. Check the [TensorRT Release Notes](https://docs.nvidia.com/deeplearning/tensorrt/release-notes/) for updates
2. Search [TensorRT GitHub Issues](https://github.com/NVIDIA/TensorRT/issues)
3. Post on [NVIDIA Developer Forums](https://forums.developer.nvidia.com/c/ai/tensorrt/)
4. Include:
   - TensorRT version
   - CUDA version
   - GPU model
   - ONNX model (if shareable)
   - Full error log
   - Output from diagnostic tool

### Contributing

Found a new workaround or improvement? Please contribute:

1. Test your solution thoroughly
2. Document it clearly
3. Submit a pull request

See [CONTRIBUTING.md](../../CONTRIBUTING.md) for guidelines.
