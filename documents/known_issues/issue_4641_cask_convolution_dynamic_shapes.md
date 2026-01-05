# Issue #4641: Cask Convolution isConsistent Check Failed with Dynamic Shapes

## Problem Description

When building TensorRT engines with dynamic input shapes, certain convolution layer configurations fail with the error:

```
[E] Error[2]: [convBaseBuilder.cpp::nvinfer1::builder::CaskConvBaseBuilder<class nvinfer1::rt::task::CaskConvolutionRunner,-2147483639>::createConvolution::259] 
Error Code 2: Internal Error (Assertion isOpConsistent(convolution.get()) failed. Cask convolution isConsistent check failed.)
```

### Affected Configuration

- **Layer Type**: Convolution with specific parameters
- **Kernel Size**: 4x4
- **Stride**: 4
- **Padding**: 0
- **Input**: Dynamic height dimension
- **TensorRT Versions**: 10.3, 10.13 (and potentially others)

### Symptoms

- Static input shapes build successfully
- Dynamic input shapes fail during engine building
- Error occurs during tactic selection for CaskConvolution

## Root Cause

The Cask convolution implementation in TensorRT has an internal consistency check that fails for certain combinations of:
1. Dynamic input dimensions (especially height)
2. Stride values that evenly divide the kernel size
3. Zero padding
4. Specific input dimension ranges

The consistency check validates that the convolution operation's output dimensions and memory layout are valid across all possible input shapes in the dynamic range. For stride=4, kernel=4, padding=0 configurations, the internal dimension calculations may produce inconsistent results when the input height varies significantly (e.g., from 32 to 480).

## Workarounds

### Workaround 1: Use Smaller Dynamic Range

Instead of using a wide dynamic range (32-480), use multiple optimization profiles with narrower ranges:

```python
# Instead of one wide profile:
# min: [1,3,32,320], opt: [1,3,320,320], max: [1,3,480,640]

# Use multiple profiles:
# Profile 1: min: [1,3,32,320], opt: [1,3,128,320], max: [1,3,256,320]
# Profile 2: min: [1,3,256,320], opt: [1,3,320,320], max: [1,3,480,640]
```

**Implementation:**
```python
import tensorrt as trt

# Create multiple optimization profiles
config = builder.create_builder_config()

# Profile 1: Small inputs
profile1 = builder.create_optimization_profile()
profile1.set_shape("left_image", (1,3,32,320), (1,3,128,320), (1,3,256,320))
profile1.set_shape("right_image", (1,3,32,320), (1,3,128,320), (1,3,256,320))
config.add_optimization_profile(profile1)

# Profile 2: Large inputs
profile2 = builder.create_optimization_profile()
profile2.set_shape("left_image", (1,3,256,320), (1,3,320,320), (1,3,480,640))
profile2.set_shape("right_image", (1,3,256,320), (1,3,320,320), (1,3,480,640))
config.add_optimization_profile(profile2)
```

### Workaround 2: Modify Convolution Parameters

Change the convolution layer to use parameters that don't trigger the consistency check:

**Option A: Add Padding**
```python
# Original (fails):
self.depth_feature_down = nn.Conv2d(depth_feature_dim, dim, kernel_size=4, stride=4, padding=0)

# Modified (may work):
self.depth_feature_down = nn.Conv2d(depth_feature_dim, dim, kernel_size=4, stride=4, padding=1)
# Note: This changes the output dimensions, so adjust subsequent layers accordingly
```

**Option B: Use Different Stride/Kernel Combination**
```python
# Replace single conv with equivalent operations:
self.depth_feature_down = nn.Sequential(
    nn.Conv2d(depth_feature_dim, dim, kernel_size=3, stride=2, padding=1),
    nn.Conv2d(dim, dim, kernel_size=3, stride=2, padding=1)
)
# This achieves similar downsampling (4x) with different parameters
```

**Option C: Use Pooling + Convolution**
```python
self.depth_feature_down = nn.Sequential(
    nn.Conv2d(depth_feature_dim, dim, kernel_size=1, stride=1, padding=0),
    nn.AvgPool2d(kernel_size=4, stride=4)
)
```

### Workaround 3: Disable Cask Convolution Tactics

Force TensorRT to use alternative convolution implementations:

```python
import tensorrt as trt

config = builder.create_builder_config()

# Disable CASK tactics
tactic_sources = 1 << int(trt.TacticSource.CUBLAS) | \
                 1 << int(trt.TacticSource.CUBLAS_LT) | \
                 1 << int(trt.TacticSource.CUDNN)
# Explicitly exclude EDGE_MASK_CONVOLUTIONS and JIT_CONVOLUTIONS
config.set_tactic_sources(tactic_sources)
```

### Workaround 4: Constrain Input Dimensions

Ensure input dimensions are always multiples of the stride:

```python
# Add dimension constraints to your model
# Ensure height and width are always multiples of 16 (or 32)
# This can be done through preprocessing or model design

# Example: Pad inputs to nearest multiple of 32
def pad_to_multiple(tensor, multiple=32):
    h, w = tensor.shape[-2:]
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    return F.pad(tensor, (0, pad_w, 0, pad_h))
```

### Workaround 5: Use ONNX Simplification

Sometimes simplifying the ONNX graph can help:

```bash
pip install onnx-simplifier
python -m onnxsim input.onnx output.onnx
```

Then build the engine from the simplified model.

## Recommended Solution

**For immediate resolution**: Use **Workaround 1** (multiple optimization profiles) as it requires no model changes and maintains accuracy.

**For long-term solution**: Consider **Workaround 2, Option B** (replace with two stride-2 convolutions) as it:
- Avoids the problematic configuration
- Maintains similar receptive field
- Works reliably with dynamic shapes
- May provide better feature extraction

## Testing

After applying a workaround, verify with:

```bash
# Test with polygraphy
polygraphy run model.onnx --trt \
    --trt-min-shapes left_image:[1,3,32,320] right_image:[1,3,32,320] \
    --trt-opt-shapes left_image:[1,3,320,320] right_image:[1,3,320,320] \
    --trt-max-shapes left_image:[1,3,480,640] right_image:[1,3,480,640] \
    --verbose

# Test multiple input sizes
for size in 32 64 128 256 320 384 480; do
    echo "Testing size: ${size}x320"
    polygraphy run model.onnx --trt \
        --input-shapes left_image:[1,3,${size},320] right_image:[1,3,${size},320]
done
```

## Status

This is a known limitation in TensorRT's Cask convolution implementation. The issue has been reported to NVIDIA and is being tracked internally.

## Related Issues

- Similar issues may occur with other stride=kernel_size configurations
- Particularly affects models with aggressive downsampling layers
- More common in stereo vision and depth estimation models

## Additional Resources

- [TensorRT Best Practices Guide - Dynamic Shapes](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#work_dynamic_shapes)
- [TensorRT Optimization Profiles](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#opt_profiles)
- [Polygraphy Documentation](https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy)
