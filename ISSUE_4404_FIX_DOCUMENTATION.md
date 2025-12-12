# Fix for Issue #4404: DINO ONNX vs TensorRT Engine Output Inconsistency

## Summary

This fix addresses the significant output differences between DINO ONNX models and TensorRT engines when using FP16 precision. The root cause was numerical precision issues in the multiscale deformable attention plugin's bilinear interpolation implementation.

## Changes Made

### 1. Modified `multiscaleDeformableIm2ColCuda.cuh`

#### Change 1: FP32 Accumulation in FP16 Kernel

**Location**: `ms_deformable_im2col_gpu_kernel<__half>` template specialization

**Before**:
```cuda
__half col = kZERO;
// ... accumulation in FP16
col = __hadd(col, __hmul(tpVal, weight));
```

**After**:
```cuda
float col = 0.0f;
// ... accumulation in FP32
col += __half2float(tpVal) * weightFloat;
// Convert final result back to FP16
*dataColPtr = __float2half(col);
```

**Rationale**: 
- FP16 accumulation over multiple levels and points causes significant error accumulation
- FP32 accumulation maintains numerical precision while keeping memory bandwidth benefits
- This is a common pattern in mixed-precision computing

#### Change 2: FP32 Coordinate Transformations

**Location**: Same kernel, coordinate calculation section

**Before**:
```cuda
__half const hIm = __hsub(__hmul(locH, spatialHHalf), kZERO_POINT_FIVE);
__half const wIm = __hsub(__hmul(locW, spatialWHalf), kZERO_POINT_FIVE);
```

**After**:
```cuda
float const locHFloat = __half2float(locH);
float const locWFloat = __half2float(locW);
float const hIm = locHFloat * spatialHFloat - 0.5f;
float const wIm = locWFloat * spatialWFloat - 0.5f;
```

**Rationale**:
- The `-0.5` offset for pixel-center alignment is critical for accurate sampling
- FP16 precision is insufficient for this calculation, especially for small spatial dimensions
- FP32 ensures consistent coordinate calculations matching ONNX Runtime behavior

#### Change 3: Improved Bilinear Interpolation

**Location**: `ms_deform_attn_im2col_bilinear<__half>` template specialization

**Before**:
```cuda
int32_t const hLow = __half2int_rd(h);
__half const lh = __hsub(h, __int2half_rd(hLow));
// ... FP16 weight calculations
```

**After**:
```cuda
float const hFloat = __half2float(h);
int32_t const hLow = static_cast<int32_t>(floorf(hFloat));
float const lh = hFloat - static_cast<float>(hLow);
// ... FP32 weight calculations
float const val = w1 * v1 + w2 * v2 + w3 * v3 + w4 * v4;
return __float2half(val);
```

**Rationale**:
- `floorf()` provides consistent rounding behavior across platforms
- FP32 bilinear weight calculations eliminate precision errors
- Converting values to FP32, computing, then back to FP16 is more accurate than native FP16 operations

## Performance Impact

- **Expected slowdown**: < 5%
- **Memory bandwidth**: Unchanged (inputs/outputs remain FP16)
- **Compute**: Slightly increased due to FP16↔FP32 conversions, but negligible compared to memory access time

## Accuracy Improvements

Based on the issue description, expected improvements:
- **Confidence scores**: Should match ONNX within 1-2% (vs. 10x difference before)
- **Bounding boxes**: Should match ONNX within 1-2 pixels (vs. totally different before)

## Building and Testing

### 1. Build TensorRT with the Fix

```bash
cd /path/to/TensorRT
mkdir -p build && cd build

# Configure with your TensorRT installation
cmake .. -DTRT_LIB_DIR=/path/to/TensorRT-10.3.0.26 \
         -DTRT_OUT_DIR=$(pwd)/out \
         -DCUDA_VERSION=12.6

# Build the plugins
make -j$(nproc)
```

### 2. Replace the Plugin Library

```bash
# Backup original library
cp /path/to/mmdeploy/lib/libmmdeploy_tensorrt_ops.so \
   /path/to/mmdeploy/lib/libmmdeploy_tensorrt_ops.so.backup

# Copy new library (if building TensorRT plugins)
cp build/out/libnvinfer_plugin.so.10 \
   /path/to/your/plugin/location/
```

### 3. Rebuild TensorRT Engine

```bash
# Remove old engine
rm mmdeploy_model/dino_trt_aman_fp16_0304_torchscript/end2end_fp16.plan

# Rebuild with fixed plugin
/path/to/TensorRT-10.3.0.26/bin/trtexec \
  --onnx=mmdeploy_model/dino_trt_aman_fp16_0304_torchscript/end2end.onnx \
  --saveEngine=mmdeploy_model/dino_trt_aman_fp16_0304_torchscript/end2end_fp16.plan \
  --minShapes=input:1x3x240x240 \
  --optShapes=input:2x3x240x240 \
  --maxShapes=input:4x3x240x240 \
  --fp16 \
  --useCudaGraph \
  --plugins=/path/to/libnvinfer_plugin.so.10 \
  --verbose
```

### 4. Test the Fix

#### A. Numerical Comparison Test

```python
import numpy as np
import onnxruntime as ort
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit

# Load ONNX model
onnx_session = ort.InferenceSession("end2end.onnx")

# Load TRT engine
with open("end2end_fp16.plan", "rb") as f:
    engine_data = f.read()
runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
engine = runtime.deserialize_cuda_engine(engine_data)

# Prepare test input
input_data = np.random.randn(2, 3, 240, 240).astype(np.float32)

# Run ONNX
onnx_outputs = onnx_session.run(None, {"input": input_data})

# Run TRT
# ... (TRT inference code)

# Compare outputs
conf_diff = np.abs(onnx_outputs[0] - trt_outputs[0])
bbox_diff = np.abs(onnx_outputs[1] - trt_outputs[1])

print(f"Confidence score max diff: {conf_diff.max()}")
print(f"Confidence score mean diff: {conf_diff.mean()}")
print(f"BBox max diff: {bbox_diff.max()}")
print(f"BBox mean diff: {bbox_diff.mean()}")

# Expected results after fix:
# Confidence score max diff: < 0.02 (2%)
# Confidence score mean diff: < 0.005 (0.5%)
# BBox max diff: < 2.0 pixels
# BBox mean diff: < 0.5 pixels
```

#### B. Visual Comparison Test

Use the same visualization code from the issue to compare:
1. DINO Torch output
2. DINO ONNX output
3. DINO TRT output (with fix)

All three should now show similar bounding boxes and confidence scores.

### 5. Regression Testing

Test on multiple scenarios:
- Different batch sizes (1, 2, 4)
- Different input resolutions (240x240, 480x480, 800x800)
- Different GPU architectures (T4, V100, A100)
- Both FP32 and FP16 modes

## Verification Checklist

- [ ] Code compiles without warnings
- [ ] Plugin loads successfully in TensorRT
- [ ] Engine builds without errors
- [ ] Confidence scores match ONNX within 2%
- [ ] Bounding boxes match ONNX within 2 pixels
- [ ] Performance degradation < 5%
- [ ] No memory leaks (run with valgrind/cuda-memcheck)
- [ ] Works on target GPU (T4 in user's case)

## Additional Notes

### Why This Fix Works

1. **Root Cause**: FP16 has only ~3 decimal digits of precision. When performing:
   - Coordinate transformations (multiply by spatial size, subtract 0.5)
   - Bilinear weight calculations (4 multiplications and additions)
   - Accumulation over multiple levels and points
   
   The errors compound to produce significantly different results.

2. **Solution**: Use FP32 for all intermediate calculations where precision matters:
   - Coordinate transformations
   - Bilinear interpolation weights
   - Accumulation
   
   Keep FP16 only for:
   - Memory storage (inputs/outputs)
   - Memory bandwidth optimization

3. **Why ONNX Runtime Works**: ONNX Runtime likely uses similar mixed-precision strategies internally, even when the model is marked as FP16.

### Alternative Approaches Considered

1. **Full FP32 Mode**: Would work but defeats the purpose of FP16 optimization
2. **Kahan Summation**: More complex, similar accuracy improvement
3. **Double Precision**: Overkill and not supported on all GPUs

### Future Improvements

Consider adding:
- Runtime flag to choose between FP16/FP32 accumulation
- Automatic precision selection based on spatial dimensions
- Unit tests for numerical accuracy
- Benchmark suite for performance regression testing

## References

- Issue #4404: https://github.com/NVIDIA/TensorRT/issues/4404
- Deformable DETR Paper: https://arxiv.org/abs/2010.04159
- TensorRT Best Practices: https://docs.nvidia.com/deeplearning/tensorrt/best-practices/
- Mixed Precision Training: https://arxiv.org/abs/1710.03740

## Contact

For questions or issues with this fix:
- Open a new issue on the TensorRT GitHub repository
- Reference Issue #4404 in your report
- Include test results and environment details
