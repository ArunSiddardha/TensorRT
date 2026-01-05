# QDQ ONNX Model Optimization for TensorRT

This guide provides solutions for optimizing QDQ (Quantize-Dequantize) ONNX models with TensorRT to achieve maximum INT8 performance.

## Problem Statement

When converting QDQ ONNX models (e.g., from NVIDIA Model Optimizer/MTQ) to TensorRT engines with `--int8` and `--fp16` flags, the resulting engines may show similar inference speeds to FP16-only engines, despite having smaller file sizes. This indicates that INT8 quantization is not being properly utilized.

## Root Cause

The issue occurs because TensorRT is not properly respecting the QDQ nodes in the ONNX graph. Common causes include:

1. **Missing Strongly-Typed Mode** (TensorRT 10.x+): QDQ models require strongly-typed networks
2. **Incorrect Builder Flags**: Mixing INT8 and FP16 flags creates mixed precision
3. **CUDNN Tactics**: Some CUDNN tactics don't support INT8 well
4. **Missing Precision Constraints**: TensorRT may fall back to FP16/FP32

## Solution Overview

### Key Requirements for QDQ Models

1. ✅ **Use Strongly-Typed Networks** (TensorRT 10.x+)
2. ✅ **Set Only INT8 Flag** (don't mix with FP16 unless needed)
3. ✅ **Disable CUDNN Tactics** for better INT8 kernel selection
4. ✅ **No Calibration Needed** (QDQ models have embedded scales)
5. ✅ **Verify INT8 Execution** using engine inspector

## Quick Start

### 1. Build INT8 Engine from QDQ ONNX

```bash
# Basic usage
python build_qdq_engine.py \
    --onnx rfdetr_qdq.onnx \
    --engine rfdetr_int8.engine \
    --precision int8

# With dynamic shapes
python build_qdq_engine.py \
    --onnx rfdetr_qdq.onnx \
    --engine rfdetr_int8.engine \
    --precision int8 \
    --min-shape 1,3,640,640 \
    --opt-shape 1,3,640,640 \
    --max-shape 8,3,640,640

# With timing cache (faster subsequent builds)
python build_qdq_engine.py \
    --onnx rfdetr_qdq.onnx \
    --engine rfdetr_int8.engine \
    --precision int8 \
    --timing-cache timing.cache

# Inspect the built engine
python build_qdq_engine.py \
    --onnx rfdetr_qdq.onnx \
    --engine rfdetr_int8.engine \
    --precision int8 \
    --inspect
```

### 2. Benchmark Performance

```bash
# Benchmark single engine
python benchmark_engine.py \
    --engine rfdetr_int8.engine \
    --input-shape 1,3,640,640 \
    --iterations 100

# Compare FP16 vs INT8
python benchmark_engine.py \
    --compare rfdetr_fp16.engine rfdetr_int8.engine \
    --input-shape 1,3,640,640 \
    --iterations 100

# Test multiple batch sizes
python benchmark_engine.py \
    --engine rfdetr_int8.engine \
    --input-shape 1,3,640,640 \
    --batch-sizes 1,2,4,8
```

## Detailed Usage

### Building Engines

The `build_qdq_engine.py` script provides a complete solution for building TensorRT engines from QDQ ONNX models:

**Options:**
- `--onnx`: Path to QDQ ONNX model (required)
- `--engine`: Path to save TensorRT engine (required)
- `--precision`: Precision mode - `int8`, `fp16`, `fp32`, or `mixed` (default: int8)
- `--workspace`: Workspace size in GB (default: 4.0)
- `--min-shape`: Minimum input shape for dynamic shapes
- `--opt-shape`: Optimal input shape for dynamic shapes
- `--max-shape`: Maximum input shape for dynamic shapes
- `--timing-cache`: Path to timing cache file
- `--inspect`: Inspect the built engine to verify INT8 usage
- `--verbose`: Enable verbose logging

**Precision Modes:**
- `int8`: Pure INT8 execution (recommended for QDQ models)
- `fp16`: FP16 execution
- `fp32`: FP32 execution
- `mixed`: Mixed INT8 + FP16 (fallback to FP16 when needed)

### Benchmarking

The `benchmark_engine.py` script helps verify performance improvements:

**Options:**
- `--engine`: Path to single engine to benchmark
- `--compare`: Compare multiple engines
- `--input-shape`: Input shape (e.g., 1,3,640,640)
- `--iterations`: Number of benchmark iterations (default: 100)
- `--warmup`: Number of warmup iterations (default: 10)
- `--batch-sizes`: Test multiple batch sizes (e.g., 1,2,4,8)
- `--verbose`: Enable verbose logging

**Metrics Reported:**
- Average, Min, Max latency
- P50, P95, P99 latency percentiles
- Throughput (FPS)
- Samples per second
- Speedup comparison (when comparing engines)

## Expected Performance

With proper configuration, you should see:

| Metric | FP32 | FP16 | INT8 (QDQ) |
|--------|------|------|------------|
| **Latency** | 1.0x | 2-3x faster | 3-5x faster |
| **Memory** | 1.0x | 0.5x | 0.25x |
| **Throughput** | 1.0x | 2-3x | 3-5x |

*Note: Actual speedup depends on model architecture, GPU, and batch size*

## Common Issues and Solutions

### Issue 1: No Performance Improvement

**Symptoms:**
- INT8 engine has similar speed to FP16 engine
- Engine size is smaller but inference time is the same

**Solution:**
```bash
# Make sure to use strongly-typed mode (automatic in build_qdq_engine.py)
# Do NOT set both INT8 and FP16 flags
python build_qdq_engine.py --onnx model.onnx --engine model.engine --precision int8
```

### Issue 2: Build Fails with Precision Errors

**Symptoms:**
- Engine build fails with precision constraint errors
- "No implementation found" errors

**Solution:**
```bash
# Try mixed precision mode
python build_qdq_engine.py --onnx model.onnx --engine model.engine --precision mixed
```

### Issue 3: Accuracy Loss

**Symptoms:**
- INT8 engine produces different results than FP16
- Accuracy metrics are lower

**Solution:**
1. Verify QDQ model was properly quantized with calibration data
2. Check input preprocessing matches quantization scale
3. Use mixed precision for sensitive layers
4. Re-quantize model with more calibration data

### Issue 4: Dynamic Shapes Not Working

**Symptoms:**
- Engine fails with dynamic input sizes
- "Binding shape mismatch" errors

**Solution:**
```bash
# Specify min/opt/max shapes during build
python build_qdq_engine.py \
    --onnx model.onnx \
    --engine model.engine \
    --precision int8 \
    --min-shape 1,3,640,640 \
    --opt-shape 4,3,640,640 \
    --max-shape 8,3,640,640
```

## Verification Steps

### 1. Inspect Engine Layers

```bash
python build_qdq_engine.py \
    --onnx model.onnx \
    --engine model.engine \
    --precision int8 \
    --inspect
```

This will:
- Show layer precision distribution
- Save detailed inspection to JSON file
- Verify INT8 layers are present

### 2. Profile Engine Execution

```python
import tensorrt as trt

# Load engine
with open('model.engine', 'rb') as f:
    runtime = trt.Runtime(trt.Logger(trt.Logger.INFO))
    engine = runtime.deserialize_cuda_engine(f.read())

# Create context with profiler
context = engine.create_execution_context()
context.profiler = trt.Profiler()

# Run inference (profiler will show layer timings and precisions)
```

### 3. Compare Outputs

```python
import numpy as np

# Run inference with both engines
fp16_output = run_inference('model_fp16.engine', input_data)
int8_output = run_inference('model_int8.engine', input_data)

# Compare outputs
diff = np.abs(fp16_output - int8_output)
print(f"Max difference: {np.max(diff)}")
print(f"Mean difference: {np.mean(diff)}")
```

## Best Practices

### 1. Model Quantization
- Use NVIDIA Model Optimizer (ModelOpt) or TensorRT Quantization Toolkit (TQT)
- Provide representative calibration data
- Validate accuracy before exporting to ONNX

### 2. Engine Building
- Use strongly-typed mode for TensorRT 10.x+
- Set only INT8 flag for pure INT8 execution
- Disable CUDNN tactics for better INT8 performance
- Use timing cache for faster subsequent builds

### 3. Inference
- Warm up the engine before benchmarking
- Use appropriate batch sizes for your use case
- Profile to identify bottlenecks
- Monitor GPU utilization

### 4. Debugging
- Always inspect the built engine
- Compare outputs with FP16/FP32 baseline
- Check layer precision distribution
- Profile execution times

## Integration Example

```python
import tensorrt as trt
import numpy as np
import pycuda.driver as cuda
import pycuda.autoinit

class TRTInference:
    def __init__(self, engine_path):
        # Load engine
        with open(engine_path, 'rb') as f:
            runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
            self.engine = runtime.deserialize_cuda_engine(f.read())
        
        self.context = self.engine.create_execution_context()
        
        # Allocate buffers
        self.inputs = []
        self.outputs = []
        self.bindings = []
        
        for i in range(self.engine.num_bindings):
            shape = self.engine.get_binding_shape(i)
            dtype = trt.nptype(self.engine.get_binding_dtype(i))
            
            # Allocate memory
            size = np.prod(shape)
            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)
            
            self.bindings.append(int(device_mem))
            
            if self.engine.binding_is_input(i):
                self.inputs.append({'host': host_mem, 'device': device_mem})
            else:
                self.outputs.append({'host': host_mem, 'device': device_mem})
    
    def infer(self, input_data):
        # Copy input to device
        self.inputs[0]['host'][:] = input_data.ravel()
        cuda.memcpy_htod(self.inputs[0]['device'], self.inputs[0]['host'])
        
        # Run inference
        self.context.execute_v2(bindings=self.bindings)
        
        # Copy output from device
        cuda.memcpy_dtoh(self.outputs[0]['host'], self.outputs[0]['device'])
        
        return self.outputs[0]['host']

# Usage
trt_infer = TRTInference('model_int8.engine')
output = trt_infer.infer(input_data)
```

## Additional Resources

- [TensorRT Developer Guide - Quantization](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#working-with-int8)
- [TensorRT Best Practices - INT8 Optimization](https://docs.nvidia.com/deeplearning/tensorrt/best-practices/index.html#int8-optimization)
- [NVIDIA Model Optimizer Documentation](https://github.com/NVIDIA/TensorRT-Model-Optimizer)
- [TensorRT Python API Reference](https://docs.nvidia.com/deeplearning/tensorrt/api/python_api/)

## Support

For issues related to:
- **TensorRT**: [TensorRT GitHub Issues](https://github.com/NVIDIA/TensorRT/issues)
- **Model Optimizer**: [ModelOpt GitHub Issues](https://github.com/NVIDIA/TensorRT-Model-Optimizer/issues)
- **General Questions**: [NVIDIA Developer Forums](https://forums.developer.nvidia.com/c/accelerated-computing/deep-learning/tensorrt/)

## License

These scripts are provided under the Apache 2.0 license. See LICENSE file for details.
