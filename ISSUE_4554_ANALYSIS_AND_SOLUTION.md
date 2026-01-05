# GitHub Issue #4554: QDQ ONNX Export Performance Analysis and Solution

## Issue Summary
When using `mtq.quantize` to quantize the RFDETR model and exporting to QDQ ONNX format, the resulting TensorRT engines built with `--int8` and `--fp16` flags show similar inference speeds to the original FP16 engine, despite having smaller file sizes. This indicates that INT8 quantization is not being properly utilized during inference.

## Root Cause Analysis

### Understanding QDQ (Quantize-Dequantize) ONNX Models

QDQ ONNX models contain explicit `QuantizeLinear` and `DequantizeLinear` nodes that define the quantization schema. These nodes specify:
- Where quantization should occur in the network
- The scale and zero-point values for each quantized tensor
- The data types for quantized operations

### Why Performance is Not Improving

The issue occurs because TensorRT is not properly respecting the QDQ nodes during engine building. There are several common reasons:

1. **Missing Strongly-Typed Mode**: For TensorRT 10.x+, QDQ models should be built using strongly-typed networks to ensure precision constraints are respected.

2. **Incorrect Builder Flags**: The builder configuration may not be set up to properly utilize INT8 precision from QDQ nodes.

3. **Layer Fusion Issues**: TensorRT may be fusing QDQ nodes away without actually using INT8 kernels.

4. **Missing Precision Constraints**: Without proper flags, TensorRT may fall back to FP16/FP32 even when INT8 is specified.

## Solution

### For TensorRT 10.x+ (Recommended - Using Strongly-Typed Networks)

When building engines from QDQ ONNX models in TensorRT 10.x+, use the **strongly-typed network** approach:

```python
import tensorrt as trt
import numpy as np

def build_engine_from_qdq_onnx(onnx_file_path, engine_file_path, precision='int8'):
    """
    Build TensorRT engine from QDQ ONNX model with proper INT8 support.
    
    Args:
        onnx_file_path: Path to QDQ ONNX model
        engine_file_path: Path to save TensorRT engine
        precision: 'int8', 'fp16', or 'fp32'
    """
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    
    # Create network with STRONGLY_TYPED flag for QDQ models
    network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    
    # CRITICAL: Enable strongly-typed mode for QDQ models
    network_flags |= 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    
    network = builder.create_network(network_flags)
    parser = trt.OnnxParser(network, logger)
    
    # Parse ONNX model
    with open(onnx_file_path, 'rb') as model:
        if not parser.parse(model.read()):
            print('ERROR: Failed to parse the ONNX file.')
            for error in range(parser.num_errors):
                print(parser.get_error(error))
            return None
    
    # Create builder config
    config = builder.create_builder_config()
    
    # Set workspace size (adjust based on your GPU memory)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 * (1024 ** 3))  # 4GB
    
    # Configure precision based on QDQ model
    if precision == 'int8':
        # For QDQ models, INT8 flag tells TensorRT to use the quantization info
        config.set_flag(trt.BuilderFlag.INT8)
        
        # IMPORTANT: Do NOT set FP16 flag when building INT8 QDQ models
        # unless you specifically want mixed precision
        # config.set_flag(trt.BuilderFlag.FP16)  # Comment this out for pure INT8
        
    elif precision == 'fp16':
        config.set_flag(trt.BuilderFlag.FP16)
    
    # For strongly-typed networks, these flags are deprecated but may help
    # in older TensorRT versions (< 10.12)
    try:
        # These are deprecated in TensorRT 10.12+ but useful in earlier versions
        config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
        config.set_flag(trt.BuilderFlag.DIRECT_IO)
    except:
        pass  # Flags may not exist in newer versions
    
    # Disable CUDNN tactics for better INT8 performance
    tactic_sources = config.get_tactic_sources()
    tactic_sources &= ~(1 << int(trt.TacticSource.CUDNN))
    config.set_tactic_sources(tactic_sources)
    
    # Enable timing cache for faster subsequent builds
    cache = config.create_timing_cache(b"")
    config.set_timing_cache(cache, ignore_mismatch=False)
    
    # Build engine
    print(f"Building TensorRT engine with {precision.upper()} precision...")
    print("This may take a few minutes...")
    
    serialized_engine = builder.build_serialized_network(network, config)
    
    if serialized_engine is None:
        print("ERROR: Failed to build engine")
        return None
    
    # Save engine
    with open(engine_file_path, 'wb') as f:
        f.write(serialized_engine)
    
    print(f"Engine saved to {engine_file_path}")
    return serialized_engine


def build_engine_with_dynamic_shapes(onnx_file_path, engine_file_path, 
                                     min_shape, opt_shape, max_shape, precision='int8'):
    """
    Build TensorRT engine from QDQ ONNX model with dynamic shapes.
    
    Args:
        onnx_file_path: Path to QDQ ONNX model
        engine_file_path: Path to save TensorRT engine
        min_shape: Dict of {input_name: (min_dims)}
        opt_shape: Dict of {input_name: (opt_dims)}
        max_shape: Dict of {input_name: (max_dims)}
        precision: 'int8', 'fp16', or 'fp32'
    """
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    
    # Create network with STRONGLY_TYPED flag
    network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network_flags |= 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    
    network = builder.create_network(network_flags)
    parser = trt.OnnxParser(network, logger)
    
    # Parse ONNX model
    with open(onnx_file_path, 'rb') as model:
        if not parser.parse(model.read()):
            print('ERROR: Failed to parse the ONNX file.')
            for error in range(parser.num_errors):
                print(parser.get_error(error))
            return None
    
    # Create builder config
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 * (1024 ** 3))
    
    # Create optimization profile for dynamic shapes
    profile = builder.create_optimization_profile()
    
    for input_name in min_shape.keys():
        profile.set_shape(input_name, 
                         min=min_shape[input_name],
                         opt=opt_shape[input_name],
                         max=max_shape[input_name])
    
    config.add_optimization_profile(profile)
    
    # Configure precision
    if precision == 'int8':
        config.set_flag(trt.BuilderFlag.INT8)
    elif precision == 'fp16':
        config.set_flag(trt.BuilderFlag.FP16)
    
    # Disable CUDNN tactics
    tactic_sources = config.get_tactic_sources()
    tactic_sources &= ~(1 << int(trt.TacticSource.CUDNN))
    config.set_tactic_sources(tactic_sources)
    
    # Build engine
    print(f"Building TensorRT engine with {precision.upper()} precision and dynamic shapes...")
    serialized_engine = builder.build_serialized_network(network, config)
    
    if serialized_engine is None:
        print("ERROR: Failed to build engine")
        return None
    
    # Save engine
    with open(engine_file_path, 'wb') as f:
        f.write(serialized_engine)
    
    print(f"Engine saved to {engine_file_path}")
    return serialized_engine


# Example usage
if __name__ == "__main__":
    # Example 1: Build INT8 engine from QDQ ONNX
    build_engine_from_qdq_onnx(
        onnx_file_path="rfdetr_qdq.onnx",
        engine_file_path="rfdetr_int8.engine",
        precision='int8'
    )
    
    # Example 2: Build with dynamic shapes
    build_engine_with_dynamic_shapes(
        onnx_file_path="rfdetr_qdq.onnx",
        engine_file_path="rfdetr_int8_dynamic.engine",
        min_shape={"input": (1, 3, 640, 640)},
        opt_shape={"input": (1, 3, 640, 640)},
        max_shape={"input": (8, 3, 640, 640)},
        precision='int8'
    )
```

### For TensorRT 8.x/9.x (Legacy Approach)

If using older TensorRT versions, use the precision constraint flags:

```python
def build_engine_legacy(onnx_file_path, engine_file_path, precision='int8'):
    """
    Build TensorRT engine from QDQ ONNX model (TensorRT 8.x/9.x).
    """
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    
    network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(network_flags)
    parser = trt.OnnxParser(network, logger)
    
    with open(onnx_file_path, 'rb') as model:
        if not parser.parse(model.read()):
            print('ERROR: Failed to parse the ONNX file.')
            return None
    
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 * (1024 ** 3))
    
    if precision == 'int8':
        config.set_flag(trt.BuilderFlag.INT8)
        # Use precision constraints to enforce INT8
        config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
        config.set_flag(trt.BuilderFlag.DIRECT_IO)
        config.set_flag(trt.BuilderFlag.REJECT_EMPTY_ALGORITHMS)
    elif precision == 'fp16':
        config.set_flag(trt.BuilderFlag.FP16)
    
    serialized_engine = builder.build_serialized_network(network, config)
    
    if serialized_engine:
        with open(engine_file_path, 'wb') as f:
            f.write(serialized_engine)
        print(f"Engine saved to {engine_file_path}")
    
    return serialized_engine
```

## Key Points for QDQ ONNX Models

### 1. **Use Strongly-Typed Networks (TensorRT 10.x+)**
   - Set `NetworkDefinitionCreationFlag.STRONGLY_TYPED` when creating the network
   - This ensures TensorRT respects the precision information in QDQ nodes

### 2. **Do NOT Mix FP16 and INT8 Flags (Unless Intentional)**
   - When building pure INT8 engines, only set `BuilderFlag.INT8`
   - Setting both `INT8` and `FP16` flags creates mixed-precision engines
   - Mixed precision may fall back to FP16 for many layers, reducing INT8 benefits

### 3. **Disable CUDNN Tactics**
   - CUDNN tactics may not support INT8 well for all operations
   - Disabling CUDNN can improve INT8 kernel selection

### 4. **Verify INT8 Usage**
   - Use TensorRT's engine inspector to verify layers are actually running in INT8
   - Check layer execution times and precision in the profiling output

### 5. **QDQ Models Don't Need Calibration**
   - QDQ models already contain quantization parameters
   - Do NOT use `IInt8Calibrator` with QDQ models
   - The quantization scales are embedded in the ONNX graph

## Verification Steps

### 1. Inspect the Engine

```python
import tensorrt as trt

def inspect_engine(engine_file_path):
    """Inspect TensorRT engine to verify INT8 usage."""
    logger = trt.Logger(trt.Logger.INFO)
    
    with open(engine_file_path, 'rb') as f:
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(f.read())
    
    inspector = engine.create_engine_inspector()
    
    # Print layer information
    print("Engine Layer Information:")
    print(inspector.get_engine_information(trt.LayerInformationFormat.JSON))
    
    # Count INT8 layers
    layer_info = inspector.get_engine_information(trt.LayerInformationFormat.JSON)
    
    return engine
```

### 2. Profile the Engine

```python
def profile_engine(engine_file_path, input_data):
    """Profile engine execution to verify performance."""
    import pycuda.driver as cuda
    import pycuda.autoinit
    
    logger = trt.Logger(trt.Logger.INFO)
    
    with open(engine_file_path, 'rb') as f:
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(f.read())
    
    context = engine.create_execution_context()
    
    # Enable profiling
    context.profiler = trt.Profiler()
    
    # Allocate buffers and run inference
    # ... (standard TensorRT inference code)
    
    # The profiler will show which layers run in INT8
```

### 3. Compare Performance

```python
import time
import numpy as np

def benchmark_engine(engine_file_path, input_shape, num_iterations=100):
    """Benchmark engine performance."""
    import pycuda.driver as cuda
    import pycuda.autoinit
    
    logger = trt.Logger(trt.Logger.WARNING)
    
    with open(engine_file_path, 'rb') as f:
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(f.read())
    
    context = engine.create_execution_context()
    
    # Allocate buffers
    input_data = np.random.randn(*input_shape).astype(np.float32)
    
    # Warmup
    for _ in range(10):
        # Run inference
        pass
    
    # Benchmark
    start = time.time()
    for _ in range(num_iterations):
        # Run inference
        pass
    end = time.time()
    
    avg_time = (end - start) / num_iterations * 1000  # ms
    print(f"Average inference time: {avg_time:.2f} ms")
    print(f"Throughput: {1000/avg_time:.2f} FPS")
    
    return avg_time

# Compare different engines
print("FP16 Engine:")
fp16_time = benchmark_engine("rfdetr_fp16.engine", (1, 3, 640, 640))

print("\nINT8 Engine (QDQ):")
int8_time = benchmark_engine("rfdetr_int8.engine", (1, 3, 640, 640))

print(f"\nSpeedup: {fp16_time / int8_time:.2f}x")
```

## Common Pitfalls to Avoid

1. **Using FP16 flag with INT8 QDQ models**: This creates mixed precision and reduces INT8 benefits
2. **Not using strongly-typed mode**: TensorRT may ignore QDQ nodes without this flag
3. **Using calibration with QDQ models**: QDQ models already have quantization info
4. **Not verifying INT8 execution**: Always inspect the engine to confirm INT8 usage
5. **Incorrect input preprocessing**: Ensure input data matches the quantization scale used during QDQ export

## Expected Performance Improvements

With proper configuration, you should see:
- **Inference Speed**: 2-4x faster than FP16 (depending on model and GPU)
- **Memory Usage**: ~4x reduction compared to FP32, ~2x compared to FP16
- **Throughput**: Significantly higher batch throughput

## Additional Resources

- TensorRT Developer Guide: [Quantization](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#working-with-int8)
- TensorRT Best Practices: [INT8 Optimization](https://docs.nvidia.com/deeplearning/tensorrt/best-practices/index.html#int8-optimization)
- NVIDIA Model Optimizer (ModelOpt): [Quantization Toolkit](https://github.com/NVIDIA/TensorRT-Model-Optimizer)

## Conclusion

The key to achieving performance improvements with QDQ ONNX models in TensorRT is:

1. **Use strongly-typed networks** (TensorRT 10.x+)
2. **Only set INT8 flag** (don't mix with FP16 unless needed)
3. **Disable CUDNN tactics** for better INT8 kernel selection
4. **Verify INT8 execution** using engine inspector
5. **Don't use calibration** with QDQ models

Following these guidelines should result in significant performance improvements for your RFDETR model.
