# GitHub Issue #4554: QDQ ONNX Export Performance Analysis and Solution

## Issue Summary
When using `mtq.quantize` to quantize the RFDETR model and exporting to QDQ ONNX format, the resulting TensorRT engines built with `--int8` and `--fp16` flags show similar inference speeds to the original FP16 engine, despite having smaller file sizes. This indicates that the INT8 quantization is not being properly utilized during inference.

## Root Cause Analysis

### Understanding QDQ (Quantize-Dequantize) ONNX Models

QDQ ONNX models contain explicit `QuantizeLinear` and `DequantizeLinear` nodes that define the quantization schema. These nodes specify:
- Where quantization should occur in the network
- The scale and zero-point values for each quantized tensor
- The data types for quantized operations

### Why Performance is Not Improving

The issue occurs because TensorRT is not properly respecting the QDQ nodes during engine building. There are several common reasons:

1. **Missing Strongly-Typed Mode**: For TensorRT 10.x+, QDQ models should be built using strongly-typed networks, which respect the precision annotations in the ONNX graph.

2. **Incorrect Builder Flags**: The builder configuration may not be set up to properly utilize INT8 precision from QDQ nodes.

3. **Layer Fusion Issues**: TensorRT may be fusing QDQ nodes away without actually using INT8 kernels.

4. **Precision Constraints Not Enforced**: Without proper flags, TensorRT may fall back to FP16/FP32 even when INT8 is specified.

## Solution

### For TensorRT 10.x and Later (Recommended)

When building engines from QDQ ONNX models, use **strongly-typed mode** which properly respects the quantization annotations:

```python
import tensorrt as trt
import numpy as np

def build_engine_from_qdq_onnx(onnx_file_path, engine_file_path, fp16=False):
    """
    Build TensorRT engine from QDQ ONNX model using strongly-typed mode.
    
    Args:
        onnx_file_path: Path to the QDQ ONNX model
        engine_file_path: Path to save the TensorRT engine
        fp16: Whether to enable FP16 mode (for mixed precision)
    """
    logger = trt.Logger(trt.Logger.INFO)
    
    # Create builder with strongly-typed flag
    builder = trt.Builder(logger)
    
    # CRITICAL: Use STRONGLY_TYPED flag for QDQ models
    network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(network_flags)
    
    # Parse ONNX model
    parser = trt.OnnxParser(network, logger)
    
    with open(onnx_file_path, 'rb') as model:
        if not parser.parse(model.read()):
            print('ERROR: Failed to parse the ONNX file.')
            for error in range(parser.num_errors):
                print(parser.get_error(error))
            return None
    
    # Configure builder
    config = builder.create_builder_config()
    
    # Set memory pool limit (adjust based on your GPU)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 * (1024 ** 3))  # 4GB
    
    # Enable FP16 if requested (for mixed INT8/FP16 precision)
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    
    # IMPORTANT: For strongly-typed networks, do NOT set INT8 flag
    # The precision is already defined in the QDQ nodes
    
    # Set optimization profiles for dynamic shapes (if needed)
    if network.num_inputs > 0:
        input_tensor = network.get_input(0)
        if -1 in input_tensor.shape:
            profile = builder.create_optimization_profile()
            # Example for batch size dynamic shape
            # Adjust min/opt/max shapes based on your model
            min_shape = (1, *input_tensor.shape[1:])
            opt_shape = (4, *input_tensor.shape[1:])
            max_shape = (8, *input_tensor.shape[1:])
            
            # Replace -1 with actual values
            min_shape = tuple(1 if x == -1 else x for x in min_shape)
            opt_shape = tuple(4 if x == -1 else x for x in opt_shape)
            max_shape = tuple(8 if x == -1 else x for x in max_shape)
            
            profile.set_shape(input_tensor.name, min_shape, opt_shape, max_shape)
            config.add_optimization_profile(profile)
    
    # Build engine
    print("Building TensorRT engine from QDQ ONNX model...")
    print("This may take a while...")
    
    serialized_engine = builder.build_serialized_network(network, config)
    
    if serialized_engine is None:
        print("ERROR: Failed to build engine")
        return None
    
    # Save engine
    with open(engine_file_path, 'wb') as f:
        f.write(serialized_engine)
    
    print(f"Engine saved to {engine_file_path}")
    return serialized_engine


def build_engine_from_qdq_onnx_with_polygraphy(onnx_file_path, engine_file_path, fp16=False):
    """
    Alternative: Use polygraphy command-line tool to build engine from QDQ ONNX.
    This is often simpler and provides better logging.
    """
    import subprocess
    
    cmd = [
        "polygraphy", "convert", onnx_file_path,
        "--output", engine_file_path,
        "--strongly-typed",  # CRITICAL for QDQ models
        "--pool-limit", "workspace:4G",
    ]
    
    if fp16:
        cmd.append("--fp16")
    
    print(f"Running command: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    print(result.stdout)
    if result.returncode != 0:
        print("ERROR:", result.stderr)
        return False
    
    return True


# Example usage
if __name__ == "__main__":
    # For pure INT8 from QDQ model
    build_engine_from_qdq_onnx(
        "model_qdq.onnx",
        "model_int8.engine",
        fp16=False
    )
    
    # For mixed INT8/FP16 precision
    build_engine_from_qdq_onnx(
        "model_qdq.onnx",
        "model_int8_fp16.engine",
        fp16=True
    )
```

### For TensorRT 8.x/9.x (Legacy Approach)

If using older TensorRT versions without strongly-typed support:

```python
import tensorrt as trt

def build_engine_legacy(onnx_file_path, engine_file_path, fp16=True):
    """
    Build TensorRT engine from QDQ ONNX model (legacy method).
    """
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    
    # Use explicit batch
    network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(network_flags)
    
    parser = trt.OnnxParser(network, logger)
    
    with open(onnx_file_path, 'rb') as model:
        if not parser.parse(model.read()):
            print('ERROR: Failed to parse the ONNX file.')
            for error in range(parser.num_errors):
                print(parser.get_error(error))
            return None
    
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 * (1024 ** 3))
    
    # Enable INT8 and FP16
    config.set_flag(trt.BuilderFlag.INT8)
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    
    # CRITICAL: Set precision constraints for QDQ models
    # These flags ensure TensorRT respects the quantization annotations
    config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
    config.set_flag(trt.BuilderFlag.DIRECT_IO)
    
    # Build engine
    serialized_engine = builder.build_serialized_network(network, config)
    
    if serialized_engine is None:
        print("ERROR: Failed to build engine")
        return None
    
    with open(engine_file_path, 'wb') as f:
        f.write(serialized_engine)
    
    print(f"Engine saved to {engine_file_path}")
    return serialized_engine
```

### Using trtexec Command-Line Tool

The simplest approach is to use `trtexec` with the correct flags:

```bash
# For TensorRT 10.x+ with strongly-typed mode (RECOMMENDED)
trtexec --onnx=model_qdq.onnx \
        --saveEngine=model_int8.engine \
        --stronglyTyped \
        --workspace=4096 \
        --verbose

# For mixed INT8/FP16 precision
trtexec --onnx=model_qdq.onnx \
        --saveEngine=model_int8_fp16.engine \
        --stronglyTyped \
        --fp16 \
        --workspace=4096 \
        --verbose

# For TensorRT 8.x/9.x (legacy)
trtexec --onnx=model_qdq.onnx \
        --saveEngine=model_int8.engine \
        --int8 \
        --fp16 \
        --precisionConstraints=prefer \
        --workspace=4096 \
        --verbose
```

## Verification Steps

After building the engine with the correct flags, verify that INT8 is actually being used:

### 1. Check Engine Inspector

```python
import tensorrt as trt

def inspect_engine(engine_file_path):
    """
    Inspect the engine to verify INT8 layers are present.
    """
    logger = trt.Logger(trt.Logger.INFO)
    
    with open(engine_file_path, 'rb') as f:
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(f.read())
    
    inspector = engine.create_engine_inspector()
    
    # Get layer information
    layer_info = inspector.get_engine_information(trt.LayerInformationFormat.JSON)
    
    # Parse and check for INT8 layers
    import json
    info = json.loads(layer_info)
    
    int8_layers = 0
    fp16_layers = 0
    fp32_layers = 0
    
    # Count layers by precision
    # Note: The exact JSON structure may vary by TensorRT version
    print("Engine Layer Information:")
    print(layer_info[:1000])  # Print first 1000 chars
    
    return inspector

# Usage
inspect_engine("model_int8.engine")
```

### 2. Use trtexec to Profile

```bash
# Profile the engine and check for INT8 kernel usage
trtexec --loadEngine=model_int8.engine \
        --verbose \
        --dumpProfile \
        --dumpLayerInfo \
        --exportProfile=profile.json

# Check the profile.json for INT8 kernel names
# INT8 kernels typically have "int8" or "i8" in their names
grep -i "int8\|i8" profile.json
```

### 3. Compare Performance

```python
import tensorrt as trt
import numpy as np
import time
import pycuda.driver as cuda
import pycuda.autoinit

def benchmark_engine(engine_file_path, num_iterations=100):
    """
    Benchmark the engine to measure actual inference time.
    """
    logger = trt.Logger(trt.Logger.WARNING)
    
    with open(engine_file_path, 'rb') as f:
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(f.read())
    
    context = engine.create_execution_context()
    
    # Allocate buffers
    inputs = []
    outputs = []
    bindings = []
    stream = cuda.Stream()
    
    for i in range(engine.num_io_tensors):
        tensor_name = engine.get_tensor_name(i)
        dtype = trt.nptype(engine.get_tensor_dtype(tensor_name))
        shape = engine.get_tensor_shape(tensor_name)
        
        # Handle dynamic shapes
        if -1 in shape:
            shape = tuple(1 if x == -1 else x for x in shape)
            context.set_input_shape(tensor_name, shape)
        
        size = trt.volume(shape)
        host_mem = cuda.pagelocked_empty(size, dtype)
        device_mem = cuda.mem_alloc(host_mem.nbytes)
        bindings.append(int(device_mem))
        
        if engine.get_tensor_mode(tensor_name) == trt.TensorIOMode.INPUT:
            inputs.append({'host': host_mem, 'device': device_mem})
        else:
            outputs.append({'host': host_mem, 'device': device_mem})
    
    # Warmup
    for _ in range(10):
        context.execute_async_v3(stream_handle=stream.handle)
    stream.synchronize()
    
    # Benchmark
    start = time.time()
    for _ in range(num_iterations):
        context.execute_async_v3(stream_handle=stream.handle)
    stream.synchronize()
    end = time.time()
    
    avg_time = (end - start) / num_iterations * 1000  # ms
    print(f"Average inference time: {avg_time:.2f} ms")
    print(f"Throughput: {1000/avg_time:.2f} FPS")
    
    return avg_time

# Compare engines
print("FP16 Engine:")
fp16_time = benchmark_engine("model_fp16.engine")

print("\nINT8 Engine (with strongly-typed):")
int8_time = benchmark_engine("model_int8.engine")

print(f"\nSpeedup: {fp16_time/int8_time:.2f}x")
```

## Expected Results

With the correct configuration:

1. **Engine Size**: INT8 engine should be ~25% the size of FP32 engine, ~50% the size of FP16 engine
2. **Performance**: INT8 should be 1.5-3x faster than FP16 on most GPUs (varies by architecture)
3. **Layer Inspection**: Should show INT8 kernels being used for quantized layers

## Common Pitfalls to Avoid

1. ❌ **Not using strongly-typed mode** (TensorRT 10.x+)
2. ❌ **Setting INT8 flag with strongly-typed networks** (conflicts with QDQ annotations)
3. ❌ **Not enabling FP16 for mixed precision** (some layers may not support INT8)
4. ❌ **Insufficient workspace size** (can prevent optimal kernel selection)
5. ❌ **Not verifying INT8 usage** (always inspect the engine to confirm)

## Additional Recommendations

### 1. Check GPU Architecture Support

INT8 performance varies significantly by GPU architecture:
- **Turing (RTX 20xx)**: Good INT8 support
- **Ampere (A100, RTX 30xx)**: Excellent INT8 support
- **Ada (RTX 40xx)**: Excellent INT8 support
- **Hopper (H100)**: Best INT8 support

### 2. Verify QDQ Model Quality

Ensure your QDQ model is properly quantized:

```python
import onnx
from onnx import numpy_helper

def check_qdq_nodes(onnx_file_path):
    """
    Check if ONNX model has QDQ nodes.
    """
    model = onnx.load(onnx_file_path)
    
    quantize_nodes = []
    dequantize_nodes = []
    
    for node in model.graph.node:
        if node.op_type == "QuantizeLinear":
            quantize_nodes.append(node.name)
        elif node.op_type == "DequantizeLinear":
            dequantize_nodes.append(node.name)
    
    print(f"Found {len(quantize_nodes)} QuantizeLinear nodes")
    print(f"Found {len(dequantize_nodes)} DequantizeLinear nodes")
    
    if len(quantize_nodes) == 0 or len(dequantize_nodes) == 0:
        print("WARNING: No QDQ nodes found! This is not a QDQ model.")
        return False
    
    return True

check_qdq_nodes("model_qdq.onnx")
```

### 3. Use Latest TensorRT Version

TensorRT 10.x has significantly improved QDQ support compared to earlier versions. Always use the latest version when possible.

### 4. Enable Verbose Logging

When debugging, enable verbose logging to see what TensorRT is doing:

```python
logger = trt.Logger(trt.Logger.VERBOSE)
```

Or with trtexec:
```bash
trtexec --onnx=model.onnx --verbose --dumpLayerInfo
```

## Summary

The key to achieving good INT8 performance with QDQ ONNX models in TensorRT is:

1. **Use strongly-typed mode** (TensorRT 10.x+) or **precision constraints** (TensorRT 8.x/9.x)
2. **Do NOT set INT8 flag** when using strongly-typed mode (precision is in QDQ nodes)
3. **Enable FP16** for mixed precision support
4. **Verify INT8 usage** with engine inspector or profiling
5. **Ensure proper QDQ model** with QuantizeLinear/DequantizeLinear nodes

Following these guidelines should result in significant performance improvements for your quantized RFDETR model.
