# Quick Reference Guide: TensorRT Dynamic Shape Inference

## The Golden Rules

### Rule 1: Set Input Shapes BEFORE Querying Output Shapes
```python
# ✅ CORRECT ORDER
context.set_input_shape("input1", shape1)
context.set_input_shape("input2", shape2)
output_shape = context.get_tensor_shape("output")  # Now this is correct

# ❌ WRONG ORDER
output_shape = context.get_tensor_shape("output")  # Wrong! Inputs not set yet
context.set_input_shape("input1", shape1)
```

### Rule 2: Always Call execute_async_v3()
```python
# ✅ CORRECT
context.set_tensor_address(name, address)
context.execute_async_v3(stream_handle=stream)  # Actually run inference
cuda.memcpy_dtoh_async(output, device_output, stream)

# ❌ WRONG
context.set_tensor_address(name, address)
# Missing execute call!
cuda.memcpy_dtoh_async(output, device_output, stream)  # Copies garbage
```

### Rule 3: Synchronize Before Using Results
```python
# ✅ CORRECT
context.execute_async_v3(stream_handle=stream)
cuda.memcpy_dtoh_async(output, device_output, stream)
stream.synchronize()  # Wait for completion
result = output  # Now safe to use

# ❌ WRONG
context.execute_async_v3(stream_handle=stream)
cuda.memcpy_dtoh_async(output, device_output, stream)
result = output  # May not be ready yet!
```

## Common Patterns

### Pattern 1: Basic Dynamic Shape Inference
```python
import tensorrt as trt
import pycuda.driver as cuda
import numpy as np

# Load engine
with open("model.engine", "rb") as f:
    engine = runtime.deserialize_cuda_engine(f.read())

context = engine.create_execution_context()
stream = cuda.Stream()

# Set input shapes
context.set_input_shape("input", (1, 3, 224, 224))

# Query output shape
output_shape = context.get_tensor_shape("output")

# Allocate buffers
input_buffer = cuda.mem_alloc(input_data.nbytes)
output_buffer = cuda.mem_alloc(output_size * dtype_size)

# Copy input
cuda.memcpy_htod_async(input_buffer, input_data, stream)

# Set addresses
context.set_tensor_address("input", int(input_buffer))
context.set_tensor_address("output", int(output_buffer))

# Execute
context.execute_async_v3(stream_handle=stream)

# Copy output
cuda.memcpy_dtoh_async(output_data, output_buffer, stream)
stream.synchronize()
```

### Pattern 2: Multiple Inputs/Outputs
```python
# Set all input shapes first
for name, shape in input_shapes.items():
    context.set_input_shape(name, shape)

# Then query all output shapes
output_shapes = {}
for name in output_names:
    output_shapes[name] = context.get_tensor_shape(name)

# Allocate and set addresses
for name in input_names:
    context.set_tensor_address(name, input_buffers[name])

for name in output_names:
    context.set_tensor_address(name, output_buffers[name])

# Execute once
context.execute_async_v3(stream_handle=stream)
```

### Pattern 3: Buffer Reuse for Performance
```python
class InferenceEngine:
    def __init__(self):
        self.cached_shape = None
        self.cached_buffers = None
    
    def infer(self, input_data):
        current_shape = input_data.shape
        
        # Reuse buffers if shape unchanged
        if current_shape != self.cached_shape:
            self._allocate_buffers(current_shape)
            self.cached_shape = current_shape
        
        # Use cached buffers
        # ... inference ...
```

## Troubleshooting Checklist

### Problem: Output shape is always (1,) or wrong
- [ ] Did you set ALL input shapes before querying output shape?
- [ ] Did you query output shape using `context.get_tensor_shape()`?
- [ ] Did you allocate output buffer AFTER setting input shapes?

### Problem: Getting garbage/zero output
- [ ] Did you call `context.execute_async_v3()`?
- [ ] Did you synchronize the stream before reading output?
- [ ] Did you set tensor addresses for both inputs AND outputs?

### Problem: Slow performance
- [ ] Are you allocating/deallocating memory every inference?
- [ ] Consider caching buffers when shapes don't change
- [ ] Are you using async operations with proper synchronization?

### Problem: Memory errors or crashes
- [ ] Did you allocate enough memory for dynamic output size?
- [ ] Are you freeing memory properly?
- [ ] Check for buffer overflows with large dynamic shapes

## Code Snippets

### Check Engine Info
```python
for i in range(engine.num_io_tensors):
    name = engine.get_tensor_name(i)
    shape = engine.get_tensor_shape(name)
    dtype = engine.get_tensor_dtype(name)
    mode = engine.get_tensor_mode(name)
    print(f"{name}: shape={shape}, dtype={dtype}, mode={mode}")
```

### Verify Shape Profiles
```python
for profile_idx in range(engine.num_optimization_profiles):
    for input_name in input_names:
        min_shape, opt_shape, max_shape = \
            engine.get_tensor_profile_shape(input_name, profile_idx)
        print(f"Profile {profile_idx} - {input_name}:")
        print(f"  Min: {min_shape}")
        print(f"  Opt: {opt_shape}")
        print(f"  Max: {max_shape}")
```

### Validate Input Shapes
```python
def validate_shape(engine, input_name, shape, profile_idx=0):
    min_shape, opt_shape, max_shape = \
        engine.get_tensor_profile_shape(input_name, profile_idx)
    
    for i, (s, min_s, max_s) in enumerate(zip(shape, min_shape, max_shape)):
        if s < min_s or s > max_s:
            raise ValueError(
                f"Shape dimension {i} value {s} out of range "
                f"[{min_s}, {max_s}] for {input_name}"
            )
```

### Measure Inference Time
```python
import time

# Warmup
for _ in range(10):
    engine.infer(input_data)

# Measure
times = []
for _ in range(100):
    start = time.time()
    output = engine.infer(input_data)
    stream.synchronize()
    times.append(time.time() - start)

print(f"Average: {np.mean(times)*1000:.2f} ms")
print(f"Std: {np.std(times)*1000:.2f} ms")
```

## Best Practices

### DO ✅
- Set all input shapes before querying outputs
- Call `execute_async_v3()` to run inference
- Synchronize stream before using results
- Reuse buffers when shapes are consistent
- Validate input shapes against profile bounds
- Use try-finally for cleanup
- Enable FP16 for better performance
- Profile your code to find bottlenecks

### DON'T ❌
- Query output shapes before setting input shapes
- Forget to call `execute_async_v3()`
- Use results before synchronizing
- Allocate/free memory every inference unnecessarily
- Ignore shape validation
- Leave memory leaks
- Use placeholder shapes for outputs
- Assume shapes without checking

## Performance Tips

1. **Buffer Reuse**: Cache buffers when shapes don't change (2-5x speedup)
2. **FP16 Mode**: Enable during engine build for 2x speedup on supported GPUs
3. **Batch Processing**: Process multiple inputs together when possible
4. **CUDA Graphs**: For fixed shapes, use CUDA graphs for minimal overhead
5. **Pinned Memory**: Use `cuda.pagelocked_empty()` for faster transfers
6. **Async Operations**: Overlap computation and data transfer
7. **Workspace Size**: Increase workspace memory for better optimization

## Quick Comparison

| Aspect | Wrong Way | Right Way |
|--------|-----------|-----------|
| Output Shape | `shape = (1,)` | `shape = context.get_tensor_shape(name)` |
| Execution | Set addresses only | Set addresses + `execute_async_v3()` |
| Timing | Query before setting inputs | Set inputs first, then query |
| Memory | Allocate/free every time | Reuse when possible |
| Sync | Use results immediately | Synchronize first |

## Additional Resources

- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
- [TensorRT Python API](https://docs.nvidia.com/deeplearning/tensorrt/api/python_api/)
- [TensorRT Best Practices](https://docs.nvidia.com/deeplearning/tensorrt/best-practices/)
- [CUDA Python Documentation](https://nvidia.github.io/cuda-python/)

## Getting Help

If you're still having issues:

1. Enable verbose logging: `trt.Logger(trt.Logger.VERBOSE)`
2. Check `context.infer_shapes()` for errors
3. Verify tensor addresses are set correctly
4. Print shapes at each step for debugging
5. Compare with working examples in TensorRT demos
6. Check NVIDIA Developer Forums
