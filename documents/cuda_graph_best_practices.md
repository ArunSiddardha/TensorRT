# CUDA Graph Best Practices for TensorRT

## Overview

CUDA graphs provide significant performance improvements by reducing kernel launch overhead. However, when using CUDA graphs with TensorRT, there are important considerations to ensure correctness.

## Critical Requirement: Update Tensor Addresses Before Graph Launch

### The Issue

When a CUDA graph is captured, it records the entire execution workflow including memory addresses. If tensor buffers are reallocated or change between inferences, the captured graph will still reference the old memory addresses, leading to incorrect results.

This issue is particularly problematic in scenarios with:
- Dynamic batching
- Multiple request patterns (e.g., alternating between different input types)
- Buffer pooling or reuse
- Triton Inference Server deployments

### The Solution

**Always call `IExecutionContext::setTensorAddress()` for all tensors before launching a CUDA graph**, even after the graph has been captured.

## Code Examples

### C++ Example

```cpp
// During graph capture (one-time setup)
void captureGraph(IExecutionContext* context, cudaStream_t stream) {
    // Set initial tensor addresses
    for (int i = 0; i < engine->getNbIOTensors(); i++) {
        const char* name = engine->getIOTensorName(i);
        context->setTensorAddress(name, deviceBuffers[i]);
    }
    
    // Warm up
    context->enqueueV3(stream);
    cudaStreamSynchronize(stream);
    
    // Capture graph
    cudaGraph_t graph;
    cudaGraphExec_t graphExec;
    
    cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed);
    context->enqueueV3(stream);
    cudaStreamEndCapture(stream, &graph);
    cudaGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0);
    cudaGraphDestroy(graph);
}

// During inference (every time)
void runInference(IExecutionContext* context, cudaGraphExec_t graphExec, 
                  cudaStream_t stream, void** deviceBuffers) {
    // Copy input data to device buffers
    // ... cudaMemcpyAsync calls ...
    
    // CRITICAL: Update tensor addresses before launching graph
    // This ensures the graph uses current buffer locations
    for (int i = 0; i < engine->getNbIOTensors(); i++) {
        const char* name = engine->getIOTensorName(i);
        context->setTensorAddress(name, deviceBuffers[i]);
    }
    
    // Launch the graph
    cudaGraphLaunch(graphExec, stream);
    cudaStreamSynchronize(stream);
}
```

### Python Example

```python
def infer_with_cuda_graph(context, engine, tensors, stream, graph_instance):
    """Run inference using CUDA graph."""
    
    # Copy input data to tensors
    # ... tensor.copy_() calls ...
    
    # CRITICAL: Update tensor addresses before launching graph
    # This ensures the graph uses current buffer locations
    for name, tensor in tensors.items():
        context.set_tensor_address(name, tensor.data_ptr())
    
    # Launch the graph
    if graph_instance is not None:
        cudart.cudaGraphLaunch(graph_instance, stream)
        cudart.cudaStreamSynchronize(stream)
    else:
        # First time: capture the graph
        context.execute_async_v3(stream)
        cudart.cudaStreamBeginCapture(stream, cudart.cudaStreamCaptureMode.cudaStreamCaptureModeGlobal)
        context.execute_async_v3(stream)
        graph = cudart.cudaStreamEndCapture(stream)
        graph_instance = cudart.cudaGraphInstantiate(graph, 0)
    
    return tensors
```

## Why This Works

1. **CUDA graphs capture kernel launches and their parameters**, but TensorRT's execution context maintains its own state for tensor addresses.

2. **`setTensorAddress()` updates the context's internal state**, which is then used by the kernels when the graph is launched.

3. **The overhead is minimal**: `setTensorAddress()` is a lightweight pointer update operation that doesn't require graph re-capture.

## Performance Impact

The fix has negligible performance impact:
- `setTensorAddress()` is O(1) pointer assignment
- No additional memory allocations
- No graph re-capture required
- Overhead is typically < 1% of total inference time

## Common Pitfalls

### ❌ Incorrect: Setting addresses only during capture

```cpp
// WRONG: Only set addresses during capture
context->setTensorAddress(name, buffer);
cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed);
context->enqueueV3(stream);
cudaStreamEndCapture(stream, &graph);

// Later, during inference
cudaGraphLaunch(graphExec, stream);  // BUG: May use stale addresses!
```

### ✅ Correct: Setting addresses before each launch

```cpp
// CORRECT: Set addresses during capture
context->setTensorAddress(name, buffer);
cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed);
context->enqueueV3(stream);
cudaStreamEndCapture(stream, &graph);

// Later, during inference
context->setTensorAddress(name, buffer);  // Update addresses!
cudaGraphLaunch(graphExec, stream);       // Now uses correct addresses
```

## Testing Recommendations

To verify your CUDA graph implementation handles buffer changes correctly:

1. **Alternating Pattern Test**: Send requests in an AAAAABBBBBAAAABBBB pattern with different inputs
2. **Buffer Reallocation Test**: Explicitly reallocate buffers between inferences
3. **Correctness Verification**: Compare outputs with and without CUDA graphs enabled
4. **Stress Test**: Run extended tests with random input patterns

## Related Issues

- GitHub Issue #4651: Tritonserver serving TensorRT model with CUDA graph results in inconsistent outputs
- Triton Server Issue #8550: Same issue reported in Triton repository

## Additional Resources

- [CUDA Graphs Documentation](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#cuda-graphs)
- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
- [TensorRT API Reference](https://docs.nvidia.com/deeplearning/tensorrt/api/)

## Summary

When using CUDA graphs with TensorRT:

1. ✅ **DO** call `setTensorAddress()` before every `cudaGraphLaunch()`
2. ✅ **DO** test with alternating input patterns
3. ✅ **DO** verify outputs match non-graph execution
4. ❌ **DON'T** assume captured addresses remain valid
5. ❌ **DON'T** skip address updates to "optimize" performance

Following these practices ensures correct and reliable CUDA graph execution with TensorRT.
