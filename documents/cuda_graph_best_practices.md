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
    
    return graphExec;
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

1. **Tensor addresses are stored in the execution context**, not in the CUDA graph itself
2. The CUDA graph captures kernel launches and their parameters
3. When kernels execute, they read buffer pointers from the execution context
4. Calling `setTensorAddress()` updates the context's internal state
5. The next graph launch uses the updated addresses

## Performance Impact

The overhead of calling `setTensorAddress()` is negligible:
- It's a simple pointer update operation
- No memory allocation or copying
- No graph re-capture required
- Typical overhead: < 1 microsecond per tensor

## Common Mistakes

### ❌ Wrong: Set addresses only during capture

```cpp
// WRONG: Only setting addresses during capture
context->setTensorAddress("input", inputBuffer);
cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed);
context->enqueueV3(stream);
cudaStreamEndCapture(stream, &graph);

// Later, with different buffer
inputBuffer = newBuffer;  // Buffer changed!
cudaGraphLaunch(graphExec, stream);  // BUG: Uses old buffer address!
```

### ✅ Correct: Set addresses before each launch

```cpp
// CORRECT: Update addresses before each launch
inputBuffer = newBuffer;
context->setTensorAddress("input", inputBuffer);  // Update address
cudaGraphLaunch(graphExec, stream);  // Uses correct buffer
```

## Triton Inference Server Considerations

When deploying TensorRT models with CUDA graphs in Triton:

1. **Enable CUDA graphs in model config**:
```
optimization {
  cuda {
    graphs: true
    graph_spec {
      batch_size: 1
      input {
        key: "input"
        value {
          dim: [3, 224, 224]
        }
      }
    }
  }
}
```

2. **Ensure TensorRT backend updates addresses**: The Triton TensorRT backend should call `setTensorAddress()` before each graph launch. If you're experiencing issues, verify you're using a version with the fix for issue #4651.

3. **Test with alternating patterns**: Validate with request patterns like AAAAABBBBBAAAABBBB to ensure correctness.

## Testing Recommendations

### Unit Test

```cpp
void testAlternatingPatterns() {
    // Create two different input patterns
    float* inputA = createInputPattern("A");
    float* inputB = createInputPattern("B");
    
    // Run pattern: AAAA BBBB AAAA BBBB
    for (int i = 0; i < 4; i++) {
        runInference(context, graphExec, stream, inputA);
        verifyOutput("A");
    }
    for (int i = 0; i < 4; i++) {
        runInference(context, graphExec, stream, inputB);
        verifyOutput("B");  // Should NOT return A's results!
    }
    for (int i = 0; i < 4; i++) {
        runInference(context, graphExec, stream, inputA);
        verifyOutput("A");  // Should NOT return B's results!
    }
}
```

## Related Issues

- GitHub Issue #4651: TensorRT CUDA graph inconsistent outputs
- Triton Server Issue #8550: CUDA graph buffer reuse problem

## References

- [CUDA Graphs Documentation](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#cuda-graphs)
- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
- [TensorRT API Reference](https://docs.nvidia.com/deeplearning/tensorrt/api/)

## Summary

**Key Takeaway**: Always call `setTensorAddress()` before launching a CUDA graph, even if the graph was already captured. This ensures correctness when buffers change between inferences.
