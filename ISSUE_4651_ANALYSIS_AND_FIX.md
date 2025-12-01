# GitHub Issue #4651: Fix for CUDA Graph Inconsistent Outputs

## Issue Summary

When serving TensorRT models with CUDA graph optimization enabled in Triton Inference Server, inconsistent and incorrect outputs occur when requests alternate between different input patterns (e.g., AAAAABBBBBAAAABBBB). The first few requests in each new pattern return results from the previous pattern.

## Root Cause Analysis

### The Problem

CUDA graphs capture the entire execution workflow including:
1. Kernel launches
2. Memory operations
3. **Memory addresses** (critical issue)

When a CUDA graph is captured:
```cpp
// Tensor addresses are set ONCE before capture
context->setTensorAddress(name, deviceBuffers[i]);

// Graph captures these addresses
cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed);
context->enqueueV3(stream);  // Uses the addresses set above
cudaStreamEndCapture(stream, &graph);
```

When the graph is replayed:
```cpp
// Graph is launched with CAPTURED addresses
cudaGraphLaunch(execGraph, stream);
// Problem: New input data may be in DIFFERENT memory locations!
```

### Why This Causes the AAAAABBBBBAAAABBBB Issue

1. **Pattern A requests arrive**: Graph captures addresses pointing to A's input buffers
2. **Pattern B requests arrive**: New data is copied to potentially different buffers, but graph still uses A's addresses
3. **Result**: First few B requests read stale data from A's buffers
4. Eventually, the buffers get overwritten, but initial requests are corrupted

### Key Insight

The issue manifests in Triton because:
- Triton uses dynamic batching and buffer pooling
- Different request patterns may use different buffer allocations
- CUDA graphs don't automatically update to new buffer addresses
- The graph needs to be either:
  - **Re-captured** for each unique buffer configuration, OR
  - Use **fixed buffer addresses** that are updated before each graph launch

## Solution Approaches

### Approach 1: Update Tensor Addresses Before Graph Launch (RECOMMENDED)

**Problem with current implementations**: Tensor addresses are only set during graph capture, not before each graph launch.

**Fix**: Always update tensor addresses before launching the CUDA graph, even though the graph is already captured.

**Why this works**: 
- TensorRT's `setTensorAddress()` can be called even after graph capture
- The addresses are stored in the execution context, not in the graph itself
- When the graph launches kernels, they read from the context's current addresses

### Approach 2: Separate CUDA Graphs Per Buffer Configuration

Create and cache separate CUDA graphs for each unique buffer address configuration. This is more complex but may offer better performance in some scenarios.

### Approach 3: Disable CUDA Graphs for Dynamic Scenarios

For workloads with highly variable input patterns, CUDA graphs may not be suitable.

## Implementation

### Fix 1: Update BERT Demo (C++)

**File**: `demo/BERT/infer_c/bert_infer.h`

The current implementation sets tensor addresses only during `prepare()` (graph capture), but not during `run()` (graph execution).

**Current problematic code**:
```cpp
void run(const void* const* inputBuffers, int warmUps, int iterations)
{
    // Copy new input data
    for (int i = 0; i < kBERT_INPUT_NUM; i++)
    {
        cudaMemcpyAsync(mDeviceBuffers[i], inputBuffers[i], 
                       mInputSizes[i], cudaMemcpyHostToDevice, mStream);
    }
    
    // Launch graph WITHOUT updating addresses
    if (mEnableGraph)
    {
        cudaGraphLaunch(mExecGraph, mStream);  // BUG: Uses old addresses!
    }
}
```

**Fixed code**: Update tensor addresses before each graph launch.

### Fix 2: Update Diffusion Demo (Python)

**File**: `demo/Diffusion/demo_diffusion/engine.py`

The current implementation has the same issue - addresses are set during capture but not before replay.

### Fix 3: Update Sample Code

**File**: `samples/common/sampleDevice.h`

The `TrtCudaGraph` class should document the requirement to update tensor addresses before graph launch.

### Fix 4: Add Documentation

Create a best practices guide for CUDA graph usage with TensorRT.

## Testing Recommendations

1. **Unit Test**: Create a test that alternates between different input patterns
2. **Stress Test**: Run AAAAABBBBBAAAABBBB pattern with verification
3. **Performance Test**: Ensure the fix doesn't significantly impact performance
4. **Triton Integration Test**: Test with actual Triton server deployment

## Performance Impact

The fix has minimal performance impact:
- `setTensorAddress()` is a lightweight operation (pointer update)
- No additional memory allocations
- No graph re-capture required
- Overhead is negligible compared to inference time

## Migration Guide for Users

If you're experiencing this issue in your deployment:

1. **Immediate workaround**: Disable CUDA graphs temporarily
2. **Proper fix**: Update to the patched version
3. **Best practice**: Always call `setTensorAddress()` before `enqueueV3()`, even with CUDA graphs

## Related Issues

- Triton Server Issue #8550
- This affects any TensorRT deployment using CUDA graphs with dynamic inputs
- Particularly impacts scenarios with:
  - Dynamic batching
  - Multiple request patterns
  - Buffer pooling/reuse

## References

- [CUDA Graphs Documentation](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#cuda-graphs)
- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
- [Triton Inference Server](https://github.com/triton-inference-server/server)
