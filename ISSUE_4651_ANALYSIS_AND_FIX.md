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

### Why This Causes the AAAAABBBBBAAAABBBB Pattern Issue

1. **Request Pattern A arrives**: 
   - Input data copied to buffer location X
   - CUDA graph captured with address X
   - Correct output produced

2. **More A requests**: 
   - Data copied to same buffer location X
   - Graph replayed with address X
   - ✅ Correct outputs

3. **Request Pattern B arrives**:
   - Input data copied to buffer location Y (different buffer/batch size)
   - Graph still uses captured address X (old A data!)
   - ❌ **WRONG OUTPUT** - returns A results for B input

4. **More B requests**:
   - Eventually new graph captured with address Y
   - Subsequent B requests work correctly

### Technical Details

The issue occurs because:

1. **Triton's dynamic batching** may use different buffer allocations for different batch sizes or request patterns
2. **CUDA graphs are immutable** - once captured, memory addresses cannot be changed
3. **No synchronization** between buffer updates and graph replay
4. **Missing validation** that tensor addresses match between capture and replay

## Solution

### Strategy 1: Per-Configuration CUDA Graph Caching (Recommended)

Create separate CUDA graphs for each unique input configuration (batch size, shape, etc.) and ensure tensor addresses are consistent.

### Strategy 2: Validate and Update Tensor Addresses Before Graph Launch

Before launching a CUDA graph, verify that current tensor addresses match captured addresses. If they don't match, either:
- Recapture the graph with new addresses, OR
- Copy data to the original captured addresses

### Strategy 3: Use CUDA Graph with Explicit Memory Management

Allocate fixed memory buffers for CUDA graph execution and always copy input data to these fixed locations before graph launch.

## Implementation

### Fix 1: Enhanced CUDA Graph Management with Address Validation

This fix adds validation and proper address management to the CUDA graph workflow.

**File: `samples/common/sampleDevice.h`**

Key changes:
1. Store captured tensor addresses
2. Validate addresses before graph launch
3. Provide mechanism to update graphs when addresses change
4. Add proper error handling

### Fix 2: Update BERT Demo Implementation

**File: `demo/BERT/infer_c/bert_infer.h`**

Key changes:
1. Store tensor addresses used during capture
2. Validate addresses before graph launch
3. Recapture graph if addresses have changed

### Fix 3: Update Diffusion Demo Implementation

**File: `demo/Diffusion/demo_diffusion/engine.py`**

Key changes:
1. Store tensor addresses during capture
2. Validate addresses before graph launch
3. Recapture or update graph when addresses change

## Best Practices for CUDA Graph Usage with TensorRT

1. **Fixed Memory Allocation**: Allocate fixed device buffers for CUDA graph execution
2. **Address Consistency**: Ensure tensor addresses remain constant across graph replays
3. **Per-Configuration Graphs**: Create separate graphs for different input configurations
4. **Validation**: Always validate tensor addresses before graph launch
5. **Synchronization**: Ensure proper stream synchronization before and after graph operations
6. **Documentation**: Clearly document CUDA graph requirements in model configuration

## Testing Recommendations

1. **Pattern Testing**: Test with alternating request patterns (AAAAABBBBBAAAABBBB)
2. **Batch Size Variations**: Test with different batch sizes
3. **Dynamic Shapes**: Test with dynamic input shapes
4. **Memory Validation**: Verify tensor addresses remain consistent
5. **Performance Testing**: Ensure fixes don't significantly impact performance

## References

- [CUDA Graphs Documentation](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#cuda-graphs)
- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
- [Triton Inference Server Issue #8550](https://github.com/triton-inference-server/server/issues/8550)
- [TensorRT Issue #4651](https://github.com/NVIDIA/TensorRT/issues/4651)
