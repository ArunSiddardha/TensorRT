# Triton Inference Server: CUDA Graph Best Practices for TensorRT

## Overview

This guide provides best practices for using CUDA graphs with TensorRT models in Triton Inference Server, specifically addressing Issue #4651 where alternating request patterns cause incorrect outputs.

## The Problem

### Symptom
When serving TensorRT models with CUDA graph optimization enabled, requests following an alternating pattern (e.g., AAAAABBBBBAAAABBBB) produce incorrect outputs. The first few requests in each new pattern return results from the previous pattern.

### Root Cause
CUDA graphs capture memory addresses during graph creation. When Triton's dynamic batching uses different buffers for different request patterns, the CUDA graph continues using the captured (stale) addresses instead of the new input data locations.

### Example Scenario
```
1. Requests A1-A5 arrive (batch_size=4)
   → Graph captured with buffer address 0x1000
   → Correct outputs ✓

2. Requests B1-B5 arrive (batch_size=8)
   → Different buffer address 0x2000 used
   → Graph still uses 0x1000 (old A data!)
   → WRONG outputs ✗ (returns A results for B inputs)

3. Eventually graph recaptured with 0x2000
   → Subsequent B requests work correctly ✓
```

## Solution Strategies

### Strategy 1: Fixed Buffer Allocation (Recommended for Production)

Allocate fixed device buffers for CUDA graph execution and always copy input data to these fixed locations.

**Triton Model Configuration:**
```protobuf
name: "resnet50"
platform: "tensorrt_plan"
max_batch_size: 8

# Use instance groups with dedicated memory
instance_group [
  {
    count: 1
    kind: KIND_GPU
    gpus: [0]
  }
]

# Disable dynamic batching or use conservative settings
dynamic_batching {
  preferred_batch_size: [1, 2, 4, 8]
  max_queue_delay_microseconds: 100
}

# CUDA graph settings - use per-batch-size graphs
optimization {
  cuda {
    graphs: true
    graph_spec {
      batch_size: 1
      input {
        key: "input"
        value: {
          dim: [3, 224, 224]
        }
      }
    }
    graph_spec {
      batch_size: 4
      input {
        key: "input"
        value: {
          dim: [3, 224, 224]
        }
      }
    }
    graph_spec {
      batch_size: 8
      input {
        key: "input"
        value: {
          dim: [3, 224, 224]
        }
      }
    }
  }
}
```

### Strategy 2: Address Validation in Custom Backend

If using a custom TensorRT backend, implement address validation:

```cpp
class TensorRTBackend {
private:
    std::map<std::string, void*> captured_addresses_;
    cudaGraphExec_t cuda_graph_;
    bool graph_captured_ = false;
    
    bool ValidateAddresses(const std::map<std::string, void*>& current) {
        for (const auto& [name, addr] : current) {
            auto it = captured_addresses_.find(name);
            if (it != captured_addresses_.end() && it->second != addr) {
                LOG_WARNING << "Address mismatch for " << name;
                return false;
            }
        }
        return true;
    }
    
    void CaptureGraph(cudaStream_t stream) {
        // Store addresses before capture
        for (const auto& [name, buffer] : buffers_) {
            captured_addresses_[name] = buffer;
            context_->setTensorAddress(name.c_str(), buffer);
        }
        
        // Warm up
        context_->enqueueV3(stream);
        cudaStreamSynchronize(stream);
        
        // Capture
        cudaGraph_t graph;
        cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed);
        context_->enqueueV3(stream);
        cudaStreamEndCapture(stream, &graph);
        cudaGraphInstantiate(&cuda_graph_, graph, nullptr, nullptr, 0);
        cudaGraphDestroy(graph);
        
        graph_captured_ = true;
    }
    
public:
    void Execute(cudaStream_t stream) {
        // Get current addresses
        std::map<std::string, void*> current_addresses;
        for (const auto& [name, buffer] : buffers_) {
            current_addresses[name] = buffer;
        }
        
        // Validate and recapture if needed
        if (graph_captured_ && !ValidateAddresses(current_addresses)) {
            LOG_INFO << "Recapturing graph due to address change";
            cudaGraphExecDestroy(cuda_graph_);
            graph_captured_ = false;
        }
        
        if (!graph_captured_) {
            CaptureGraph(stream);
        }
        
        // Ensure data is copied before graph launch
        cudaStreamSynchronize(stream);
        
        // Launch graph
        cudaGraphLaunch(cuda_graph_, stream);
    }
};
```

### Strategy 3: Disable CUDA Graphs for Dynamic Workloads

If your workload has highly variable batch sizes or input shapes, consider disabling CUDA graphs:

```protobuf
optimization {
  cuda {
    graphs: false  # Disable CUDA graphs
  }
}
```

## Implementation Checklist

### For TensorRT Application Developers

- [ ] **Store tensor addresses** before CUDA graph capture
- [ ] **Validate addresses** before each graph launch
- [ ] **Recapture graph** when addresses change
- [ ] **Synchronize stream** before graph operations
- [ ] **Use fixed buffers** when possible
- [ ] **Test with alternating patterns** (AAAAABBBBBAAAABBBB)

### For Triton Users

- [ ] **Specify graph specs** for each batch size in model config
- [ ] **Use conservative batching** settings
- [ ] **Monitor for incorrect outputs** with varied request patterns
- [ ] **Test thoroughly** before production deployment
- [ ] **Consider disabling graphs** for highly dynamic workloads

## Testing Recommendations

### 1. Pattern Testing
Test with alternating request patterns:
```python
# Send requests in AAAAABBBBBAAAABBBB pattern
patterns = ['A']*5 + ['B']*5 + ['A']*4 + ['B']*4

for pattern in patterns:
    if pattern == 'A':
        result = send_request(batch_size=4, input_data=data_a)
    else:
        result = send_request(batch_size=8, input_data=data_b)
    
    # Verify result matches expected output for input
    assert verify_output(result, pattern)
```

### 2. Batch Size Variation
```python
batch_sizes = [1, 2, 4, 8, 4, 2, 1, 8, 1]
for bs in batch_sizes:
    result = send_request(batch_size=bs)
    verify_output(result)
```

### 3. Stress Testing
```python
# Rapid alternation between patterns
for i in range(1000):
    pattern = 'A' if i % 2 == 0 else 'B'
    result = send_request(pattern)
    verify_output(result, pattern)
```

## Performance Considerations

### CUDA Graph Benefits
- **Reduced CPU overhead**: ~10-30% latency improvement
- **Better GPU utilization**: Especially for small models
- **Consistent performance**: Reduced variance

### CUDA Graph Costs
- **Memory overhead**: Separate graph per configuration
- **Capture overhead**: Initial graph capture takes time
- **Flexibility loss**: Fixed execution path

### When to Use CUDA Graphs
✅ **Good candidates:**
- Fixed or limited batch sizes
- Consistent input shapes
- High throughput requirements
- Small models with CPU overhead

❌ **Poor candidates:**
- Highly dynamic batch sizes
- Variable input shapes
- Models with conditional execution
- Large models (already GPU-bound)

## Debugging

### Enable Verbose Logging
```protobuf
# In model config
parameters {
  key: "verbose"
  value: { string_value: "1" }
}
```

### Check for Address Mismatches
Add logging to detect address changes:
```cpp
LOG_INFO << "Tensor " << name << " address: " << std::hex << address;
```

### Validate Outputs
Compare outputs with and without CUDA graphs:
```python
# Without CUDA graphs
result_no_graph = infer(use_cuda_graph=False)

# With CUDA graphs
result_with_graph = infer(use_cuda_graph=True)

# Should be identical
assert np.allclose(result_no_graph, result_with_graph)
```

## References

- [TensorRT Issue #4651](https://github.com/NVIDIA/TensorRT/issues/4651)
- [Triton Issue #8550](https://github.com/triton-inference-server/server/issues/8550)
- [CUDA Graphs Documentation](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#cuda-graphs)
- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
- [Triton Model Configuration](https://github.com/triton-inference-server/server/blob/main/docs/model_configuration.md)

## Support

For issues related to:
- **TensorRT**: File issues at https://github.com/NVIDIA/TensorRT/issues
- **Triton**: File issues at https://github.com/triton-inference-server/server/issues
- **CUDA**: Use NVIDIA Developer Forums

## Changelog

- **2024-12-01**: Initial guide created addressing Issue #4651
- Added address validation strategies
- Added testing recommendations
- Added Triton configuration examples
