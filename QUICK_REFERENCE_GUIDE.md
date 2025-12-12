# Quick Reference Guide: TensorRT Plugin Lifecycle and Best Practices

## TL;DR - The Solution

**Problem**: `configurePlugin()` is called repeatedly, causing graph to rebuild every time.

**Solution**: 
1. Create cuDNN handle in `initialize()` (one-time setup)
2. Add shape caching in `configurePlugin()` (only rebuild when shapes change)
3. Use cached graph in `enqueue()` (fast execution)

## Plugin Lifecycle Overview

```
┌─────────────────────────────────────────────────────────────┐
│                    ENGINE BUILD PHASE                        │
├─────────────────────────────────────────────────────────────┤
│ 1. Constructor()          - Create plugin instance          │
│ 2. initialize()           - ONE-TIME SETUP ✅                │
│ 3. configurePlugin()      - Called per profile (build)      │
│ 4. getWorkspaceSize()     - Query workspace needs           │
│ 5. serialize()            - Save plugin state               │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│                   ENGINE EXECUTION PHASE                     │
├─────────────────────────────────────────────────────────────┤
│ 1. Deserialize Constructor - Load plugin from engine        │
│ 2. initialize()           - ONE-TIME SETUP ✅                │
│ 3. configurePlugin()      - Called when shapes change ⚠️    │
│ 4. enqueue()              - Called for each inference       │
│ 5. enqueue()              - Called for each inference       │
│ 6. enqueue()              - Called for each inference       │
│    ...                                                       │
│ 7. terminate()            - Cleanup resources               │
│ 8. destroy()              - Delete plugin                   │
└─────────────────────────────────────────────────────────────┘
```

## When is `configurePlugin()` Called?

### Build Phase (IBuilder):
- ✅ Once per optimization profile
- ✅ May have wildcard dimensions
- ✅ Used for profiling and format selection

### Execution Phase (IExecutionContext):
- ⚠️ When batch size changes (implicit batch dimension)
- ⚠️ When optimization profile changes (`setOptimizationProfileAsync()`)
- ⚠️ When input shape changes (`setInputShape()`)

**Key Insight**: `configurePlugin()` can be called MANY times during execution!

## Best Practices Checklist

### ✅ DO:

1. **Use `initialize()` for one-time setup**
   ```cpp
   int32_t initialize() noexcept override {
       cudnn_handle_ = create_cudnn_handle();  // ✅ Once
       return 0;
   }
   ```

2. **Cache based on input shapes**
   ```cpp
   void configurePlugin(...) noexcept override {
       if (is_configured_ && current_config_ == new_config) {
           return;  // ✅ Use cached graph
       }
       // Build new graph only when needed
   }
   ```

3. **Check for wildcard dimensions**
   ```cpp
   if (batch <= 0 || seq_len <= 0) {
       return;  // ✅ Skip configuration
   }
   ```

4. **Use smart pointers for resource management**
   ```cpp
   std::shared_ptr<cudnnHandle_t> cudnn_handle_;  // ✅ Auto cleanup
   ```

5. **Implement proper cleanup**
   ```cpp
   void terminate() noexcept override {
       // ✅ Free resources
   }
   
   void destroy() noexcept override {
       terminate();
       delete this;  // ✅ Delete plugin
   }
   ```

### ❌ DON'T:

1. **Don't create handles in `configurePlugin()`**
   ```cpp
   void configurePlugin(...) {
       cudnn_handle_ = create_cudnn_handle();  // ❌ Called repeatedly!
   }
   ```

2. **Don't rebuild graphs unconditionally**
   ```cpp
   void configurePlugin(...) {
       graph_ = build_graph();  // ❌ Expensive!
   }
   ```

3. **Don't allocate without checking**
   ```cpp
   void configurePlugin(...) {
       cudaMalloc(&buffer_, size);  // ❌ Memory leak!
   }
   ```

4. **Don't synchronize in hot path**
   ```cpp
   int32_t enqueue(...) {
       execute_kernel();
       cudaStreamSynchronize(stream);  // ❌ Kills performance!
   }
   ```

5. **Don't assume shapes are always valid**
   ```cpp
   void configurePlugin(...) {
       int batch = dims[0];  // ❌ Could be -1 (wildcard)!
   }
   ```

## Code Template

```cpp
class MyPlugin : public nvinfer1::IPluginV2DynamicExt {
private:
    // Configuration tracking
    struct ShapeConfig {
        int64_t dim1, dim2, dim3;
        bool operator==(const ShapeConfig& o) const {
            return dim1 == o.dim1 && dim2 == o.dim2 && dim3 == o.dim3;
        }
    };
    
    ShapeConfig current_config_;
    bool is_configured_;
    
    // Resources
    std::shared_ptr<cudnnHandle_t> cudnn_handle_;
    std::shared_ptr<Graph> graph_;
    
public:
    // ONE-TIME SETUP
    int32_t initialize() noexcept override {
        cudnn_handle_ = create_cudnn_handle();
        is_configured_ = false;
        return 0;
    }
    
    // SMART CONFIGURATION
    void configurePlugin(const DynamicPluginTensorDesc* in, int32_t nbInputs,
                        const DynamicPluginTensorDesc* out, int32_t nbOutputs) noexcept override {
        // Extract new configuration
        ShapeConfig new_config;
        new_config.dim1 = in[0].desc.dims.d[0];
        new_config.dim2 = in[0].desc.dims.d[1];
        new_config.dim3 = in[0].desc.dims.d[2];
        
        // Check for wildcards
        if (new_config.dim1 <= 0 || new_config.dim2 <= 0 || new_config.dim3 <= 0) {
            return;  // Skip
        }
        
        // Check if unchanged
        if (is_configured_ && current_config_ == new_config) {
            return;  // Use cache
        }
        
        // Build new graph
        graph_ = build_graph(new_config);
        current_config_ = new_config;
        is_configured_ = true;
    }
    
    // FAST EXECUTION
    int32_t enqueue(const PluginTensorDesc* inputDesc,
                   const PluginTensorDesc* outputDesc,
                   const void* const* inputs,
                   void* const* outputs,
                   void* workspace,
                   cudaStream_t stream) noexcept override {
        if (!is_configured_ || !graph_) {
            return -1;
        }
        
        // Execute cached graph
        graph_->execute(inputs, outputs, stream);
        return 0;
    }
    
    // CLEANUP
    void terminate() noexcept override {
        graph_.reset();
        is_configured_ = false;
    }
    
    void destroy() noexcept override {
        cudnn_handle_.reset();
        terminate();
        delete this;
    }
};
```

## Common Pitfalls and Solutions

### Pitfall 1: Memory Leak from Repeated Allocation
```cpp
// ❌ BAD
void configurePlugin(...) {
    cudaMalloc(&buffer_, size);  // Leaks if called multiple times
}

// ✅ GOOD
void configurePlugin(...) {
    if (buffer_ == nullptr || buffer_size_ != new_size) {
        if (buffer_) cudaFree(buffer_);
        cudaMalloc(&buffer_, new_size);
        buffer_size_ = new_size;
    }
}
```

### Pitfall 2: Not Handling Wildcard Dimensions
```cpp
// ❌ BAD
void configurePlugin(...) {
    int batch = dims[0];  // Could be -1!
    allocate_buffer(batch);  // Crash!
}

// ✅ GOOD
void configurePlugin(...) {
    int batch = dims[0];
    if (batch <= 0) return;  // Skip wildcards
    allocate_buffer(batch);
}
```

### Pitfall 3: Rebuilding Graph Every Time
```cpp
// ❌ BAD
void configurePlugin(...) {
    graph_ = build_graph();  // Always rebuilds
}

// ✅ GOOD
void configurePlugin(...) {
    if (is_configured_ && shapes_unchanged) {
        return;  // Use cached graph
    }
    graph_ = build_graph();
}
```

### Pitfall 4: Creating Resources in Wrong Place
```cpp
// ❌ BAD
void configurePlugin(...) {
    cudnn_handle_ = create_handle();  // Called repeatedly
}

// ✅ GOOD
int32_t initialize() {
    cudnn_handle_ = create_handle();  // Called once
    return 0;
}
```

## Performance Optimization Tips

1. **Profile your plugin**
   ```bash
   nsys profile --trace=cuda,nvtx ./your_app
   ```

2. **Use async operations**
   - Avoid `cudaStreamSynchronize()` in `enqueue()`
   - Use `cudaMemcpyAsync()` instead of `cudaMemcpy()`

3. **Minimize allocations**
   - Allocate in `configurePlugin()`, not `enqueue()`
   - Reuse buffers when possible

4. **Cache expensive operations**
   - Graph building
   - Kernel compilation
   - Descriptor creation

5. **Use workspace efficiently**
   - Request workspace in `getWorkspaceSize()`
   - Use TensorRT's workspace instead of separate allocations

## Debugging Tips

1. **Add logging to track calls**
   ```cpp
   void configurePlugin(...) {
       std::cout << "[Plugin] configurePlugin called with shape: " 
                 << dims[0] << "x" << dims[1] << std::endl;
   }
   ```

2. **Track configuration state**
   ```cpp
   bool is_configured_;
   int config_count_ = 0;
   
   void configurePlugin(...) {
       config_count_++;
       std::cout << "Configuration #" << config_count_ << std::endl;
   }
   ```

3. **Validate assumptions**
   ```cpp
   void enqueue(...) {
       assert(is_configured_);
       assert(graph_ != nullptr);
       assert(cudnn_handle_ != nullptr);
   }
   ```

## Summary

**The Golden Rule**: 
- `initialize()` → One-time setup
- `configurePlugin()` → Smart caching
- `enqueue()` → Fast execution
- `terminate()` → Proper cleanup

**Remember**: `configurePlugin()` can be called multiple times during execution. Always check if configuration has actually changed before doing expensive operations!

## Additional Resources

- [TensorRT Plugin API Documentation](https://docs.nvidia.com/deeplearning/tensorrt/api/c_api/classnvinfer1_1_1_i_plugin_v2_dynamic_ext.html)
- [TensorRT Best Practices Guide](https://docs.nvidia.com/deeplearning/tensorrt/best-practices/index.html)
- [cuDNN Frontend Documentation](https://github.com/NVIDIA/cudnn-frontend)
- Example plugins in `plugin/` directory of TensorRT OSS repository
