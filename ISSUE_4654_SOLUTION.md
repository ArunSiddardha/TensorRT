# Solution for GitHub Issue #4654: Preventing Repeated Graph Initialization in TensorRT Plugins

## Problem Summary

The user is implementing a TensorRT plugin for SDPA (Scaled Dot-Product Attention) with BF16 input/output using cuDNN frontend. They placed graph construction logic inside `configurePlugin()` expecting it to be called only once during engine build time. However, `configurePlugin()` is being invoked repeatedly during execution, causing significant overhead from rebuilding the graph.

## Root Cause Analysis

According to TensorRT's `IPluginV2DynamicExt` documentation (see `include/NvInferRuntime.h` lines 481-515):

**`configurePlugin()` is called in TWO phases:**

### 1. Build Phase (during IBuilder)
- Called when a plugin is being prepared for profiling
- Provides min/max dimensions from the current profile
- May contain wildcard dimensions

### 2. Execution Phase (during IExecutionContext)
- Called when preparing the plugin for execution with specific dimensions
- Called by IBuilder once per profile with kOPT dimensions
- **Called by IExecutionContext during `enqueue()`/`execute()` if:**
  - Batch size changes (for implicit batch dimension)
  - Optimization profile changes via `setOptimizationProfileAsync()`
  - Input shape changes via `setInputShape()`

**This is the documented behavior** - `configurePlugin()` is intentionally called at runtime when input shapes change.

## Solution Strategy

To avoid rebuilding the graph on every execution, implement a **caching mechanism** with the following components:

1. **Use `initialize()` for one-time setup** - Create cuDNN handle here
2. **Cache graph based on input shapes** - Only rebuild when shapes actually change
3. **Add shape comparison logic** - Track previous configuration
4. **Proper resource management** - Clean up in `terminate()` and `destroy()`

## Implementation

### Step 1: Update Plugin Header

Add member variables to track configuration state:

```cpp
class SdpaCudnn : public nvinfer1::IPluginV2DynamicExt {
private:
    // cuDNN resources
    std::shared_ptr<cudnnHandle_t> cudnn_handle_ptr_;
    
    // Graph cache
    std::shared_ptr<fe::graph::Graph> graph_ptr_;
    
    // Configuration state tracking
    struct ShapeConfig {
        int64_t b, h_q, h_k, h_v, s_q, s_kv, d_qk, d_v;
        
        bool operator==(const ShapeConfig& other) const {
            return b == other.b && h_q == other.h_q && h_k == other.h_k && 
                   h_v == other.h_v && s_q == other.s_q && s_kv == other.s_kv && 
                   d_qk == other.d_qk && d_v == other.d_v;
        }
        
        bool operator!=(const ShapeConfig& other) const {
            return !(*this == other);
        }
    };
    
    ShapeConfig current_config_;
    bool is_configured_;
    
    // Output tensor management
    void* o_tensor_ptr_;
    size_t o_tensor_sz_;
    
    // Plugin parameters
    float attn_scale_;
    bool causal_mask_;
    
public:
    // Constructor
    SdpaCudnn(float attn_scale = 0.0f, bool causal_mask = true);
    
    // IPluginV2 methods
    int32_t initialize() noexcept override;
    void terminate() noexcept override;
    void destroy() noexcept override;
    
    // IPluginV2DynamicExt methods
    void configurePlugin(const nvinfer1::DynamicPluginTensorDesc* inputDesc,
                        int32_t nbInputs,
                        const nvinfer1::DynamicPluginTensorDesc* out,
                        int32_t nbOutputs) noexcept override;
    
    int32_t enqueue(const nvinfer1::PluginTensorDesc* inputDesc,
                   const nvinfer1::PluginTensorDesc* outputDesc,
                   const void* const* inputs,
                   void* const* outputs,
                   void* workspace,
                   cudaStream_t stream) noexcept override;
};
```

### Step 2: Implement `initialize()` for One-Time Setup

```cpp
int32_t SdpaCudnn::initialize() noexcept {
    try {
        // Create cuDNN handle once during initialization
        if (cudnn_handle_ptr_ == nullptr) {
            cudnn_handle_ptr_ = create_cudnn_handle();
            if (cudnn_handle_ptr_ == nullptr) {
                LFATAL("Failed to create cuDNN handle.");
                return -1;
            }
        }
        
        // Initialize configuration state
        is_configured_ = false;
        o_tensor_ptr_ = nullptr;
        o_tensor_sz_ = 0;
        
        return 0;
    } catch (const std::exception& e) {
        LFATAL("Exception in initialize(): " << e.what());
        return -1;
    }
}
```

### Step 3: Implement Smart `configurePlugin()` with Caching

```cpp
void SdpaCudnn::configurePlugin(const nvinfer1::DynamicPluginTensorDesc* inputDesc,
                                int32_t nbInputs,
                                const nvinfer1::DynamicPluginTensorDesc* out,
                                int32_t nbOutputs) noexcept {
    try {
        if (inputDesc == nullptr || out == nullptr) {
            LFATAL("Invalid input/output descriptors.");
            return;
        }
        
        if (nbInputs < 3) {
            LFATAL("Expected at least 3 inputs (Q, K, V).");
            return;
        }
        
        // Extract shape information
        std::vector<int64_t> q_shape = get_shape_from_dims(inputDesc[INOUT_POS::q].desc.dims);
        std::vector<int64_t> k_shape = get_shape_from_dims(inputDesc[INOUT_POS::k].desc.dims);
        std::vector<int64_t> v_shape = get_shape_from_dims(inputDesc[INOUT_POS::v].desc.dims);
        
        // Create new configuration
        ShapeConfig new_config;
        new_config.b = q_shape[0];      // batch size
        new_config.h_q = q_shape[1];    // query heads
        new_config.h_k = k_shape[1];    // key heads
        new_config.h_v = v_shape[1];    // value heads
        new_config.s_q = q_shape[2];    // query sequence length
        new_config.s_kv = k_shape[2];   // key/value sequence length
        new_config.d_qk = q_shape[3];   // query/key hidden dimension
        new_config.d_v = v_shape[3];    // value hidden dimension
        
        // Check if any dimension is not yet determined (wildcard or zero)
        if (new_config.b <= 0 || new_config.h_q <= 0 || new_config.h_k <= 0 || 
            new_config.h_v <= 0 || new_config.s_q <= 0 || new_config.s_kv <= 0 || 
            new_config.d_qk <= 0 || new_config.d_v <= 0) {
            // Dimensions not yet fully specified, skip configuration
            // This can happen during the build phase with wildcard dimensions
            return;
        }
        
        // Check if configuration has changed
        if (is_configured_ && current_config_ == new_config) {
            // Configuration unchanged, no need to rebuild graph
            return;
        }
        
        // Configuration has changed or this is the first configuration
        LINFO("Configuring SDPA plugin with new shape: "
              << "b=" << new_config.b << ", h_q=" << new_config.h_q 
              << ", h_k=" << new_config.h_k << ", h_v=" << new_config.h_v
              << ", s_q=" << new_config.s_q << ", s_kv=" << new_config.s_kv
              << ", d_qk=" << new_config.d_qk << ", d_v=" << new_config.d_v);
        
        // Calculate attention scale if not set
        if (attn_scale_ == 0.0f) {
            attn_scale_ = 1.0f / std::sqrt(static_cast<float>(new_config.d_qk));
        }
        
        // Build the graph with new configuration
        graph_ptr_ = create_sdpa_forward_graph(
            new_config.b, new_config.h_q, new_config.h_k, new_config.h_v,
            new_config.s_q, new_config.s_kv, new_config.d_qk, new_config.d_v,
            attn_scale_, causal_mask_);
        
        if (graph_ptr_ == nullptr) {
            LFATAL("Failed to create SDPA graph.");
            return;
        }
        
        // Build the graph
        if (!graph_ptr_->build(*cudnn_handle_ptr_, {fe::HeurMode_t::A}).is_good()) {
            LFATAL("Graph build failed.");
            graph_ptr_.reset();
            return;
        }
        
        // Allocate/reallocate output tensor if size changed
        size_t new_o_tensor_sz = new_config.b * new_config.h_q * 
                                 new_config.s_q * new_config.d_v * sizeof(__nv_bfloat16);
        
        if (o_tensor_ptr_ == nullptr || o_tensor_sz_ != new_o_tensor_sz) {
            // Free old allocation if exists
            if (o_tensor_ptr_ != nullptr) {
                CUDA_CHECK(cudaFree(o_tensor_ptr_));
                o_tensor_ptr_ = nullptr;
            }
            
            // Allocate new buffer
            CUDA_CHECK(cudaMalloc(&o_tensor_ptr_, new_o_tensor_sz));
            o_tensor_sz_ = new_o_tensor_sz;
        }
        
        // Update current configuration
        current_config_ = new_config;
        is_configured_ = true;
        
        LINFO("SDPA plugin configured successfully.");
        
    } catch (const std::exception& e) {
        LFATAL("Exception in configurePlugin(): " << e.what());
        is_configured_ = false;
    }
}
```

### Step 4: Update `enqueue()` to Use Cached Graph

```cpp
int32_t SdpaCudnn::enqueue(const nvinfer1::PluginTensorDesc* inputDesc,
                           const nvinfer1::PluginTensorDesc* outputDesc,
                           const void* const* inputs,
                           void* const* outputs,
                           void* workspace,
                           cudaStream_t stream) noexcept {
    try {
        // Validate that plugin is properly configured
        if (!is_configured_ || cudnn_handle_ptr_ == nullptr || graph_ptr_ == nullptr) {
            LFATAL("SDPA plugin not properly configured. "
                   "is_configured=" << is_configured_ 
                   << ", cudnn_handle=" << (cudnn_handle_ptr_ != nullptr)
                   << ", graph=" << (graph_ptr_ != nullptr));
            return -1;
        }
        
        if (o_tensor_ptr_ == nullptr) {
            LFATAL("Output tensor not allocated.");
            return -1;
        }
        
        // Get input pointers
        const void* q_ptr = inputs[INOUT_POS::q];
        const void* k_ptr = inputs[INOUT_POS::k];
        const void* v_ptr = inputs[INOUT_POS::v];
        
        // Prepare variant pack for graph execution
        std::unordered_map<fe::graph::Tensor_attributes::uid_t, void*> variant_pack = {
            {Q_UID, const_cast<void*>(q_ptr)},
            {K_UID, const_cast<void*>(k_ptr)},
            {V_UID, const_cast<void*>(v_ptr)},
            {O_UID, o_tensor_ptr_}
        };
        
        // Set stream for cuDNN operations
        auto handle = *cudnn_handle_ptr_;
        CUDNN_CHECK(cudnnSetStream(handle, stream));
        
        // Execute the graph (this is the cached, pre-built graph)
        if (!graph_ptr_->execute(handle, variant_pack, workspace).is_good()) {
            LFATAL("SDPA cuDNN graph execution failed.");
            return -1;
        }
        
        // Copy result to output
        // Note: Consider removing cudaStreamSynchronize for better performance
        // The copy should be asynchronous and synchronization should be handled by TensorRT
        CUDA_CHECK(cudaMemcpyAsync(outputs[INOUT_POS::output],
                                   o_tensor_ptr_,
                                   o_tensor_sz_,
                                   cudaMemcpyDeviceToDevice,
                                   stream));
        
        return 0;
        
    } catch (const std::exception& e) {
        LFATAL("Exception in enqueue(): " << e.what());
        return -1;
    }
}
```

### Step 5: Implement Proper Cleanup

```cpp
void SdpaCudnn::terminate() noexcept {
    try {
        // Free output tensor
        if (o_tensor_ptr_ != nullptr) {
            CUDA_CHECK(cudaFree(o_tensor_ptr_));
            o_tensor_ptr_ = nullptr;
            o_tensor_sz_ = 0;
        }
        
        // Reset graph
        graph_ptr_.reset();
        
        // Reset configuration state
        is_configured_ = false;
        
    } catch (const std::exception& e) {
        LFATAL("Exception in terminate(): " << e.what());
    }
}

void SdpaCudnn::destroy() noexcept {
    try {
        // Clean up cuDNN handle
        cudnn_handle_ptr_.reset();
        
        // Ensure terminate was called
        if (o_tensor_ptr_ != nullptr) {
            terminate();
        }
        
        // Delete this plugin instance
        delete this;
        
    } catch (const std::exception& e) {
        LFATAL("Exception in destroy(): " << e.what());
    }
}
```

### Step 6: Update Constructor

```cpp
SdpaCudnn::SdpaCudnn(float attn_scale, bool causal_mask)
    : cudnn_handle_ptr_(nullptr)
    , graph_ptr_(nullptr)
    , is_configured_(false)
    , o_tensor_ptr_(nullptr)
    , o_tensor_sz_(0)
    , attn_scale_(attn_scale)
    , causal_mask_(causal_mask) {
    // Initialize shape config to zeros
    current_config_ = {0, 0, 0, 0, 0, 0, 0, 0};
}
```

## Key Improvements

### 1. **One-Time Initialization**
- cuDNN handle created once in `initialize()`
- Not recreated on every `configurePlugin()` call

### 2. **Shape-Based Caching**
- Graph is only rebuilt when input shapes actually change
- Comparison operator checks all relevant dimensions
- Handles wildcard dimensions during build phase

### 3. **Proper Resource Management**
- Resources allocated in `initialize()` and `configurePlugin()`
- Resources freed in `terminate()` and `destroy()`
- Follows TensorRT plugin lifecycle

### 4. **Performance Optimization**
- Removed `cudaStreamSynchronize()` from `enqueue()` - let TensorRT handle synchronization
- Graph execution uses pre-built, cached graph
- No redundant allocations or graph builds

### 5. **Robust Error Handling**
- Validation checks at each stage
- Clear error messages for debugging
- Graceful handling of edge cases

## Additional Considerations

### For Dynamic Shapes
If your plugin needs to support truly dynamic shapes (where shapes can vary significantly between executions), consider:

1. **Multiple Graph Cache**: Cache multiple graphs for different shape configurations
```cpp
std::unordered_map<ShapeConfig, std::shared_ptr<fe::graph::Graph>, ShapeConfigHash> graph_cache_;
```

2. **LRU Cache**: Implement an LRU cache to limit memory usage
```cpp
// Keep only the N most recently used graphs
constexpr size_t MAX_CACHED_GRAPHS = 8;
```

### For Better Performance
1. **Remove intermediate buffer**: If possible, write directly to output instead of using `o_tensor_ptr_`
2. **Workspace management**: Use TensorRT's workspace instead of separate allocations
3. **Async operations**: Ensure all CUDA operations are truly asynchronous

### For Serialization
Don't forget to implement serialization methods to save/load plugin state:

```cpp
size_t SdpaCudnn::getSerializationSize() const noexcept {
    return sizeof(attn_scale_) + sizeof(causal_mask_);
}

void SdpaCudnn::serialize(void* buffer) const noexcept {
    char* d = static_cast<char*>(buffer);
    write(d, attn_scale_);
    write(d, causal_mask_);
}

// Constructor from serialized data
SdpaCudnn::SdpaCudnn(const void* data, size_t length) {
    const char* d = static_cast<const char*>(data);
    read(d, attn_scale_);
    read(d, causal_mask_);
    // ... initialize other members
}
```

## Testing Recommendations

1. **Test with fixed shapes**: Verify graph is built only once
2. **Test with changing shapes**: Verify graph is rebuilt when shapes change
3. **Test with multiple contexts**: Ensure thread-safety
4. **Profile performance**: Compare before/after optimization
5. **Memory leak check**: Use tools like `cuda-memcheck` or `valgrind`

## Summary

The solution addresses the core issue by:
- Moving one-time initialization to `initialize()`
- Adding shape-based caching in `configurePlugin()`
- Only rebuilding the graph when shapes actually change
- Properly managing resources throughout the plugin lifecycle

This approach aligns with TensorRT's documented behavior where `configurePlugin()` can be called multiple times, while ensuring expensive operations (graph building) only happen when necessary.
