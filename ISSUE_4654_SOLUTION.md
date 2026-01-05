# Solution for GitHub Issue #4654: `configurePlugin` Called Repeatedly

## Problem Analysis

The issue stems from a misunderstanding of the TensorRT plugin lifecycle. According to the TensorRT documentation in `NvInferRuntime.h`:

### `configurePlugin()` Lifecycle (IPluginV2DynamicExt)

`configurePlugin()` is called **multiple times in both build and execution phases**:

**Build Phase:**
- Called during engine creation by IBuilder
- Called when plugin is being prepared for profiling
- Provides min/max dimensions from the current profile

**Execution Phase:**
- Called during engine creation by IBuilder (once per profile with kOPT dimensions)
- **Called by IExecutionContext during runtime** when:
  - Batch size changes (if `hasImplicitBatchDimension()` returns true)
  - Optimization profile changes via `setOptimizationProfileAsync()`
  - Input execution binding changes via `setInputShape()`

⚠️ **Critical**: Performance bottlenecks in `configurePlugin()` won't show up during engine building but **will be visible during execution**.

### `onShapeChange()` Lifecycle (IPluginV3OneRuntime)

For IPluginV3 plugins, `onShapeChange()` is the **correct method** for runtime-specific initialization:

- Called when plugin is prepared for execution with specific dimensions
- Called during execution phase only
- Called by IBuilder once per profile (with kOPT dimensions)
- Called by IExecutionContext when:
  - Optimization profile changes
  - Input binding changes via `setInputTensorAddress()`, `setTensorAddress()`, or `setInputShape()`

## Root Cause

The user placed graph construction logic in `configurePlugin()`, expecting it to run only once during engine build. However, `configurePlugin()` is **also called at runtime** whenever input shapes change, causing the graph to be rebuilt repeatedly.

## Solution

### Option 1: Use IPluginV3 API with Proper Separation (Recommended)

Migrate to the IPluginV3 API and separate build-time and runtime logic:

1. **Build-time logic** → `configurePlugin()` (IPluginV3OneBuild)
2. **Runtime initialization** → `onShapeChange()` (IPluginV3OneRuntime)
3. **One-time initialization** → Constructor or `attachToContext()`

### Option 2: Add Caching Logic to IPluginV2DynamicExt

If migrating to IPluginV3 is not feasible, add caching to prevent redundant graph builds:

```cpp
class SdpaCudnn : public IPluginV2DynamicExt {
private:
    std::shared_ptr<fe::graph::Graph> graph_ptr_;
    std::shared_ptr<cudnnHandle_t> cudnn_handle_ptr_;
    void* o_tensor_ptr_ = nullptr;
    size_t o_tensor_sz_ = 0;
    
    // Cache key to track if graph needs rebuilding
    struct GraphConfig {
        int64_t b, h_q, h_k, h_v, s_q, s_kv, d_qk, d_v;
        
        bool operator==(const GraphConfig& other) const {
            return b == other.b && h_q == other.h_q && h_k == other.h_k && 
                   h_v == other.h_v && s_q == other.s_q && s_kv == other.s_kv && 
                   d_qk == other.d_qk && d_v == other.d_v;
        }
    };
    
    GraphConfig current_config_{0, 0, 0, 0, 0, 0, 0, 0};
    bool graph_initialized_ = false;

public:
    void configurePlugin(const nvinfer1::DynamicPluginTensorDesc* inputDesc,
                        int32_t nbInputs,
                        const nvinfer1::DynamicPluginTensorDesc* out,
                        int32_t nbOutputs) noexcept override {
        // Extract dimensions
        std::vector<int64_t> q_shape = get_shape_from_dims(inputDesc[INOUT_POS::q].desc.dims);
        std::vector<int64_t> k_shape = get_shape_from_dims(inputDesc[INOUT_POS::k].desc.dims);
        std::vector<int64_t> v_shape = get_shape_from_dims(inputDesc[INOUT_POS::v].desc.dims);

        GraphConfig new_config{
            q_shape[0],  // b
            q_shape[1],  // h_q
            k_shape[1],  // h_k
            v_shape[1],  // h_v
            q_shape[2],  // s_q
            k_shape[2],  // s_kv
            q_shape[3],  // d_qk
            v_shape[3]   // d_v
        };

        // Only rebuild graph if configuration changed
        if (!graph_initialized_ || !(current_config_ == new_config)) {
            float attn_scale = 1.0f / std::sqrt(static_cast<float>(new_config.d_qk));
            
            // Initialize cuDNN handle if needed
            if (!cudnn_handle_ptr_) {
                cudnn_handle_ptr_ = create_cudnn_handle();
            }

            // Build graph
            graph_ptr_ = create_sdpa_forward_graph(
                new_config.b, new_config.h_q, new_config.h_k, new_config.h_v,
                new_config.s_q, new_config.s_kv, new_config.d_qk, new_config.d_v,
                attn_scale, true
            );
            
            if (!graph_ptr_->build(*cudnn_handle_ptr_, {fe::HeurMode_t::A}).is_good()) {
                LFATAL("graph is not good.");
                return;
            }

            // Allocate output tensor if size changed
            size_t new_o_tensor_sz = new_config.b * new_config.h_q * 
                                     new_config.s_q * new_config.d_v * sizeof(half);
            if (o_tensor_sz_ != new_o_tensor_sz) {
                if (o_tensor_ptr_) {
                    CUDA_CHECK(cudaFree(o_tensor_ptr_));
                }
                o_tensor_sz_ = new_o_tensor_sz;
                CUDA_CHECK(cudaMalloc(&o_tensor_ptr_, o_tensor_sz_));
            }

            current_config_ = new_config;
            graph_initialized_ = true;
        }
    }

    int32_t enqueue(const nvinfer1::PluginTensorDesc* inputDesc,
                   const nvinfer1::PluginTensorDesc* outputDesc,
                   const void* const* inputs,
                   void* const* outputs,
                   void* workspace,
                   cudaStream_t stream) noexcept override {
        if (cudnn_handle_ptr_ == nullptr || graph_ptr_ == nullptr) {
            LFATAL("CUDNN handle or graph is not initialized.");
            return -1;
        }

        const void* q_ptr = inputs[INOUT_POS::q];
        const void* k_ptr = inputs[INOUT_POS::k];
        const void* v_ptr = inputs[INOUT_POS::v];

        std::unordered_map<fe::graph::Tensor_attributes::uid_t, void*> variant_pack = {
            {Q_UID, const_cast<void*>(q_ptr)},
            {K_UID, const_cast<void*>(k_ptr)},
            {V_UID, const_cast<void*>(v_ptr)},
            {O_UID, o_tensor_ptr_}
        };

        auto handle = *cudnn_handle_ptr_;
        cudnnSetStream(handle, stream);

        if (!graph_ptr_->execute(handle, variant_pack, workspace).is_good()) {
            LFATAL("SDPA CUDNN graph execution failed.");
            return -1;
        }

        CUDA_CHECK(cudaStreamSynchronize(stream));

        CUDA_CHECK(cudaMemcpyAsync(outputs[INOUT_POS::output],
                                   o_tensor_ptr_,
                                   o_tensor_sz_,
                                   cudaMemcpyDeviceToDevice,
                                   stream));
        return 0;
    }

    // Don't forget to free resources in destructor
    ~SdpaCudnn() {
        if (o_tensor_ptr_) {
            cudaFree(o_tensor_ptr_);
            o_tensor_ptr_ = nullptr;
        }
    }
};
```

### Option 3: Migrate to IPluginV3 (Best Practice)

For new plugins or major refactoring, use IPluginV3 API:

```cpp
class SdpaCudnnV3 : public IPluginV3,
                    public IPluginV3OneCore,
                    public IPluginV3OneBuild,
                    public IPluginV3OneRuntime {
private:
    std::shared_ptr<fe::graph::Graph> graph_ptr_;
    std::shared_ptr<cudnnHandle_t> cudnn_handle_ptr_;
    void* o_tensor_ptr_ = nullptr;
    size_t o_tensor_sz_ = 0;
    bool graph_built_ = false;
    
    // Store configuration from build phase
    struct BuildConfig {
        int64_t b, h_q, h_k, h_v, s_q, s_kv, d_qk, d_v;
    } build_config_;

public:
    // IPluginV3OneBuild::configurePlugin - called during build phase only
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t nbInputs,
                           DynamicPluginTensorDesc const* out, int32_t nbOutputs) noexcept override {
        // Store configuration for later use
        // This is called during profiling with min/max bounds
        // Do NOT build the graph here - just validate and store config
        
        std::vector<int64_t> q_shape = get_shape_from_dims(in[INOUT_POS::q].desc.dims);
        std::vector<int64_t> k_shape = get_shape_from_dims(in[INOUT_POS::k].desc.dims);
        std::vector<int64_t> v_shape = get_shape_from_dims(in[INOUT_POS::v].desc.dims);

        // Store for later
        build_config_.b = q_shape[0];
        build_config_.h_q = q_shape[1];
        build_config_.h_k = k_shape[1];
        build_config_.h_v = v_shape[1];
        build_config_.s_q = q_shape[2];
        build_config_.s_kv = k_shape[2];
        build_config_.d_qk = q_shape[3];
        build_config_.d_v = v_shape[3];

        return 0;
    }

    // IPluginV3OneRuntime::onShapeChange - called when shapes are finalized
    int32_t onShapeChange(PluginTensorDesc const* in, int32_t nbInputs,
                         PluginTensorDesc const* out, int32_t nbOutputs) noexcept override {
        // This is called with concrete dimensions
        // Build the graph HERE - only when shapes are finalized
        
        if (graph_built_) {
            // Graph already built, no need to rebuild unless shapes changed
            return 0;
        }

        std::vector<int64_t> q_shape = get_shape_from_dims(in[INOUT_POS::q].dims);
        std::vector<int64_t> k_shape = get_shape_from_dims(in[INOUT_POS::k].dims);
        std::vector<int64_t> v_shape = get_shape_from_dims(in[INOUT_POS::v].dims);

        int64_t b = q_shape[0];
        int64_t h_q = q_shape[1];
        int64_t h_k = k_shape[1];
        int64_t h_v = v_shape[1];
        int64_t s_q = q_shape[2];
        int64_t s_kv = k_shape[2];
        int64_t d_qk = q_shape[3];
        int64_t d_v = v_shape[3];

        float attn_scale = 1.0f / std::sqrt(static_cast<float>(d_qk));

        if (!cudnn_handle_ptr_) {
            cudnn_handle_ptr_ = create_cudnn_handle();
        }

        graph_ptr_ = create_sdpa_forward_graph(
            b, h_q, h_k, h_v, s_q, s_kv, d_qk, d_v, attn_scale, true
        );
        
        if (!graph_ptr_->build(*cudnn_handle_ptr_, {fe::HeurMode_t::A}).is_good()) {
            LFATAL("graph is not good.");
            return -1;
        }

        o_tensor_sz_ = b * h_q * s_q * d_v * sizeof(half);
        CUDA_CHECK(cudaMalloc(&o_tensor_ptr_, o_tensor_sz_));

        graph_built_ = true;
        return 0;
    }

    // IPluginV3OneRuntime::attachToContext - for per-context resources
    IPluginV3* attachToContext(IPluginResourceContext* context) noexcept override {
        // Clone the plugin for this execution context
        // Allocate per-context resources here if needed
        auto* clone = new SdpaCudnnV3(*this);
        
        // Each context gets its own cuDNN handle
        clone->cudnn_handle_ptr_ = create_cudnn_handle();
        
        return clone;
    }

    int32_t enqueue(PluginTensorDesc const* inputDesc,
                   PluginTensorDesc const* outputDesc,
                   void const* const* inputs,
                   void* const* outputs,
                   void* workspace,
                   cudaStream_t stream) noexcept override {
        if (cudnn_handle_ptr_ == nullptr || graph_ptr_ == nullptr) {
            LFATAL("CUDNN handle or graph is not initialized.");
            return -1;
        }

        const void* q_ptr = inputs[INOUT_POS::q];
        const void* k_ptr = inputs[INOUT_POS::k];
        const void* v_ptr = inputs[INOUT_POS::v];

        std::unordered_map<fe::graph::Tensor_attributes::uid_t, void*> variant_pack = {
            {Q_UID, const_cast<void*>(q_ptr)},
            {K_UID, const_cast<void*>(k_ptr)},
            {V_UID, const_cast<void*>(v_ptr)},
            {O_UID, o_tensor_ptr_}
        };

        auto handle = *cudnn_handle_ptr_;
        cudnnSetStream(handle, stream);

        if (!graph_ptr_->execute(handle, variant_pack, workspace).is_good()) {
            LFATAL("SDPA CUDNN graph execution failed.");
            return -1;
        }

        CUDA_CHECK(cudaStreamSynchronize(stream));

        CUDA_CHECK(cudaMemcpyAsync(outputs[INOUT_POS::output],
                                   o_tensor_ptr_,
                                   o_tensor_sz_,
                                   cudaMemcpyDeviceToDevice,
                                   stream));
        return 0;
    }

    ~SdpaCudnnV3() {
        if (o_tensor_ptr_) {
            cudaFree(o_tensor_ptr_);
        }
    }
};
```

## Key Takeaways

1. **`configurePlugin()` is NOT one-time initialization** - it's called multiple times during both build and runtime
2. **For IPluginV2DynamicExt**: Add caching logic to avoid redundant work
3. **For IPluginV3**: Use `onShapeChange()` for runtime initialization
4. **Use `attachToContext()`** for per-execution-context resources
5. **Performance-critical initialization** should be cached or moved to appropriate lifecycle methods

## Recommended Approach

**Short-term**: Implement Option 2 (caching) to fix the immediate performance issue.

**Long-term**: Migrate to IPluginV3 API (Option 3) for better separation of concerns and cleaner code.

## Additional Resources

- TensorRT Plugin API Documentation: `/vercel/sandbox/include/NvInferRuntime.h`
- Example IPluginV3 implementation: `/vercel/sandbox/plugin/bertQKVToContextPlugin/qkvToContextPlugin.cpp`
- Plugin lifecycle explanation: Lines 481-515 and 902-1145 in `NvInferRuntime.h`

## Testing Recommendations

1. Add logging to track when `configurePlugin()` / `onShapeChange()` are called
2. Profile the plugin to verify graph is built only once
3. Test with multiple execution contexts to ensure proper resource management
4. Test with dynamic shapes to verify caching logic works correctly
