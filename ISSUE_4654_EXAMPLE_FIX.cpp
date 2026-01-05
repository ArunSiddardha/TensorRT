/*
 * Example Fix for GitHub Issue #4654
 * 
 * This file demonstrates how to fix the repeated configurePlugin() calls
 * by adding proper caching logic to prevent redundant graph builds.
 * 
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cuda_runtime.h>
#include <cudnn.h>
#include <memory>
#include <unordered_map>
#include <vector>
#include <cmath>

// Assuming these are defined elsewhere in your codebase
// #include "your_cudnn_frontend_headers.h"

namespace nvinfer1 {
namespace plugin {

// Helper struct to track graph configuration
struct GraphConfig {
    int64_t b;      // batch size
    int64_t h_q;    // query heads
    int64_t h_k;    // key heads
    int64_t h_v;    // value heads
    int64_t s_q;    // query sequence length
    int64_t s_kv;   // key/value sequence length
    int64_t d_qk;   // query/key dimension
    int64_t d_v;    // value dimension

    // Equality operator for comparison
    bool operator==(const GraphConfig& other) const {
        return b == other.b && 
               h_q == other.h_q && 
               h_k == other.h_k && 
               h_v == other.h_v && 
               s_q == other.s_q && 
               s_kv == other.s_kv && 
               d_qk == other.d_qk && 
               d_v == other.d_v;
    }

    bool operator!=(const GraphConfig& other) const {
        return !(*this == other);
    }
};

class SdpaCudnnFixed {
private:
    // Graph and handle pointers
    std::shared_ptr<fe::graph::Graph> graph_ptr_;
    std::shared_ptr<cudnnHandle_t> cudnn_handle_ptr_;
    
    // Output tensor
    void* o_tensor_ptr_ = nullptr;
    size_t o_tensor_sz_ = 0;
    
    // Configuration tracking for caching
    GraphConfig current_config_;
    bool graph_initialized_ = false;
    
    // Debug counter to track how many times configurePlugin is called
    mutable int configure_call_count_ = 0;

    // Helper to extract shape from dims
    std::vector<int64_t> get_shape_from_dims(const nvinfer1::Dims& dims) const {
        std::vector<int64_t> shape;
        for (int i = 0; i < dims.nbDims; ++i) {
            shape.push_back(dims.d[i]);
        }
        return shape;
    }

    // Helper to create cuDNN handle
    std::shared_ptr<cudnnHandle_t> create_cudnn_handle() {
        cudnnHandle_t handle;
        cudnnCreate(&handle);
        return std::shared_ptr<cudnnHandle_t>(
            new cudnnHandle_t(handle),
            [](cudnnHandle_t* h) {
                if (h && *h) {
                    cudnnDestroy(*h);
                }
                delete h;
            }
        );
    }

    // Graph creation function (same as original)
    std::shared_ptr<fe::graph::Graph> create_sdpa_forward_graph(
        int64_t const b,
        int64_t const h_q,
        int64_t const h_k,
        int64_t const h_v,
        int64_t const s_q,
        int64_t const s_kv,
        int64_t const d_qk,
        int64_t const d_v,
        float const attn_scale = 1.0f,
        bool const causal_mask = true) {
        
        // Create a graph and set common global properties.
        auto graph = std::make_shared<fe::graph::Graph>();
        graph->set_io_data_type(fe::DataType_t::BFLOAT16)
            .set_intermediate_data_type(fe::DataType_t::FLOAT)
            .set_compute_data_type(fe::DataType_t::FLOAT);

        auto Q = graph->tensor(fe::graph::Tensor_attributes()
                                .set_name("Q")
                                .set_uid(Q_UID)
                                .set_dim({b, h_q, s_q, d_qk})
                                .set_stride({h_q * s_q * d_qk, s_q * d_qk, d_qk, 1}));

        auto K = graph->tensor(fe::graph::Tensor_attributes()
                                .set_name("K")
                                .set_uid(K_UID)
                                .set_dim({b, h_k, s_kv, d_qk})
                                .set_stride({h_k * s_kv * d_qk, s_kv * d_qk, d_qk, 1}));

        auto V = graph->tensor(fe::graph::Tensor_attributes()
                                .set_name("V")
                                .set_uid(V_UID)
                                .set_dim({b, h_v, s_kv, d_v})
                                .set_stride({h_v * s_kv * d_v, s_kv * d_v, d_v, 1}));

        auto sdpa_options =
            fe::graph::SDPA_attributes().set_name("flash_attention").set_attn_scale(attn_scale);

        if (causal_mask) {
            sdpa_options.set_diagonal_alignment(cudnn_frontend::DiagonalAlignment_t::TOP_LEFT)
                .set_diagonal_band_right_bound(0);
        }

        auto [O, Stats] = graph->sdpa(Q, K, V, sdpa_options);

        O->set_output(true)
            .set_dim({b, h_q, s_q, d_v})
            .set_stride({h_q * s_q * d_v, s_q * d_v, d_v, 1})
            .set_uid(O_UID);

        return graph;
    }

public:
    SdpaCudnnFixed() {
        // Initialize config to zeros
        current_config_ = {0, 0, 0, 0, 0, 0, 0, 0};
    }

    ~SdpaCudnnFixed() {
        // Clean up output tensor
        if (o_tensor_ptr_) {
            cudaFree(o_tensor_ptr_);
            o_tensor_ptr_ = nullptr;
        }
    }

    // FIXED VERSION: configurePlugin with caching
    void configurePlugin(const nvinfer1::DynamicPluginTensorDesc* inputDesc,
                        int32_t nbInputs,
                        const nvinfer1::DynamicPluginTensorDesc* out,
                        int32_t nbOutputs) noexcept {
        
        // Increment debug counter
        configure_call_count_++;
        
        // Log the call for debugging
        LINFO("configurePlugin called (call #%d)", configure_call_count_);

        // Extract dimensions from input descriptors
        std::vector<int64_t> q_shape = get_shape_from_dims(inputDesc[INOUT_POS::q].desc.dims);
        std::vector<int64_t> k_shape = get_shape_from_dims(inputDesc[INOUT_POS::k].desc.dims);
        std::vector<int64_t> v_shape = get_shape_from_dims(inputDesc[INOUT_POS::v].desc.dims);

        // Create new configuration
        GraphConfig new_config{
            q_shape[0],  // b - batch size
            q_shape[1],  // h_q - query heads
            k_shape[1],  // h_k - key heads
            v_shape[1],  // h_v - value heads
            q_shape[2],  // s_q - query sequence length
            k_shape[2],  // s_kv - key/value sequence length
            q_shape[3],  // d_qk - query/key dimension
            v_shape[3]   // d_v - value dimension
        };

        // CHECK: Only rebuild graph if configuration has changed
        if (!graph_initialized_ || current_config_ != new_config) {
            LINFO("Configuration changed or first initialization - rebuilding graph");
            LINFO("  Previous config: [b=%ld, h_q=%ld, h_k=%ld, h_v=%ld, s_q=%ld, s_kv=%ld, d_qk=%ld, d_v=%ld]",
                  current_config_.b, current_config_.h_q, current_config_.h_k, current_config_.h_v,
                  current_config_.s_q, current_config_.s_kv, current_config_.d_qk, current_config_.d_v);
            LINFO("  New config:      [b=%ld, h_q=%ld, h_k=%ld, h_v=%ld, s_q=%ld, s_kv=%ld, d_qk=%ld, d_v=%ld]",
                  new_config.b, new_config.h_q, new_config.h_k, new_config.h_v,
                  new_config.s_q, new_config.s_kv, new_config.d_qk, new_config.d_v);

            // Calculate attention scale
            float attn_scale = 1.0f / std::sqrt(static_cast<float>(new_config.d_qk));
            
            // Initialize cuDNN handle if not already created
            if (!cudnn_handle_ptr_) {
                LINFO("Creating cuDNN handle");
                cudnn_handle_ptr_ = create_cudnn_handle();
            }

            // Build the graph
            LINFO("Building SDPA graph");
            graph_ptr_ = create_sdpa_forward_graph(
                new_config.b, new_config.h_q, new_config.h_k, new_config.h_v,
                new_config.s_q, new_config.s_kv, new_config.d_qk, new_config.d_v,
                attn_scale, true
            );
            
            if (!graph_ptr_->build(*cudnn_handle_ptr_, {fe::HeurMode_t::A}).is_good()) {
                LFATAL("Graph build failed");
                return;
            }
            LINFO("Graph built successfully");

            // Calculate new output tensor size
            size_t new_o_tensor_sz = new_config.b * new_config.h_q * 
                                     new_config.s_q * new_config.d_v * sizeof(half);

            // Reallocate output tensor if size changed
            if (o_tensor_sz_ != new_o_tensor_sz) {
                LINFO("Output tensor size changed: %zu -> %zu bytes", o_tensor_sz_, new_o_tensor_sz);
                
                if (o_tensor_ptr_) {
                    CUDA_CHECK(cudaFree(o_tensor_ptr_));
                    o_tensor_ptr_ = nullptr;
                }
                
                o_tensor_sz_ = new_o_tensor_sz;
                CUDA_CHECK(cudaMalloc(&o_tensor_ptr_, o_tensor_sz_));
                LINFO("Allocated output tensor: %zu bytes", o_tensor_sz_);
            }

            // Update current configuration
            current_config_ = new_config;
            graph_initialized_ = true;
            
            LINFO("Graph initialization complete");
        } else {
            // Configuration unchanged - skip rebuild
            LINFO("Configuration unchanged - reusing existing graph (optimization working!)");
        }
    }

    int32_t enqueue(const nvinfer1::PluginTensorDesc* inputDesc,
                   const nvinfer1::PluginTensorDesc* outputDesc,
                   const void* const* inputs,
                   void* const* outputs,
                   void* workspace,
                   cudaStream_t stream) noexcept {
        
        // Validate initialization
        if (cudnn_handle_ptr_ == nullptr || graph_ptr_ == nullptr) {
            LFATAL("CUDNN handle or graph is not initialized");
            return -1;
        }

        // Get input pointers
        const void* q_ptr = inputs[INOUT_POS::q];
        const void* k_ptr = inputs[INOUT_POS::k];
        const void* v_ptr = inputs[INOUT_POS::v];

        // Create variant pack for graph execution
        std::unordered_map<fe::graph::Tensor_attributes::uid_t, void*> variant_pack = {
            {Q_UID, const_cast<void*>(q_ptr)},
            {K_UID, const_cast<void*>(k_ptr)},
            {V_UID, const_cast<void*>(v_ptr)},
            {O_UID, o_tensor_ptr_}
        };

        // Set stream for cuDNN operations
        auto handle = *cudnn_handle_ptr_;
        cudnnSetStream(handle, stream);

        // Execute the graph
        if (!graph_ptr_->execute(handle, variant_pack, workspace).is_good()) {
            LFATAL("SDPA CUDNN graph execution failed");
            return -1;
        }

        // Synchronize stream
        CUDA_CHECK(cudaStreamSynchronize(stream));

        // Copy output to final destination
        CUDA_CHECK(cudaMemcpyAsync(outputs[INOUT_POS::output],
                                   o_tensor_ptr_,
                                   o_tensor_sz_,
                                   cudaMemcpyDeviceToDevice,
                                   stream));
        
        return 0;
    }

    // Getter for debug purposes
    int getConfigureCallCount() const {
        return configure_call_count_;
    }

    bool isGraphInitialized() const {
        return graph_initialized_;
    }
};

} // namespace plugin
} // namespace nvinfer1

/*
 * USAGE NOTES:
 * 
 * 1. The key change is the addition of GraphConfig struct and caching logic
 * 2. configurePlugin() now checks if the configuration has changed before rebuilding
 * 3. Debug logging helps track when rebuilds occur
 * 4. The configure_call_count_ helps verify the optimization is working
 * 
 * EXPECTED BEHAVIOR:
 * - First call to configurePlugin(): Graph is built
 * - Subsequent calls with same config: Graph is reused (no rebuild)
 * - Call with different config: Graph is rebuilt
 * 
 * PERFORMANCE IMPROVEMENT:
 * - Before fix: Graph rebuilt on every execution (expensive)
 * - After fix: Graph built once per unique configuration (optimal)
 * 
 * TESTING:
 * - Add unit tests to verify configure_call_count_ vs actual graph builds
 * - Profile to confirm graph build overhead is eliminated
 * - Test with multiple batch sizes/sequence lengths to verify caching works
 */
