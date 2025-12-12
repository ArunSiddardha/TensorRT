/*
 * Example Implementation: SDPA cuDNN Plugin with Proper Caching
 * 
 * This file demonstrates the solution to GitHub Issue #4654:
 * Preventing repeated graph initialization in TensorRT plugins
 * 
 * Key Features:
 * - One-time cuDNN handle creation in initialize()
 * - Shape-based graph caching in configurePlugin()
 * - Efficient enqueue() using cached graph
 * - Proper resource cleanup
 */

#include <NvInfer.h>
#include <cudnn_frontend.h>
#include <cuda_runtime.h>
#include <memory>
#include <vector>
#include <unordered_map>
#include <cmath>
#include <iostream>

namespace fe = cudnn_frontend;

// Tensor UIDs for cuDNN graph
constexpr int64_t Q_UID = 1;
constexpr int64_t K_UID = 2;
constexpr int64_t V_UID = 3;
constexpr int64_t O_UID = 4;

// Input/Output positions
enum INOUT_POS {
    q = 0,
    k = 1,
    v = 2,
    output = 0
};

// Helper function to create cuDNN handle
std::shared_ptr<cudnnHandle_t> create_cudnn_handle() {
    cudnnHandle_t handle;
    if (cudnnCreate(&handle) != CUDNN_STATUS_SUCCESS) {
        return nullptr;
    }
    return std::shared_ptr<cudnnHandle_t>(new cudnnHandle_t(handle), 
        [](cudnnHandle_t* h) {
            if (h && *h) {
                cudnnDestroy(*h);
            }
            delete h;
        });
}

// Helper function to convert nvinfer1::Dims to vector
std::vector<int64_t> get_shape_from_dims(const nvinfer1::Dims& dims) {
    std::vector<int64_t> shape;
    for (int i = 0; i < dims.nbDims; ++i) {
        shape.push_back(dims.d[i]);
    }
    return shape;
}

// Create SDPA forward graph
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
    
    // Create a graph and set common global properties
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

    auto sdpa_options = fe::graph::SDPA_attributes()
                            .set_name("flash_attention")
                            .set_attn_scale(attn_scale);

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

class SdpaCudnnPlugin : public nvinfer1::IPluginV2DynamicExt {
private:
    // Configuration state tracking
    struct ShapeConfig {
        int64_t b, h_q, h_k, h_v, s_q, s_kv, d_qk, d_v;
        
        ShapeConfig() : b(0), h_q(0), h_k(0), h_v(0), s_q(0), s_kv(0), d_qk(0), d_v(0) {}
        
        bool operator==(const ShapeConfig& other) const {
            return b == other.b && h_q == other.h_q && h_k == other.h_k && 
                   h_v == other.h_v && s_q == other.s_q && s_kv == other.s_kv && 
                   d_qk == other.d_qk && d_v == other.d_v;
        }
        
        bool operator!=(const ShapeConfig& other) const {
            return !(*this == other);
        }
        
        bool is_valid() const {
            return b > 0 && h_q > 0 && h_k > 0 && h_v > 0 && 
                   s_q > 0 && s_kv > 0 && d_qk > 0 && d_v > 0;
        }
    };
    
    // cuDNN resources
    std::shared_ptr<cudnnHandle_t> cudnn_handle_ptr_;
    
    // Graph cache
    std::shared_ptr<fe::graph::Graph> graph_ptr_;
    
    // Configuration state
    ShapeConfig current_config_;
    bool is_configured_;
    
    // Output tensor management
    void* o_tensor_ptr_;
    size_t o_tensor_sz_;
    
    // Plugin parameters
    float attn_scale_;
    bool causal_mask_;
    std::string plugin_namespace_;

public:
    // Constructor
    SdpaCudnnPlugin(float attn_scale = 0.0f, bool causal_mask = true)
        : cudnn_handle_ptr_(nullptr)
        , graph_ptr_(nullptr)
        , is_configured_(false)
        , o_tensor_ptr_(nullptr)
        , o_tensor_sz_(0)
        , attn_scale_(attn_scale)
        , causal_mask_(causal_mask) {
    }
    
    // Constructor from serialized data
    SdpaCudnnPlugin(const void* data, size_t length)
        : cudnn_handle_ptr_(nullptr)
        , graph_ptr_(nullptr)
        , is_configured_(false)
        , o_tensor_ptr_(nullptr)
        , o_tensor_sz_(0) {
        
        const char* d = static_cast<const char*>(data);
        const char* a = d;
        
        attn_scale_ = *reinterpret_cast<const float*>(d);
        d += sizeof(float);
        
        causal_mask_ = *reinterpret_cast<const bool*>(d);
        d += sizeof(bool);
    }
    
    // IPluginV2 methods
    
    const char* getPluginType() const noexcept override {
        return "SdpaCudnnPlugin";
    }
    
    const char* getPluginVersion() const noexcept override {
        return "1";
    }
    
    int32_t getNbOutputs() const noexcept override {
        return 1;
    }
    
    int32_t initialize() noexcept override {
        try {
            std::cout << "[SdpaCudnnPlugin] initialize() called - ONE-TIME SETUP" << std::endl;
            
            // Create cuDNN handle once during initialization
            if (cudnn_handle_ptr_ == nullptr) {
                cudnn_handle_ptr_ = create_cudnn_handle();
                if (cudnn_handle_ptr_ == nullptr) {
                    std::cerr << "[SdpaCudnnPlugin] Failed to create cuDNN handle" << std::endl;
                    return -1;
                }
                std::cout << "[SdpaCudnnPlugin] cuDNN handle created successfully" << std::endl;
            }
            
            // Initialize configuration state
            is_configured_ = false;
            o_tensor_ptr_ = nullptr;
            o_tensor_sz_ = 0;
            
            return 0;
        } catch (const std::exception& e) {
            std::cerr << "[SdpaCudnnPlugin] Exception in initialize(): " << e.what() << std::endl;
            return -1;
        }
    }
    
    void terminate() noexcept override {
        try {
            std::cout << "[SdpaCudnnPlugin] terminate() called - CLEANUP" << std::endl;
            
            // Free output tensor
            if (o_tensor_ptr_ != nullptr) {
                cudaFree(o_tensor_ptr_);
                o_tensor_ptr_ = nullptr;
                o_tensor_sz_ = 0;
            }
            
            // Reset graph
            graph_ptr_.reset();
            
            // Reset configuration state
            is_configured_ = false;
            
        } catch (const std::exception& e) {
            std::cerr << "[SdpaCudnnPlugin] Exception in terminate(): " << e.what() << std::endl;
        }
    }
    
    size_t getSerializationSize() const noexcept override {
        return sizeof(float) + sizeof(bool);
    }
    
    void serialize(void* buffer) const noexcept override {
        char* d = static_cast<char*>(buffer);
        
        *reinterpret_cast<float*>(d) = attn_scale_;
        d += sizeof(float);
        
        *reinterpret_cast<bool*>(d) = causal_mask_;
        d += sizeof(bool);
    }
    
    void destroy() noexcept override {
        try {
            std::cout << "[SdpaCudnnPlugin] destroy() called" << std::endl;
            
            // Clean up cuDNN handle
            cudnn_handle_ptr_.reset();
            
            // Ensure terminate was called
            if (o_tensor_ptr_ != nullptr) {
                terminate();
            }
            
            delete this;
        } catch (const std::exception& e) {
            std::cerr << "[SdpaCudnnPlugin] Exception in destroy(): " << e.what() << std::endl;
        }
    }
    
    void setPluginNamespace(const char* pluginNamespace) noexcept override {
        plugin_namespace_ = pluginNamespace;
    }
    
    const char* getPluginNamespace() const noexcept override {
        return plugin_namespace_.c_str();
    }
    
    // IPluginV2Ext methods
    
    nvinfer1::DataType getOutputDataType(int32_t index, 
                                         const nvinfer1::DataType* inputTypes, 
                                         int32_t nbInputs) const noexcept override {
        return nvinfer1::DataType::kBF16;
    }
    
    // IPluginV2DynamicExt methods
    
    nvinfer1::IPluginV2DynamicExt* clone() const noexcept override {
        try {
            auto* plugin = new SdpaCudnnPlugin(attn_scale_, causal_mask_);
            plugin->setPluginNamespace(plugin_namespace_.c_str());
            return plugin;
        } catch (const std::exception& e) {
            std::cerr << "[SdpaCudnnPlugin] Exception in clone(): " << e.what() << std::endl;
            return nullptr;
        }
    }
    
    nvinfer1::DimsExprs getOutputDimensions(int32_t outputIndex,
                                           const nvinfer1::DimsExprs* inputs,
                                           int32_t nbInputs,
                                           nvinfer1::IExprBuilder& exprBuilder) noexcept override {
        // Output has same shape as Q, but last dimension is d_v from V
        nvinfer1::DimsExprs output;
        output.nbDims = inputs[0].nbDims;
        output.d[0] = inputs[0].d[0];  // batch
        output.d[1] = inputs[0].d[1];  // heads
        output.d[2] = inputs[0].d[2];  // seq_len
        output.d[3] = inputs[2].d[3];  // d_v from V
        return output;
    }
    
    bool supportsFormatCombination(int32_t pos,
                                   const nvinfer1::PluginTensorDesc* inOut,
                                   int32_t nbInputs,
                                   int32_t nbOutputs) noexcept override {
        // All inputs and outputs should be BF16
        return inOut[pos].type == nvinfer1::DataType::kBF16 &&
               inOut[pos].format == nvinfer1::TensorFormat::kLINEAR;
    }
    
    void configurePlugin(const nvinfer1::DynamicPluginTensorDesc* inputDesc,
                        int32_t nbInputs,
                        const nvinfer1::DynamicPluginTensorDesc* outputDesc,
                        int32_t nbOutputs) noexcept override {
        try {
            std::cout << "[SdpaCudnnPlugin] configurePlugin() called" << std::endl;
            
            if (inputDesc == nullptr || outputDesc == nullptr) {
                std::cerr << "[SdpaCudnnPlugin] Invalid input/output descriptors" << std::endl;
                return;
            }
            
            if (nbInputs < 3) {
                std::cerr << "[SdpaCudnnPlugin] Expected at least 3 inputs (Q, K, V)" << std::endl;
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
            
            std::cout << "[SdpaCudnnPlugin] Shape: b=" << new_config.b 
                      << ", h_q=" << new_config.h_q << ", h_k=" << new_config.h_k 
                      << ", h_v=" << new_config.h_v << ", s_q=" << new_config.s_q 
                      << ", s_kv=" << new_config.s_kv << ", d_qk=" << new_config.d_qk 
                      << ", d_v=" << new_config.d_v << std::endl;
            
            // Check if dimensions are valid (not wildcard or zero)
            if (!new_config.is_valid()) {
                std::cout << "[SdpaCudnnPlugin] Dimensions not yet fully specified, skipping configuration" << std::endl;
                return;
            }
            
            // Check if configuration has changed
            if (is_configured_ && current_config_ == new_config) {
                std::cout << "[SdpaCudnnPlugin] Configuration unchanged, using cached graph" << std::endl;
                return;
            }
            
            // Configuration has changed or this is the first configuration
            std::cout << "[SdpaCudnnPlugin] Building new graph for changed configuration" << std::endl;
            
            // Calculate attention scale if not set
            float scale = attn_scale_;
            if (scale == 0.0f) {
                scale = 1.0f / std::sqrt(static_cast<float>(new_config.d_qk));
            }
            
            // Build the graph with new configuration
            graph_ptr_ = create_sdpa_forward_graph(
                new_config.b, new_config.h_q, new_config.h_k, new_config.h_v,
                new_config.s_q, new_config.s_kv, new_config.d_qk, new_config.d_v,
                scale, causal_mask_);
            
            if (graph_ptr_ == nullptr) {
                std::cerr << "[SdpaCudnnPlugin] Failed to create SDPA graph" << std::endl;
                return;
            }
            
            // Build the graph
            if (!graph_ptr_->build(*cudnn_handle_ptr_, {fe::HeurMode_t::A}).is_good()) {
                std::cerr << "[SdpaCudnnPlugin] Graph build failed" << std::endl;
                graph_ptr_.reset();
                return;
            }
            
            std::cout << "[SdpaCudnnPlugin] Graph built successfully" << std::endl;
            
            // Allocate/reallocate output tensor if size changed
            size_t new_o_tensor_sz = new_config.b * new_config.h_q * 
                                     new_config.s_q * new_config.d_v * sizeof(__nv_bfloat16);
            
            if (o_tensor_ptr_ == nullptr || o_tensor_sz_ != new_o_tensor_sz) {
                // Free old allocation if exists
                if (o_tensor_ptr_ != nullptr) {
                    cudaFree(o_tensor_ptr_);
                    o_tensor_ptr_ = nullptr;
                }
                
                // Allocate new buffer
                cudaError_t err = cudaMalloc(&o_tensor_ptr_, new_o_tensor_sz);
                if (err != cudaSuccess) {
                    std::cerr << "[SdpaCudnnPlugin] Failed to allocate output tensor: " 
                              << cudaGetErrorString(err) << std::endl;
                    return;
                }
                o_tensor_sz_ = new_o_tensor_sz;
                std::cout << "[SdpaCudnnPlugin] Allocated output tensor: " 
                          << new_o_tensor_sz << " bytes" << std::endl;
            }
            
            // Update current configuration
            current_config_ = new_config;
            is_configured_ = true;
            
            std::cout << "[SdpaCudnnPlugin] Configuration complete" << std::endl;
            
        } catch (const std::exception& e) {
            std::cerr << "[SdpaCudnnPlugin] Exception in configurePlugin(): " << e.what() << std::endl;
            is_configured_ = false;
        }
    }
    
    size_t getWorkspaceSize(const nvinfer1::PluginTensorDesc* inputs,
                           int32_t nbInputs,
                           const nvinfer1::PluginTensorDesc* outputs,
                           int32_t nbOutputs) const noexcept override {
        // cuDNN frontend manages workspace internally
        return 0;
    }
    
    int32_t enqueue(const nvinfer1::PluginTensorDesc* inputDesc,
                   const nvinfer1::PluginTensorDesc* outputDesc,
                   const void* const* inputs,
                   void* const* outputs,
                   void* workspace,
                   cudaStream_t stream) noexcept override {
        try {
            // Validate that plugin is properly configured
            if (!is_configured_ || cudnn_handle_ptr_ == nullptr || graph_ptr_ == nullptr) {
                std::cerr << "[SdpaCudnnPlugin] Plugin not properly configured: "
                          << "is_configured=" << is_configured_ 
                          << ", cudnn_handle=" << (cudnn_handle_ptr_ != nullptr)
                          << ", graph=" << (graph_ptr_ != nullptr) << std::endl;
                return -1;
            }
            
            if (o_tensor_ptr_ == nullptr) {
                std::cerr << "[SdpaCudnnPlugin] Output tensor not allocated" << std::endl;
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
            cudnnStatus_t status = cudnnSetStream(handle, stream);
            if (status != CUDNN_STATUS_SUCCESS) {
                std::cerr << "[SdpaCudnnPlugin] Failed to set cuDNN stream" << std::endl;
                return -1;
            }
            
            // Execute the graph (using cached, pre-built graph)
            if (!graph_ptr_->execute(handle, variant_pack, workspace).is_good()) {
                std::cerr << "[SdpaCudnnPlugin] Graph execution failed" << std::endl;
                return -1;
            }
            
            // Copy result to output (asynchronously)
            cudaError_t err = cudaMemcpyAsync(outputs[INOUT_POS::output],
                                              o_tensor_ptr_,
                                              o_tensor_sz_,
                                              cudaMemcpyDeviceToDevice,
                                              stream);
            if (err != cudaSuccess) {
                std::cerr << "[SdpaCudnnPlugin] Failed to copy output: " 
                          << cudaGetErrorString(err) << std::endl;
                return -1;
            }
            
            return 0;
            
        } catch (const std::exception& e) {
            std::cerr << "[SdpaCudnnPlugin] Exception in enqueue(): " << e.what() << std::endl;
            return -1;
        }
    }
};

// Plugin Creator
class SdpaCudnnPluginCreator : public nvinfer1::IPluginCreator {
private:
    std::string plugin_namespace_;
    std::string plugin_name_;
    std::vector<nvinfer1::PluginField> plugin_attributes_;
    nvinfer1::PluginFieldCollection field_collection_;

public:
    SdpaCudnnPluginCreator() {
        plugin_name_ = "SdpaCudnnPlugin";
        plugin_namespace_ = "";
        
        plugin_attributes_.clear();
        plugin_attributes_.emplace_back(nvinfer1::PluginField("attn_scale", nullptr, 
                                        nvinfer1::PluginFieldType::kFLOAT32, 1));
        plugin_attributes_.emplace_back(nvinfer1::PluginField("causal_mask", nullptr, 
                                        nvinfer1::PluginFieldType::kINT32, 1));
        
        field_collection_.nbFields = plugin_attributes_.size();
        field_collection_.fields = plugin_attributes_.data();
    }
    
    const char* getPluginName() const noexcept override {
        return plugin_name_.c_str();
    }
    
    const char* getPluginVersion() const noexcept override {
        return "1";
    }
    
    const nvinfer1::PluginFieldCollection* getFieldNames() noexcept override {
        return &field_collection_;
    }
    
    nvinfer1::IPluginV2* createPlugin(const char* name, 
                                     const nvinfer1::PluginFieldCollection* fc) noexcept override {
        float attn_scale = 0.0f;
        bool causal_mask = true;
        
        for (int i = 0; i < fc->nbFields; ++i) {
            std::string field_name(fc->fields[i].name);
            if (field_name == "attn_scale") {
                attn_scale = *static_cast<const float*>(fc->fields[i].data);
            } else if (field_name == "causal_mask") {
                causal_mask = *static_cast<const int*>(fc->fields[i].data) != 0;
            }
        }
        
        auto* plugin = new SdpaCudnnPlugin(attn_scale, causal_mask);
        plugin->setPluginNamespace(plugin_namespace_.c_str());
        return plugin;
    }
    
    nvinfer1::IPluginV2* deserializePlugin(const char* name, 
                                          const void* serialData, 
                                          size_t serialLength) noexcept override {
        auto* plugin = new SdpaCudnnPlugin(serialData, serialLength);
        plugin->setPluginNamespace(plugin_namespace_.c_str());
        return plugin;
    }
    
    void setPluginNamespace(const char* pluginNamespace) noexcept override {
        plugin_namespace_ = pluginNamespace;
    }
    
    const char* getPluginNamespace() const noexcept override {
        return plugin_namespace_.c_str();
    }
};
