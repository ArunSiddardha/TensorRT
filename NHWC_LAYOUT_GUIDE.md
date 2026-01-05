# Forcing NHWC Layout for Convolutions in Mixed CNN-Transformer Graphs on TensorRT 10.10 (Blackwell GPUs)

## Problem Statement

When building a mixed CNN-Transformer model on TensorRT 10.10 for Blackwell GPUs:
- **Model Architecture**: RGB Input → Backbone (CNN) → BiFPN (CNN) → Transformer → 3D Deconvolution
- **Issue**: TensorRT defaults Backbone and BiFPN to NCHW, but Transformer and Deconv3D use NHWC
- **Result**: "Reformat" nodes are inserted, causing latency overhead

## Solution Overview

To force NHWC layout throughout the network and eliminate reformat nodes, you need to:

1. **Set allowed formats on network inputs/outputs**
2. **Use IAlgorithmSelector to prefer NHWC tactics**
3. **Configure builder flags appropriately**
4. **Handle Q/DQ nodes carefully**

## Detailed Implementation

### 1. Setting Allowed Formats on Network Tensors

```cpp
#include "NvInfer.h"

// After creating your network
INetworkDefinition* network = builder->createNetworkV2(0);

// Parse your model (ONNX, etc.)
// ...

// Force NHWC format on all network inputs
for (int i = 0; i < network->getNbInputs(); i++) {
    ITensor* input = network->getInput(i);
    // Set allowed formats to kHWC (NHWC for 4D tensors)
    input->setAllowedFormats(1U << static_cast<int32_t>(TensorFormat::kHWC));
}

// Force NHWC format on all network outputs
for (int i = 0; i < network->getNbOutputs(); i++) {
    ITensor* output = network->getOutput(i);
    output->setAllowedFormats(1U << static_cast<int32_t>(TensorFormat::kHWC));
}
```

### 2. Implementing IAlgorithmSelector to Prefer NHWC Tactics

```cpp
#include "NvInfer.h"
#include <vector>
#include <algorithm>

class NHWCAlgorithmSelector : public IAlgorithmSelector {
public:
    int32_t selectAlgorithms(const IAlgorithmContext& context,
                            const IAlgorithm* const* choices,
                            int32_t nbChoices,
                            int32_t* selection) noexcept override {
        
        std::vector<int32_t> selectedIndices;
        
        for (int32_t i = 0; i < nbChoices; i++) {
            const IAlgorithm* algo = choices[i];
            
            // Check if this algorithm uses NHWC format
            bool usesNHWC = false;
            
            // Check input formats
            for (int32_t j = 0; j < context.getNbInputs(); j++) {
                const IAlgorithmIOInfo& ioInfo = algo->getAlgorithmIOInfoByIndex(j);
                
                // Check if format is HWC (channels last)
                // Note: You may need to inspect strides to determine format
                auto strides = ioInfo.getStrides();
                
                // For NHWC, the channel dimension should have stride 1
                // This is a simplified check - adjust based on your needs
                if (strides.nbDims >= 3 && strides.d[strides.nbDims - 1] == 1) {
                    usesNHWC = true;
                    break;
                }
            }
            
            // Prefer NHWC tactics
            if (usesNHWC) {
                selectedIndices.push_back(i);
            }
        }
        
        // If no NHWC tactics found, fall back to all choices
        if (selectedIndices.empty()) {
            for (int32_t i = 0; i < nbChoices; i++) {
                selectedIndices.push_back(i);
            }
        }
        
        // Copy selected indices to output
        for (size_t i = 0; i < selectedIndices.size(); i++) {
            selection[i] = selectedIndices[i];
        }
        
        return static_cast<int32_t>(selectedIndices.size());
    }
    
    void reportAlgorithms(const IAlgorithmContext* const* algoContexts,
                         const IAlgorithm* const* algoChoices,
                         int32_t nbAlgorithms) noexcept override {
        // Optional: Log selected algorithms for debugging
    }
};
```

### 3. Configuring Builder with Algorithm Selector

```cpp
// Create builder and config
IBuilder* builder = createInferBuilder(gLogger);
IBuilderConfig* config = builder->createBuilderConfig();

// Create and set algorithm selector
NHWCAlgorithmSelector algorithmSelector;
config->setAlgorithmSelector(&algorithmSelector);

// Enable FP16 for better NHWC support on Blackwell
config->setFlag(BuilderFlag::kFP16);

// Optionally enable TF32 for better performance
config->setFlag(BuilderFlag::kTF32);

// Build the engine
IHostMemory* serializedModel = builder->buildSerializedNetwork(*network, *config);
```

### 4. Handling Q/DQ Nodes

For INT8 quantization with Q/DQ nodes:

```cpp
// When using INT8 with Q/DQ nodes
config->setFlag(BuilderFlag::kINT8);

// Important: Set allowed formats BEFORE adding Q/DQ nodes
for (int i = 0; i < network->getNbInputs(); i++) {
    ITensor* input = network->getInput(i);
    input->setAllowedFormats(1U << static_cast<int32_t>(TensorFormat::kHWC));
}

// Add Q/DQ nodes using IQuantizeLayer and IDequantizeLayer
// The format will be inherited from the input tensor settings
```

## Complete Example

```cpp
#include "NvInfer.h"
#include "NvOnnxParser.h"
#include <iostream>

class NHWCAlgorithmSelector : public IAlgorithmSelector {
    // Implementation as shown above
};

int main() {
    // Create builder
    IBuilder* builder = createInferBuilder(gLogger);
    INetworkDefinition* network = builder->createNetworkV2(0);
    IBuilderConfig* config = builder->createBuilderConfig();
    
    // Parse ONNX model
    nvonnxparser::IParser* parser = nvonnxparser::createParser(*network, gLogger);
    parser->parseFromFile("model.onnx", static_cast<int>(ILogger::Severity::kWARNING));
    
    // Force NHWC on all inputs
    for (int i = 0; i < network->getNbInputs(); i++) {
        ITensor* input = network->getInput(i);
        input->setAllowedFormats(1U << static_cast<int32_t>(TensorFormat::kHWC));
    }
    
    // Force NHWC on all outputs
    for (int i = 0; i < network->getNbOutputs(); i++) {
        ITensor* output = network->getOutput(i);
        output->setAllowedFormats(1U << static_cast<int32_t>(TensorFormat::kHWC));
    }
    
    // Set algorithm selector
    NHWCAlgorithmSelector algorithmSelector;
    config->setAlgorithmSelector(&algorithmSelector);
    
    // Enable FP16 for Blackwell
    config->setFlag(BuilderFlag::kFP16);
    
    // Build engine
    IHostMemory* serializedModel = builder->buildSerializedNetwork(*network, *config);
    
    // Save or use the engine
    // ...
    
    return 0;
}
```

## Verification

To verify that reformats are eliminated:

```cpp
// After building the engine
IRuntime* runtime = createInferRuntime(gLogger);
ICudaEngine* engine = runtime->deserializeCudaEngine(
    serializedModel->data(), serializedModel->size());

// Inspect the network
for (int i = 0; i < engine->getNbIOTensors(); i++) {
    const char* name = engine->getIOTensorName(i);
    TensorFormat format = engine->getTensorFormat(name);
    
    std::cout << "Tensor: " << name 
              << " Format: " << static_cast<int>(format) 
              << std::endl;
}
```

## Expected Results

- All convolution layers (Backbone, BiFPN) will use NHWC format
- Transformer layers will continue using NHWC
- 3D Deconvolution will use NHWC
- **No reformat nodes** between CNN and Transformer stages
- Improved latency due to:
  - Eliminated reformat overhead
  - Better Tensor Core utilization on Blackwell
  - Optimized memory access patterns

## Troubleshooting

1. **If reformats still appear**:
   - Check that all intermediate tensors allow NHWC
   - Verify IAlgorithmSelector is properly set
   - Use `trtexec` with `--dumpLayerInfo` to inspect formats

2. **For Q/DQ models**:
   - Ensure Q/DQ nodes are added AFTER setting allowed formats
   - Use `--int8` flag with `trtexec` to test

3. **Performance validation**:
   - Use `nsys` profiling to verify no reformat kernels
   - Compare latency with and without forced NHWC

## Key Insights

### IAlgorithmSelector vs Native TensorRT

**IAlgorithmSelector**:
- Allows fine-grained control over tactic selection
- Can filter algorithms based on format preferences
- Useful for forcing specific formats across the network

**Native TensorRT (setAllowedFormats)**:
- Simpler API, directly sets allowed formats on tensors
- TensorRT optimizer respects these constraints
- Recommended approach for most use cases

### CUTLASS Integration

Blackwell GPUs have native CUTLASS kernels optimized for NHWC:
- Tensor Cores work more efficiently with channels-last data
- Memory access patterns are optimized for NHWC
- No need for explicit CUTLASS integration - TensorRT handles it

### Q/DQ and Format Selection

Q/DQ nodes do NOT lock format to NCHW:
- Format is determined by surrounding layers
- Set allowed formats on input/output tensors
- Q/DQ nodes will adapt to the chosen format

### Graph Surgeon vs Native TensorRT

**ONNX Graph Surgeon**:
- Useful for pre-processing ONNX models
- Can insert transpose nodes to convert NCHW to NHWC
- More manual control but requires ONNX expertise

**Native TensorRT**:
- Cleaner approach using setAllowedFormats
- TensorRT optimizer handles format propagation
- Recommended for most users

## Best Practices

1. **Always set formats on network boundaries** (inputs/outputs)
2. **Use IAlgorithmSelector for fine-grained control**
3. **Profile with nsys to verify no reformat kernels**
4. **Test on actual Blackwell hardware for best results**
5. **For Q/DQ models, set formats before quantization**

## Additional Resources

- TensorRT Developer Guide: [I/O Formats](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#reformat-free-network-tensors)
- Sample Code: `samples/sampleIOFormats/`
- API Reference: `ITensor::setAllowedFormats()`
- Blackwell GPU Architecture Guide

## Conclusion

Forcing NHWC layout for convolutions in mixed CNN-Transformer graphs on Blackwell GPUs is straightforward:

1. Use `setAllowedFormats(TensorFormat::kHWC)` on network inputs/outputs
2. Optionally implement IAlgorithmSelector to prefer NHWC tactics
3. Enable FP16 for optimal Blackwell performance

This eliminates reformat nodes and leverages Blackwell's native NHWC Tensor Core capabilities for improved latency.
