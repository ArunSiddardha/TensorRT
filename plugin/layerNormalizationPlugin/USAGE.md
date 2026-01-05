# LayerNormalization Plugin - Usage Examples

## Quick Start

### C++ API

```cpp
#include "NvInfer.h"
#include "NvInferPlugin.h"
#include <iostream>
#include <fstream>
#include <vector>

class Logger : public nvinfer1::ILogger {
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kINFO)
            std::cout << msg << std::endl;
    }
} gLogger;

int main() {
    // Initialize plugin library
    initLibNvInferPlugins(&gLogger, "");
    
    // Parse ONNX model with LayerNormalization operators
    auto builder = nvinfer1::createInferBuilder(gLogger);
    auto network = builder->createNetworkV2(
        1U << static_cast<uint32_t>(
            nvinfer1::NetworkDefinitionCreationFlag::kEXPLICIT_BATCH));
    
    auto parser = nvonnxparser::createParser(*network, gLogger);
    
    // Parse the ONNX model
    parser->parseFromFile("model_with_layernorm.onnx",
        static_cast<int>(nvinfer1::ILogger::Severity::kWARNING));
    
    // Build engine
    auto config = builder->createBuilderConfig();
    config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 1ULL << 30);
    
    auto engine = builder->buildEngineWithConfig(*network, *config);
    
    // Serialize and save
    auto serialized = engine->serialize();
    std::ofstream engineFile("model.trt", std::ios::binary);
    engineFile.write(static_cast<const char*>(serialized->data()), 
                     serialized->size());
    
    // Cleanup
    delete serialized;
    delete engine;
    delete config;
    delete parser;
    delete network;
    delete builder;
    
    return 0;
}
```

### Python API

```python
import tensorrt as trt
import numpy as np

# Create logger
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

# Initialize plugin library
trt.init_libnvinfer_plugins(TRT_LOGGER, "")

# Create builder
builder = trt.Builder(TRT_LOGGER)
network = builder.create_network(
    1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))

# Parse ONNX model
parser = trt.OnnxParser(network, TRT_LOGGER)

with open("model_with_layernorm.onnx", "rb") as f:
    if not parser.parse(f.read()):
        for error in range(parser.num_errors):
            print(parser.get_error(error))
        raise RuntimeError("Failed to parse ONNX model")

# Build engine
config = builder.create_builder_config()
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)

serialized_engine = builder.build_serialized_network(network, config)

# Save engine
with open("model.trt", "wb") as f:
    f.write(serialized_engine)

print("Engine built successfully!")
```

## Manual Plugin Creation

If you need to create the plugin manually (not through ONNX parsing):

### C++ Example

```cpp
#include "NvInfer.h"
#include "NvInferPlugin.h"

// Get plugin creator
auto* registry = getPluginRegistry();
auto* creator = registry->getPluginCreator("LayerNormalization", "1", "");

if (!creator) {
    std::cerr << "LayerNormalization plugin not found!" << std::endl;
    return -1;
}

// Set plugin parameters
std::vector<nvinfer1::PluginField> fields;
float epsilon = 1e-5f;
int32_t axis = -1;

fields.emplace_back("epsilon", &epsilon, 
                    nvinfer1::PluginFieldType::kFLOAT32, 1);
fields.emplace_back("axis", &axis, 
                    nvinfer1::PluginFieldType::kINT32, 1);

nvinfer1::PluginFieldCollection fc;
fc.nbFields = fields.size();
fc.fields = fields.data();

// Create plugin
auto* plugin = creator->createPlugin("my_layernorm", &fc, 
                                     nvinfer1::TensorRTPhase::kBUILD);

// Add to network
// Assuming you have input, scale, and bias tensors
std::vector<nvinfer1::ITensor*> inputs = {inputTensor, scaleTensor, biasTensor};
auto* layer = network->addPluginV3(inputs.data(), inputs.size(), 
                                   nullptr, 0, *plugin);

// Set output name
layer->getOutput(0)->setName("layernorm_output");
```

### Python Example

```python
import tensorrt as trt
import numpy as np

# Get plugin creator
registry = trt.get_plugin_registry()
creator = registry.get_plugin_creator("LayerNormalization", "1", "")

if not creator:
    raise RuntimeError("LayerNormalization plugin not found!")

# Set plugin parameters
epsilon = trt.PluginField("epsilon", np.array([1e-5], dtype=np.float32), 
                          trt.PluginFieldType.FLOAT32)
axis = trt.PluginField("axis", np.array([-1], dtype=np.int32), 
                       trt.PluginFieldType.INT32)

field_collection = trt.PluginFieldCollection([epsilon, axis])

# Create plugin
plugin = creator.create_plugin("my_layernorm", field_collection, 
                               trt.TensorRTPhase.BUILD)

# Add to network (assuming you have input, scale, bias tensors)
layer = network.add_plugin_v3([input_tensor, scale_tensor, bias_tensor], 
                              [], plugin)

# Set output name
layer.get_output(0).name = "layernorm_output"
```

## Using with trtexec

### Basic Usage

```bash
# Build engine from ONNX model
trtexec --onnx=model_with_layernorm.onnx \
        --saveEngine=model.trt \
        --plugins=libnvinfer_plugin.so

# Run inference
trtexec --loadEngine=model.trt \
        --plugins=libnvinfer_plugin.so
```

### With Specific Options

```bash
# FP16 precision
trtexec --onnx=model.onnx \
        --saveEngine=model_fp16.trt \
        --fp16 \
        --plugins=libnvinfer_plugin.so

# Verbose output
trtexec --onnx=model.onnx \
        --saveEngine=model.trt \
        --verbose \
        --dumpLayerInfo \
        --exportLayerInfo=layers.json \
        --plugins=libnvinfer_plugin.so

# With specific batch size
trtexec --onnx=model.onnx \
        --saveEngine=model.trt \
        --minShapes=input:1x3x224x224 \
        --optShapes=input:8x3x224x224 \
        --maxShapes=input:16x3x224x224 \
        --plugins=libnvinfer_plugin.so
```

## Verifying Plugin Installation

### List All Plugins

```cpp
#include "NvInferPlugin.h"
#include <iostream>

int main() {
    nvinfer1::ILogger logger;
    initLibNvInferPlugins(&logger, "");
    
    auto* registry = getPluginRegistry();
    int32_t numCreators = 0;
    auto** creators = registry->getPluginCreatorList(&numCreators);
    
    std::cout << "Total plugins: " << numCreators << std::endl;
    
    for (int32_t i = 0; i < numCreators; ++i) {
        std::cout << "Plugin: " << creators[i]->getPluginName() 
                  << " Version: " << creators[i]->getPluginVersion() 
                  << std::endl;
    }
    
    return 0;
}
```

### Python Version

```python
import tensorrt as trt

TRT_LOGGER = trt.Logger(trt.Logger.INFO)
trt.init_libnvinfer_plugins(TRT_LOGGER, "")

registry = trt.get_plugin_registry()
creators = registry.plugin_creator_list

print(f"Total plugins: {len(creators)}")

for creator in creators:
    print(f"Plugin: {creator.name} Version: {creator.plugin_version}")
    
# Check for LayerNormalization specifically
ln_creator = registry.get_plugin_creator("LayerNormalization", "1", "")
if ln_creator:
    print("\n✓ LayerNormalization plugin is available!")
else:
    print("\n✗ LayerNormalization plugin not found!")
```

## Troubleshooting

### Plugin Not Found

If you get "plugin not found" errors:

1. **Check plugin library is loaded:**
```bash
# Verify the plugin is in the library
nm -D libnvinfer_plugin.so | grep LayerNormalization
```

2. **Ensure initialization:**
```cpp
// Must be called before using plugins
initLibNvInferPlugins(&gLogger, "");
```

3. **Check library path:**
```bash
export LD_LIBRARY_PATH=/path/to/tensorrt/lib:$LD_LIBRARY_PATH
```

### Compilation Errors

If you get compilation errors:

1. **Check TensorRT version:**
```bash
dpkg -l | grep tensorrt  # Ubuntu
rpm -qa | grep tensorrt  # RHEL/CentOS
```

2. **Verify CUDA version:**
```bash
nvcc --version
```

3. **Check include paths:**
```bash
# Should include TensorRT headers
ls /usr/include/x86_64-linux-gnu/NvInfer*.h
```

### Runtime Errors

If you get runtime errors:

1. **Enable verbose logging:**
```cpp
class Logger : public nvinfer1::ILogger {
    void log(Severity severity, const char* msg) noexcept override {
        std::cout << "[" << severity << "] " << msg << std::endl;
    }
};
```

2. **Check input shapes:**
```python
# Print input shapes
for i in range(network.num_inputs):
    input_tensor = network.get_input(i)
    print(f"Input {i}: {input_tensor.name} {input_tensor.shape}")
```

3. **Verify plugin parameters:**
```cpp
// Check plugin field names
auto* fc = creator->getFieldNames();
for (int i = 0; i < fc->nbFields; ++i) {
    std::cout << "Field: " << fc->fields[i].name << std::endl;
}
```

## Performance Tips

1. **Use FP16 when possible:**
```bash
trtexec --onnx=model.onnx --fp16 --saveEngine=model_fp16.trt
```

2. **Optimize for specific batch sizes:**
```bash
trtexec --onnx=model.onnx \
        --optShapes=input:8x3x224x224 \
        --saveEngine=model_opt.trt
```

3. **Profile the engine:**
```bash
trtexec --loadEngine=model.trt --dumpProfile --exportProfile=profile.json
```

## Additional Resources

- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html)
- [TensorRT Python API](https://docs.nvidia.com/deeplearning/tensorrt/api/python_api/index.html)
- [TensorRT C++ API](https://docs.nvidia.com/deeplearning/tensorrt/api/c_api/index.html)
- [Plugin API Documentation](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#add_custom_layer)
