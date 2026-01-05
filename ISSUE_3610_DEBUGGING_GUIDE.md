# Debugging Guide for Issue #3610

## Quick Diagnostic Script

Create this Python script to diagnose the issue:

```python
#!/usr/bin/env python3
"""
Diagnostic script for TensorRT LayerNormalization issues
"""

import tensorrt as trt
import onnx
import sys

def check_tensorrt_version():
    """Check TensorRT version and plugin library"""
    print("=" * 60)
    print("TensorRT Version Check")
    print("=" * 60)
    print(f"TensorRT Version: {trt.__version__}")
    
    # Check if version is 8.5.x
    major, minor = map(int, trt.__version__.split('.')[:2])
    if major == 8 and minor == 5:
        print("⚠️  WARNING: You are using TensorRT 8.5.x")
        print("   LayerNormalization support is limited in this version.")
        print("   Consider upgrading to TensorRT 8.6.1 or later.")
    print()

def check_plugin_registry():
    """Check registered plugins"""
    print("=" * 60)
    print("Plugin Registry Check")
    print("=" * 60)
    
    logger = trt.Logger(trt.Logger.INFO)
    
    # Initialize plugin library
    trt.init_libnvinfer_plugins(logger, namespace="")
    
    # Get plugin registry
    registry = trt.get_plugin_registry()
    
    # List all plugin creators
    plugin_creators = registry.plugin_creator_list
    
    print(f"Total registered plugins: {len(plugin_creators)}")
    
    # Look for LayerNorm-related plugins
    layernorm_plugins = [
        pc for pc in plugin_creators 
        if 'layernorm' in pc.name.lower() or 'norm' in pc.name.lower()
    ]
    
    if layernorm_plugins:
        print("\nNormalization-related plugins found:")
        for pc in layernorm_plugins:
            print(f"  - {pc.name} (version: {pc.plugin_version})")
    else:
        print("\n⚠️  No LayerNorm plugins found in registry")
        print("   This is expected for TensorRT 8.6.0+")
    
    # Check for Col2Im plugin (user's custom plugin)
    col2im_plugins = [pc for pc in plugin_creators if 'col2im' in pc.name.lower()]
    if col2im_plugins:
        print("\nCol2Im plugins found:")
        for pc in col2im_plugins:
            print(f"  - {pc.name} (version: {pc.plugin_version})")
    
    print()

def analyze_onnx_model(model_path):
    """Analyze ONNX model for LayerNormalization nodes"""
    print("=" * 60)
    print("ONNX Model Analysis")
    print("=" * 60)
    
    try:
        model = onnx.load(model_path)
        print(f"Model: {model_path}")
        print(f"IR Version: {model.ir_version}")
        print(f"Opset Version: {model.opset_import[0].version}")
        print()
        
        # Find LayerNormalization nodes
        layernorm_nodes = [
            node for node in model.graph.node 
            if node.op_type == "LayerNormalization"
        ]
        
        if not layernorm_nodes:
            print("✓ No LayerNormalization nodes found in model")
            return
        
        print(f"Found {len(layernorm_nodes)} LayerNormalization node(s):")
        print()
        
        for i, node in enumerate(layernorm_nodes, 1):
            print(f"Node {i}: {node.name}")
            print(f"  Inputs: {list(node.input)}")
            print(f"  Outputs: {list(node.output)}")
            
            # Parse attributes
            attrs = {}
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.FLOAT:
                    attrs[attr.name] = attr.f
                elif attr.type == onnx.AttributeProto.INT:
                    attrs[attr.name] = attr.i
            
            print(f"  Attributes: {attrs}")
            
            # Check input shapes
            for input_name in node.input:
                for value_info in list(model.graph.value_info) + list(model.graph.input):
                    if value_info.name == input_name:
                        shape = value_info.type.tensor_type.shape
                        dims = [d.dim_value if d.dim_value > 0 else "dynamic" 
                               for d in shape.dim]
                        dtype = value_info.type.tensor_type.elem_type
                        print(f"  Input '{input_name}' shape: {dims}, dtype: {dtype}")
            print()
        
    except Exception as e:
        print(f"❌ Error analyzing ONNX model: {e}")
    print()

def test_layernorm_support():
    """Test if TensorRT can build a simple LayerNorm network"""
    print("=" * 60)
    print("LayerNormalization Support Test")
    print("=" * 60)
    
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    
    # Create a simple network with normalization
    input_tensor = network.add_input(
        name="input",
        dtype=trt.float32,
        shape=(1, 10, 768)
    )
    
    # Add scale and bias as constants
    import numpy as np
    scale = np.ones((768,), dtype=np.float32)
    bias = np.zeros((768,), dtype=np.float32)
    
    scale_const = network.add_constant(
        shape=(768,),
        weights=trt.Weights(scale)
    )
    bias_const = network.add_constant(
        shape=(768,),
        weights=trt.Weights(bias)
    )
    
    # Try to add normalization layer
    try:
        # Normalize over the last dimension (axis=2)
        axes = 1 << 2  # Bit mask for axis 2
        norm_layer = network.add_normalization(
            input_tensor,
            scale_const.get_output(0),
            bias_const.get_output(0),
            axes
        )
        norm_layer.epsilon = 1e-5
        
        network.mark_output(norm_layer.get_output(0))
        
        print("✓ Successfully created normalization layer in network")
        
        # Try to build engine
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1GB
        
        print("Attempting to build engine...")
        serialized_engine = builder.build_serialized_network(network, config)
        
        if serialized_engine:
            print("✓ Successfully built engine with LayerNormalization")
            print("  Your TensorRT installation supports LayerNormalization")
        else:
            print("❌ Failed to build engine")
            print("  This indicates a problem with LayerNormalization support")
            
    except Exception as e:
        print(f"❌ Error creating normalization layer: {e}")
    
    print()

def print_recommendations():
    """Print recommendations based on findings"""
    print("=" * 60)
    print("Recommendations")
    print("=" * 60)
    print("""
1. If using TensorRT 8.5.x:
   - Upgrade to TensorRT 8.6.1 or later for better LayerNorm support
   - Ensure all TensorRT libraries are from the same version
   - Verify custom plugin builds don't interfere with core functionality

2. If the simple test fails:
   - Check LD_LIBRARY_PATH points to correct TensorRT libraries
   - Verify CUDA and cuDNN versions are compatible
   - Ensure GPU drivers are up to date

3. If ONNX model has unusual LayerNorm configurations:
   - Try exporting with different ONNX opset versions
   - Check if input data types are supported (FP32, FP16)
   - Verify input dimensions are reasonable

4. For custom TensorRT builds:
   - Ensure all components are rebuilt consistently
   - Test with standard TensorRT build first
   - Check for plugin registry corruption

5. Enable verbose logging in your application:
   - Use TensorRT logger with VERBOSE level
   - Set builder config profiling verbosity to DETAILED
   - Capture and analyze all warning messages
""")

def main():
    """Main diagnostic function"""
    print("\n" + "=" * 60)
    print("TensorRT LayerNormalization Diagnostic Tool")
    print("Issue #3610 Debugging Helper")
    print("=" * 60 + "\n")
    
    # Check TensorRT version
    check_tensorrt_version()
    
    # Check plugin registry
    check_plugin_registry()
    
    # Test LayerNorm support
    test_layernorm_support()
    
    # Analyze ONNX model if provided
    if len(sys.argv) > 1:
        model_path = sys.argv[1]
        analyze_onnx_model(model_path)
    else:
        print("💡 Tip: Run with ONNX model path to analyze:")
        print(f"   python {sys.argv[0]} your_model.onnx")
        print()
    
    # Print recommendations
    print_recommendations()

if __name__ == "__main__":
    main()
```

## Usage

```bash
# Basic diagnostic
python diagnostic_script.py

# With ONNX model analysis
python diagnostic_script.py /path/to/your/model.onnx
```

## C++ Debugging Code

If you need to debug from C++, add this to your engine building code:

```cpp
#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <iostream>
#include <vector>

class VerboseLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        // Print all messages including verbose
        if (severity <= Severity::kVERBOSE) {
            std::cout << "[TRT] " << msg << std::endl;
        }
    }
};

void diagnosePluginRegistry() {
    VerboseLogger logger;
    
    // Initialize plugin library
    initLibNvInferPlugins(&logger, "");
    
    // Get plugin registry
    auto* registry = getPluginRegistry();
    
    std::cout << "=== Plugin Registry Diagnosis ===" << std::endl;
    
    // In TensorRT 8.5.x, you would iterate through plugins
    // Note: API varies by version
    
    std::cout << "Plugin library initialized successfully" << std::endl;
}

void buildEngineWithDiagnostics(const char* onnxModelPath) {
    VerboseLogger logger;
    
    // Initialize plugins
    initLibNvInferPlugins(&logger, "");
    
    // Create builder
    auto builder = nvinfer1::createInferBuilder(logger);
    if (!builder) {
        std::cerr << "Failed to create builder" << std::endl;
        return;
    }
    
    // Create network
    const auto explicitBatch = 1U << static_cast<uint32_t>(
        nvinfer1::NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
    auto network = builder->createNetworkV2(explicitBatch);
    
    // Create ONNX parser
    auto parser = nvonnxparser::createParser(*network, logger);
    
    // Parse ONNX model
    std::cout << "Parsing ONNX model: " << onnxModelPath << std::endl;
    if (!parser->parseFromFile(onnxModelPath, 
                               static_cast<int>(nvinfer1::ILogger::Severity::kVERBOSE))) {
        std::cerr << "Failed to parse ONNX model" << std::endl;
        
        // Print parser errors
        for (int i = 0; i < parser->getNbErrors(); ++i) {
            std::cerr << "Parser error " << i << ": " 
                     << parser->getError(i)->desc() << std::endl;
        }
        return;
    }
    
    // Create builder config
    auto config = builder->createBuilderConfig();
    
    // Set verbose profiling
    config->setProfilingVerbosity(nvinfer1::ProfilingVerbosity::kDETAILED);
    
    // Increase workspace
    config->setMaxWorkspaceSize(4ULL << 30); // 4GB
    
    // Try to build
    std::cout << "Building engine..." << std::endl;
    auto engine = builder->buildEngineWithConfig(*network, *config);
    
    if (engine) {
        std::cout << "✓ Engine built successfully!" << std::endl;
    } else {
        std::cerr << "❌ Failed to build engine" << std::endl;
        std::cerr << "Check the verbose output above for details" << std::endl;
    }
    
    // Cleanup
    if (engine) engine->destroy();
    config->destroy();
    parser->destroy();
    network->destroy();
    builder->destroy();
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <onnx_model_path>" << std::endl;
        return 1;
    }
    
    std::cout << "TensorRT LayerNormalization Diagnostic Tool (C++)" << std::endl;
    std::cout << "=================================================" << std::endl;
    
    diagnosePluginRegistry();
    buildEngineWithDiagnostics(argv[1]);
    
    return 0;
}
```

## Compilation

```bash
# Compile the C++ diagnostic tool
g++ -std=c++14 diagnostic.cpp \
    -I/usr/include/x86_64-linux-gnu \
    -L/usr/lib/x86_64-linux-gnu \
    -lnvinfer -lnvonnxparser -lnvinfer_plugin \
    -o diagnostic

# Run
./diagnostic /path/to/your/model.onnx
```

## Common Issues and Solutions

### Issue 1: "Could not find any implementation"

**Symptoms**: 
```
ERROR: Could not find any implementation for node /network.0/network.0.0/norm1/LayerNormalization
```

**Possible Causes**:
1. Incompatible data types
2. Unsupported input dimensions
3. Missing or corrupted TensorRT libraries
4. Plugin registry corruption from custom builds

**Solutions**:
- Run the diagnostic script above
- Check library versions: `ldd your_app | grep nvinfer`
- Verify CUDA/cuDNN compatibility
- Try with a clean TensorRT installation

### Issue 2: Custom Plugin Interference

**Symptoms**:
- Standard operations fail after adding custom plugin
- Plugin registry errors

**Solutions**:
```cpp
// Ensure proper plugin initialization order
initLibNvInferPlugins(&logger, "");  // Initialize standard plugins first
// Then register your custom plugins
```

### Issue 3: Library Version Mismatch

**Symptoms**:
- Segmentation faults
- Undefined behavior
- Random failures

**Check**:
```bash
# All should show same version
strings /usr/lib/x86_64-linux-gnu/libnvinfer.so.8 | grep "8.5.3"
strings /usr/lib/x86_64-linux-gnu/libnvinfer_plugin.so.8 | grep "8.5.3"
strings /usr/lib/x86_64-linux-gnu/libnvonnxparser.so.8 | grep "8.5.3"
```

## Next Steps

1. Run the diagnostic script
2. Analyze the output
3. Follow the recommendations
4. If issues persist, provide diagnostic output when seeking help

## Additional Resources

- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
- [TensorRT Release Notes](https://docs.nvidia.com/deeplearning/tensorrt/release-notes/)
- [ONNX-TensorRT GitHub](https://github.com/onnx/onnx-tensorrt)
