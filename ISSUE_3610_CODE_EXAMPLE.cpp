/*
 * GitHub Issue #3610 - Solution Code Example
 * 
 * This file demonstrates how to properly use the LayerNorm plugin
 * with ONNX models that have LayerNormalization nodes.
 * 
 * SPDX-License-Identifier: Apache-2.0
 */

#include "NvInfer.h"
#include "NvOnnxParser.h"
#include <iostream>
#include <fstream>
#include <memory>
#include <vector>

using namespace nvinfer1;

// Custom logger for TensorRT
class Logger : public ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        // Filter out info messages
        if (severity <= Severity::kWARNING) {
            std::cout << msg << std::endl;
        }
    }
} gLogger;

/**
 * Solution 1: Using ONNX Parser with Plugin Factory
 * 
 * This approach uses a custom plugin factory to handle LayerNormalization
 * nodes and map them to the LayerNorm plugin.
 */
class CustomPluginFactory : public nvonnxparser::IPluginFactory {
public:
    // This method is called when the parser encounters an unsupported operator
    virtual nvinfer1::IPluginV2* createPlugin(
        const char* layerName,
        const nvinfer1::PluginFieldCollection* fc) override {
        
        std::cout << "Plugin factory called for layer: " << layerName << std::endl;
        
        // Here you would create and return your LayerNorm plugin instance
        // For this example, we return nullptr (you need to implement this)
        // 
        // Example implementation:
        // if (std::string(layerName).find("LayerNormalization") != std::string::npos) {
        //     return createLayerNormPlugin(fc);
        // }
        
        return nullptr;
    }
    
    // Destroy plugin instance
    virtual void destroyPlugin() override {
        // Cleanup if needed
    }
};

/**
 * Solution 2: Direct Plugin Registration and Usage
 * 
 * This approach manually registers the plugin and ensures it's available
 * before parsing the ONNX model.
 */
bool buildEngineWithLayerNormPlugin(
    const std::string& onnxModelPath,
    const std::string& enginePath,
    size_t maxBatchSize = 1) {
    
    // Step 1: Initialize TensorRT plugin library
    // This loads all built-in plugins including your custom LayerNorm plugin
    bool success = initLibNvInferPlugins(&gLogger, "");
    if (!success) {
        std::cerr << "Failed to initialize plugin library!" << std::endl;
        return false;
    }
    
    // Step 2: Verify LayerNorm plugin is registered
    auto* registry = getPluginRegistry();
    if (!registry) {
        std::cerr << "Failed to get plugin registry!" << std::endl;
        return false;
    }
    
    // Try to find the LayerNorm plugin creator
    auto* pluginCreator = registry->getPluginCreator("LayerNorm", "1", "");
    if (!pluginCreator) {
        std::cerr << "LayerNorm plugin not found in registry!" << std::endl;
        std::cerr << "Make sure you've compiled and linked the plugin library correctly." << std::endl;
        return false;
    }
    std::cout << "✓ LayerNorm plugin found in registry" << std::endl;
    
    // Step 3: Create builder and network
    auto builder = std::unique_ptr<IBuilder>(createInferBuilder(gLogger));
    if (!builder) {
        std::cerr << "Failed to create builder!" << std::endl;
        return false;
    }
    
    const auto explicitBatch = 1U << static_cast<uint32_t>(
        NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
    auto network = std::unique_ptr<INetworkDefinition>(
        builder->createNetworkV2(explicitBatch));
    if (!network) {
        std::cerr << "Failed to create network!" << std::endl;
        return false;
    }
    
    // Step 4: Create ONNX parser
    auto parser = std::unique_ptr<nvonnxparser::IParser>(
        nvonnxparser::createParser(*network, gLogger));
    if (!parser) {
        std::cerr << "Failed to create ONNX parser!" << std::endl;
        return false;
    }
    
    // Step 5: Set plugin namespace (important!)
    // This ensures the parser looks for plugins in the correct namespace
    parser->setPluginNamespace("");
    
    // Step 6: Parse ONNX model
    std::cout << "Parsing ONNX model: " << onnxModelPath << std::endl;
    bool parsed = parser->parseFromFile(
        onnxModelPath.c_str(),
        static_cast<int>(ILogger::Severity::kWARNING));
    
    if (!parsed) {
        std::cerr << "Failed to parse ONNX model!" << std::endl;
        std::cerr << "Number of errors: " << parser->getNbErrors() << std::endl;
        for (int i = 0; i < parser->getNbErrors(); ++i) {
            std::cerr << "Error " << i << ": " 
                      << parser->getError(i)->desc() << std::endl;
        }
        return false;
    }
    std::cout << "✓ ONNX model parsed successfully" << std::endl;
    
    // Step 7: Create builder config
    auto config = std::unique_ptr<IBuilderConfig>(builder->createBuilderConfig());
    if (!config) {
        std::cerr << "Failed to create builder config!" << std::endl;
        return false;
    }
    
    // Set max workspace size (adjust based on your GPU memory)
    config->setMemoryPoolLimit(MemoryPoolType::kWORKSPACE, 1ULL << 30); // 1GB
    
    // Enable FP16 if supported (optional)
    if (builder->platformHasFastFp16()) {
        std::cout << "Enabling FP16 mode" << std::endl;
        config->setFlag(BuilderFlag::kFP16);
    }
    
    // Step 8: Build engine
    std::cout << "Building TensorRT engine..." << std::endl;
    auto serializedEngine = std::unique_ptr<IHostMemory>(
        builder->buildSerializedNetwork(*network, *config));
    
    if (!serializedEngine) {
        std::cerr << "Failed to build engine!" << std::endl;
        std::cerr << "This usually means TensorRT couldn't find an implementation for some layers." << std::endl;
        return false;
    }
    std::cout << "✓ Engine built successfully" << std::endl;
    
    // Step 9: Save engine to file
    std::ofstream engineFile(enginePath, std::ios::binary);
    if (!engineFile) {
        std::cerr << "Failed to open engine file for writing!" << std::endl;
        return false;
    }
    
    engineFile.write(
        static_cast<const char*>(serializedEngine->data()),
        serializedEngine->size());
    engineFile.close();
    
    std::cout << "✓ Engine saved to: " << enginePath << std::endl;
    return true;
}

/**
 * Solution 3: Using ONNX GraphSurgeon to Preprocess the Model
 * 
 * This is a Python-based approach that modifies the ONNX model
 * before passing it to TensorRT. Here's the equivalent Python code:
 * 
 * ```python
 * import onnx
 * import onnx_graphsurgeon as gs
 * import numpy as np
 * 
 * # Load the ONNX model
 * graph = gs.import_onnx(onnx.load("model.onnx"))
 * 
 * # Find all LayerNormalization nodes
 * for node in graph.nodes:
 *     if node.op == "LayerNormalization":
 *         # Change the operator type to match your plugin name
 *         node.op = "LayerNorm"
 *         # Or add plugin-specific attributes
 *         node.attrs["plugin_version"] = "1"
 *         node.attrs["plugin_namespace"] = ""
 * 
 * # Clean up and export
 * graph.cleanup().toposort()
 * onnx.save(gs.export_onnx(graph), "model_modified.onnx")
 * ```
 */

/**
 * Utility function to list all available plugins
 */
void listAvailablePlugins() {
    auto* registry = getPluginRegistry();
    if (!registry) {
        std::cerr << "Failed to get plugin registry!" << std::endl;
        return;
    }
    
    std::cout << "\n=== Available TensorRT Plugins ===" << std::endl;
    
    // Note: There's no direct API to list all plugins, but you can try
    // to get specific plugin creators by name
    const char* pluginNames[] = {
        "LayerNorm",
        "GroupNorm",
        "SkipLayerNorm",
        "EmbLayerNorm",
        "Col2Im",
        // Add more plugin names as needed
    };
    
    for (const char* name : pluginNames) {
        auto* creator = registry->getPluginCreator(name, "1", "");
        if (creator) {
            std::cout << "  ✓ " << name << " (version 1)" << std::endl;
        }
    }
    std::cout << "==================================\n" << std::endl;
}

/**
 * Main function demonstrating the solution
 */
int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " <onnx_model_path> <engine_output_path>" << std::endl;
        return 1;
    }
    
    std::string onnxPath = argv[1];
    std::string enginePath = argv[2];
    
    std::cout << "=== TensorRT LayerNorm Plugin Solution ===" << std::endl;
    std::cout << "ONNX Model: " << onnxPath << std::endl;
    std::cout << "Engine Output: " << enginePath << std::endl;
    std::cout << "==========================================\n" << std::endl;
    
    // List available plugins
    listAvailablePlugins();
    
    // Build engine with LayerNorm plugin support
    bool success = buildEngineWithLayerNormPlugin(onnxPath, enginePath);
    
    if (success) {
        std::cout << "\n✓ SUCCESS: Engine built successfully!" << std::endl;
        std::cout << "You can now use this engine for inference." << std::endl;
        return 0;
    } else {
        std::cerr << "\n✗ FAILED: Could not build engine!" << std::endl;
        std::cerr << "\nTroubleshooting steps:" << std::endl;
        std::cerr << "1. Ensure LayerNormPlugin is compiled and linked" << std::endl;
        std::cerr << "2. Check that libnvinfer_plugin.so contains the plugin" << std::endl;
        std::cerr << "3. Verify ONNX model has LayerNormalization nodes" << std::endl;
        std::cerr << "4. Consider upgrading to TensorRT 8.6.0+ for native support" << std::endl;
        return 1;
    }
}

/**
 * Additional Notes:
 * 
 * 1. Compilation:
 *    g++ -std=c++14 ISSUE_3610_CODE_EXAMPLE.cpp \
 *        -I/path/to/TensorRT/include \
 *        -L/path/to/TensorRT/lib \
 *        -lnvinfer -lnvonnxparser -lnvinfer_plugin \
 *        -o layernorm_example
 * 
 * 2. Runtime:
 *    export LD_LIBRARY_PATH=/path/to/TensorRT/lib:$LD_LIBRARY_PATH
 *    ./layernorm_example model.onnx engine.trt
 * 
 * 3. Debugging:
 *    - Set TRT_LOGGER_VERBOSITY=VERBOSE for detailed logs
 *    - Use trtexec for quick testing: trtexec --onnx=model.onnx --verbose
 *    - Check plugin registration: nm -D libnvinfer_plugin.so | grep LayerNorm
 * 
 * 4. Alternative: If you're using Python:
 *    import tensorrt as trt
 *    trt.init_libnvinfer_plugins(logger, '')
 *    # Then proceed with normal engine building
 */
