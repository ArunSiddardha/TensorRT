/*
 * Example code demonstrating proper initialization and usage of LayerNorm plugin
 * for TensorRT 8.5.x
 * 
 * This example shows:
 * 1. How to properly initialize the plugin library
 * 2. How to verify plugin registration
 * 3. How to build an engine with ONNX models containing LayerNorm operators
 * 
 * Compile with:
 *   g++ -std=c++14 layernorm_plugin_example.cpp -o layernorm_example \
 *       -I/path/to/TensorRT/include \
 *       -L/path/to/TensorRT/lib \
 *       -lnvinfer -lnvonnxparser -lnvinfer_plugin
 */

#include <iostream>
#include <fstream>
#include <memory>
#include <vector>

#include "NvInfer.h"
#include "NvOnnxParser.h"
#include "NvInferPlugin.h"

using namespace nvinfer1;

// Simple logger for TensorRT
class Logger : public ILogger
{
public:
    void log(Severity severity, const char* msg) noexcept override
    {
        // Suppress info-level messages
        if (severity <= Severity::kWARNING)
        {
            std::cout << "[TensorRT] " << msg << std::endl;
        }
    }
} gLogger;


// Helper function to read ONNX model file
std::vector<char> readModelFile(const std::string& filename)
{
    std::ifstream file(filename, std::ios::binary | std::ios::ate);
    if (!file.is_open())
    {
        throw std::runtime_error("Failed to open model file: " + filename);
    }
    
    std::streamsize size = file.tellg();
    file.seekg(0, std::ios::beg);
    
    std::vector<char> buffer(size);
    if (!file.read(buffer.data(), size))
    {
        throw std::runtime_error("Failed to read model file: " + filename);
    }
    
    return buffer;
}


// Function to verify plugin registration
bool verifyPluginRegistration(const std::string& pluginName, const std::string& pluginVersion)
{
    auto* registry = getPluginRegistry();
    if (!registry)
    {
        std::cerr << "Failed to get plugin registry!" << std::endl;
        return false;
    }
    
    auto* creator = registry->getPluginCreator(pluginName.c_str(), pluginVersion.c_str());
    if (!creator)
    {
        std::cerr << "Plugin '" << pluginName << "' version '" << pluginVersion 
                  << "' not found in registry!" << std::endl;
        return false;
    }
    
    std::cout << "✓ Plugin '" << pluginName << "' version '" << pluginVersion 
              << "' is registered" << std::endl;
    return true;
}


// Function to list all registered plugins
void listAllPlugins()
{
    auto* registry = getPluginRegistry();
    if (!registry)
    {
        std::cerr << "Failed to get plugin registry!" << std::endl;
        return;
    }
    
    std::cout << "\nRegistered plugins:" << std::endl;
    std::cout << "===================" << std::endl;
    
    int32_t numCreators = registry->getNbCreators();
    for (int32_t i = 0; i < numCreators; ++i)
    {
        auto* creator = registry->getCreator(i);
        if (creator)
        {
            std::cout << "  - " << creator->getPluginName() 
                      << " (version " << creator->getPluginVersion() << ")" << std::endl;
        }
    }
    std::cout << "Total: " << numCreators << " plugins\n" << std::endl;
}


// Build TensorRT engine from ONNX model
ICudaEngine* buildEngineFromOnnx(const std::string& onnxModelPath, 
                                  int maxBatchSize = 1,
                                  size_t maxWorkspaceSize = 1ULL << 30)
{
    std::cout << "\nBuilding TensorRT engine from ONNX model..." << std::endl;
    std::cout << "Model: " << onnxModelPath << std::endl;
    
    // Create builder
    auto builder = std::unique_ptr<IBuilder>(createInferBuilder(gLogger));
    if (!builder)
    {
        std::cerr << "Failed to create builder!" << std::endl;
        return nullptr;
    }
    
    // Create network with explicit batch flag
    const auto explicitBatch = 1U << static_cast<uint32_t>(
        NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
    auto network = std::unique_ptr<INetworkDefinition>(
        builder->createNetworkV2(explicitBatch));
    if (!network)
    {
        std::cerr << "Failed to create network!" << std::endl;
        return nullptr;
    }
    
    // Create ONNX parser
    auto parser = std::unique_ptr<nvonnxparser::IParser>(
        nvonnxparser::createParser(*network, gLogger));
    if (!parser)
    {
        std::cerr << "Failed to create ONNX parser!" << std::endl;
        return nullptr;
    }
    
    // Parse ONNX model
    std::cout << "Parsing ONNX model..." << std::endl;
    if (!parser->parseFromFile(onnxModelPath.c_str(), 
                                static_cast<int>(ILogger::Severity::kWARNING)))
    {
        std::cerr << "Failed to parse ONNX model!" << std::endl;
        
        // Print parser errors
        for (int32_t i = 0; i < parser->getNbErrors(); ++i)
        {
            std::cerr << "  Error " << i << ": " 
                      << parser->getError(i)->desc() << std::endl;
        }
        return nullptr;
    }
    
    std::cout << "✓ ONNX model parsed successfully" << std::endl;
    
    // Create builder config
    auto config = std::unique_ptr<IBuilderConfig>(builder->createBuilderConfig());
    if (!config)
    {
        std::cerr << "Failed to create builder config!" << std::endl;
        return nullptr;
    }
    
    // Set max workspace size
    config->setMaxWorkspaceSize(maxWorkspaceSize);
    
    // Enable FP16 if supported
    if (builder->platformHasFastFp16())
    {
        std::cout << "Enabling FP16 mode" << std::endl;
        config->setFlag(BuilderFlag::kFP16);
    }
    
    // Build engine
    std::cout << "Building CUDA engine (this may take a while)..." << std::endl;
    auto engine = std::unique_ptr<ICudaEngine>(
        builder->buildEngineWithConfig(*network, *config));
    
    if (!engine)
    {
        std::cerr << "Failed to build engine!" << std::endl;
        return nullptr;
    }
    
    std::cout << "✓ Engine built successfully!" << std::endl;
    
    return engine.release();
}


// Save engine to file
bool saveEngine(ICudaEngine* engine, const std::string& filename)
{
    if (!engine)
    {
        std::cerr << "Invalid engine!" << std::endl;
        return false;
    }
    
    auto serialized = std::unique_ptr<IHostMemory>(engine->serialize());
    if (!serialized)
    {
        std::cerr << "Failed to serialize engine!" << std::endl;
        return false;
    }
    
    std::ofstream file(filename, std::ios::binary);
    if (!file.is_open())
    {
        std::cerr << "Failed to open file for writing: " << filename << std::endl;
        return false;
    }
    
    file.write(static_cast<const char*>(serialized->data()), serialized->size());
    file.close();
    
    std::cout << "✓ Engine saved to: " << filename << std::endl;
    return true;
}


int main(int argc, char** argv)
{
    std::cout << "==================================================" << std::endl;
    std::cout << "TensorRT LayerNorm Plugin Example" << std::endl;
    std::cout << "==================================================" << std::endl;
    
    // Check arguments
    if (argc < 2)
    {
        std::cerr << "\nUsage: " << argv[0] << " <onnx_model_path> [output_engine_path]" << std::endl;
        std::cerr << "\nExample:" << std::endl;
        std::cerr << "  " << argv[0] << " model.onnx model.engine" << std::endl;
        return 1;
    }
    
    std::string onnxModelPath = argv[1];
    std::string enginePath = (argc >= 3) ? argv[2] : "model.engine";
    
    try
    {
        // CRITICAL: Initialize plugin library BEFORE any TensorRT operations
        std::cout << "\n1. Initializing TensorRT plugin library..." << std::endl;
        bool success = initLibNvInferPlugins(&gLogger, "");
        if (!success)
        {
            std::cerr << "Failed to initialize plugin library!" << std::endl;
            return 1;
        }
        std::cout << "✓ Plugin library initialized" << std::endl;
        
        // Verify LayerNorm plugin is registered
        std::cout << "\n2. Verifying LayerNorm plugin registration..." << std::endl;
        if (!verifyPluginRegistration("LayerNorm", "1"))
        {
            std::cerr << "\nERROR: LayerNorm plugin is not registered!" << std::endl;
            std::cerr << "\nPossible causes:" << std::endl;
            std::cerr << "  1. Using TensorRT version that doesn't include LayerNorm plugin" << std::endl;
            std::cerr << "     (Plugin was added in 8.5.2 and removed in 8.6.0)" << std::endl;
            std::cerr << "  2. Plugin library not properly compiled/linked" << std::endl;
            std::cerr << "  3. Wrong TensorRT version" << std::endl;
            std::cerr << "\nSolution:" << std::endl;
            std::cerr << "  - Upgrade to TensorRT 8.6.0+ (LayerNormalization is native)" << std::endl;
            std::cerr << "  - OR use TensorRT 8.5.2 or 8.5.3 with proper plugin build" << std::endl;
            
            // List all available plugins for debugging
            listAllPlugins();
            return 1;
        }
        
        // Optional: List all plugins for verification
        listAllPlugins();
        
        // Build engine from ONNX model
        std::cout << "\n3. Building TensorRT engine..." << std::endl;
        auto engine = std::unique_ptr<ICudaEngine>(buildEngineFromOnnx(onnxModelPath));
        if (!engine)
        {
            std::cerr << "\nFailed to build engine!" << std::endl;
            std::cerr << "\nTroubleshooting:" << std::endl;
            std::cerr << "  1. Ensure ONNX model uses 'LayerNorm' operator (not 'LayerNormalization')" << std::endl;
            std::cerr << "  2. Use the fix_layernorm_onnx.py script to convert the model" << std::endl;
            std::cerr << "  3. Check that all operators in the model are supported" << std::endl;
            return 1;
        }
        
        // Save engine to file
        std::cout << "\n4. Saving engine..." << std::endl;
        if (!saveEngine(engine.get(), enginePath))
        {
            std::cerr << "Failed to save engine!" << std::endl;
            return 1;
        }
        
        std::cout << "\n==================================================" << std::endl;
        std::cout << "SUCCESS! Engine built and saved successfully." << std::endl;
        std::cout << "==================================================" << std::endl;
        std::cout << "\nEngine file: " << enginePath << std::endl;
        std::cout << "\nYou can now use this engine for inference." << std::endl;
        
    }
    catch (const std::exception& e)
    {
        std::cerr << "\nException: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}
