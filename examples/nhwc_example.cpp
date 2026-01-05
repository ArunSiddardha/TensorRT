/*
 * SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

//! \file nhwc_example.cpp
//! \brief Example of forcing NHWC layout for mixed CNN-Transformer networks on Blackwell GPUs
//!
//! This example demonstrates how to:
//! 1. Set allowed formats to NHWC on network inputs/outputs
//! 2. Implement IAlgorithmSelector to prefer NHWC tactics
//! 3. Build an engine optimized for Blackwell GPUs

#include "NvInfer.h"
#include "NvOnnxParser.h"
#include <iostream>
#include <vector>
#include <fstream>

using namespace nvinfer1;

//! Logger for TensorRT info/warning/errors
class Logger : public ILogger
{
    void log(Severity severity, const char* msg) noexcept override
    {
        if (severity <= Severity::kWARNING)
            std::cout << msg << std::endl;
    }
} gLogger;

//! Custom Algorithm Selector to prefer NHWC tactics
class NHWCAlgorithmSelector : public IAlgorithmSelector
{
public:
    int32_t selectAlgorithms(const IAlgorithmContext& context,
                            const IAlgorithm* const* choices,
                            int32_t nbChoices,
                            int32_t* selection) noexcept override
    {
        std::vector<int32_t> nhwcIndices;
        std::vector<int32_t> otherIndices;
        
        for (int32_t i = 0; i < nbChoices; i++)
        {
            const IAlgorithm* algo = choices[i];
            bool usesNHWC = false;
            
            // Check if algorithm uses NHWC format
            for (int32_t j = 0; j < context.getNbInputs(); j++)
            {
                const IAlgorithmIOInfo& ioInfo = algo->getAlgorithmIOInfoByIndex(j);
                auto strides = ioInfo.getStrides();
                
                // For NHWC, the last dimension (channels) should have stride 1
                // This is a heuristic - adjust based on your specific needs
                if (strides.nbDims >= 3)
                {
                    // Check if it's channels-last format
                    // For NHWC: strides are typically [H*W*C, W*C, C, 1]
                    if (strides.d[strides.nbDims - 1] == 1)
                    {
                        usesNHWC = true;
                        break;
                    }
                }
            }
            
            if (usesNHWC)
            {
                nhwcIndices.push_back(i);
            }
            else
            {
                otherIndices.push_back(i);
            }
        }
        
        // Prefer NHWC tactics first, then others
        int32_t count = 0;
        for (auto idx : nhwcIndices)
        {
            selection[count++] = idx;
        }
        for (auto idx : otherIndices)
        {
            selection[count++] = idx;
        }
        
        return count;
    }
    
    void reportAlgorithms(const IAlgorithmContext* const* algoContexts,
                         const IAlgorithm* const* algoChoices,
                         int32_t nbAlgorithms) noexcept override
    {
        // Optional: Log selected algorithms
        std::cout << "Selected " << nbAlgorithms << " algorithms" << std::endl;
    }
};

//! Build TensorRT engine with forced NHWC layout
bool buildEngineWithNHWC(const std::string& onnxModelPath, const std::string& enginePath)
{
    // Create builder
    IBuilder* builder = createInferBuilder(gLogger);
    if (!builder)
    {
        std::cerr << "Failed to create builder" << std::endl;
        return false;
    }
    
    // Create network
    const auto explicitBatch = 1U << static_cast<uint32_t>(NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
    INetworkDefinition* network = builder->createNetworkV2(explicitBatch);
    if (!network)
    {
        std::cerr << "Failed to create network" << std::endl;
        return false;
    }
    
    // Create builder config
    IBuilderConfig* config = builder->createBuilderConfig();
    if (!config)
    {
        std::cerr << "Failed to create builder config" << std::endl;
        return false;
    }
    
    // Parse ONNX model
    nvonnxparser::IParser* parser = nvonnxparser::createParser(*network, gLogger);
    if (!parser)
    {
        std::cerr << "Failed to create ONNX parser" << std::endl;
        return false;
    }
    
    if (!parser->parseFromFile(onnxModelPath.c_str(), static_cast<int>(ILogger::Severity::kWARNING)))
    {
        std::cerr << "Failed to parse ONNX model" << std::endl;
        return false;
    }
    
    // Force NHWC format on all network inputs
    std::cout << "Setting NHWC format on " << network->getNbInputs() << " inputs" << std::endl;
    for (int i = 0; i < network->getNbInputs(); i++)
    {
        ITensor* input = network->getInput(i);
        input->setAllowedFormats(1U << static_cast<int32_t>(TensorFormat::kHWC));
        std::cout << "  Input " << i << ": " << input->getName() << " -> NHWC" << std::endl;
    }
    
    // Force NHWC format on all network outputs
    std::cout << "Setting NHWC format on " << network->getNbOutputs() << " outputs" << std::endl;
    for (int i = 0; i < network->getNbOutputs(); i++)
    {
        ITensor* output = network->getOutput(i);
        output->setAllowedFormats(1U << static_cast<int32_t>(TensorFormat::kHWC));
        std::cout << "  Output " << i << ": " << output->getName() << " -> NHWC" << std::endl;
    }
    
    // Create and set algorithm selector
    NHWCAlgorithmSelector algorithmSelector;
    config->setAlgorithmSelector(&algorithmSelector);
    std::cout << "Algorithm selector set to prefer NHWC tactics" << std::endl;
    
    // Enable FP16 for Blackwell GPUs
    config->setFlag(BuilderFlag::kFP16);
    std::cout << "FP16 mode enabled" << std::endl;
    
    // Optionally enable TF32
    config->setFlag(BuilderFlag::kTF32);
    std::cout << "TF32 mode enabled" << std::endl;
    
    // Build engine
    std::cout << "Building engine..." << std::endl;
    IHostMemory* serializedModel = builder->buildSerializedNetwork(*network, *config);
    if (!serializedModel)
    {
        std::cerr << "Failed to build engine" << std::endl;
        return false;
    }
    
    // Save engine to file
    std::ofstream engineFile(enginePath, std::ios::binary);
    if (!engineFile)
    {
        std::cerr << "Failed to open engine file for writing" << std::endl;
        return false;
    }
    
    engineFile.write(reinterpret_cast<const char*>(serializedModel->data()), serializedModel->size());
    engineFile.close();
    
    std::cout << "Engine saved to " << enginePath << std::endl;
    
    // Verify formats
    IRuntime* runtime = createInferRuntime(gLogger);
    ICudaEngine* engine = runtime->deserializeCudaEngine(serializedModel->data(), serializedModel->size());
    
    std::cout << "\nVerifying tensor formats:" << std::endl;
    for (int i = 0; i < engine->getNbIOTensors(); i++)
    {
        const char* name = engine->getIOTensorName(i);
        TensorFormat format = engine->getTensorFormat(name);
        
        std::cout << "  " << name << ": ";
        switch (format)
        {
            case TensorFormat::kLINEAR:
                std::cout << "LINEAR (NCHW)" << std::endl;
                break;
            case TensorFormat::kHWC:
                std::cout << "HWC (NHWC)" << std::endl;
                break;
            case TensorFormat::kCHW4:
                std::cout << "CHW4" << std::endl;
                break;
            default:
                std::cout << "Other (" << static_cast<int>(format) << ")" << std::endl;
                break;
        }
    }
    
    // Cleanup
    delete engine;
    delete runtime;
    delete serializedModel;
    delete parser;
    delete config;
    delete network;
    delete builder;
    
    return true;
}

int main(int argc, char** argv)
{
    if (argc != 3)
    {
        std::cerr << "Usage: " << argv[0] << " <onnx_model_path> <output_engine_path>" << std::endl;
        return 1;
    }
    
    std::string onnxPath = argv[1];
    std::string enginePath = argv[2];
    
    std::cout << "Building TensorRT engine with forced NHWC layout" << std::endl;
    std::cout << "Input ONNX: " << onnxPath << std::endl;
    std::cout << "Output Engine: " << enginePath << std::endl;
    std::cout << std::endl;
    
    if (!buildEngineWithNHWC(onnxPath, enginePath))
    {
        std::cerr << "Failed to build engine" << std::endl;
        return 1;
    }
    
    std::cout << "\nSuccess! Engine built with NHWC layout" << std::endl;
    return 0;
}
