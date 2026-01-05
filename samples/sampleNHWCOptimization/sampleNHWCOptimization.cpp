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

//!
//! sampleNHWCOptimization.cpp
//! This sample demonstrates how to use IAlgorithmSelector to prefer NHWC (channel-last)
//! tensor layouts in TensorRT engines. This is particularly useful for mixed CNN-Transformer
//! architectures on Blackwell GPUs (SM 100/120).
//!
//! Addresses GitHub Issue #4677: Forcing NHWC layout for convolutions in mixed graphs.
//!

#include "NvInfer.h"
#include "NvOnnxParser.h"
#include "logger.h"
#include "common.h"
#include "buffers.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cuda_runtime_api.h>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace nvinfer1;
using namespace sample;

const std::string gSampleName = "TensorRT.sample_nhwc_optimization";

//!
//! \brief NHWC Algorithm Selector
//!
//! This class implements IAlgorithmSelector to prefer NHWC (channel-last) tensor formats.
//! It analyzes the stride patterns of algorithm I/O tensors to identify NHWC layouts
//! and ranks them higher than NCHW layouts.
//!
class NHWCAlgorithmSelector : public IAlgorithmSelector
{
public:
    NHWCAlgorithmSelector(bool verbose = false, bool strict = false)
        : mVerbose(verbose)
        , mStrict(strict)
        , mSelectionCount(0)
        , mNHWCSelected(0)
        , mFallbackCount(0)
    {
    }

    //!
    //! \brief Select algorithms that prefer NHWC layout
    //!
    int32_t selectAlgorithms(IAlgorithmContext const& context, IAlgorithm const* const* choices,
        int32_t nbChoices, int32_t* selection) noexcept override
    {
        mSelectionCount++;

        if (mVerbose)
        {
            std::cout << "\n[NHWCSelector] Layer: " << context.getName() << std::endl;
            std::cout << "  Num choices: " << nbChoices << std::endl;
            std::cout << "  Num inputs: " << context.getNbInputs() << std::endl;
            std::cout << "  Num outputs: " << context.getNbOutputs() << std::endl;
        }

        // Score each algorithm based on NHWC compatibility
        std::vector<std::pair<int32_t, float>> scoredChoices;

        for (int32_t i = 0; i < nbChoices; i++)
        {
            float score = scoreAlgorithm(choices[i], context);
            scoredChoices.push_back({i, score});

            if (mVerbose)
            {
                float timing = choices[i]->getTimingMSec();
                size_t workspace = choices[i]->getWorkspaceSize();
                int64_t impl = choices[i]->getAlgorithmVariant().getImplementation();
                int64_t tactic = choices[i]->getAlgorithmVariant().getTactic();

                std::cout << "  Choice " << i << ": score=" << score
                          << ", time=" << timing << "ms"
                          << ", workspace=" << (workspace / (1024.0 * 1024.0)) << "MB"
                          << ", impl=" << impl
                          << ", tactic=" << tactic << std::endl;
            }
        }

        // Sort by score (descending), then by timing (ascending)
        std::sort(scoredChoices.begin(), scoredChoices.end(),
            [&choices](const std::pair<int32_t, float>& a, const std::pair<int32_t, float>& b) {
                if (std::abs(a.second - b.second) > 0.01f)
                {
                    return a.second > b.second; // Higher score first
                }
                return choices[a.first]->getTimingMSec() < choices[b.first]->getTimingMSec(); // Faster first
            });

        // Select algorithms
        int32_t numSelected = 0;

        if (mStrict)
        {
            // Only select NHWC algorithms (score > 0)
            for (const auto& pair : scoredChoices)
            {
                if (pair.second > 0.0f)
                {
                    selection[numSelected++] = pair.first;
                }
            }

            if (numSelected == 0)
            {
                std::cerr << "[ERROR] No NHWC algorithm found for layer " << context.getName()
                          << " in strict mode" << std::endl;
                return -1;
            }
        }
        else
        {
            // Select all algorithms in preference order (NHWC first, then others)
            for (const auto& pair : scoredChoices)
            {
                selection[numSelected++] = pair.first;
            }
        }

        if (scoredChoices[0].second > 0.0f)
        {
            mNHWCSelected++;
            if (mVerbose)
            {
                std::cout << "  ✓ NHWC algorithm selected" << std::endl;
            }
        }
        else
        {
            mFallbackCount++;
            if (mVerbose)
            {
                std::cout << "  ⚠ No NHWC algorithm available, using fallback" << std::endl;
            }
        }

        return numSelected;
    }

    //!
    //! \brief Report final algorithm selections
    //!
    void reportAlgorithms(IAlgorithmContext const* const* algoContexts, IAlgorithm const* const* algoChoices,
        int32_t nbAlgorithms) noexcept override
    {
        if (mVerbose)
        {
            std::cout << "\n" << std::string(80, '=') << std::endl;
            std::cout << "NHWC Algorithm Selector - Final Report" << std::endl;
            std::cout << std::string(80, '=') << std::endl;
            std::cout << "Total layers processed: " << mSelectionCount << std::endl;
            std::cout << "NHWC algorithms selected: " << mNHWCSelected << std::endl;
            std::cout << "Fallback algorithms used: " << mFallbackCount << std::endl;
            if (mSelectionCount > 0)
            {
                std::cout << "NHWC selection rate: "
                          << (100.0f * mNHWCSelected / mSelectionCount) << "%" << std::endl;
            }
            std::cout << std::string(80, '=') << "\n" << std::endl;
        }
    }

private:
    //!
    //! \brief Score an algorithm based on NHWC compatibility
    //!
    float scoreAlgorithm(IAlgorithm const* algo, IAlgorithmContext const& context) const
    {
        int32_t numIOs = context.getNbInputs() + context.getNbOutputs();
        int32_t nhwcCount = 0;

        // Check inputs
        for (int32_t i = 0; i < context.getNbInputs(); i++)
        {
            auto const* ioInfo = algo->getAlgorithmIOInfoByIndex(i);
            if (isNHWCFormat(ioInfo))
            {
                nhwcCount++;
            }
        }

        // Check outputs
        for (int32_t i = 0; i < context.getNbOutputs(); i++)
        {
            auto const* ioInfo = algo->getAlgorithmIOInfoByIndex(context.getNbInputs() + i);
            if (isNHWCFormat(ioInfo))
            {
                nhwcCount++;
            }
        }

        // Calculate score
        if (nhwcCount == numIOs)
        {
            return 10.0f; // All NHWC
        }
        else if (nhwcCount > numIOs / 2)
        {
            return 5.0f; // Majority NHWC
        }
        else if (nhwcCount > 0)
        {
            return 2.0f; // Some NHWC
        }
        else
        {
            return 0.0f; // No NHWC
        }
    }

    //!
    //! \brief Determine if an I/O tensor uses NHWC format based on strides
    //!
    bool isNHWCFormat(IAlgorithmIOInfo const* ioInfo) const
    {
        auto strides = ioInfo->getStrides();
        int32_t nbDims = strides.nbDims;

        // Need at least 3D tensor for meaningful layout detection
        if (nbDims < 3)
        {
            return false;
        }

        // For 4D tensors (most common case)
        if (nbDims == 4)
        {
            // NHWC: strides = [H*W*C, 1, W*C, C]
            // Check if stride[1] == 1 (channel has unit stride)
            if (strides.d[1] == 1)
            {
                return true;
            }

            // Additional check: stride[3] should be small (channel stride)
            // and stride[0] should be large (batch stride)
            if (strides.d[3] < strides.d[2] && strides.d[2] < strides.d[0])
            {
                if (strides.d[3] > 1) // Not NCHW (which has stride[3]=1)
                {
                    return true;
                }
            }
        }

        // For 3D tensors [C, H, W] or [H, W, C]
        if (nbDims == 3)
        {
            // HWC: strides = [W*C, C, 1]
            if (strides.d[2] == 1 && strides.d[1] < strides.d[0])
            {
                return true;
            }
        }

        return false;
    }

    bool mVerbose;
    bool mStrict;
    int32_t mSelectionCount;
    int32_t mNHWCSelected;
    int32_t mFallbackCount;
};

//!
//! \brief Sample parameters
//!
struct SampleParams
{
    std::string onnxFileName;
    std::string baselineEngineFile;
    std::string nhwcEngineFile;
    bool fp16{false};
    bool int8{false};
    bool verbose{false};
    bool skipBaseline{false};
    bool convOnly{false};
};

//!
//! \brief Build baseline engine without NHWC optimization
//!
bool buildBaselineEngine(const SampleParams& params, IHostMemory*& serializedEngine)
{
    std::cout << "\n" << std::string(80, '=') << std::endl;
    std::cout << "Building BASELINE Engine (Default Layout Selection)" << std::endl;
    std::cout << std::string(80, '=') << std::endl;

    auto builder = std::unique_ptr<IBuilder>(createInferBuilder(sample::gLogger.getTRTLogger()));
    if (!builder)
    {
        return false;
    }

    const auto explicitBatch = 1U << static_cast<uint32_t>(NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
    auto network = std::unique_ptr<INetworkDefinition>(builder->createNetworkV2(explicitBatch));
    if (!network)
    {
        return false;
    }

    auto parser = std::unique_ptr<nvonnxparser::IParser>(nvonnxparser::createParser(*network, sample::gLogger.getTRTLogger()));
    if (!parser)
    {
        return false;
    }

    // Parse ONNX model
    std::cout << "Parsing ONNX model: " << params.onnxFileName << std::endl;
    if (!parser->parseFromFile(params.onnxFileName.c_str(), static_cast<int>(ILogger::Severity::kWARNING)))
    {
        std::cerr << "Failed to parse ONNX model" << std::endl;
        return false;
    }

    // Configure builder
    auto config = std::unique_ptr<IBuilderConfig>(builder->createBuilderConfig());
    config->setMemoryPoolLimit(MemoryPoolType::kWORKSPACE, 4ULL << 30); // 4 GB

    if (params.fp16)
    {
        config->setFlag(BuilderFlag::kFP16);
        std::cout << "FP16 mode enabled" << std::endl;
    }

    if (params.int8)
    {
        config->setFlag(BuilderFlag::kINT8);
        std::cout << "INT8 mode enabled" << std::endl;
    }

    // Build engine
    std::cout << "Building engine..." << std::endl;
    serializedEngine = builder->buildSerializedNetwork(*network, *config);

    if (!serializedEngine)
    {
        std::cerr << "Failed to build baseline engine" << std::endl;
        return false;
    }

    std::cout << "✓ Baseline engine built successfully" << std::endl;

    // Save engine
    std::ofstream engineFile(params.baselineEngineFile, std::ios::binary);
    if (!engineFile)
    {
        std::cerr << "Failed to open engine file for writing" << std::endl;
        return false;
    }

    engineFile.write(static_cast<char*>(serializedEngine->data()), serializedEngine->size());
    std::cout << "  Saved to: " << params.baselineEngineFile << std::endl;

    return true;
}

//!
//! \brief Build NHWC-optimized engine
//!
bool buildNHWCEngine(const SampleParams& params, IHostMemory*& serializedEngine)
{
    std::cout << "\n" << std::string(80, '=') << std::endl;
    std::cout << "Building NHWC-OPTIMIZED Engine" << std::endl;
    std::cout << std::string(80, '=') << std::endl;

    auto builder = std::unique_ptr<IBuilder>(createInferBuilder(sample::gLogger.getTRTLogger()));
    if (!builder)
    {
        return false;
    }

    const auto explicitBatch = 1U << static_cast<uint32_t>(NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
    auto network = std::unique_ptr<INetworkDefinition>(builder->createNetworkV2(explicitBatch));
    if (!network)
    {
        return false;
    }

    auto parser = std::unique_ptr<nvonnxparser::IParser>(nvonnxparser::createParser(*network, sample::gLogger.getTRTLogger()));
    if (!parser)
    {
        return false;
    }

    // Parse ONNX model
    std::cout << "Parsing ONNX model: " << params.onnxFileName << std::endl;
    if (!parser->parseFromFile(params.onnxFileName.c_str(), static_cast<int>(ILogger::Severity::kWARNING)))
    {
        std::cerr << "Failed to parse ONNX model" << std::endl;
        return false;
    }

    // Configure builder
    auto config = std::unique_ptr<IBuilderConfig>(builder->createBuilderConfig());
    config->setMemoryPoolLimit(MemoryPoolType::kWORKSPACE, 4ULL << 30); // 4 GB

    if (params.fp16)
    {
        config->setFlag(BuilderFlag::kFP16);
        std::cout << "FP16 mode enabled" << std::endl;
    }

    if (params.int8)
    {
        config->setFlag(BuilderFlag::kINT8);
        std::cout << "INT8 mode enabled" << std::endl;
    }

    // Set NHWC algorithm selector
    auto selector = std::make_unique<NHWCAlgorithmSelector>(params.verbose, false);
    config->setAlgorithmSelector(selector.get());
    std::cout << "Using NHWC Algorithm Selector" << std::endl;

    // Set allowed formats on tensors
    std::cout << "Setting allowed formats on tensors..." << std::endl;
    TensorFormats formats = (1U << static_cast<int>(TensorFormat::kHWC)) |
                           (1U << static_cast<int>(TensorFormat::kLINEAR));

    for (int32_t i = 0; i < network->getNbInputs(); i++)
    {
        network->getInput(i)->setAllowedFormats(formats);
    }

    for (int32_t i = 0; i < network->getNbLayers(); i++)
    {
        auto layer = network->getLayer(i);
        for (int32_t j = 0; j < layer->getNbOutputs(); j++)
        {
            layer->getOutput(j)->setAllowedFormats(formats);
        }
    }

    // Build engine
    std::cout << "Building engine..." << std::endl;
    serializedEngine = builder->buildSerializedNetwork(*network, *config);

    if (!serializedEngine)
    {
        std::cerr << "Failed to build NHWC engine" << std::endl;
        return false;
    }

    std::cout << "✓ NHWC engine built successfully" << std::endl;

    // Save engine
    std::ofstream engineFile(params.nhwcEngineFile, std::ios::binary);
    if (!engineFile)
    {
        std::cerr << "Failed to open engine file for writing" << std::endl;
        return false;
    }

    engineFile.write(static_cast<char*>(serializedEngine->data()), serializedEngine->size());
    std::cout << "  Saved to: " << params.nhwcEngineFile << std::endl;

    return true;
}

//!
//! \brief Main entry point
//!
int main(int argc, char** argv)
{
    SampleParams params;

    // Parse command line arguments
    if (argc < 2)
    {
        std::cout << "Usage: " << argv[0] << " <onnx_model> [options]" << std::endl;
        std::cout << "Options:" << std::endl;
        std::cout << "  --fp16              Enable FP16 precision" << std::endl;
        std::cout << "  --int8              Enable INT8 precision" << std::endl;
        std::cout << "  --verbose           Enable verbose logging" << std::endl;
        std::cout << "  --skip-baseline     Skip baseline engine build" << std::endl;
        std::cout << "  --baseline <file>   Baseline engine output file" << std::endl;
        std::cout << "  --nhwc <file>       NHWC engine output file" << std::endl;
        return 1;
    }

    params.onnxFileName = argv[1];
    params.baselineEngineFile = "baseline.engine";
    params.nhwcEngineFile = "nhwc_optimized.engine";

    for (int i = 2; i < argc; i++)
    {
        std::string arg = argv[i];
        if (arg == "--fp16")
        {
            params.fp16 = true;
        }
        else if (arg == "--int8")
        {
            params.int8 = true;
        }
        else if (arg == "--verbose")
        {
            params.verbose = true;
        }
        else if (arg == "--skip-baseline")
        {
            params.skipBaseline = true;
        }
        else if (arg == "--baseline" && i + 1 < argc)
        {
            params.baselineEngineFile = argv[++i];
        }
        else if (arg == "--nhwc" && i + 1 < argc)
        {
            params.nhwcEngineFile = argv[++i];
        }
    }

    std::cout << gSampleName << std::endl;

    // Build engines
    IHostMemory* baselineEngine = nullptr;
    IHostMemory* nhwcEngine = nullptr;

    if (!params.skipBaseline)
    {
        if (!buildBaselineEngine(params, baselineEngine))
        {
            std::cerr << "Failed to build baseline engine" << std::endl;
            return 1;
        }
    }

    if (!buildNHWCEngine(params, nhwcEngine))
    {
        std::cerr << "Failed to build NHWC engine" << std::endl;
        return 1;
    }

    std::cout << "\n" << std::string(80, '=') << std::endl;
    std::cout << "Summary" << std::endl;
    std::cout << std::string(80, '=') << std::endl;
    std::cout << "✓ Successfully built NHWC-optimized engine" << std::endl;
    if (!params.skipBaseline)
    {
        std::cout << "  Baseline engine: " << params.baselineEngineFile << std::endl;
    }
    std::cout << "  NHWC engine: " << params.nhwcEngineFile << std::endl;
    std::cout << std::string(80, '=') << "\n" << std::endl;

    // Cleanup
    if (baselineEngine)
    {
        delete baselineEngine;
    }
    if (nhwcEngine)
    {
        delete nhwcEngine;
    }

    return 0;
}
