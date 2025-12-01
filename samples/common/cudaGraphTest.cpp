/*
 * SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
//! cudaGraphTest.cpp
//! This file contains a test to verify that CUDA graphs work correctly with TensorRT
//! when tensor addresses are updated between inferences. This test specifically
//! addresses GitHub Issue #4651.
//!

#include "NvInfer.h"
#include "NvInferRuntime.h"
#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <cstring>
#include <cassert>

using namespace nvinfer1;

// Simple logger for TensorRT
class Logger : public ILogger
{
    void log(Severity severity, const char* msg) noexcept override
    {
        if (severity <= Severity::kWARNING)
            std::cout << msg << std::endl;
    }
} gLogger;

//!
//! \\brief Test CUDA graph with alternating input patterns
//!
//! This test verifies that CUDA graphs work correctly when:
//! 1. Tensor addresses are updated before each graph launch
//! 2. Input patterns alternate (simulating the AAAAABBBBBAAAABBBB pattern from issue #4651)
//!
//! The test creates a simple identity network and runs inference with CUDA graphs,
//! alternating between two different input buffers to ensure the graph uses the
//! correct addresses.
//!
bool testCudaGraphWithAlternatingInputs()
{
    std::cout << "Testing CUDA Graph with alternating input patterns..." << std::endl;

    // Create a simple network (identity operation)
    IBuilder* builder = createInferBuilder(gLogger);
    if (!builder)
    {
        std::cerr << "Failed to create builder" << std::endl;
        return false;
    }

    INetworkDefinition* network = builder->createNetworkV2(
        1U << static_cast<uint32_t>(NetworkDefinitionCreationFlag::kEXPLICIT_BATCH));
    if (!network)
    {
        std::cerr << "Failed to create network" << std::endl;
        builder->destroy();
        return false;
    }

    // Add input tensor
    const int batchSize = 1;
    const int channels = 3;
    const int height = 224;
    const int width = 224;
    ITensor* input = network->addInput("input", DataType::kFLOAT, Dims4{batchSize, channels, height, width});
    if (!input)
    {
        std::cerr << "Failed to add input" << std::endl;
        network->destroy();
        builder->destroy();
        return false;
    }

    // Add identity layer (output = input)
    IIdentityLayer* identity = network->addIdentity(*input);
    if (!identity)
    {
        std::cerr << "Failed to add identity layer" << std::endl;
        network->destroy();
        builder->destroy();
        return false;
    }

    identity->getOutput(0)->setName("output");
    network->markOutput(*identity->getOutput(0));

    // Build engine
    IBuilderConfig* config = builder->createBuilderConfig();
    config->setMemoryPoolLimit(MemoryPoolType::kWORKSPACE, 1ULL << 30); // 1GB

    IHostMemory* serializedEngine = builder->buildSerializedNetwork(*network, *config);
    if (!serializedEngine)
    {
        std::cerr << "Failed to build engine" << std::endl;
        config->destroy();
        network->destroy();
        builder->destroy();
        return false;
    }

    IRuntime* runtime = createInferRuntime(gLogger);
    ICudaEngine* engine = runtime->deserializeCudaEngine(serializedEngine->data(), serializedEngine->size());
    IExecutionContext* context = engine->createExecutionContext();

    // Cleanup build-time objects
    serializedEngine->destroy();
    config->destroy();
    network->destroy();
    builder->destroy();

    // Allocate buffers
    const size_t bufferSize = batchSize * channels * height * width * sizeof(float);
    
    // Create two different input buffers (pattern A and pattern B)
    float* hostInputA = new float[batchSize * channels * height * width];
    float* hostInputB = new float[batchSize * channels * height * width];
    float* hostOutput = new float[batchSize * channels * height * width];

    // Fill with different patterns
    for (size_t i = 0; i < batchSize * channels * height * width; i++)
    {
        hostInputA[i] = 1.0f; // Pattern A: all ones
        hostInputB[i] = 2.0f; // Pattern B: all twos
    }

    void* deviceInputA;
    void* deviceInputB;
    void* deviceOutput;
    cudaMalloc(&deviceInputA, bufferSize);
    cudaMalloc(&deviceInputB, bufferSize);
    cudaMalloc(&deviceOutput, bufferSize);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // Copy initial data
    cudaMemcpy(deviceInputA, hostInputA, bufferSize, cudaMemcpyHostToDevice);
    cudaMemcpy(deviceInputB, hostInputB, bufferSize, cudaMemcpyHostToDevice);

    // Set initial tensor addresses and capture graph
    context->setTensorAddress("input", deviceInputA);
    context->setTensorAddress("output", deviceOutput);

    // Warm up
    context->enqueueV3(stream);
    cudaStreamSynchronize(stream);

    // Capture CUDA graph
    cudaGraph_t graph;
    cudaGraphExec_t graphExec;

    cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed);
    context->enqueueV3(stream);
    cudaStreamEndCapture(stream, &graph);
    cudaGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0);
    cudaGraphDestroy(graph);

    std::cout << "CUDA graph captured successfully" << std::endl;

    // Test alternating pattern: AAAAABBBBBAAAABBBB
    const char* pattern = "AAAAABBBBBAAAABBBB";
    bool testPassed = true;

    for (size_t i = 0; i < strlen(pattern); i++)
    {
        void* currentInput = (pattern[i] == 'A') ? deviceInputA : deviceInputB;
        float expectedValue = (pattern[i] == 'A') ? 1.0f : 2.0f;

        // CRITICAL: Update tensor address before launching graph
        // This is the fix for GitHub Issue #4651
        context->setTensorAddress("input", currentInput);
        context->setTensorAddress("output", deviceOutput);

        // Launch graph
        cudaGraphLaunch(graphExec, stream);
        cudaStreamSynchronize(stream);

        // Copy output back and verify
        cudaMemcpy(hostOutput, deviceOutput, bufferSize, cudaMemcpyDeviceToHost);

        // Check first few values
        bool iterationPassed = true;
        for (int j = 0; j < 10; j++)
        {
            if (std::abs(hostOutput[j] - expectedValue) > 1e-5)
            {
                std::cerr << "FAILED at iteration " << i << " (pattern " << pattern[i] 
                          << "): Expected " << expectedValue << ", got " << hostOutput[j] << std::endl;
                iterationPassed = false;
                testPassed = false;
                break;
            }
        }

        if (iterationPassed)
        {
            std::cout << "Iteration " << i << " (pattern " << pattern[i] << "): PASSED" << std::endl;
        }
    }

    // Cleanup
    cudaGraphExecDestroy(graphExec);
    cudaStreamDestroy(stream);
    cudaFree(deviceInputA);
    cudaFree(deviceInputB);
    cudaFree(deviceOutput);
    delete[] hostInputA;
    delete[] hostInputB;
    delete[] hostOutput;
    context->destroy();
    engine->destroy();
    runtime->destroy();

    if (testPassed)
    {
        std::cout << "\n✓ Test PASSED: CUDA graph correctly handles alternating input patterns" << std::endl;
    }
    else
    {
        std::cout << "\n✗ Test FAILED: CUDA graph produced incorrect results" << std::endl;
    }

    return testPassed;
}

int main()
{
    std::cout << "=== CUDA Graph Test for GitHub Issue #4651 ===" << std::endl;
    std::cout << "This test verifies that CUDA graphs work correctly when tensor" << std::endl;
    std::cout << "addresses are updated between inferences.\n" << std::endl;

    bool result = testCudaGraphWithAlternatingInputs();

    return result ? 0 : 1;
}
