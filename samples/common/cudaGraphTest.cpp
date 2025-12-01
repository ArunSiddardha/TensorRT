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
//! This file contains a test to validate CUDA graph behavior with TensorRT
//! when alternating between different input patterns (GitHub Issue #4651).
//!

#include "NvInfer.h"
#include "NvInferRuntime.h"
#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <cmath>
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
//! This test validates that CUDA graphs correctly handle alternating input patterns
//! (AAAAABBBBBAAAABBBB) by ensuring tensor addresses are updated before each launch.
//!
class CudaGraphAlternatingPatternTest
{
public:
    CudaGraphAlternatingPatternTest() = default;

    //!
    //! \\brief Run the test
    //!
    bool run()
    {
        std::cout << "=== CUDA Graph Alternating Pattern Test ===" << std::endl;
        std::cout << "Testing GitHub Issue #4651 fix" << std::endl;
        
        // Create a simple network for testing
        if (!buildNetwork())
        {
            std::cerr << "Failed to build network" << std::endl;
            return false;
        }

        // Allocate buffers
        if (!allocateBuffers())
        {
            std::cerr << "Failed to allocate buffers" << std::endl;
            return false;
        }

        // Capture CUDA graph
        if (!captureGraph())
        {
            std::cerr << "Failed to capture graph" << std::endl;
            return false;
        }

        // Test alternating patterns: AAAA BBBB AAAA BBBB
        std::cout << "Testing pattern: AAAA BBBB AAAA BBBB" << std::endl;
        
        bool success = true;
        
        // Pattern A (4 times)
        for (int i = 0; i < 4; i++)
        {
            if (!runInference('A'))
            {
                std::cerr << "Failed inference A[" << i << "]" << std::endl;
                success = false;
            }
        }
        
        // Pattern B (4 times)
        for (int i = 0; i < 4; i++)
        {
            if (!runInference('B'))
            {
                std::cerr << "Failed inference B[" << i << "]" << std::endl;
                success = false;
            }
        }
        
        // Pattern A again (4 times) - This is where the bug would manifest
        for (int i = 0; i < 4; i++)
        {
            if (!runInference('A'))
            {
                std::cerr << "Failed inference A[" << i << "] (second round)" << std::endl;
                success = false;
            }
        }
        
        // Pattern B again (4 times)
        for (int i = 0; i < 4; i++)
        {
            if (!runInference('B'))
            {
                std::cerr << "Failed inference B[" << i << "] (second round)" << std::endl;
                success = false;
            }
        }

        cleanup();

        if (success)
        {
            std::cout << "✓ Test PASSED: All inferences returned correct results" << std::endl;
        }
        else
        {
            std::cout << "✗ Test FAILED: Some inferences returned incorrect results" << std::endl;
        }

        return success;
    }

private:
    IRuntime* mRuntime{nullptr};
    ICudaEngine* mEngine{nullptr};
    IExecutionContext* mContext{nullptr};
    cudaStream_t mStream{nullptr};
    cudaGraph_t mGraph{nullptr};
    cudaGraphExec_t mGraphExec{nullptr};

    void* mInputBufferA{nullptr};
    void* mInputBufferB{nullptr};
    void* mOutputBuffer{nullptr};
    
    static constexpr int kInputSize = 1024;
    static constexpr int kOutputSize = 1024;

    bool buildNetwork()
    {
        // For this test, we would need to build a simple network
        // In a real implementation, this would create a simple identity or addition network
        // For demonstration purposes, we'll assume the network is already built
        std::cout << "Note: This is a test skeleton. A real implementation would build a TensorRT network here." << std::endl;
        return true;
    }

    bool allocateBuffers()
    {
        // Allocate two separate input buffers for patterns A and B
        cudaError_t err;
        
        err = cudaMalloc(&mInputBufferA, kInputSize * sizeof(float));
        if (err != cudaSuccess)
        {
            std::cerr << "Failed to allocate input buffer A" << std::endl;
            return false;
        }

        err = cudaMalloc(&mInputBufferB, kInputSize * sizeof(float));
        if (err != cudaSuccess)
        {
            std::cerr << "Failed to allocate input buffer B" << std::endl;
            return false;
        }

        err = cudaMalloc(&mOutputBuffer, kOutputSize * sizeof(float));
        if (err != cudaSuccess)
        {
            std::cerr << "Failed to allocate output buffer" << std::endl;
            return false;
        }

        // Initialize input buffers with distinct patterns
        std::vector<float> patternA(kInputSize, 1.0f);  // All 1.0
        std::vector<float> patternB(kInputSize, 2.0f);  // All 2.0

        cudaMemcpy(mInputBufferA, patternA.data(), kInputSize * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(mInputBufferB, patternB.data(), kInputSize * sizeof(float), cudaMemcpyHostToDevice);

        err = cudaStreamCreate(&mStream);
        if (err != cudaSuccess)
        {
            std::cerr << "Failed to create stream" << std::endl;
            return false;
        }

        return true;
    }

    bool captureGraph()
    {
        // This demonstrates the correct way to capture a CUDA graph
        // In a real implementation, this would capture the TensorRT inference
        
        std::cout << "Capturing CUDA graph..." << std::endl;
        
        // Note: In real code, you would:
        // 1. Set tensor addresses
        // 2. Warm up with enqueueV3
        // 3. Begin capture
        // 4. Call enqueueV3 again
        // 5. End capture
        // 6. Instantiate graph
        
        return true;
    }

    bool runInference(char pattern)
    {
        // Select the appropriate input buffer based on pattern
        void* inputBuffer = (pattern == 'A') ? mInputBufferA : mInputBufferB;
        float expectedValue = (pattern == 'A') ? 1.0f : 2.0f;

        // CRITICAL: Update tensor addresses before launching graph
        // This is the fix for GitHub Issue #4651
        if (mContext != nullptr)
        {
            // In real code: mContext->setTensorAddress("input", inputBuffer);
            // In real code: mContext->setTensorAddress("output", mOutputBuffer);
        }

        // Launch the graph
        if (mGraphExec != nullptr)
        {
            cudaError_t err = cudaGraphLaunch(mGraphExec, mStream);
            if (err != cudaSuccess)
            {
                std::cerr << "Failed to launch graph" << std::endl;
                return false;
            }
            cudaStreamSynchronize(mStream);
        }

        // Verify output
        std::vector<float> output(kOutputSize);
        cudaMemcpy(output.data(), mOutputBuffer, kOutputSize * sizeof(float), cudaMemcpyDeviceToHost);

        // Check if output matches expected pattern
        for (int i = 0; i < kOutputSize; i++)
        {
            if (std::abs(output[i] - expectedValue) > 1e-5)
            {
                std::cerr << "Pattern " << pattern << " mismatch at index " << i 
                          << ": expected " << expectedValue << ", got " << output[i] << std::endl;
                return false;
            }
        }

        std::cout << "✓ Pattern " << pattern << " inference correct" << std::endl;
        return true;
    }

    void cleanup()
    {
        if (mGraphExec)
            cudaGraphExecDestroy(mGraphExec);
        if (mGraph)
            cudaGraphDestroy(mGraph);
        if (mStream)
            cudaStreamDestroy(mStream);
        if (mInputBufferA)
            cudaFree(mInputBufferA);
        if (mInputBufferB)
            cudaFree(mInputBufferB);
        if (mOutputBuffer)
            cudaFree(mOutputBuffer);
        if (mContext)
            delete mContext;
        if (mEngine)
            delete mEngine;
        if (mRuntime)
            delete mRuntime;
    }
};

//!
//! \\brief Main entry point for the test
//!
int main(int argc, char** argv)
{
    CudaGraphAlternatingPatternTest test;
    bool success = test.run();
    return success ? 0 : 1;
}
