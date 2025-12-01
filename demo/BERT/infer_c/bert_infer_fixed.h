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

#ifndef INFER_C_BERT_INFER_FIXED_H
#define INFER_C_BERT_INFER_FIXED_H

#include "common.h"
#include "logging.h"
#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <algorithm>
#include <cuda_runtime.h>
#include <fstream>
#include <map>
#include <numeric>
#include <string.h>
#include <vector>

using namespace nvinfer1;

//!
//! \\brief Fixed BERT Inference with proper CUDA graph address management
//!
//! This implementation fixes the issue where CUDA graphs capture tensor addresses
//! and continue using stale addresses when input patterns change. The fix includes:
//! 1. Storing tensor addresses during graph capture
//! 2. Validating addresses before graph launch
//! 3. Recapturing graph when addresses change
//!
struct BertInferenceFixed
{
    BertInferenceFixed(
        const std::string& enginePath, const int maxBatchSize, const int seqLength, const bool enableGraph = false)
        : mSeqLength(seqLength)
        , mEnableGraph(enableGraph)
    {
        gLogInfo << "--------------------\\n";
        gLogInfo << "Using BERT inference C++ (FIXED VERSION)\\n";
        if (enableGraph)
        {
            gLogInfo << "CUDA Graph is enabled with address validation\\n";
        }
        else
        {
            gLogInfo << "CUDA Graph is disabled\\n";
        }
        gLogInfo << "--------------------\\n";

        initLibNvInferPlugins(&gLogger, "");

        gLogInfo << "Loading BERT Inference Engine ... \\n";
        std::ifstream input(enginePath, std::ios::binary);
        if (!input)
        {
            gLogError << "Error opening engine file: " << enginePath << "\\n";
            exit(-1);
        }

        input.seekg(0, input.end);
        const size_t fsize = input.tellg();
        input.seekg(0, input.beg);

        std::vector<char> bytes(fsize);
        input.read(bytes.data(), fsize);

        mRuntime = TrtUniquePtr<IRuntime>(createInferRuntime(gLogger));
        if (mRuntime == nullptr)
        {
            gLogError << "Error creating TRT mRuntime\\n";
            exit(-1);
        }

        mEngine = TrtUniquePtr<ICudaEngine>(mRuntime->deserializeCudaEngine(bytes.data(), bytes.size()));
        if (mEngine == nullptr)
        {
            gLogError << "Error deserializing CUDA engine\\n";
            exit(-1);
        }
        gLogInfo << "Done\\n";

        mEnableVariableLen = mEngine->getNbIOTensors() == kBERT_INPUT_NUM + 1 ? false : true;
        if (mEnableVariableLen)
        {
            gLogInfo << "Variable length is enabled\\n";
        }
        else
        {
            gLogInfo << "Variable length is disabled\\n";
        }

        mContext = TrtUniquePtr<IExecutionContext>(mEngine->createExecutionContext());
        if (!mContext)
        {
            gLogError << "Error creating execution context\\n";
            exit(-1);
        }

        gpuErrChk(cudaStreamCreate(&mStream));

        allocateBindings(maxBatchSize);
    }

    void allocateBindings(const int maxBatchSize)
    {
        const size_t allocationSize = mSeqLength * maxBatchSize * sizeof(int32_t);

        if (mEnableVariableLen)
        {
            const size_t allocationSizes[] = {allocationSize, allocationSize,
                                              sizeof(int32_t) * (maxBatchSize + 1),
                                              sizeof(int32_t) * (mSeqLength)};
            for (int i = 0; i < sizeof(allocationSizes) / sizeof(allocationSizes[0]); i++)
            {
                void* devBuf;
                gpuErrChk(cudaMalloc(&devBuf, allocationSizes[i]));
                gpuErrChk(cudaMemset(devBuf, 0, allocationSizes[i]));
                mDeviceBuffers.emplace_back(devBuf);
                mInputSizes.emplace_back(allocationSizes[i]);
            }
        }
        else
        {
            for (int i = 0; i < kBERT_INPUT_NUM; i++)
            {
                void* devBuf;
                gpuErrChk(cudaMalloc(&devBuf, allocationSize));
                gpuErrChk(cudaMemset(devBuf, 0, allocationSize));
                mDeviceBuffers.emplace_back(devBuf);
                mInputSizes.emplace_back(allocationSize);
            }
        }

        const size_t numOutputItems = maxBatchSize * mSeqLength * 2;
        mOutputSize = numOutputItems * sizeof(float);
        if (mEnableVariableLen)
        {
            mOutputDims = {maxBatchSize * mSeqLength * 2};
        }
        else
        {
            mOutputDims = {maxBatchSize, mSeqLength, 2, 1, 1};
        }
        void* devBuf;
        gpuErrChk(cudaMalloc(&devBuf, mOutputSize));
        gpuErrChk(cudaMemset(devBuf, 0, mOutputSize));
        mDeviceBuffers.emplace_back(devBuf);
        mHostOutput.resize(numOutputItems);
    }

    //!
    //! \\brief Store current tensor addresses for validation
    //!
    void storeTensorAddresses()
    {
        mCapturedAddresses.clear();
        for (int32_t i = 0; i < mEngine->getNbIOTensors(); i++)
        {
            auto const& name = mEngine->getIOTensorName(i);
            mCapturedAddresses[name] = mDeviceBuffers[i];
        }
        gLogVerbose << "Stored " << mCapturedAddresses.size() << " tensor addresses\\n";
    }

    //!
    //! \\brief Validate that current addresses match captured addresses
    //!
    bool validateTensorAddresses()
    {
        if (mCapturedAddresses.empty())
        {
            return true;
        }

        for (int32_t i = 0; i < mEngine->getNbIOTensors(); i++)
        {
            auto const& name = mEngine->getIOTensorName(i);
            auto it = mCapturedAddresses.find(name);
            if (it != mCapturedAddresses.end() && it->second != mDeviceBuffers[i])
            {
                gLogWarning << "Address mismatch for tensor '" << name << "': "
                           << "captured=" << it->second << ", current=" << mDeviceBuffers[i] << "\\n";
                return false;
            }
        }
        return true;
    }

    //!
    //! \\brief Capture CUDA graph with proper address management
    //!
    void captureGraph()
    {
        // Store addresses before capture
        storeTensorAddresses();

        // Set tensor addresses
        for (int32_t i = 0; i < mEngine->getNbIOTensors(); i++)
        {
            auto const& name = mEngine->getIOTensorName(i);
            mContext->setTensorAddress(name, mDeviceBuffers[i]);
        }

        // Warm up and let context do initialization
        bool status = mContext->enqueueV3(mStream);
        if (!status)
        {
            gLogError << "Enqueue failed during warmup\\n";
            exit(-1);
        }
        gpuErrChk(cudaStreamSynchronize(mStream));

        gLogVerbose << "Capturing CUDA graph\\n";

        // Begin capture
        cudaGraph_t graph;
        gpuErrChk(cudaStreamBeginCapture(mStream, cudaStreamCaptureModeRelaxed));
        
        status = mContext->enqueueV3(mStream);
        if (!status)
        {
            gLogError << "Enqueue failed during capture\\n";
            exit(-1);
        }

        // End capture and instantiate
        gpuErrChk(cudaStreamEndCapture(mStream, &graph));
        gpuErrChk(cudaStreamSynchronize(mStream));

        cudaGraphExec_t exec;
        gpuErrChk(cudaGraphInstantiate(&exec, graph, NULL, NULL, 0));
        gpuErrChk(cudaGraphDestroy(graph));
        
        mExecGraph = exec;
        mGraphCaptured = true;
        
        gLogInfo << "CUDA graph captured successfully\\n";
    }

    void prepare(int profIdx, int batchSize)
    {
        mContext->setOptimizationProfileAsync(profIdx, mStream);

        if (mEnableVariableLen)
        {
            const int allocationSizes[] = {mSeqLength * batchSize, mSeqLength * batchSize, batchSize + 1, mSeqLength};
            for (int i = 0; i < sizeof(allocationSizes)/sizeof(allocationSizes[0]); i++)
            {
                auto const tensorName = mEngine->getIOTensorName(i % mEngine->getNbIOTensors());
                mContext->setInputShape(tensorName, Dims{1, {allocationSizes[i]}});
            }
        }
        else
        {
            for (int i = 0; i < kBERT_INPUT_NUM; i++)
            {
                auto const tensorName = mEngine->getIOTensorName(i);
                mContext->setInputShape(tensorName, Dims2(batchSize, mSeqLength));
            }
        }

        if (!mContext->allInputDimensionsSpecified())
        {
            gLogError << "Not all input dimensions are specified for the execution context\\n";
            exit(-1);
        }

        if (mEnableGraph)
        {
            // FIX: Validate addresses before using graph, recapture if needed
            if (!mGraphCaptured || !validateTensorAddresses())
            {
                if (mGraphCaptured)
                {
                    gLogWarning << "Tensor addresses changed, recapturing CUDA graph\\n";
                    if (mExecGraph)
                    {
                        cudaGraphExecDestroy(mExecGraph);
                        mExecGraph = nullptr;
                    }
                }
                captureGraph();
            }
        }
        
        mCuSeqlens.resize(batchSize + 1);
        std::generate(mCuSeqlens.begin(), mCuSeqlens.end(), [pos = -mSeqLength, this]() mutable{ pos += mSeqLength; return pos; });
    }

    void run(const void* const* inputBuffers, int warmUps, int iterations)
    {
        // Copy input data to device buffers
        for (int i = 0; i < kBERT_INPUT_NUM; i++)
        {
            gpuErrChk(
                cudaMemcpyAsync(mDeviceBuffers[i], inputBuffers[i], mInputSizes[i], cudaMemcpyHostToDevice, mStream));
        }

        // FIX: Ensure data is copied before graph launch
        gpuErrChk(cudaStreamSynchronize(mStream));

        gLogInfo << "Warming up " << warmUps << " iterations ...\\n";
        for (int it = 0; it < warmUps; it++)
        {
            if (mEnableGraph)
            {
                // FIX: Validate addresses before each launch
                if (!validateTensorAddresses())
                {
                    gLogWarning << "Address validation failed, recapturing graph\\n";
                    captureGraph();
                }
                gpuErrChk(cudaGraphLaunch(mExecGraph, mStream));
            }
            else
            {
                bool status = mContext->enqueueV3(mStream);
                if (!status)
                {
                    gLogError << "Enqueue failed\\n";
                    exit(-1);
                }
            }
        }
        gpuErrChk(cudaStreamSynchronize(mStream));

        cudaEvent_t start, stop;
        gpuErrChk(cudaEventCreate(&start));
        gpuErrChk(cudaEventCreate(&stop));

        std::vector<float> times;
        gLogInfo << "Running " << iterations << " iterations ...\\n";
        for (int it = 0; it < iterations; it++)
        {
            gpuErrChk(cudaEventRecord(start, mStream));
            if (mEnableGraph)
            {
                gpuErrChk(cudaGraphLaunch(mExecGraph, mStream));
            }
            else
            {
                bool status = mContext->enqueueV3(mStream);
                if (!status)
                {
                    gLogError << "Enqueue failed\\n";
                    exit(-1);
                }
            }
            gpuErrChk(cudaEventRecord(stop, mStream));
            gpuErrChk(cudaStreamSynchronize(mStream));
            float time;
            gpuErrChk(cudaEventElapsedTime(&time, start, stop));
            times.push_back(time);
        }

        gpuErrChk(cudaMemcpyAsync(
            mHostOutput.data(), mDeviceBuffers[mEnableVariableLen ? kBERT_INPUT_NUM + 1 : kBERT_INPUT_NUM], 
            mOutputSize, cudaMemcpyDeviceToHost, mStream));
        gpuErrChk(cudaStreamSynchronize(mStream));

        float totalTime = std::accumulate(times.begin(), times.end(), 0.0f);
        gLogInfo << "Average time: " << totalTime / iterations << " ms\\n";
        gLogInfo << "Throughput: " << 1000.0f * iterations / totalTime << " inferences/sec\\n";

        gpuErrChk(cudaEventDestroy(start));
        gpuErrChk(cudaEventDestroy(stop));
    }

    ~BertInferenceFixed()
    {
        if (mExecGraph)
        {
            cudaGraphExecDestroy(mExecGraph);
        }
        for (auto buf : mDeviceBuffers)
        {
            cudaFree(buf);
        }
        cudaStreamDestroy(mStream);
    }

private:
    static constexpr int kBERT_INPUT_NUM = 3;
    
    int mSeqLength;
    bool mEnableGraph;
    bool mEnableVariableLen;
    bool mGraphCaptured{false};
    
    TrtUniquePtr<IRuntime> mRuntime;
    TrtUniquePtr<ICudaEngine> mEngine;
    TrtUniquePtr<IExecutionContext> mContext;
    
    cudaStream_t mStream;
    cudaGraphExec_t mExecGraph{nullptr};
    
    std::vector<void*> mDeviceBuffers;
    std::vector<size_t> mInputSizes;
    std::vector<float> mHostOutput;
    std::vector<int> mCuSeqlens;
    std::vector<int> mOutputDims;
    size_t mOutputSize;
    
    // FIX: Store captured tensor addresses for validation
    std::map<std::string, void*> mCapturedAddresses;
};

#endif // INFER_C_BERT_INFER_FIXED_H
