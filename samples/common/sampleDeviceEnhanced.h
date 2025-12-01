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

#ifndef TENSORRT_SAMPLE_DEVICE_ENHANCED_H
#define TENSORRT_SAMPLE_DEVICE_ENHANCED_H

#include "sampleDevice.h"
#include <map>
#include <string>

namespace sample
{

//!
//! \\class TrtCudaGraphEnhanced
//! \\brief Enhanced CUDA graph manager with tensor address validation
//!
//! This class extends CUDA graph functionality to handle the issue where
//! tensor addresses change between graph captures, causing stale data to be
//! used in inference. This is critical for Triton Inference Server deployments
//! with dynamic batching and alternating request patterns.
//!
//! Key features:
//! - Stores and validates tensor addresses before graph launch
//! - Detects when addresses have changed and graph needs recapture
//! - Provides mechanisms to reset and recapture graphs safely
//!
//! Usage pattern:
//! 1. Store tensor addresses before capture: storeTensorAddresses()
//! 2. Begin capture: beginCapture()
//! 3. Execute inference: context->enqueueV3()
//! 4. End capture: endCapture()
//! 5. Before each launch: validateTensorAddresses() or use launchWithValidation()
//! 6. If validation fails: reset() and recapture
//!
class TrtCudaGraphEnhanced
{
public:
    explicit TrtCudaGraphEnhanced() = default;

    TrtCudaGraphEnhanced(const TrtCudaGraphEnhanced&) = delete;
    TrtCudaGraphEnhanced& operator=(const TrtCudaGraphEnhanced&) = delete;
    TrtCudaGraphEnhanced(TrtCudaGraphEnhanced&&) = delete;
    TrtCudaGraphEnhanced& operator=(TrtCudaGraphEnhanced&&) = delete;

    ~TrtCudaGraphEnhanced()
    {
        if (mGraphExec)
        {
            cudaGraphExecDestroy(mGraphExec);
        }
    }

    //!
    //! \\brief Begin capturing a CUDA graph
    //!
    void beginCapture(TrtCudaStream& stream)
    {
        CHECK(cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeThreadLocal));
    }

    //!
    //! \\brief Launch the CUDA graph
    //!
    //! \\param stream The CUDA stream to launch on
    //! \\return True if launch succeeded, false otherwise
    //!
    bool launch(TrtCudaStream& stream)
    {
        return cudaGraphLaunch(mGraphExec, stream.get()) == cudaSuccess;
    }

    //!
    //! \\brief Launch the CUDA graph with automatic address validation
    //!
    //! This method validates that current tensor addresses match the captured
    //! addresses before launching. If addresses have changed, returns false
    //! to indicate the graph needs to be recaptured.
    //!
    //! \\param stream The CUDA stream to launch on
    //! \\param currentAddresses Map of current tensor names to addresses
    //! \\return True if launch succeeded with valid addresses, false if recapture needed
    //!
    bool launchWithValidation(TrtCudaStream& stream, const std::map<std::string, void*>& currentAddresses)
    {
        if (!validateTensorAddresses(currentAddresses))
        {
            gLogWarning << "Tensor addresses have changed since graph capture. "
                       << "Graph needs to be recaptured to avoid stale data." << std::endl;
            return false;
        }
        return launch(stream);
    }

    //!
    //! \\brief Store tensor addresses that will be captured in the graph
    //!
    //! Call this BEFORE beginCapture() to record which addresses are being
    //! captured. These will be validated before each launch.
    //!
    //! \\param addresses Map of tensor names to device memory addresses
    //!
    void storeTensorAddresses(const std::map<std::string, void*>& addresses)
    {
        mCapturedAddresses = addresses;
        gLogVerbose << "Stored " << addresses.size() << " tensor addresses for CUDA graph" << std::endl;
    }

    //!
    //! \\brief Validate that current addresses match captured addresses
    //!
    //! This is the critical function that prevents the stale data bug.
    //! It checks if any tensor addresses have changed since graph capture.
    //!
    //! \\param currentAddresses Map of tensor names to current addresses
    //! \\return True if all addresses match, false if any have changed
    //!
    bool validateTensorAddresses(const std::map<std::string, void*>& currentAddresses) const
    {
        if (mCapturedAddresses.empty())
        {
            gLogVerbose << "No captured addresses to validate" << std::endl;
            return true;
        }

        bool allMatch = true;
        for (const auto& entry : currentAddresses)
        {
            auto it = mCapturedAddresses.find(entry.first);
            if (it != mCapturedAddresses.end())
            {
                if (it->second != entry.second)
                {
                    gLogWarning << "Address mismatch for tensor '" << entry.first << "': "
                               << "captured=" << it->second << ", current=" << entry.second << std::endl;
                    allMatch = false;
                }
            }
        }
        return allMatch;
    }

    //!
    //! \\brief Check if a graph has been captured
    //!
    bool isCaptured() const
    {
        return mGraphExec != nullptr;
    }

    //!
    //! \\brief Reset the graph to allow recapture
    //!
    //! Call this when tensor addresses have changed and the graph needs
    //! to be recaptured with new addresses.
    //!
    void reset()
    {
        if (mGraphExec)
        {
            cudaGraphExecDestroy(mGraphExec);
            mGraphExec = nullptr;
        }
        mCapturedAddresses.clear();
        gLogVerbose << "CUDA graph reset for recapture" << std::endl;
    }

    //!
    //! \\brief End graph capture and instantiate the graph
    //!
    void endCapture(TrtCudaStream& stream)
    {
        CHECK(cudaStreamEndCapture(stream.get(), &mGraph));
        CHECK(cudaGraphInstantiate(&mGraphExec, mGraph, nullptr, nullptr, 0));
        CHECK(cudaGraphDestroy(mGraph));
        gLogVerbose << "CUDA graph captured and instantiated successfully" << std::endl;
    }

    //!
    //! \\brief Handle capture errors gracefully
    //!
    void endCaptureOnError(TrtCudaStream& stream)
    {
        const auto ret = cudaStreamEndCapture(stream.get(), &mGraph);
        if (ret == cudaErrorStreamCaptureInvalidated)
        {
            assert(mGraph == nullptr);
        }
        else
        {
            CHECK(ret);
            assert(mGraph != nullptr);
            CHECK(cudaGraphDestroy(mGraph));
            mGraph = nullptr;
        }
        cudaGetLastError();
        gLogWarning << "CUDA graph capture failed" << std::endl;
    }

private:
    cudaGraph_t mGraph{};
    cudaGraphExec_t mGraphExec{};
    std::map<std::string, void*> mCapturedAddresses{};
};

} // namespace sample

#endif // TENSORRT_SAMPLE_DEVICE_ENHANCED_H
