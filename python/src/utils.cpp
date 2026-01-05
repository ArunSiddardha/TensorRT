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

#include "utils.h"
#include <cuda_runtime_api.h>

#if defined(_WIN32)
#if !defined(WIN32_LEAN_AND_MEAN)
#define WIN32_LEAN_AND_MEAN
#endif // defined(WIN32_LEAN_AND_MEAN)
#define NOMINMAX
#include <windows.h>
#else // defined(_WIN32)
#include <dlfcn.h>
#endif // defined(_WIN32)

namespace tensorrt
{
namespace utils
{

void issueDeprecationWarning(char const* useInstead)
{
    std::string msg{"Use " + std::string{useInstead} + " instead."};

    py::gil_scoped_acquire acquire{};
    PyErr_WarnEx(PyExc_DeprecationWarning, msg.c_str(), 1);
}

void* nvdllOpen(char const* libName)
{
    std::ostringstream fullLibName;
#if defined(_WIN32)
    fullLibName << "nv" << libName << ".dll";
    std::string strFullLibName = fullLibName.str();
    return static_cast<void*>(LoadLibraryA(strFullLibName.c_str()));
#else  // defined(_WIN32)
    fullLibName << "lib" << libName << ".so.1";
    std::string strFullLibName = fullLibName.str();
    return dlopen(strFullLibName.c_str(), RTLD_LAZY);
#endif // defined(_WIN32)
}

void dllClose(void* handle)
{
    if (handle)
    {
#if defined(_WIN32)
        FreeLibrary(static_cast<HMODULE>(handle));
#else  // defined(_WIN32)
        dlclose(handle);
#endif // defined(_WIN32)
    }
}

void* dllGetSym(void* handle, char const* name)
{
#if defined(_WIN32)
    return GetProcAddress(static_cast<HMODULE>(handle), name);
#else  // defined(_WIN32)
    return dlsym(handle, name);
#endif // defined(_WIN32)
}

// Returns the size in bytes of the specified data type.
size_t size(nvinfer1::DataType type)
{
    switch (type)
    {
    case nvinfer1::DataType::kFLOAT: return 4;
    case nvinfer1::DataType::kHALF: return 2;
    case nvinfer1::DataType::kINT8: return 1;
    case nvinfer1::DataType::kINT32: return 4;
    case nvinfer1::DataType::kINT64: return 8;
    case nvinfer1::DataType::kBOOL: return 1;
    case nvinfer1::DataType::kUINT8: return 1;
    case nvinfer1::DataType::kFP8: return 1;
    case nvinfer1::DataType::kE8M0: return 1;
    case nvinfer1::DataType::kBF16: return 2;
    case nvinfer1::DataType::kINT4:
    case nvinfer1::DataType::kFP4: break; // TRT-22011 - need to address sub-byte element size
    }
    return -1;
}

std::unique_ptr<py::dtype> nptype(nvinfer1::DataType type)
{
    auto const makeDtype = [](char const* typeStr) { return std::make_unique<py::dtype>(typeStr); };

    switch (type)
    {
    case nvinfer1::DataType::kFLOAT: return makeDtype("f4");
    case nvinfer1::DataType::kHALF: return makeDtype("f2");
    case nvinfer1::DataType::kINT8: return makeDtype("i1");
    case nvinfer1::DataType::kINT32: return makeDtype("i4");
    case nvinfer1::DataType::kINT64: return makeDtype("i8");
    case nvinfer1::DataType::kBOOL: return makeDtype("b1");
    case nvinfer1::DataType::kUINT8: return makeDtype("u1");
    case nvinfer1::DataType::kFP8:
    case nvinfer1::DataType::kBF16:
    case nvinfer1::DataType::kINT4:
    case nvinfer1::DataType::kFP4:
    case nvinfer1::DataType::kE8M0: return nullptr;
    }
    return nullptr;
}

nvinfer1::DataType type(py::dtype const& type)
{
    if (type.is(py::dtype("f4")))
    {
        return nvinfer1::DataType::kFLOAT;
    }
    else if (type.is(py::dtype("f2")))
    {
        return nvinfer1::DataType::kHALF;
    }
    else if (type.is(py::dtype("i8")))
    {
        return nvinfer1::DataType::kINT64;
    }
    else if (type.is(py::dtype("i4")))
    {
        return nvinfer1::DataType::kINT32;
    }
    else if (type.is(py::dtype("i1")))
    {
        return nvinfer1::DataType::kINT8;
    }
    else if (type.is(py::dtype("b1")))
    {
        return nvinfer1::DataType::kBOOL;
    }
    else if (type.is(py::dtype("u1")))
    {
        return nvinfer1::DataType::kUINT8;
    }
    int32_t constexpr kBITS_PER_BYTE{8};
    std::stringstream ss{};
    ss << "[TRT] [E] Could not implicitly convert NumPy data type: " << type.kind()
       << (type.itemsize() * kBITS_PER_BYTE) << " to TensorRT.";
    std::cerr << ss.str() << std::endl;
    PY_ASSERT_VALUE_ERROR(false, ss.str());
    return nvinfer1::DataType::kFLOAT;
}

void throwPyError(PyObject* type, std::string const& message)
{
    PyErr_SetString(type, message.data());
    throw py::error_already_set();
}

std::pair<int, int> getGpuComputeCapability()
{
    int device = 0;
    cudaError_t err = cudaGetDevice(&device);
    if (err != cudaSuccess)
    {
        std::cerr << "[TRT] [W] Failed to get current CUDA device: " << cudaGetErrorString(err) << std::endl;
        return {-1, -1};
    }

    cudaDeviceProp prop;
    err = cudaGetDeviceProperties(&prop, device);
    if (err != cudaSuccess)
    {
        std::cerr << "[TRT] [W] Failed to get device properties: " << cudaGetErrorString(err) << std::endl;
        return {-1, -1};
    }

    return {prop.major, prop.minor};
}

bool isFP8Supported()
{
    auto [major, minor] = getGpuComputeCapability();
    if (major < 0)
    {
        return false;
    }

    // FP8 is supported on:
    // - Hopper (SM 90+)
    // - Ada Lovelace (SM 89)
    // NOT supported on:
    // - Jetson Thor (SM 110) - despite marketing claims
    // - Ampere (SM 80-87)
    // - Other architectures
    
    int computeCapability = major * 10 + minor;
    
    // Ada Lovelace: SM 89
    if (computeCapability == 89)
    {
        return true;
    }
    
    // Hopper and beyond: SM 90+
    // Note: Explicitly exclude SM 110 (Jetson Thor) which doesn't have true FP8 support
    if (major == 9 && minor >= 0)
    {
        return true;
    }
    
    // Blackwell and future architectures (SM 100+) - but exclude Jetson Thor (SM 110)
    if (major >= 10 && computeCapability != 110)
    {
        // Future architectures assumed to support FP8, but Jetson Thor (SM 110) is excluded
        return true;
    }
    
    return false;
}

bool isFP4Supported()
{
    auto [major, minor] = getGpuComputeCapability();
    if (major < 0)
    {
        return false;
    }

    // FP4 support is very limited and experimental
    // Currently not widely supported in hardware
    // Jetson Thor (SM 110) advertises FP4 but doesn't actually support it
    
    // For now, return false for all architectures as FP4 is not production-ready
    // This can be updated when true hardware FP4 support is available
    return false;
}

void validateBuilderFlagsForGpu(nvinfer1::IBuilderConfig const& config, nvinfer1::ILogger& logger)
{
    auto [major, minor] = getGpuComputeCapability();
    if (major < 0)
    {
        // Could not determine GPU capability, skip validation
        return;
    }

    int computeCapability = major * 10 + minor;
    std::string gpuName;
    
    // Get GPU name for better error messages
    int device = 0;
    cudaGetDevice(&device);
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, device) == cudaSuccess)
    {
        gpuName = prop.name;
    }
    else
    {
        gpuName = "Unknown GPU";
    }

    // Check FP8 flag
    bool fp8Requested = config.getFlag(nvinfer1::BuilderFlag::kFP8);
    if (fp8Requested && !isFP8Supported())
    {
        std::ostringstream msg;
        msg << "[TRT] [W] BuilderFlag::FP8 is set, but FP8 is not supported on " << gpuName 
            << " (compute capability " << major << "." << minor << "). "
            << "TensorRT will silently fall back to FP32, which may result in larger engine sizes "
            << "and lower performance than expected.\n"
            << "[TRT] [W] FP8 is supported on:\n"
            << "[TRT] [W]   - NVIDIA Hopper GPUs (SM 90+): H100, H200\n"
            << "[TRT] [W]   - NVIDIA Ada Lovelace GPUs (SM 89): RTX 40 series\n"
            << "[TRT] [W] Consider using BuilderFlag::FP16 or BuilderFlag::INT8 instead for better performance "
            << "on this hardware.";
        
        logger.log(nvinfer1::ILogger::Severity::kWARNING, msg.str().c_str());
    }

    // Check FP4 flag
    bool fp4Requested = config.getFlag(nvinfer1::BuilderFlag::kFP4);
    if (fp4Requested && !isFP4Supported())
    {
        std::ostringstream msg;
        msg << "[TRT] [W] BuilderFlag::FP4 is set, but FP4 is not supported on " << gpuName 
            << " (compute capability " << major << "." << minor << "). "
            << "TensorRT will silently fall back to FP32, which may result in larger engine sizes "
            << "and lower performance than expected.\n"
            << "[TRT] [W] FP4 support is currently experimental and not widely available in hardware.\n"
            << "[TRT] [W] Consider using BuilderFlag::FP16 or BuilderFlag::INT8 instead for better performance.";
        
        logger.log(nvinfer1::ILogger::Severity::kWARNING, msg.str().c_str());
    }

    // Special warning for Jetson Thor (SM 110)
    if (computeCapability == 110 && (fp8Requested || fp4Requested))
    {
        std::ostringstream msg;
        msg << "[TRT] [W] Jetson Thor (SM 110) advertises FP8/FP4 throughput in marketing materials, "
            << "but TensorRT does not currently support true FP8/FP4 acceleration on this platform. "
            << "The engine will use FP32 precision instead. "
            << "For optimal performance on Jetson Thor, use BuilderFlag::FP16 or BuilderFlag::INT8.";
        
        logger.log(nvinfer1::ILogger::Severity::kWARNING, msg.str().c_str());
    }
}

} // namespace utils
} // namespace tensorrt
