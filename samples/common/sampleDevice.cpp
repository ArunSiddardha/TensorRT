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

#include "sampleDevice.h"

#include <iomanip>

namespace sample
{

// Construct GPU UUID string in the same format as nvidia-smi does.
std::string getUuidString(cudaUUID_t uuid)
{
    constexpr int32_t kUUID_SIZE = sizeof(cudaUUID_t);
    static_assert(kUUID_SIZE == 16, "Unexpected size for cudaUUID_t!");

    std::ostringstream ss;
    std::vector<int32_t> const splits = {0, 4, 6, 8, 10, kUUID_SIZE};

    ss << "GPU" << std::hex << std::setfill('0');
    for (int32_t splitIdx = 0; splitIdx < static_cast<int32_t>(splits.size()) - 1; ++splitIdx)
    {
        ss << "-";
        for (int32_t byteIdx = splits[splitIdx]; byteIdx < splits[splitIdx + 1]; ++byteIdx)
        {
            ss << std::setw(2) << +static_cast<uint8_t>(uuid.bytes[byteIdx]);
        }
    }
    return ss.str();
}

void setCudaDevice(int32_t device, std::ostream& os)
{
    os << "=== Device Information ===" << std::endl;

    // Check CUDA driver and runtime version compatibility before proceeding
    int32_t driverVersion{-1};
    int32_t runtimeVersion{-1};
    
    cudaError_t driverStatus = cudaDriverGetVersion(&driverVersion);
    cudaError_t runtimeStatus = cudaRuntimeGetVersion(&runtimeVersion);
    
    if (driverStatus != cudaSuccess || runtimeStatus != cudaSuccess)
    {
        os << "Warning: Unable to query CUDA version information" << std::endl;
        if (driverStatus != cudaSuccess)
        {
            os << "  Driver version query failed: " << cudaGetErrorString(driverStatus) << std::endl;
        }
        if (runtimeStatus != cudaSuccess)
        {
            os << "  Runtime version query failed: " << cudaGetErrorString(runtimeStatus) << std::endl;
        }
    }
    else
    {
        os << "CUDA Driver Version: " << driverVersion / 1000 << "." << (driverVersion % 100) / 10 << std::endl;
        os << "CUDA Runtime Version: " << runtimeVersion / 1000 << "." << (runtimeVersion % 100) / 10 << std::endl;
        
        // Check if driver version is sufficient for runtime version
        // CUDA driver is backward compatible, so driver >= runtime is required
        if (driverVersion < runtimeVersion)
        {
            os << std::endl;
            os << "ERROR: CUDA Driver version (" << driverVersion / 1000 << "." << (driverVersion % 100) / 10 
               << ") is insufficient for CUDA Runtime version (" << runtimeVersion / 1000 << "." << (runtimeVersion % 100) / 10 << ")" << std::endl;
            os << "Please update your NVIDIA driver to version " << runtimeVersion / 1000 << "." << (runtimeVersion % 100) / 10 
               << " or higher." << std::endl;
            os << "Visit https://www.nvidia.com/Download/index.aspx to download the latest driver." << std::endl;
            exit(EXIT_FAILURE);
        }
        else if (driverVersion > runtimeVersion)
        {
            os << "Note: CUDA Driver version is newer than Runtime version. This is supported through backward compatibility." << std::endl;
        }
        os << std::endl;
    }

    // Get the number of visible GPUs.
    int32_t nbDevices{-1};
    CHECK(cudaGetDeviceCount(&nbDevices));

    if (nbDevices <= 0)
    {
        os << "Cannot find any available devices (GPUs)!" << std::endl;
        exit(EXIT_FAILURE);
    }

    // Print out the GPU name and PCIe bus ID of each GPU.
    os << "Available Devices: " << std::endl;
    cudaDeviceProp properties;
    for (int32_t deviceIdx = 0; deviceIdx < nbDevices; ++deviceIdx)
    {
        cudaDeviceProp tempProperties;
        CHECK(cudaGetDeviceProperties(&tempProperties, deviceIdx));

        // clang-format off
        os << "  Device " << deviceIdx << ": \"" << tempProperties.name << "\" UUID: "
           << getUuidString(tempProperties.uuid) << std::endl;
        // clang-format on

        // Record the properties of the desired GPU.
        if (deviceIdx == device)
        {
            properties = tempProperties;
        }
    }

    // Exit with error if the requested device ID does not exist.
    if (device < 0 || device >= nbDevices)
    {
        os << "Cannot find device ID " << device << "!" << std::endl;
        exit(EXIT_FAILURE);
    }

    // Set to the corresponding GPU.
    CHECK(cudaSetDevice(device));

    // clang-format off
    os << "Selected Device: "      << properties.name                                               << std::endl;
    os << "Selected Device ID: "   << device                                                        << std::endl;
    os << "Selected Device UUID: " << getUuidString(properties.uuid)                                << std::endl;
    os << "Compute Capability: "   << properties.major << "." << properties.minor                   << std::endl;
    os << "SMs: "                  << properties.multiProcessorCount                                << std::endl;
    os << "Device Global Memory: " << (properties.totalGlobalMem >> 20) << " MiB"                   << std::endl;
    os << "Shared Memory per SM: " << (properties.sharedMemPerMultiprocessor >> 10) << " KiB"       << std::endl;
    os << "Memory Bus Width: "     << properties.memoryBusWidth << " bits"
                        << " (ECC " << (properties.ECCEnabled != 0 ? "enabled" : "disabled") << ")" << std::endl;
    int32_t clockRate = 0;
    int32_t memoryClockRate = 0;
    CHECK(cudaDeviceGetAttribute(&clockRate, cudaDevAttrClockRate, device));
    CHECK(cudaDeviceGetAttribute(&memoryClockRate, cudaDevAttrMemoryClockRate, device));
    os << "Application Compute Clock Rate: "   << clockRate / 1000000.0F << " GHz"       << std::endl;
    os << "Application Memory Clock Rate: "    << memoryClockRate / 1000000.0F << " GHz" << std::endl;
    os << std::endl;
    os << "Note: The application clock rates do not reflect the actual clock rates that the GPU is "
                                                                         << "currently running at." << std::endl;
    // clang-format on
}

int32_t getCudaDriverVersion()
{
    int32_t version{-1};
    CHECK(cudaDriverGetVersion(&version));
    return version;
}

int32_t getCudaRuntimeVersion()
{
    int32_t version{-1};
    CHECK(cudaRuntimeGetVersion(&version));
    return version;
}

void checkCudaVersionCompatibility(std::ostream& os)
{
    int32_t driverVersion{-1};
    int32_t runtimeVersion{-1};
    
    cudaError_t driverStatus = cudaDriverGetVersion(&driverVersion);
    cudaError_t runtimeStatus = cudaRuntimeGetVersion(&runtimeVersion);
    
    os << "=== CUDA Version Compatibility Check ===" << std::endl;
    
    if (driverStatus != cudaSuccess)
    {
        os << "ERROR: Failed to query CUDA driver version: " << cudaGetErrorString(driverStatus) << std::endl;
        os << "This usually indicates:" << std::endl;
        os << "  1. NVIDIA driver is not properly installed" << std::endl;
        os << "  2. NVIDIA driver is too old for this CUDA runtime" << std::endl;
        os << "  3. GPU device is not accessible" << std::endl;
        os << std::endl;
        os << "Troubleshooting steps:" << std::endl;
        os << "  - Run 'nvidia-smi' to check if the driver is working" << std::endl;
        os << "  - Update your NVIDIA driver from https://www.nvidia.com/Download/index.aspx" << std::endl;
        os << "  - Check CUDA installation: https://docs.nvidia.com/cuda/cuda-installation-guide-linux/" << std::endl;
        return;
    }
    
    if (runtimeStatus != cudaSuccess)
    {
        os << "ERROR: Failed to query CUDA runtime version: " << cudaGetErrorString(runtimeStatus) << std::endl;
        return;
    }
    
    os << "CUDA Driver Version: " << driverVersion / 1000 << "." << (driverVersion % 100) / 10 
       << " (API version " << driverVersion << ")" << std::endl;
    os << "CUDA Runtime Version: " << runtimeVersion / 1000 << "." << (runtimeVersion % 100) / 10 
       << " (API version " << runtimeVersion << ")" << std::endl;
    
    if (driverVersion < runtimeVersion)
    {
        os << std::endl;
        os << "COMPATIBILITY ERROR: CUDA Driver version is insufficient for CUDA Runtime version" << std::endl;
        os << "  Required: Driver >= " << runtimeVersion / 1000 << "." << (runtimeVersion % 100) / 10 << std::endl;
        os << "  Current:  Driver = " << driverVersion / 1000 << "." << (driverVersion % 100) / 10 << std::endl;
        os << std::endl;
        os << "Solution: Update your NVIDIA driver to version " << runtimeVersion / 1000 << "." << (runtimeVersion % 100) / 10 
           << " or higher" << std::endl;
        os << "Download from: https://www.nvidia.com/Download/index.aspx" << std::endl;
    }
    else if (driverVersion > runtimeVersion)
    {
        os << "Status: COMPATIBLE (Driver is newer than Runtime - backward compatibility supported)" << std::endl;
    }
    else
    {
        os << "Status: COMPATIBLE (Driver and Runtime versions match)" << std::endl;
    }
    os << std::endl;
}

} // namespace sample
