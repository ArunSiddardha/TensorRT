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

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>

// Warp-level reduction for sum
template <typename T>
__device__ __forceinline__ T warpReduceSum(T val)
{
    for (int offset = 16; offset > 0; offset /= 2)
    {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

// Block-level reduction for sum
template <typename T>
__device__ __forceinline__ T blockReduceSum(T val)
{
    static __shared__ T shared[32];
    int lane = threadIdx.x % 32;
    int wid = threadIdx.x / 32;

    val = warpReduceSum(val);

    if (lane == 0)
    {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < blockDim.x / 32) ? shared[lane] : T(0);
    if (wid == 0)
    {
        val = warpReduceSum(val);
    }

    return val;
}

// CUDA kernel for layer normalization (float)
__global__ void layerNormKernelFloat(
    float const* input,
    float const* scale,
    float const* bias,
    float* output,
    int32_t const outerSize,
    int32_t const normSize,
    float const epsilon)
{
    int32_t const idx = blockIdx.x;
    if (idx >= outerSize)
    {
        return;
    }

    float const* inputPtr = input + idx * normSize;
    float* outputPtr = output + idx * normSize;

    // Calculate mean
    float sum = 0.0f;
    for (int32_t i = threadIdx.x; i < normSize; i += blockDim.x)
    {
        sum += inputPtr[i];
    }
    sum = blockReduceSum(sum);
    __shared__ float meanShared;
    if (threadIdx.x == 0)
    {
        meanShared = sum / normSize;
    }
    __syncthreads();
    float const mean = meanShared;

    // Calculate variance
    float varSum = 0.0f;
    for (int32_t i = threadIdx.x; i < normSize; i += blockDim.x)
    {
        float const diff = inputPtr[i] - mean;
        varSum += diff * diff;
    }
    varSum = blockReduceSum(varSum);
    __shared__ float invStdDevShared;
    if (threadIdx.x == 0)
    {
        float const variance = varSum / normSize;
        invStdDevShared = rsqrtf(variance + epsilon);
    }
    __syncthreads();
    float const invStdDev = invStdDevShared;

    // Normalize and apply scale/bias
    for (int32_t i = threadIdx.x; i < normSize; i += blockDim.x)
    {
        float const normalized = (inputPtr[i] - mean) * invStdDev;
        float const scaled = normalized * scale[i];
        outputPtr[i] = scaled + bias[i];
    }
}

// CUDA kernel for layer normalization (half)
__global__ void layerNormKernelHalf(
    __half const* input,
    __half const* scale,
    __half const* bias,
    __half* output,
    int32_t const outerSize,
    int32_t const normSize,
    float const epsilon)
{
    int32_t const idx = blockIdx.x;
    if (idx >= outerSize)
    {
        return;
    }

    __half const* inputPtr = input + idx * normSize;
    __half* outputPtr = output + idx * normSize;

    // Calculate mean (in float for better precision)
    float sum = 0.0f;
    for (int32_t i = threadIdx.x; i < normSize; i += blockDim.x)
    {
        sum += __half2float(inputPtr[i]);
    }
    sum = blockReduceSum(sum);
    __shared__ float meanShared;
    if (threadIdx.x == 0)
    {
        meanShared = sum / normSize;
    }
    __syncthreads();
    float const mean = meanShared;

    // Calculate variance
    float varSum = 0.0f;
    for (int32_t i = threadIdx.x; i < normSize; i += blockDim.x)
    {
        float const diff = __half2float(inputPtr[i]) - mean;
        varSum += diff * diff;
    }
    varSum = blockReduceSum(varSum);
    __shared__ float invStdDevShared;
    if (threadIdx.x == 0)
    {
        float const variance = varSum / normSize;
        invStdDevShared = rsqrtf(variance + epsilon);
    }
    __syncthreads();
    float const invStdDev = invStdDevShared;

    // Normalize and apply scale/bias
    for (int32_t i = threadIdx.x; i < normSize; i += blockDim.x)
    {
        float const normalized = (__half2float(inputPtr[i]) - mean) * invStdDev;
        float const scaled = normalized * __half2float(scale[i]);
        float const biased = scaled + __half2float(bias[i]);
        outputPtr[i] = __float2half(biased);
    }
}

// Host function to launch the kernel
extern "C" int32_t layerNormalizationInference(
    void const* input,
    void const* scale,
    void const* bias,
    void* output,
    int32_t const outerSize,
    int32_t const normSize,
    float const epsilon,
    cudaStream_t stream,
    int32_t const dataType)
{
    // Use 256 threads per block for good occupancy
    int32_t const threadsPerBlock = 256;
    int32_t const numBlocks = outerSize;

    if (dataType == 0) // kFLOAT
    {
        layerNormKernelFloat<<<numBlocks, threadsPerBlock, 0, stream>>>(
            static_cast<float const*>(input),
            static_cast<float const*>(scale),
            static_cast<float const*>(bias),
            static_cast<float*>(output),
            outerSize,
            normSize,
            epsilon);
    }
    else if (dataType == 1) // kHALF
    {
        layerNormKernelHalf<<<numBlocks, threadsPerBlock, 0, stream>>>(
            static_cast<__half const*>(input),
            static_cast<__half const*>(scale),
            static_cast<__half const*>(bias),
            static_cast<__half*>(output),
            outerSize,
            normSize,
            epsilon);
    }
    else
    {
        return -1;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        return -1;
    }

    return 0;
}
