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

#include "gridSampleKernel.h"
#include <cuda_fp16.h>

namespace nvinfer1
{
namespace plugin
{

template <typename T>
__device__ __forceinline__ T clip(T value, T minVal, T maxVal)
{
    return max(minVal, min(value, maxVal));
}

template <typename T>
__device__ __forceinline__ T reflect(T x, T xMax)
{
    T xReflect = fabs(x);
    T xMax2 = xMax * 2;
    xReflect = fmod(xReflect, xMax2);
    if (xReflect >= xMax)
    {
        xReflect = xMax2 - xReflect;
    }
    return xReflect;
}

template <typename T>
__device__ T gridSampleGetValue(T const* input, int32_t n, int32_t c, int32_t h, int32_t w, int32_t H, int32_t W,
    int32_t C, int32_t paddingMode)
{
    // Handle out of bounds
    if (h < 0 || h >= H || w < 0 || w >= W)
    {
        if (paddingMode == 0) // zeros
        {
            return static_cast<T>(0);
        }
        else if (paddingMode == 1) // border/clamp
        {
            h = clip(h, 0, H - 1);
            w = clip(w, 0, W - 1);
        }
        else if (paddingMode == 2) // reflection
        {
            h = static_cast<int32_t>(reflect(static_cast<float>(h), static_cast<float>(H)));
            w = static_cast<int32_t>(reflect(static_cast<float>(w), static_cast<float>(W)));
        }
    }

    int32_t index = ((n * C + c) * H + h) * W + w;
    return input[index];
}

template <typename T>
__global__ void gridSampleKernel(T const* input, T const* grid, T* output, int32_t N, int32_t C, int32_t H_in,
    int32_t W_in, int32_t H_out, int32_t W_out, int32_t interpolationMode, int32_t paddingMode, bool alignCorners)
{
    int32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t totalThreads = N * C * H_out * W_out;

    if (index >= totalThreads)
        return;

    // Compute indices
    int32_t w_out = index % W_out;
    int32_t h_out = (index / W_out) % H_out;
    int32_t c = (index / (W_out * H_out)) % C;
    int32_t n = index / (C * W_out * H_out);

    // Get grid values
    int32_t gridIndex = ((n * H_out + h_out) * W_out + w_out) * 2;
    float x = static_cast<float>(grid[gridIndex]);
    float y = static_cast<float>(grid[gridIndex + 1]);

    // Unnormalize coordinates
    float ix, iy;
    if (alignCorners)
    {
        ix = ((x + 1.f) / 2.f) * (W_in - 1);
        iy = ((y + 1.f) / 2.f) * (H_in - 1);
    }
    else
    {
        ix = ((x + 1.f) * W_in - 1) / 2.f;
        iy = ((y + 1.f) * H_in - 1) / 2.f;
    }

    T value = static_cast<T>(0);

    if (interpolationMode == 0) // bilinear
    {
        int32_t ix_nw = static_cast<int32_t>(floor(ix));
        int32_t iy_nw = static_cast<int32_t>(floor(iy));
        int32_t ix_ne = ix_nw + 1;
        int32_t iy_ne = iy_nw;
        int32_t ix_sw = ix_nw;
        int32_t iy_sw = iy_nw + 1;
        int32_t ix_se = ix_nw + 1;
        int32_t iy_se = iy_nw + 1;

        float nw_weight = (ix_se - ix) * (iy_se - iy);
        float ne_weight = (ix - ix_sw) * (iy_sw - iy);
        float sw_weight = (ix_ne - ix) * (iy - iy_ne);
        float se_weight = (ix - ix_nw) * (iy - iy_nw);

        T nw_val = gridSampleGetValue(input, n, c, iy_nw, ix_nw, H_in, W_in, C, paddingMode);
        T ne_val = gridSampleGetValue(input, n, c, iy_ne, ix_ne, H_in, W_in, C, paddingMode);
        T sw_val = gridSampleGetValue(input, n, c, iy_sw, ix_sw, H_in, W_in, C, paddingMode);
        T se_val = gridSampleGetValue(input, n, c, iy_se, ix_se, H_in, W_in, C, paddingMode);

        value = static_cast<T>(nw_weight * static_cast<float>(nw_val) + ne_weight * static_cast<float>(ne_val)
            + sw_weight * static_cast<float>(sw_val) + se_weight * static_cast<float>(se_val));
    }
    else if (interpolationMode == 1) // nearest
    {
        int32_t ix_nearest = static_cast<int32_t>(round(ix));
        int32_t iy_nearest = static_cast<int32_t>(round(iy));
        value = gridSampleGetValue(input, n, c, iy_nearest, ix_nearest, H_in, W_in, C, paddingMode);
    }

    output[index] = value;
}

// Explicit template instantiation for float
template __global__ void gridSampleKernel<float>(float const* input, float const* grid, float* output, int32_t N,
    int32_t C, int32_t H_in, int32_t W_in, int32_t H_out, int32_t W_out, int32_t interpolationMode,
    int32_t paddingMode, bool alignCorners);

// Explicit template instantiation for half
template __global__ void gridSampleKernel<__half>(__half const* input, __half const* grid, __half* output, int32_t N,
    int32_t C, int32_t H_in, int32_t W_in, int32_t H_out, int32_t W_out, int32_t interpolationMode,
    int32_t paddingMode, bool alignCorners);

cudaError_t gridSampleInference(cudaStream_t stream, int32_t N, int32_t C, int32_t H_in, int32_t W_in, int32_t H_out,
    int32_t W_out, void const* input, void const* grid, void* output, int32_t interpolationMode, int32_t paddingMode,
    bool alignCorners, DataType dataType)
{
    int32_t totalThreads = N * C * H_out * W_out;
    int32_t blockSize = 256;
    int32_t gridSize = (totalThreads + blockSize - 1) / blockSize;

    if (dataType == DataType::kFLOAT)
    {
        gridSampleKernel<float><<<gridSize, blockSize, 0, stream>>>(static_cast<float const*>(input),
            static_cast<float const*>(grid), static_cast<float*>(output), N, C, H_in, W_in, H_out, W_out,
            interpolationMode, paddingMode, alignCorners);
    }
    else if (dataType == DataType::kHALF)
    {
        gridSampleKernel<__half><<<gridSize, blockSize, 0, stream>>>(static_cast<__half const*>(input),
            static_cast<__half const*>(grid), static_cast<__half*>(output), N, C, H_in, W_in, H_out, W_out,
            interpolationMode, paddingMode, alignCorners);
    }

    return cudaGetLastError();
}

} // namespace plugin
} // namespace nvinfer1
