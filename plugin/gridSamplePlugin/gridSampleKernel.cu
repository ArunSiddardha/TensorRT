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
__device__ __forceinline__ T gridSampleComputeSourceIndex(
    T coord, int32_t size, GridSamplePaddingMode paddingMode, bool alignCorners)
{
    // Unnormalize coord from [-1, 1] to [0, size - 1] or [0, size]
    if (alignCorners)
    {
        coord = ((coord + 1.f) / 2.f) * (size - 1);
    }
    else
    {
        coord = ((coord + 1.f) * size - 1) / 2.f;
    }
    return coord;
}

template <typename T>
__device__ __forceinline__ T gridSampleGetValueBounded(
    T const* data, int32_t x, int32_t y, int32_t width, int32_t height, GridSamplePaddingMode paddingMode)
{
    // Handle out-of-bounds coordinates based on padding mode
    if (paddingMode == GridSamplePaddingMode::kBORDER)
    {
        // Clamp to border
        x = max(0, min(x, width - 1));
        y = max(0, min(y, height - 1));
    }
    else if (paddingMode == GridSamplePaddingMode::kREFLECTION)
    {
        // Reflect at boundaries
        if (x < 0)
            x = -x;
        if (x >= width)
            x = 2 * width - x - 2;
        if (y < 0)
            y = -y;
        if (y >= height)
            y = 2 * height - y - 2;
        
        // Clamp after reflection
        x = max(0, min(x, width - 1));
        y = max(0, min(y, height - 1));
    }
    else // kZEROS
    {
        // Return 0 for out-of-bounds
        if (x < 0 || x >= width || y < 0 || y >= height)
        {
            return static_cast<T>(0);
        }
    }
    
    return data[y * width + x];
}

template <typename T>
__device__ __forceinline__ T cubicInterpolate(T p0, T p1, T p2, T p3, T x)
{
    return p1 + static_cast<T>(0.5) * x * (p2 - p0 + x * (static_cast<T>(2.0) * p0 - static_cast<T>(5.0) * p1 + static_cast<T>(4.0) * p2 - p3 + x * (static_cast<T>(3.0) * (p1 - p2) + p3 - p0)));
}

template <typename T>
__global__ void gridSampleKernelImpl(
    int32_t nthreads,
    int32_t channels,
    int32_t inputHeight,
    int32_t inputWidth,
    int32_t outputHeight,
    int32_t outputWidth,
    T const* input,
    T const* grid,
    T* output,
    GridSampleInterpolationMode interpolationMode,
    GridSamplePaddingMode paddingMode,
    bool alignCorners)
{
    int32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= nthreads)
        return;

    // Calculate indices
    int32_t w = index % outputWidth;
    int32_t h = (index / outputWidth) % outputHeight;
    int32_t c = (index / (outputWidth * outputHeight)) % channels;
    int32_t n = index / (outputWidth * outputHeight * channels);

    // Input and grid offsets
    int32_t inputOffset = n * channels * inputHeight * inputWidth + c * inputHeight * inputWidth;
    int32_t gridOffset = n * outputHeight * outputWidth * 2;

    // Get grid coordinates
    int32_t gridIdx = gridOffset + h * outputWidth * 2 + w * 2;
    T x = grid[gridIdx];
    T y = grid[gridIdx + 1];

    // Compute source coordinates
    T srcX = gridSampleComputeSourceIndex(x, inputWidth, paddingMode, alignCorners);
    T srcY = gridSampleComputeSourceIndex(y, inputHeight, paddingMode, alignCorners);

    T outputValue = static_cast<T>(0);

    if (interpolationMode == GridSampleInterpolationMode::kNEAREST)
    {
        // Nearest neighbor interpolation
        int32_t nearestX = static_cast<int32_t>(roundf(static_cast<float>(srcX)));
        int32_t nearestY = static_cast<int32_t>(roundf(static_cast<float>(srcY)));
        outputValue = gridSampleGetValueBounded(input + inputOffset, nearestX, nearestY, inputWidth, inputHeight, paddingMode);
    }
    else if (interpolationMode == GridSampleInterpolationMode::kBILINEAR)
    {
        // Bilinear interpolation
        int32_t x0 = static_cast<int32_t>(floorf(static_cast<float>(srcX)));
        int32_t x1 = x0 + 1;
        int32_t y0 = static_cast<int32_t>(floorf(static_cast<float>(srcY)));
        int32_t y1 = y0 + 1;

        T wx1 = srcX - static_cast<T>(x0);
        T wx0 = static_cast<T>(1) - wx1;
        T wy1 = srcY - static_cast<T>(y0);
        T wy0 = static_cast<T>(1) - wy1;

        T v00 = gridSampleGetValueBounded(input + inputOffset, x0, y0, inputWidth, inputHeight, paddingMode);
        T v01 = gridSampleGetValueBounded(input + inputOffset, x1, y0, inputWidth, inputHeight, paddingMode);
        T v10 = gridSampleGetValueBounded(input + inputOffset, x0, y1, inputWidth, inputHeight, paddingMode);
        T v11 = gridSampleGetValueBounded(input + inputOffset, x1, y1, inputWidth, inputHeight, paddingMode);

        outputValue = wy0 * (wx0 * v00 + wx1 * v01) + wy1 * (wx0 * v10 + wx1 * v11);
    }
    else if (interpolationMode == GridSampleInterpolationMode::kBICUBIC)
    {
        // Bicubic interpolation
        int32_t x1 = static_cast<int32_t>(floorf(static_cast<float>(srcX)));
        int32_t y1 = static_cast<int32_t>(floorf(static_cast<float>(srcY)));
        
        T dx = srcX - static_cast<T>(x1);
        T dy = srcY - static_cast<T>(y1);

        T coeffsY[4];
        for (int32_t i = 0; i < 4; ++i)
        {
            int32_t yy = y1 - 1 + i;
            T coeffsX[4];
            for (int32_t j = 0; j < 4; ++j)
            {
                int32_t xx = x1 - 1 + j;
                coeffsX[j] = gridSampleGetValueBounded(input + inputOffset, xx, yy, inputWidth, inputHeight, paddingMode);
            }
            coeffsY[i] = cubicInterpolate(coeffsX[0], coeffsX[1], coeffsX[2], coeffsX[3], dx);
        }
        outputValue = cubicInterpolate(coeffsY[0], coeffsY[1], coeffsY[2], coeffsY[3], dy);
    }

    output[index] = outputValue;
}

// FP16 specialization helpers
__device__ __forceinline__ float half2float(__half h)
{
    return __half2float(h);
}

__device__ __forceinline__ __half float2half(float f)
{
    return __float2half(f);
}

// FP16 kernel specialization
template <>
__global__ void gridSampleKernelImpl<__half>(
    int32_t nthreads,
    int32_t channels,
    int32_t inputHeight,
    int32_t inputWidth,
    int32_t outputHeight,
    int32_t outputWidth,
    __half const* input,
    __half const* grid,
    __half* output,
    GridSampleInterpolationMode interpolationMode,
    GridSamplePaddingMode paddingMode,
    bool alignCorners)
{
    int32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= nthreads)
        return;

    // Calculate indices
    int32_t w = index % outputWidth;
    int32_t h = (index / outputWidth) % outputHeight;
    int32_t c = (index / (outputWidth * outputHeight)) % channels;
    int32_t n = index / (outputWidth * outputHeight * channels);

    // Input and grid offsets
    int32_t inputOffset = n * channels * inputHeight * inputWidth + c * inputHeight * inputWidth;
    int32_t gridOffset = n * outputHeight * outputWidth * 2;

    // Get grid coordinates (convert to float for computation)
    int32_t gridIdx = gridOffset + h * outputWidth * 2 + w * 2;
    float x = half2float(grid[gridIdx]);
    float y = half2float(grid[gridIdx + 1]);

    // Compute source coordinates
    float srcX = gridSampleComputeSourceIndex(x, inputWidth, paddingMode, alignCorners);
    float srcY = gridSampleComputeSourceIndex(y, inputHeight, paddingMode, alignCorners);

    float outputValue = 0.0f;

    if (interpolationMode == GridSampleInterpolationMode::kNEAREST)
    {
        int32_t nearestX = static_cast<int32_t>(roundf(srcX));
        int32_t nearestY = static_cast<int32_t>(roundf(srcY));
        
        // Get value with bounds checking
        if (paddingMode == GridSamplePaddingMode::kZEROS)
        {
            if (nearestX >= 0 && nearestX < inputWidth && nearestY >= 0 && nearestY < inputHeight)
            {
                outputValue = half2float(input[inputOffset + nearestY * inputWidth + nearestX]);
            }
        }
        else
        {
            nearestX = max(0, min(nearestX, inputWidth - 1));
            nearestY = max(0, min(nearestY, inputHeight - 1));
            outputValue = half2float(input[inputOffset + nearestY * inputWidth + nearestX]);
        }
    }
    else if (interpolationMode == GridSampleInterpolationMode::kBILINEAR)
    {
        int32_t x0 = static_cast<int32_t>(floorf(srcX));
        int32_t x1 = x0 + 1;
        int32_t y0 = static_cast<int32_t>(floorf(srcY));
        int32_t y1 = y0 + 1;

        float wx1 = srcX - static_cast<float>(x0);
        float wx0 = 1.0f - wx1;
        float wy1 = srcY - static_cast<float>(y0);
        float wy0 = 1.0f - wy1;

        auto getValue = [&](int32_t xx, int32_t yy) -> float {
            if (paddingMode == GridSamplePaddingMode::kZEROS)
            {
                if (xx < 0 || xx >= inputWidth || yy < 0 || yy >= inputHeight)
                    return 0.0f;
            }
            else
            {
                xx = max(0, min(xx, inputWidth - 1));
                yy = max(0, min(yy, inputHeight - 1));
            }
            return half2float(input[inputOffset + yy * inputWidth + xx]);
        };

        float v00 = getValue(x0, y0);
        float v01 = getValue(x1, y0);
        float v10 = getValue(x0, y1);
        float v11 = getValue(x1, y1);

        outputValue = wy0 * (wx0 * v00 + wx1 * v01) + wy1 * (wx0 * v10 + wx1 * v11);
    }

    output[index] = float2half(outputValue);
}

template <typename T>
int32_t gridSampleKernel(
    cudaStream_t stream,
    int32_t batch,
    int32_t channels,
    int32_t inputHeight,
    int32_t inputWidth,
    int32_t outputHeight,
    int32_t outputWidth,
    T const* input,
    T const* grid,
    T* output,
    GridSampleInterpolationMode interpolationMode,
    GridSamplePaddingMode paddingMode,
    bool alignCorners)
{
    int32_t nthreads = batch * channels * outputHeight * outputWidth;
    int32_t blockSize = 256;
    int32_t gridSize = (nthreads + blockSize - 1) / blockSize;

    gridSampleKernelImpl<T><<<gridSize, blockSize, 0, stream>>>(
        nthreads, channels, inputHeight, inputWidth, outputHeight, outputWidth,
        input, grid, output, interpolationMode, paddingMode, alignCorners);

    return cudaGetLastError();
}

// Explicit template instantiations
template int32_t gridSampleKernel<float>(
    cudaStream_t stream, int32_t batch, int32_t channels, int32_t inputHeight, int32_t inputWidth,
    int32_t outputHeight, int32_t outputWidth, float const* input, float const* grid, float* output,
    GridSampleInterpolationMode interpolationMode, GridSamplePaddingMode paddingMode, bool alignCorners);

template int32_t gridSampleKernel<__half>(
    cudaStream_t stream, int32_t batch, int32_t channels, int32_t inputHeight, int32_t inputWidth,
    int32_t outputHeight, int32_t outputWidth, __half const* input, __half const* grid, __half* output,
    GridSampleInterpolationMode interpolationMode, GridSamplePaddingMode paddingMode, bool alignCorners);

} // namespace plugin
} // namespace nvinfer1
