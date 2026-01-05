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

#ifndef TRT_GRID_SAMPLE_KERNEL_H
#define TRT_GRID_SAMPLE_KERNEL_H

#include <cuda_runtime_api.h>
#include <stdint.h>

namespace nvinfer1
{
namespace plugin
{

enum class GridSampleInterpolationMode : int32_t
{
    kNEAREST = 0,
    kBILINEAR = 1,
    kBICUBIC = 2
};

enum class GridSamplePaddingMode : int32_t
{
    kZEROS = 0,
    kBORDER = 1,
    kREFLECTION = 2
};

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
    bool alignCorners);

} // namespace plugin
} // namespace nvinfer1

#endif // TRT_GRID_SAMPLE_KERNEL_H
