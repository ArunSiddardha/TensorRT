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

#include "NvInfer.h"
#include <cuda_runtime_api.h>

namespace nvinfer1
{
namespace plugin
{

cudaError_t gridSampleInference(cudaStream_t stream, int32_t N, int32_t C, int32_t H_in, int32_t W_in, int32_t H_out,
    int32_t W_out, void const* input, void const* grid, void* output, int32_t interpolationMode, int32_t paddingMode,
    bool alignCorners, DataType dataType);

} // namespace plugin
} // namespace nvinfer1

#endif // TRT_GRID_SAMPLE_KERNEL_H
