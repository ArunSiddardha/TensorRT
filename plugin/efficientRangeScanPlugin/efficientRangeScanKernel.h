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

#ifndef TRT_EFFICIENT_RANGE_SCAN_KERNEL_H
#define TRT_EFFICIENT_RANGE_SCAN_KERNEL_H

#include "NvInferRuntime.h"
#include <cuda_runtime.h>

namespace nvinfer1
{
namespace plugin
{

//! \brief Launch range scan filter kernel with work-shrinking optimization
//! \param queries Input query vectors [batch_size, query_dim]
//! \param candidates Candidate vectors [num_candidates, query_dim]
//! \param rangeMin Minimum range values per query [batch_size]
//! \param rangeMax Maximum range values per query [batch_size]
//! \param filteredIndices Output filtered candidate indices [batch_size, max_filtered]
//! \param filteredCounts Output count of filtered candidates per query [batch_size]
//! \param filteredScores Output scores for filtered candidates [batch_size, max_filtered]
//! \param batchSize Number of queries
//! \param numCandidates Total number of candidates
//! \param queryDim Dimension of query/candidate vectors
//! \param maxFiltered Maximum number of filtered candidates per query
//! \param dataType Data type (kFLOAT or kHALF)
//! \param stream CUDA stream
cudaError_t launchRangeScanFilter(
    void const* queries,
    void const* candidates,
    void const* rangeMin,
    void const* rangeMax,
    void* filteredIndices,
    void* filteredCounts,
    void* filteredScores,
    int32_t batchSize,
    int32_t numCandidates,
    int32_t queryDim,
    int32_t maxFiltered,
    DataType dataType,
    cudaStream_t stream);

//! \brief Launch full scan kernel (baseline for comparison)
//! \param queries Input query vectors [batch_size, query_dim]
//! \param candidates Candidate vectors [num_candidates, query_dim]
//! \param scores Output similarity scores [batch_size, num_candidates]
//! \param batchSize Number of queries
//! \param numCandidates Total number of candidates
//! \param queryDim Dimension of query/candidate vectors
//! \param dataType Data type (kFLOAT or kHALF)
//! \param stream CUDA stream
cudaError_t launchFullScan(
    void const* queries,
    void const* candidates,
    void* scores,
    int32_t batchSize,
    int32_t numCandidates,
    int32_t queryDim,
    DataType dataType,
    cudaStream_t stream);

//! \brief Launch top-k selection kernel
//! \param scores Input similarity scores [batch_size, num_scores]
//! \param indices Input candidate indices [batch_size, num_scores]
//! \param counts Actual count of scores per batch [batch_size]
//! \param topKIndices Output top-k indices [batch_size, k]
//! \param topKScores Output top-k scores [batch_size, k]
//! \param batchSize Number of queries
//! \param numScores Number of scores per query
//! \param k Number of top results to retrieve
//! \param stream CUDA stream
cudaError_t launchTopKSelection(
    void const* scores,
    void const* indices,
    void const* counts,
    void* topKIndices,
    void* topKScores,
    int32_t batchSize,
    int32_t numScores,
    int32_t k,
    cudaStream_t stream);

} // namespace plugin
} // namespace nvinfer1

#endif // TRT_EFFICIENT_RANGE_SCAN_KERNEL_H
