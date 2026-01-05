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

#include "efficientRangeScanKernel.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cub/cub.cuh>
#include <algorithm>

namespace nvinfer1
{
namespace plugin
{

// Constants for optimization
constexpr int32_t BLOCK_SIZE = 256;
constexpr int32_t WARP_SIZE = 32;
constexpr int32_t MAX_K = 1024;

//! \brief Device function to compute similarity score (dot product)
template <typename T>
__device__ __forceinline__ float computeSimilarity(T const* query, T const* candidate, int32_t dim)
{
    float score = 0.0f;
    for (int32_t i = 0; i < dim; ++i)
    {
        float q = static_cast<float>(query[i]);
        float c = static_cast<float>(candidate[i]);
        score += q * c;
    }
    return score;
}

//! \brief Kernel for range-based filtering (work-shrinking phase)
//! This kernel implements the M<<N optimization by only processing candidates
//! that fall within the specified range threshold
template <typename T>
__global__ void rangeScanFilterKernel(
    T const* queries,           // [batch_size, query_dim]
    T const* candidates,        // [num_candidates, query_dim]
    float const* rangeMin,      // [batch_size] - minimum range values
    float const* rangeMax,      // [batch_size] - maximum range values
    int32_t* filteredIndices,   // [batch_size, max_filtered] - output filtered indices
    int32_t* filteredCounts,    // [batch_size] - count of filtered candidates per query
    float* filteredScores,      // [batch_size, max_filtered] - scores for filtered candidates
    int32_t batchSize,
    int32_t numCandidates,
    int32_t queryDim,
    int32_t maxFiltered)
{
    int32_t batchIdx = blockIdx.x;
    int32_t candidateIdx = blockIdx.y * blockDim.x + threadIdx.x;
    
    if (batchIdx >= batchSize || candidateIdx >= numCandidates)
    {
        return;
    }
    
    // Compute similarity score
    T const* query = queries + batchIdx * queryDim;
    T const* candidate = candidates + candidateIdx * queryDim;
    float score = computeSimilarity(query, candidate, queryDim);
    
    // Check if candidate falls within range
    float minRange = rangeMin[batchIdx];
    float maxRange = rangeMax[batchIdx];
    
    if (score >= minRange && score <= maxRange)
    {
        // Atomically increment count and get position
        int32_t pos = atomicAdd(&filteredCounts[batchIdx], 1);
        
        if (pos < maxFiltered)
        {
            int32_t outputIdx = batchIdx * maxFiltered + pos;
            filteredIndices[outputIdx] = candidateIdx;
            filteredScores[outputIdx] = score;
        }
    }
}

//! \brief Kernel for full scan (baseline comparison)
template <typename T>
__global__ void fullScanKernel(
    T const* queries,           // [batch_size, query_dim]
    T const* candidates,        // [num_candidates, query_dim]
    float* scores,              // [batch_size, num_candidates] - output scores
    int32_t batchSize,
    int32_t numCandidates,
    int32_t queryDim)
{
    int32_t batchIdx = blockIdx.x;
    int32_t candidateIdx = blockIdx.y * blockDim.x + threadIdx.x;
    
    if (batchIdx >= batchSize || candidateIdx >= numCandidates)
    {
        return;
    }
    
    T const* query = queries + batchIdx * queryDim;
    T const* candidate = candidates + candidateIdx * queryDim;
    float score = computeSimilarity(query, candidate, queryDim);
    
    scores[batchIdx * numCandidates + candidateIdx] = score;
}

//! \brief Kernel for top-k selection using shared memory and warp-level primitives
//! Optimized for energy efficiency by minimizing memory accesses
__global__ void topKSelectionKernel(
    float const* scores,        // [batch_size, num_scores]
    int32_t const* indices,     // [batch_size, num_scores]
    int32_t const* counts,      // [batch_size] - actual count per batch
    int32_t* topKIndices,       // [batch_size, k] - output top-k indices
    float* topKScores,          // [batch_size, k] - output top-k scores
    int32_t batchSize,
    int32_t numScores,
    int32_t k)
{
    int32_t batchIdx = blockIdx.x;
    
    if (batchIdx >= batchSize)
    {
        return;
    }
    
    int32_t actualCount = counts[batchIdx];
    actualCount = min(actualCount, numScores);
    
    // Shared memory for top-k heap
    extern __shared__ float sharedMem[];
    float* topScores = sharedMem;
    int32_t* topIndices = reinterpret_cast<int32_t*>(topScores + k);
    
    // Initialize with minimum values
    for (int32_t i = threadIdx.x; i < k; i += blockDim.x)
    {
        topScores[i] = -1e9f;
        topIndices[i] = -1;
    }
    __syncthreads();
    
    // Process scores in parallel
    int32_t offset = batchIdx * numScores;
    for (int32_t i = threadIdx.x; i < actualCount; i += blockDim.x)
    {
        float score = scores[offset + i];
        int32_t idx = indices[offset + i];
        
        // Find insertion point in top-k
        for (int32_t j = 0; j < k; ++j)
        {
            if (score > topScores[j])
            {
                // Shift elements down
                for (int32_t m = k - 1; m > j; --m)
                {
                    topScores[m] = topScores[m - 1];
                    topIndices[m] = topIndices[m - 1];
                }
                topScores[j] = score;
                topIndices[j] = idx;
                break;
            }
        }
    }
    __syncthreads();
    
    // Write results
    int32_t outputOffset = batchIdx * k;
    for (int32_t i = threadIdx.x; i < k; i += blockDim.x)
    {
        topKIndices[outputOffset + i] = topIndices[i];
        topKScores[outputOffset + i] = topScores[i];
    }
}

// Template instantiations
template __global__ void rangeScanFilterKernel<float>(
    float const*, float const*, float const*, float const*,
    int32_t*, int32_t*, float*, int32_t, int32_t, int32_t, int32_t);

template __global__ void rangeScanFilterKernel<__half>(
    __half const*, __half const*, float const*, float const*,
    int32_t*, int32_t*, float*, int32_t, int32_t, int32_t, int32_t);

template __global__ void fullScanKernel<float>(
    float const*, float const*, float*, int32_t, int32_t, int32_t);

template __global__ void fullScanKernel<__half>(
    __half const*, __half const*, float*, int32_t, int32_t, int32_t);

//! \brief Host function to launch range scan with work-shrinking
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
    cudaStream_t stream)
{
    dim3 blockSize(BLOCK_SIZE);
    dim3 gridSize(batchSize, (numCandidates + BLOCK_SIZE - 1) / BLOCK_SIZE);
    
    // Initialize filtered counts to zero
    cudaMemsetAsync(filteredCounts, 0, batchSize * sizeof(int32_t), stream);
    
    if (dataType == DataType::kFLOAT)
    {
        rangeScanFilterKernel<float><<<gridSize, blockSize, 0, stream>>>(
            static_cast<float const*>(queries),
            static_cast<float const*>(candidates),
            static_cast<float const*>(rangeMin),
            static_cast<float const*>(rangeMax),
            static_cast<int32_t*>(filteredIndices),
            static_cast<int32_t*>(filteredCounts),
            static_cast<float*>(filteredScores),
            batchSize, numCandidates, queryDim, maxFiltered);
    }
    else if (dataType == DataType::kHALF)
    {
        rangeScanFilterKernel<__half><<<gridSize, blockSize, 0, stream>>>(
            static_cast<__half const*>(queries),
            static_cast<__half const*>(candidates),
            static_cast<float const*>(rangeMin),
            static_cast<float const*>(rangeMax),
            static_cast<int32_t*>(filteredIndices),
            static_cast<int32_t*>(filteredCounts),
            static_cast<float*>(filteredScores),
            batchSize, numCandidates, queryDim, maxFiltered);
    }
    
    return cudaGetLastError();
}

//! \brief Host function to launch full scan (baseline)
cudaError_t launchFullScan(
    void const* queries,
    void const* candidates,
    void* scores,
    int32_t batchSize,
    int32_t numCandidates,
    int32_t queryDim,
    DataType dataType,
    cudaStream_t stream)
{
    dim3 blockSize(BLOCK_SIZE);
    dim3 gridSize(batchSize, (numCandidates + BLOCK_SIZE - 1) / BLOCK_SIZE);
    
    if (dataType == DataType::kFLOAT)
    {
        fullScanKernel<float><<<gridSize, blockSize, 0, stream>>>(
            static_cast<float const*>(queries),
            static_cast<float const*>(candidates),
            static_cast<float*>(scores),
            batchSize, numCandidates, queryDim);
    }
    else if (dataType == DataType::kHALF)
    {
        fullScanKernel<__half><<<gridSize, blockSize, 0, stream>>>(
            static_cast<__half const*>(queries),
            static_cast<__half const*>(candidates),
            static_cast<float*>(scores),
            batchSize, numCandidates, queryDim);
    }
    
    return cudaGetLastError();
}

//! \brief Host function to launch top-k selection
cudaError_t launchTopKSelection(
    void const* scores,
    void const* indices,
    void const* counts,
    void* topKIndices,
    void* topKScores,
    int32_t batchSize,
    int32_t numScores,
    int32_t k,
    cudaStream_t stream)
{
    dim3 blockSize(BLOCK_SIZE);
    dim3 gridSize(batchSize);
    
    size_t sharedMemSize = k * (sizeof(float) + sizeof(int32_t));
    
    topKSelectionKernel<<<gridSize, blockSize, sharedMemSize, stream>>>(
        static_cast<float const*>(scores),
        static_cast<int32_t const*>(indices),
        static_cast<int32_t const*>(counts),
        static_cast<int32_t*>(topKIndices),
        static_cast<float*>(topKScores),
        batchSize, numScores, k);
    
    return cudaGetLastError();
}

} // namespace plugin
} // namespace nvinfer1
