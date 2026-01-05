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

#include "efficientRangeScanPlugin.h"
#include "efficientRangeScanKernel.h"
#include "common/plugin.h"
#include <cstring>
#include <iostream>
#include <vector>

using namespace nvinfer1;
using namespace nvinfer1::plugin;

namespace
{
constexpr char const* EFFICIENT_RANGE_SCAN_PLUGIN_VERSION{"1"};
constexpr char const* EFFICIENT_RANGE_SCAN_PLUGIN_NAME{"EfficientRangeScan_TRT"};
} // namespace

// Static plugin field collection
PluginFieldCollection EfficientRangeScanPluginCreator::mFC{};
std::vector<PluginField> EfficientRangeScanPluginCreator::mPluginAttributes;

REGISTER_TENSORRT_PLUGIN(EfficientRangeScanPluginCreator);

EfficientRangeScanPlugin::EfficientRangeScanPlugin(int32_t k, float rangeThreshold, bool useWorkShrinking)
    : mK(k)
    , mRangeThreshold(rangeThreshold)
    , mUseWorkShrinking(useWorkShrinking)
{
}

EfficientRangeScanPlugin::EfficientRangeScanPlugin(void const* data, size_t length)
{
    char const* d = reinterpret_cast<char const*>(data);
    char const* a = d;
    
    mK = read<int32_t>(d);
    mRangeThreshold = read<float>(d);
    mUseWorkShrinking = read<bool>(d);
    
    PLUGIN_ASSERT(d == a + length);
}

IPluginV2DynamicExt* EfficientRangeScanPlugin::clone() const noexcept
{
    try
    {
        auto* plugin = new EfficientRangeScanPlugin(mK, mRangeThreshold, mUseWorkShrinking);
        plugin->setPluginNamespace(mNamespace.c_str());
        return plugin;
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return nullptr;
}

DimsExprs EfficientRangeScanPlugin::getOutputDimensions(
    int32_t outputIndex, DimsExprs const* inputs, int32_t nbInputs, IExprBuilder& exprBuilder) noexcept
{
    try
    {
        PLUGIN_ASSERT(nbInputs == 4); // queries, candidates, rangeMin, rangeMax
        PLUGIN_ASSERT(outputIndex >= 0 && outputIndex < 2); // topKIndices, topKScores
        
        DimsExprs output;
        output.nbDims = 2;
        output.d[0] = inputs[0].d[0]; // batch_size
        output.d[1] = exprBuilder.constant(mK); // k
        
        return output;
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return DimsExprs{};
}

bool EfficientRangeScanPlugin::supportsFormatCombination(
    int32_t pos, PluginTensorDesc const* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept
{
    PLUGIN_ASSERT(nbInputs == 4);
    PLUGIN_ASSERT(nbOutputs == 2);
    PLUGIN_ASSERT(pos >= 0 && pos < nbInputs + nbOutputs);
    
    PluginTensorDesc const& desc = inOut[pos];
    
    if (pos == 0 || pos == 1) // queries or candidates
    {
        return (desc.type == DataType::kFLOAT || desc.type == DataType::kHALF)
            && desc.format == TensorFormat::kLINEAR;
    }
    else if (pos == 2 || pos == 3) // rangeMin or rangeMax
    {
        return desc.type == DataType::kFLOAT && desc.format == TensorFormat::kLINEAR;
    }
    else if (pos == 4) // topKIndices
    {
        return desc.type == DataType::kINT32 && desc.format == TensorFormat::kLINEAR;
    }
    else if (pos == 5) // topKScores
    {
        return desc.type == DataType::kFLOAT && desc.format == TensorFormat::kLINEAR;
    }
    
    return false;
}

void EfficientRangeScanPlugin::configurePlugin(
    DynamicPluginTensorDesc const* in, int32_t nbInputs,
    DynamicPluginTensorDesc const* out, int32_t nbOutputs) noexcept
{
    PLUGIN_ASSERT(nbInputs == 4);
    PLUGIN_ASSERT(nbOutputs == 2);
}

size_t EfficientRangeScanPlugin::getWorkspaceSize(
    PluginTensorDesc const* inputs, int32_t nbInputs,
    PluginTensorDesc const* outputs, int32_t nbOutputs) const noexcept
{
    try
    {
        PLUGIN_ASSERT(nbInputs == 4);
        
        int32_t batchSize = inputs[0].dims.d[0];
        int32_t numCandidates = inputs[1].dims.d[0];
        
        size_t workspaceSize = 0;
        
        if (mUseWorkShrinking)
        {
            // Workspace for filtered indices, counts, and scores
            int32_t maxFiltered = std::min(numCandidates, 10000); // Limit filtered candidates
            workspaceSize += batchSize * maxFiltered * sizeof(int32_t); // filteredIndices
            workspaceSize += batchSize * sizeof(int32_t);                // filteredCounts
            workspaceSize += batchSize * maxFiltered * sizeof(float);    // filteredScores
        }
        else
        {
            // Workspace for full scan scores
            workspaceSize += batchSize * numCandidates * sizeof(float);
            workspaceSize += batchSize * numCandidates * sizeof(int32_t); // indices
        }
        
        return workspaceSize;
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return 0;
}

int32_t EfficientRangeScanPlugin::enqueue(
    PluginTensorDesc const* inputDesc, PluginTensorDesc const* outputDesc,
    void const* const* inputs, void* const* outputs, void* workspace, cudaStream_t stream) noexcept
{
    try
    {
        int32_t batchSize = inputDesc[0].dims.d[0];
        int32_t queryDim = inputDesc[0].dims.d[1];
        int32_t numCandidates = inputDesc[1].dims.d[0];
        
        void const* queries = inputs[0];
        void const* candidates = inputs[1];
        void const* rangeMin = inputs[2];
        void const* rangeMax = inputs[3];
        
        void* topKIndices = outputs[0];
        void* topKScores = outputs[1];
        
        DataType dataType = inputDesc[0].type;
        
        if (mUseWorkShrinking)
        {
            // Work-shrinking path: range scan + top-k
            int32_t maxFiltered = std::min(numCandidates, 10000);
            
            char* workspacePtr = static_cast<char*>(workspace);
            void* filteredIndices = workspacePtr;
            workspacePtr += batchSize * maxFiltered * sizeof(int32_t);
            void* filteredCounts = workspacePtr;
            workspacePtr += batchSize * sizeof(int32_t);
            void* filteredScores = workspacePtr;
            
            // Step 1: Range-based filtering (M<<N work-shrinking)
            cudaError_t status = launchRangeScanFilter(
                queries, candidates, rangeMin, rangeMax,
                filteredIndices, filteredCounts, filteredScores,
                batchSize, numCandidates, queryDim, maxFiltered,
                dataType, stream);
            
            if (status != cudaSuccess)
            {
                return -1;
            }
            
            // Step 2: Top-k selection from filtered candidates
            status = launchTopKSelection(
                filteredScores, filteredIndices, filteredCounts,
                topKIndices, topKScores,
                batchSize, maxFiltered, mK, stream);
            
            if (status != cudaSuccess)
            {
                return -1;
            }
        }
        else
        {
            // Full scan path (baseline)
            char* workspacePtr = static_cast<char*>(workspace);
            void* scores = workspacePtr;
            workspacePtr += batchSize * numCandidates * sizeof(float);
            void* indices = workspacePtr;
            
            // Initialize indices
            std::vector<int32_t> hostIndices(numCandidates);
            for (int32_t i = 0; i < numCandidates; ++i)
            {
                hostIndices[i] = i;
            }
            
            for (int32_t b = 0; b < batchSize; ++b)
            {
                cudaMemcpyAsync(
                    static_cast<char*>(indices) + b * numCandidates * sizeof(int32_t),
                    hostIndices.data(),
                    numCandidates * sizeof(int32_t),
                    cudaMemcpyHostToDevice,
                    stream);
            }
            
            // Full scan
            cudaError_t status = launchFullScan(
                queries, candidates, scores,
                batchSize, numCandidates, queryDim,
                dataType, stream);
            
            if (status != cudaSuccess)
            {
                return -1;
            }
            
            // Create counts array (all candidates)
            std::vector<int32_t> counts(batchSize, numCandidates);
            void* deviceCounts;
            cudaMallocAsync(&deviceCounts, batchSize * sizeof(int32_t), stream);
            cudaMemcpyAsync(deviceCounts, counts.data(), batchSize * sizeof(int32_t),
                cudaMemcpyHostToDevice, stream);
            
            // Top-k selection
            status = launchTopKSelection(
                scores, indices, deviceCounts,
                topKIndices, topKScores,
                batchSize, numCandidates, mK, stream);
            
            cudaFreeAsync(deviceCounts, stream);
            
            if (status != cudaSuccess)
            {
                return -1;
            }
        }
        
        return 0;
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return -1;
}

DataType EfficientRangeScanPlugin::getOutputDataType(
    int32_t index, DataType const* inputTypes, int32_t nbInputs) const noexcept
{
    PLUGIN_ASSERT(index >= 0 && index < 2);
    return (index == 0) ? DataType::kINT32 : DataType::kFLOAT;
}

char const* EfficientRangeScanPlugin::getPluginType() const noexcept
{
    return EFFICIENT_RANGE_SCAN_PLUGIN_NAME;
}

char const* EfficientRangeScanPlugin::getPluginVersion() const noexcept
{
    return EFFICIENT_RANGE_SCAN_PLUGIN_VERSION;
}

int32_t EfficientRangeScanPlugin::getNbOutputs() const noexcept
{
    return 2; // topKIndices, topKScores
}

int32_t EfficientRangeScanPlugin::initialize() noexcept
{
    return 0;
}

void EfficientRangeScanPlugin::terminate() noexcept
{
}

size_t EfficientRangeScanPlugin::getSerializationSize() const noexcept
{
    return sizeof(mK) + sizeof(mRangeThreshold) + sizeof(mUseWorkShrinking);
}

void EfficientRangeScanPlugin::serialize(void* buffer) const noexcept
{
    char* d = reinterpret_cast<char*>(buffer);
    char* a = d;
    
    write(d, mK);
    write(d, mRangeThreshold);
    write(d, mUseWorkShrinking);
    
    PLUGIN_ASSERT(d == a + getSerializationSize());
}

void EfficientRangeScanPlugin::destroy() noexcept
{
    delete this;
}

void EfficientRangeScanPlugin::setPluginNamespace(char const* pluginNamespace) noexcept
{
    mNamespace = pluginNamespace;
}

char const* EfficientRangeScanPlugin::getPluginNamespace() const noexcept
{
    return mNamespace.c_str();
}

// Plugin creator
EfficientRangeScanPluginCreator::EfficientRangeScanPluginCreator()
{
    mPluginAttributes.clear();
    mPluginAttributes.emplace_back(PluginField("k", nullptr, PluginFieldType::kINT32, 1));
    mPluginAttributes.emplace_back(PluginField("range_threshold", nullptr, PluginFieldType::kFLOAT32, 1));
    mPluginAttributes.emplace_back(PluginField("use_work_shrinking", nullptr, PluginFieldType::kINT32, 1));
    
    mFC.nbFields = mPluginAttributes.size();
    mFC.fields = mPluginAttributes.data();
}

char const* EfficientRangeScanPluginCreator::getPluginName() const noexcept
{
    return EFFICIENT_RANGE_SCAN_PLUGIN_NAME;
}

char const* EfficientRangeScanPluginCreator::getPluginVersion() const noexcept
{
    return EFFICIENT_RANGE_SCAN_PLUGIN_VERSION;
}

PluginFieldCollection const* EfficientRangeScanPluginCreator::getFieldNames() noexcept
{
    return &mFC;
}

IPluginV2* EfficientRangeScanPluginCreator::createPlugin(char const* name, PluginFieldCollection const* fc) noexcept
{
    try
    {
        int32_t k = 1;
        float rangeThreshold = 0.5f;
        bool useWorkShrinking = true;
        
        PluginField const* fields = fc->fields;
        for (int32_t i = 0; i < fc->nbFields; ++i)
        {
            char const* attrName = fields[i].name;
            if (!strcmp(attrName, "k"))
            {
                PLUGIN_ASSERT(fields[i].type == PluginFieldType::kINT32);
                k = *static_cast<int32_t const*>(fields[i].data);
            }
            else if (!strcmp(attrName, "range_threshold"))
            {
                PLUGIN_ASSERT(fields[i].type == PluginFieldType::kFLOAT32);
                rangeThreshold = *static_cast<float const*>(fields[i].data);
            }
            else if (!strcmp(attrName, "use_work_shrinking"))
            {
                PLUGIN_ASSERT(fields[i].type == PluginFieldType::kINT32);
                useWorkShrinking = (*static_cast<int32_t const*>(fields[i].data)) != 0;
            }
        }
        
        auto* plugin = new EfficientRangeScanPlugin(k, rangeThreshold, useWorkShrinking);
        plugin->setPluginNamespace(mNamespace.c_str());
        return plugin;
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return nullptr;
}

IPluginV2* EfficientRangeScanPluginCreator::deserializePlugin(
    char const* name, void const* serialData, size_t serialLength) noexcept
{
    try
    {
        auto* plugin = new EfficientRangeScanPlugin(serialData, serialLength);
        plugin->setPluginNamespace(mNamespace.c_str());
        return plugin;
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return nullptr;
}
