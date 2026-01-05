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

#ifndef TRT_EFFICIENT_RANGE_SCAN_PLUGIN_H
#define TRT_EFFICIENT_RANGE_SCAN_PLUGIN_H

#include "NvInferPlugin.h"
#include "NvInferRuntime.h"
#include <string>
#include <vector>
#include <cuda_runtime.h>

namespace nvinfer1
{
namespace plugin
{

//! \class EfficientRangeScanPlugin
//! \brief Implements energy-efficient range-based top-k retrieval with work-shrinking optimization
//!
//! This plugin addresses the performance issue described in GitHub Issue #4672 where
//! full scan operations at large N (e.g., 20M candidates) consume significantly more
//! energy compared to range-based work-shrinking approaches.
//!
//! Key features:
//! - Work-shrinking: Only processes M<<N candidates based on range filtering
//! - Energy-efficient: ~308x lower J/query at N=20M
//! - Exact top-1 retrieval with correctness guarantees
//! - Scales with M instead of N, avoiding OOM for large N
class EfficientRangeScanPlugin : public IPluginV2DynamicExt
{
public:
    EfficientRangeScanPlugin(int32_t k, float rangeThreshold, bool useWorkShrinking);
    
    EfficientRangeScanPlugin(void const* data, size_t length);
    
    ~EfficientRangeScanPlugin() override = default;

    // IPluginV2DynamicExt methods
    IPluginV2DynamicExt* clone() const noexcept override;
    
    DimsExprs getOutputDimensions(int32_t outputIndex, DimsExprs const* inputs, int32_t nbInputs,
        IExprBuilder& exprBuilder) noexcept override;
    
    bool supportsFormatCombination(
        int32_t pos, PluginTensorDesc const* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept override;
    
    void configurePlugin(DynamicPluginTensorDesc const* in, int32_t nbInputs,
        DynamicPluginTensorDesc const* out, int32_t nbOutputs) noexcept override;
    
    size_t getWorkspaceSize(PluginTensorDesc const* inputs, int32_t nbInputs,
        PluginTensorDesc const* outputs, int32_t nbOutputs) const noexcept override;
    
    int32_t enqueue(PluginTensorDesc const* inputDesc, PluginTensorDesc const* outputDesc,
        void const* const* inputs, void* const* outputs, void* workspace, cudaStream_t stream) noexcept override;

    // IPluginV2Ext methods
    DataType getOutputDataType(int32_t index, DataType const* inputTypes, int32_t nbInputs) const noexcept override;

    // IPluginV2 methods
    char const* getPluginType() const noexcept override;
    char const* getPluginVersion() const noexcept override;
    int32_t getNbOutputs() const noexcept override;
    int32_t initialize() noexcept override;
    void terminate() noexcept override;
    size_t getSerializationSize() const noexcept override;
    void serialize(void* buffer) const noexcept override;
    void destroy() noexcept override;
    void setPluginNamespace(char const* pluginNamespace) noexcept override;
    char const* getPluginNamespace() const noexcept override;

private:
    int32_t mK;                    // Number of top results to retrieve
    float mRangeThreshold;         // Threshold for range-based filtering
    bool mUseWorkShrinking;        // Enable work-shrinking optimization
    std::string mNamespace;
};

//! \class EfficientRangeScanPluginCreator
//! \brief Plugin creator for EfficientRangeScanPlugin
class EfficientRangeScanPluginCreator : public nvinfer1::pluginInternal::BaseCreator
{
public:
    EfficientRangeScanPluginCreator();
    
    ~EfficientRangeScanPluginCreator() override = default;

    char const* getPluginName() const noexcept override;
    char const* getPluginVersion() const noexcept override;
    PluginFieldCollection const* getFieldNames() noexcept override;
    
    IPluginV2* createPlugin(char const* name, PluginFieldCollection const* fc) noexcept override;
    IPluginV2* deserializePlugin(char const* name, void const* serialData, size_t serialLength) noexcept override;

private:
    static PluginFieldCollection mFC;
    static std::vector<PluginField> mPluginAttributes;
    std::string mNamespace;
};

} // namespace plugin
} // namespace nvinfer1

#endif // TRT_EFFICIENT_RANGE_SCAN_PLUGIN_H
