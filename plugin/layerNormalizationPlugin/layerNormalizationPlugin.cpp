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

#include "layerNormalizationPlugin.h"
#include "common/serialize.hpp"
#include "common/dimsHelpers.h"
#include <cuda_fp16.h>
#include <cstring>
#include <vector>
#include <numeric>

using namespace nvinfer1;
using namespace nvinfer1::plugin;
using namespace nvinfer1::pluginInternal;

namespace
{
constexpr char const* kLAYER_NORM_VERSION{"1"};
constexpr char const* kLAYER_NORM_PLUGIN_NAME{"LayerNormalization"};
} // namespace

REGISTER_TENSORRT_PLUGIN(LayerNormalizationPluginCreator);

// Plugin implementation
LayerNormalizationPlugin::LayerNormalizationPlugin(float epsilon, int32_t axis)
    : mEpsilon(epsilon)
    , mAxis(axis)
    , mNormSize(0)
    , mOuterSize(0)
{
    PLUGIN_VALIDATE(mEpsilon > 0.0F);
}

LayerNormalizationPlugin::LayerNormalizationPlugin(void const* data, size_t length)
{
    deserialize_value(&data, &length, &mEpsilon);
    deserialize_value(&data, &length, &mAxis);
    deserialize_value(&data, &length, &mNormSize);
    deserialize_value(&data, &length, &mOuterSize);
}

IPluginCapability* LayerNormalizationPlugin::getCapabilityInterface(PluginCapabilityType type) noexcept
{
    try
    {
        if (type == PluginCapabilityType::kBUILD)
        {
            return static_cast<IPluginV3OneBuild*>(this);
        }
        if (type == PluginCapabilityType::kRUNTIME)
        {
            return static_cast<IPluginV3OneRuntime*>(this);
        }
        PLUGIN_ASSERT(type == PluginCapabilityType::kCORE);
        return static_cast<IPluginV3OneCore*>(this);
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return nullptr;
}

IPluginV3* LayerNormalizationPlugin::clone() noexcept
{
    try
    {
        auto* plugin = new LayerNormalizationPlugin(mEpsilon, mAxis);
        plugin->setPluginNamespace(mNamespace.c_str());
        plugin->mNormSize = mNormSize;
        plugin->mOuterSize = mOuterSize;
        return plugin;
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return nullptr;
}

char const* LayerNormalizationPlugin::getPluginName() const noexcept
{
    return kLAYER_NORM_PLUGIN_NAME;
}

char const* LayerNormalizationPlugin::getPluginVersion() const noexcept
{
    return kLAYER_NORM_VERSION;
}

char const* LayerNormalizationPlugin::getPluginNamespace() const noexcept
{
    return mNamespace.c_str();
}

void LayerNormalizationPlugin::setPluginNamespace(char const* pluginNamespace) noexcept
{
    try
    {
        PLUGIN_VALIDATE(pluginNamespace != nullptr);
        mNamespace = pluginNamespace;
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
}

int32_t LayerNormalizationPlugin::getNbOutputs() const noexcept
{
    return 1;
}

int32_t LayerNormalizationPlugin::configurePlugin(DynamicPluginTensorDesc const* in, int32_t nbInputs,
    DynamicPluginTensorDesc const* out, int32_t nbOutputs) noexcept
{
    try
    {
        PLUGIN_VALIDATE(in != nullptr);
        PLUGIN_VALIDATE(out != nullptr);
        PLUGIN_VALIDATE(nbInputs == 3); // input, scale, bias
        PLUGIN_VALIDATE(nbOutputs == 1);

        // Calculate normalization dimensions
        nvinfer1::Dims inputDims = in[0].desc.dims;
        int32_t const nbDims = inputDims.nbDims;
        
        // Handle negative axis
        int32_t axis = mAxis;
        if (axis < 0)
        {
            axis = nbDims + axis;
        }
        PLUGIN_VALIDATE(axis >= 0 && axis < nbDims);

        // Calculate outer size (product of dimensions before axis)
        mOuterSize = 1;
        for (int32_t i = 0; i < axis; ++i)
        {
            mOuterSize *= inputDims.d[i];
        }

        // Calculate normalization size (product of dimensions from axis onwards)
        mNormSize = 1;
        for (int32_t i = axis; i < nbDims; ++i)
        {
            mNormSize *= inputDims.d[i];
        }
    }
    catch (std::exception const& e)
    {
        caughtError(e);
        return -1;
    }
    return 0;
}

int32_t LayerNormalizationPlugin::getOutputDataTypes(DataType* outputTypes, int32_t nbOutputs,
    DataType const* inputTypes, int32_t nbInputs) const noexcept
{
    try
    {
        PLUGIN_VALIDATE(outputTypes != nullptr);
        PLUGIN_VALIDATE(inputTypes != nullptr);
        PLUGIN_VALIDATE(nbOutputs == 1);
        PLUGIN_VALIDATE(nbInputs == 3);
        outputTypes[0] = inputTypes[0];
    }
    catch (std::exception const& e)
    {
        caughtError(e);
        return -1;
    }
    return 0;
}

int32_t LayerNormalizationPlugin::getOutputShapes(DimsExprs const* inputs, int32_t nbInputs,
    DimsExprs const* shapeInputs, int32_t nbShapeInputs,
    DimsExprs* outputs, int32_t nbOutputs, IExprBuilder& exprBuilder) noexcept
{
    try
    {
        PLUGIN_VALIDATE(inputs != nullptr);
        PLUGIN_VALIDATE(outputs != nullptr);
        PLUGIN_VALIDATE(nbInputs == 3);
        PLUGIN_VALIDATE(nbOutputs == 1);
        outputs[0] = inputs[0];
    }
    catch (std::exception const& e)
    {
        caughtError(e);
        return -1;
    }
    return 0;
}

bool LayerNormalizationPlugin::supportsFormatCombination(int32_t pos,
    DynamicPluginTensorDesc const* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept
{
    try
    {
        PLUGIN_VALIDATE(inOut != nullptr);
        PLUGIN_VALIDATE(pos < nbInputs + nbOutputs);
        PLUGIN_VALIDATE(nbInputs == 3);
        PLUGIN_VALIDATE(nbOutputs == 1);
        
        auto const& desc = inOut[pos].desc;
        bool const isValidType = (desc.type == DataType::kFLOAT || desc.type == DataType::kHALF);
        bool const isValidFormat = (desc.format == PluginFormat::kLINEAR);
        bool const isSameTypeAsInput = (desc.type == inOut[0].desc.type);
        
        return isValidType && isValidFormat && isSameTypeAsInput;
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return false;
}

size_t LayerNormalizationPlugin::getWorkspaceSize(DynamicPluginTensorDesc const* inputs, int32_t nbInputs,
    DynamicPluginTensorDesc const* outputs, int32_t nbOutputs) const noexcept
{
    return 0;
}

int32_t LayerNormalizationPlugin::enqueue(PluginTensorDesc const* inputDesc,
    PluginTensorDesc const* outputDesc, void const* const* inputs, void* const* outputs,
    void* workspace, cudaStream_t stream) noexcept
{
    try
    {
        PLUGIN_VALIDATE(inputDesc != nullptr);
        PLUGIN_VALIDATE(outputDesc != nullptr);
        PLUGIN_VALIDATE(inputs != nullptr);
        PLUGIN_VALIDATE(outputs != nullptr);
        
        int32_t dataType = 0; // kFLOAT
        if (inputDesc[0].type == DataType::kHALF)
        {
            dataType = 1; // kHALF
        }
        
        return layerNormalizationInference(
            inputs[0],      // input
            inputs[1],      // scale
            inputs[2],      // bias
            outputs[0],     // output
            mOuterSize,
            mNormSize,
            mEpsilon,
            stream,
            dataType);
    }
    catch (std::exception const& e)
    {
        caughtError(e);
        return -1;
    }
}

int32_t LayerNormalizationPlugin::onShapeChange(PluginTensorDesc const* in, int32_t nbInputs,
    PluginTensorDesc const* out, int32_t nbOutputs) noexcept
{
    return 0;
}

IPluginV3* LayerNormalizationPlugin::attachToContext(IPluginResourceContext* context) noexcept
{
    return clone();
}

PluginFieldCollection const* LayerNormalizationPlugin::getFieldsToSerialize() noexcept
{
    mDataToSerialize.clear();
    mDataToSerialize.emplace_back("epsilon", &mEpsilon, PluginFieldType::kFLOAT32, 1);
    mDataToSerialize.emplace_back("axis", &mAxis, PluginFieldType::kINT32, 1);
    mDataToSerialize.emplace_back("norm_size", &mNormSize, PluginFieldType::kINT32, 1);
    mDataToSerialize.emplace_back("outer_size", &mOuterSize, PluginFieldType::kINT32, 1);
    mFCToSerialize.nbFields = mDataToSerialize.size();
    mFCToSerialize.fields = mDataToSerialize.data();
    return &mFCToSerialize;
}

// Plugin Creator implementation
LayerNormalizationPluginCreator::LayerNormalizationPluginCreator()
{
    mPluginAttributes.clear();
    mPluginAttributes.emplace_back(PluginField("epsilon", nullptr, PluginFieldType::kFLOAT32, 1));
    mPluginAttributes.emplace_back(PluginField("axis", nullptr, PluginFieldType::kINT32, 1));
    mFC.nbFields = mPluginAttributes.size();
    mFC.fields = mPluginAttributes.data();
}

char const* LayerNormalizationPluginCreator::getPluginName() const noexcept
{
    return kLAYER_NORM_PLUGIN_NAME;
}

char const* LayerNormalizationPluginCreator::getPluginVersion() const noexcept
{
    return kLAYER_NORM_VERSION;
}

PluginFieldCollection const* LayerNormalizationPluginCreator::getFieldNames() noexcept
{
    return &mFC;
}

IPluginV3* LayerNormalizationPluginCreator::createPlugin(char const* name,
    PluginFieldCollection const* fc, TensorRTPhase phase) noexcept
{
    try
    {
        PLUGIN_VALIDATE(fc != nullptr);
        
        float epsilon = 1e-5f;
        int32_t axis = -1;
        
        for (int32_t i = 0; i < fc->nbFields; i++)
        {
            std::string fieldName(fc->fields[i].name);
            if (fieldName == "epsilon" || fieldName == "eps")
            {
                epsilon = *static_cast<float const*>(fc->fields[i].data);
            }
            else if (fieldName == "axis")
            {
                axis = *static_cast<int32_t const*>(fc->fields[i].data);
            }
        }
        
        auto* plugin = new LayerNormalizationPlugin(epsilon, axis);
        plugin->setPluginNamespace(mNamespace.c_str());
        return plugin;
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return nullptr;
}

char const* LayerNormalizationPluginCreator::getPluginNamespace() const noexcept
{
    return mNamespace.c_str();
}

void LayerNormalizationPluginCreator::setPluginNamespace(char const* pluginNamespace) noexcept
{
    try
    {
        PLUGIN_VALIDATE(pluginNamespace != nullptr);
        mNamespace = pluginNamespace;
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
}
