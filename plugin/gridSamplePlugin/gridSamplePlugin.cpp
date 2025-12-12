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

#include "gridSamplePlugin.h"
#include "gridSampleKernel.h"
#include <cstring>
#include <iostream>
#include <sstream>

using namespace nvinfer1;
using namespace nvinfer1::plugin;

namespace
{
char const* const kGRID_SAMPLE_PLUGIN_VERSION{"1"};
char const* const kGRID_SAMPLE_PLUGIN_NAME{"GridSample_TRT"};
} // namespace

PluginFieldCollection GridSamplePluginCreator::mFC{};
std::vector<PluginField> GridSamplePluginCreator::mPluginAttributes;

GridSamplePlugin::GridSamplePlugin(
    GridSampleInterpolationMode interpolationMode, GridSamplePaddingMode paddingMode, bool alignCorners)
    : mInterpolationMode(interpolationMode)
    , mPaddingMode(paddingMode)
    , mAlignCorners(alignCorners)
{
}

GridSamplePlugin::GridSamplePlugin(void const* data, size_t length)
{
    char const* d = reinterpret_cast<char const*>(data);
    char const* a = d;

    mInterpolationMode = *reinterpret_cast<GridSampleInterpolationMode const*>(d);
    d += sizeof(GridSampleInterpolationMode);
    mPaddingMode = *reinterpret_cast<GridSamplePaddingMode const*>(d);
    d += sizeof(GridSamplePaddingMode);
    mAlignCorners = *reinterpret_cast<bool const*>(d);
    d += sizeof(bool);

    PLUGIN_ASSERT(d == a + length);
}

IPluginV2DynamicExt* GridSamplePlugin::clone() const noexcept
{
    try
    {
        auto* plugin = new GridSamplePlugin(mInterpolationMode, mPaddingMode, mAlignCorners);
        plugin->setPluginNamespace(mNamespace.c_str());
        return plugin;
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return nullptr;
}

DimsExprs GridSamplePlugin::getOutputDimensions(
    int32_t outputIndex, DimsExprs const* inputs, int32_t nbInputs, IExprBuilder& exprBuilder) noexcept
{
    try
    {
        PLUGIN_ASSERT(nbInputs == 2);
        PLUGIN_ASSERT(outputIndex == 0);

        // Input: [N, C, H_in, W_in]
        // Grid: [N, H_out, W_out, 2]
        // Output: [N, C, H_out, W_out]
        DimsExprs output;
        output.nbDims = 4;
        output.d[0] = inputs[0].d[0]; // N
        output.d[1] = inputs[0].d[1]; // C
        output.d[2] = inputs[1].d[1]; // H_out
        output.d[3] = inputs[1].d[2]; // W_out

        return output;
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return DimsExprs{};
}

bool GridSamplePlugin::supportsFormatCombination(
    int32_t pos, PluginTensorDesc const* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept
{
    try
    {
        PLUGIN_ASSERT(nbInputs == 2 && nbOutputs == 1);
        PLUGIN_ASSERT(pos >= 0 && pos < 3);

        bool const isInput = pos < nbInputs;
        auto const* desc = &inOut[pos];

        if (desc->format != TensorFormat::kLINEAR)
        {
            return false;
        }

        if (isInput)
        {
            // Both inputs should have the same type
            return (desc->type == DataType::kFLOAT || desc->type == DataType::kHALF)
                && (desc->type == inOut[0].type);
        }

        // Output should have the same type as inputs
        return desc->type == inOut[0].type;
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return false;
}

void GridSamplePlugin::configurePlugin(DynamicPluginTensorDesc const* in, int32_t nbInputs,
    DynamicPluginTensorDesc const* out, int32_t nbOutputs) noexcept
{
    try
    {
        PLUGIN_ASSERT(nbInputs == 2);
        PLUGIN_ASSERT(nbOutputs == 1);
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
}

size_t GridSamplePlugin::getWorkspaceSize(PluginTensorDesc const* inputs, int32_t nbInputs,
    PluginTensorDesc const* outputs, int32_t nbOutputs) const noexcept
{
    return 0;
}

int32_t GridSamplePlugin::enqueue(PluginTensorDesc const* inputDesc, PluginTensorDesc const* outputDesc,
    void const* const* inputs, void* const* outputs, void* workspace, cudaStream_t stream) noexcept
{
    try
    {
        PLUGIN_ASSERT(inputDesc != nullptr && outputDesc != nullptr && inputs != nullptr && outputs != nullptr);

        // Input dimensions: [N, C, H_in, W_in]
        int32_t const N = inputDesc[0].dims.d[0];
        int32_t const C = inputDesc[0].dims.d[1];
        int32_t const H_in = inputDesc[0].dims.d[2];
        int32_t const W_in = inputDesc[0].dims.d[3];

        // Grid dimensions: [N, H_out, W_out, 2]
        int32_t const H_out = inputDesc[1].dims.d[1];
        int32_t const W_out = inputDesc[1].dims.d[2];

        auto status = gridSampleInference(stream, N, C, H_in, W_in, H_out, W_out, inputs[0], inputs[1], outputs[0],
            static_cast<int32_t>(mInterpolationMode), static_cast<int32_t>(mPaddingMode), mAlignCorners,
            inputDesc[0].type);

        return status == cudaSuccess ? 0 : -1;
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return -1;
}

DataType GridSamplePlugin::getOutputDataType(
    int32_t index, DataType const* inputTypes, int32_t nbInputs) const noexcept
{
    PLUGIN_ASSERT(index == 0);
    return inputTypes[0];
}

char const* GridSamplePlugin::getPluginType() const noexcept
{
    return kGRID_SAMPLE_PLUGIN_NAME;
}

char const* GridSamplePlugin::getPluginVersion() const noexcept
{
    return kGRID_SAMPLE_PLUGIN_VERSION;
}

int32_t GridSamplePlugin::getNbOutputs() const noexcept
{
    return 1;
}

int32_t GridSamplePlugin::initialize() noexcept
{
    return 0;
}

void GridSamplePlugin::terminate() noexcept {}

size_t GridSamplePlugin::getSerializationSize() const noexcept
{
    return sizeof(GridSampleInterpolationMode) + sizeof(GridSamplePaddingMode) + sizeof(bool);
}

void GridSamplePlugin::serialize(void* buffer) const noexcept
{
    char* d = reinterpret_cast<char*>(buffer);
    char* a = d;

    *reinterpret_cast<GridSampleInterpolationMode*>(d) = mInterpolationMode;
    d += sizeof(GridSampleInterpolationMode);
    *reinterpret_cast<GridSamplePaddingMode*>(d) = mPaddingMode;
    d += sizeof(GridSamplePaddingMode);
    *reinterpret_cast<bool*>(d) = mAlignCorners;
    d += sizeof(bool);

    PLUGIN_ASSERT(d == a + getSerializationSize());
}

void GridSamplePlugin::destroy() noexcept
{
    delete this;
}

void GridSamplePlugin::setPluginNamespace(char const* pluginNamespace) noexcept
{
    try
    {
        mNamespace = pluginNamespace;
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
}

char const* GridSamplePlugin::getPluginNamespace() const noexcept
{
    return mNamespace.c_str();
}

// Plugin creator
GridSamplePluginCreator::GridSamplePluginCreator()
{
    mPluginAttributes.clear();
    mPluginAttributes.emplace_back(PluginField("interpolation_mode", nullptr, PluginFieldType::kINT32, 1));
    mPluginAttributes.emplace_back(PluginField("padding_mode", nullptr, PluginFieldType::kINT32, 1));
    mPluginAttributes.emplace_back(PluginField("align_corners", nullptr, PluginFieldType::kINT32, 1));

    mFC.nbFields = mPluginAttributes.size();
    mFC.fields = mPluginAttributes.data();
}

char const* GridSamplePluginCreator::getPluginName() const noexcept
{
    return kGRID_SAMPLE_PLUGIN_NAME;
}

char const* GridSamplePluginCreator::getPluginVersion() const noexcept
{
    return kGRID_SAMPLE_PLUGIN_VERSION;
}

PluginFieldCollection const* GridSamplePluginCreator::getFieldNames() noexcept
{
    return &mFC;
}

IPluginV2* GridSamplePluginCreator::createPlugin(char const* name, PluginFieldCollection const* fc) noexcept
{
    try
    {
        int32_t interpolationMode = 0; // bilinear
        int32_t paddingMode = 0;       // zeros
        int32_t alignCorners = 0;      // false

        for (int32_t i = 0; i < fc->nbFields; i++)
        {
            std::string fieldName(fc->fields[i].name);
            if (fieldName == "interpolation_mode")
            {
                interpolationMode = *static_cast<int32_t const*>(fc->fields[i].data);
            }
            else if (fieldName == "padding_mode")
            {
                paddingMode = *static_cast<int32_t const*>(fc->fields[i].data);
            }
            else if (fieldName == "align_corners")
            {
                alignCorners = *static_cast<int32_t const*>(fc->fields[i].data);
            }
        }

        auto* plugin = new GridSamplePlugin(static_cast<GridSampleInterpolationMode>(interpolationMode),
            static_cast<GridSamplePaddingMode>(paddingMode), alignCorners != 0);
        plugin->setPluginNamespace(mNamespace.c_str());
        return plugin;
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return nullptr;
}

IPluginV2* GridSamplePluginCreator::deserializePlugin(
    char const* name, void const* serialData, size_t serialLength) noexcept
{
    try
    {
        auto* plugin = new GridSamplePlugin(serialData, serialLength);
        plugin->setPluginNamespace(mNamespace.c_str());
        return plugin;
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return nullptr;
}

REGISTER_TENSORRT_PLUGIN(GridSamplePluginCreator);
