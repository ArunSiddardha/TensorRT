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
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <cstring>

using namespace nvinfer1;
using namespace plugin;
using nvinfer1::plugin::GridSamplePluginV3;
using nvinfer1::plugin::GridSamplePluginV3PluginCreator;

namespace
{
char const* kGridSamplePluginVersion{"1"};
char const* kGridSamplePluginName{"GridSample_TRT"};
} // namespace

// Plugin Creator
GridSamplePluginV3PluginCreator::GridSamplePluginV3PluginCreator()
{
    static std::mutex sMutex;
    std::lock_guard<std::mutex> guard(sMutex);
    mPluginAttributes.clear();
    mPluginAttributes.emplace_back(PluginField("interpolation_mode", nullptr, PluginFieldType::kINT32, 1));
    mPluginAttributes.emplace_back(PluginField("padding_mode", nullptr, PluginFieldType::kINT32, 1));
    mPluginAttributes.emplace_back(PluginField("align_corners", nullptr, PluginFieldType::kINT32, 1));

    mFC.nbFields = mPluginAttributes.size();
    mFC.fields = mPluginAttributes.data();
}

char const* GridSamplePluginV3PluginCreator::getPluginName() const noexcept
{
    return kGridSamplePluginName;
}

char const* GridSamplePluginV3PluginCreator::getPluginVersion() const noexcept
{
    return kGridSamplePluginVersion;
}

PluginFieldCollection const* GridSamplePluginV3PluginCreator::getFieldNames() noexcept
{
    return &mFC;
}

IPluginV3* GridSamplePluginV3PluginCreator::createPlugin(
    char const* name, PluginFieldCollection const* fc, TensorRTPhase phase) noexcept
{
    try
    {
        PLUGIN_VALIDATE(fc != nullptr);
        PluginField const* fields = fc->fields;

        // Default values
        int32_t interpolationMode = 1; // bilinear
        int32_t paddingMode = 0;       // zeros
        int32_t alignCorners = 0;      // false

        for (int32_t i = 0; i < fc->nbFields; ++i)
        {
            char const* attrName = fields[i].name;
            if (!strcmp(attrName, "interpolation_mode"))
            {
                PLUGIN_VALIDATE(fields[i].type == PluginFieldType::kINT32);
                interpolationMode = static_cast<int32_t>(*(static_cast<int32_t const*>(fields[i].data)));
            }
            else if (!strcmp(attrName, "padding_mode"))
            {
                PLUGIN_VALIDATE(fields[i].type == PluginFieldType::kINT32);
                paddingMode = static_cast<int32_t>(*(static_cast<int32_t const*>(fields[i].data)));
            }
            else if (!strcmp(attrName, "align_corners"))
            {
                PLUGIN_VALIDATE(fields[i].type == PluginFieldType::kINT32);
                alignCorners = static_cast<int32_t>(*(static_cast<int32_t const*>(fields[i].data)));
            }
        }
        return new GridSamplePluginV3(interpolationMode, paddingMode, alignCorners);
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return nullptr;
}

void GridSamplePluginV3PluginCreator::setPluginNamespace(char const* libNamespace) noexcept
{
    mNamespace = libNamespace;
}

char const* GridSamplePluginV3PluginCreator::getPluginNamespace() const noexcept
{
    return mNamespace.c_str();
}

// Plugin Implementation
GridSamplePluginV3::GridSamplePluginV3(int32_t interpolationMode, int32_t paddingMode, int32_t alignCorners)
    : mInterpolationMode(static_cast<GridSampleInterpolationMode>(interpolationMode))
    , mPaddingMode(static_cast<GridSamplePaddingMode>(paddingMode))
    , mAlignCorners(alignCorners != 0)
{
    PLUGIN_VALIDATE(interpolationMode >= 0 && interpolationMode <= 2);
    PLUGIN_VALIDATE(paddingMode >= 0 && paddingMode <= 2);
}

IPluginCapability* GridSamplePluginV3::getCapabilityInterface(PluginCapabilityType type) noexcept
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

IPluginV3* GridSamplePluginV3::clone() noexcept
{
    try
    {
        auto* plugin = new GridSamplePluginV3(*this);
        plugin->setPluginNamespace(mNamespace.c_str());
        return plugin;
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return nullptr;
}

char const* GridSamplePluginV3::getPluginName() const noexcept
{
    return kGridSamplePluginName;
}

char const* GridSamplePluginV3::getPluginVersion() const noexcept
{
    return kGridSamplePluginVersion;
}

char const* GridSamplePluginV3::getPluginNamespace() const noexcept
{
    return mNamespace.c_str();
}

int32_t GridSamplePluginV3::getNbOutputs() const noexcept
{
    return 1;
}

int32_t GridSamplePluginV3::configurePlugin(DynamicPluginTensorDesc const* in, int32_t nbInputs,
    DynamicPluginTensorDesc const* out, int32_t nbOutputs) noexcept
{
    try
    {
        PLUGIN_VALIDATE(nbInputs == 2);
        PLUGIN_VALIDATE(nbOutputs == 1);
        PLUGIN_VALIDATE(in[0].desc.dims.nbDims == 4); // Input: [N, C, H, W]
        PLUGIN_VALIDATE(in[1].desc.dims.nbDims == 4); // Grid: [N, H_out, W_out, 2]
        return 0;
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return -1;
}

bool GridSamplePluginV3::supportsFormatCombination(
    int32_t pos, DynamicPluginTensorDesc const* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept
{
    try
    {
        PLUGIN_VALIDATE(nbInputs == 2);
        PLUGIN_VALIDATE(nbOutputs == 1);
        PLUGIN_VALIDATE(pos >= 0 && pos < 3);

        bool const isFP32 = (inOut[pos].desc.type == DataType::kFLOAT) && (inOut[pos].desc.format == TensorFormat::kLINEAR);
        bool const isFP16 = (inOut[pos].desc.type == DataType::kHALF) && (inOut[pos].desc.format == TensorFormat::kLINEAR);

        // All inputs and outputs must have the same type
        if (pos == 0)
        {
            return isFP32 || isFP16;
        }
        else
        {
            return (inOut[pos].desc.type == inOut[0].desc.type) && (inOut[pos].desc.format == inOut[0].desc.format);
        }
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return false;
}

int32_t GridSamplePluginV3::getOutputDataTypes(
    DataType* outputTypes, int32_t nbOutputs, DataType const* inputTypes, int32_t nbInputs) const noexcept
{
    try
    {
        PLUGIN_VALIDATE(nbInputs == 2);
        PLUGIN_VALIDATE(nbOutputs == 1);
        outputTypes[0] = inputTypes[0];
        return 0;
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return -1;
}

int32_t GridSamplePluginV3::getOutputShapes(DimsExprs const* inputs, int32_t nbInputs,
    DimsExprs const* shapeInputs, int32_t nbShapeInputs, DimsExprs* outputs, int32_t nbOutputs,
    IExprBuilder& exprBuilder) noexcept
{
    try
    {
        PLUGIN_VALIDATE(nbInputs == 2);
        PLUGIN_VALIDATE(nbOutputs == 1);

        // Input: [N, C, H_in, W_in]
        // Grid: [N, H_out, W_out, 2]
        // Output: [N, C, H_out, W_out]
        outputs[0].nbDims = 4;
        outputs[0].d[0] = inputs[0].d[0]; // N
        outputs[0].d[1] = inputs[0].d[1]; // C
        outputs[0].d[2] = inputs[1].d[1]; // H_out
        outputs[0].d[3] = inputs[1].d[2]; // W_out

        return 0;
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return -1;
}

int32_t GridSamplePluginV3::enqueue(PluginTensorDesc const* inputDesc, PluginTensorDesc const* outputDesc,
    void const* const* inputs, void* const* outputs, void* workspace, cudaStream_t stream) noexcept
{
    try
    {
        PLUGIN_VALIDATE(inputDesc != nullptr && outputDesc != nullptr && inputs != nullptr && outputs != nullptr);

        // Get dimensions
        int32_t const batch = inputDesc[0].dims.d[0];
        int32_t const channels = inputDesc[0].dims.d[1];
        int32_t const inputHeight = inputDesc[0].dims.d[2];
        int32_t const inputWidth = inputDesc[0].dims.d[3];
        int32_t const outputHeight = inputDesc[1].dims.d[1];
        int32_t const outputWidth = inputDesc[1].dims.d[2];

        int32_t status = 0;
        if (inputDesc[0].type == DataType::kFLOAT)
        {
            status = gridSampleKernel<float>(stream, batch, channels, inputHeight, inputWidth, outputHeight,
                outputWidth, static_cast<float const*>(inputs[0]), static_cast<float const*>(inputs[1]),
                static_cast<float*>(outputs[0]), mInterpolationMode, mPaddingMode, mAlignCorners);
        }
        else if (inputDesc[0].type == DataType::kHALF)
        {
            status = gridSampleKernel<__half>(stream, batch, channels, inputHeight, inputWidth, outputHeight,
                outputWidth, static_cast<__half const*>(inputs[0]), static_cast<__half const*>(inputs[1]),
                static_cast<__half*>(outputs[0]), mInterpolationMode, mPaddingMode, mAlignCorners);
        }
        else
        {
            return -1;
        }

        return status;
    }
    catch (std::exception const& e)
    {
        caughtError(e);
    }
    return -1;
}

int32_t GridSamplePluginV3::onShapeChange(
    PluginTensorDesc const* in, int32_t nbInputs, PluginTensorDesc const* out, int32_t nbOutputs) noexcept
{
    return 0;
}

IPluginV3* GridSamplePluginV3::attachToContext(IPluginResourceContext* context) noexcept
{
    return clone();
}

PluginFieldCollection const* GridSamplePluginV3::getFieldsToSerialize() noexcept
{
    mDataToSerialize.clear();
    mDataToSerialize.emplace_back("interpolation_mode", &mInterpolationMode, PluginFieldType::kINT32, 1);
    mDataToSerialize.emplace_back("padding_mode", &mPaddingMode, PluginFieldType::kINT32, 1);
    int32_t alignCornersInt = mAlignCorners ? 1 : 0;
    mDataToSerialize.emplace_back("align_corners", &alignCornersInt, PluginFieldType::kINT32, 1);
    mFCToSerialize.nbFields = mDataToSerialize.size();
    mFCToSerialize.fields = mDataToSerialize.data();
    return &mFCToSerialize;
}

size_t GridSamplePluginV3::getWorkspaceSize(DynamicPluginTensorDesc const* inputs, int32_t nbInputs,
    DynamicPluginTensorDesc const* outputs, int32_t nbOutputs) const noexcept
{
    return 0;
}

// Register the plugin creator
REGISTER_TENSORRT_PLUGIN(GridSamplePluginV3PluginCreator);

