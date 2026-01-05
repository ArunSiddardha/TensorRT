# LayerNormalization Plugin

## Description

This plugin implements the ONNX LayerNormalization operator for TensorRT. It performs layer normalization on the input tensor along a specified axis.

## Purpose

This plugin was created to address GitHub Issue #3610, where users need to handle ONNX models with `LayerNormalization` operators that may not be automatically converted by TensorRT's ONNX parser in certain scenarios.

## Structure

The plugin takes three inputs:
1. **Input tensor**: The tensor to be normalized
2. **Scale (gamma)**: Scale parameters for the normalization
3. **Bias (beta)**: Bias parameters for the normalization

The plugin produces one output:
- **Output tensor**: The normalized tensor with the same shape as the input

## Parameters

- `epsilon` (float): A small value added to the variance to avoid division by zero. Default: 1e-5
- `axis` (int32): The axis along which to perform normalization. Default: -1 (last axis)

## Algorithm

The layer normalization is computed as follows:

1. Calculate the mean of the input along the normalization dimensions
2. Calculate the variance of the input along the normalization dimensions
3. Normalize: `normalized = (input - mean) / sqrt(variance + epsilon)`
4. Apply scale and bias: `output = normalized * scale + bias`

## Usage

### In C++ API

```cpp
#include "NvInferPlugin.h"

// Initialize plugin library
initLibNvInferPlugins(&gLogger, "");

// The plugin will be automatically used when parsing ONNX models
// with LayerNormalization operators
```

### In Python API

```python
import tensorrt as trt

# Initialize plugin library
trt.init_libnvinfer_plugins(logger, "")

# The plugin will be automatically used when parsing ONNX models
# with LayerNormalization operators
```

### Manual Plugin Creation

```cpp
// Create plugin manually
nvinfer1::IPluginCreatorV3One* creator = 
    getPluginRegistry()->getPluginCreator("LayerNormalization", "1", "");

std::vector<nvinfer1::PluginField> fields;
float epsilon = 1e-5f;
int32_t axis = -1;
fields.emplace_back("epsilon", &epsilon, nvinfer1::PluginFieldType::kFLOAT32, 1);
fields.emplace_back("axis", &axis, nvinfer1::PluginFieldType::kINT32, 1);

nvinfer1::PluginFieldCollection fc;
fc.nbFields = fields.size();
fc.fields = fields.data();

nvinfer1::IPluginV3* plugin = creator->createPlugin("layernorm", &fc, nvinfer1::TensorRTPhase::kBUILD);
```

## Supported Data Types

- FP32 (float)
- FP16 (half)

## Supported Formats

- Linear (NCHW, NHWC, etc.)

## Performance Considerations

- The kernel uses warp-level and block-level reductions for efficient computation of mean and variance
- FP16 computations use FP32 accumulation for better numerical stability
- The implementation is optimized for normalization dimensions up to several thousand elements

## Limitations

- Only supports linear tensor formats
- Requires all three inputs (input, scale, bias) to be present
- Scale and bias must have the same size as the normalization dimensions

## Building

This plugin is built as part of the TensorRT OSS build process. To include it:

1. Ensure the plugin directory is added to the main plugin CMakeLists.txt
2. Build TensorRT OSS as usual:

```bash
cd build
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=`pwd`/out
make -j$(nproc)
```

## Testing

To test the plugin with an ONNX model:

```bash
trtexec --onnx=model_with_layernorm.onnx \
        --saveEngine=model.trt \
        --plugins=libnvinfer_plugin.so \
        --verbose
```

## References

- [ONNX LayerNormalization Operator](https://github.com/onnx/onnx/blob/main/docs/Operators.md#LayerNormalization)
- [TensorRT Plugin API Documentation](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#add_custom_layer)
- [GitHub Issue #3610](https://github.com/NVIDIA/TensorRT/issues/3610)
