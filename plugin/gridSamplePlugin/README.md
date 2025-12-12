# GridSample Plugin for TensorRT 8.2.x

## Overview

This plugin provides GridSample functionality for TensorRT versions that don't have native GridSample support (TensorRT < 8.5). It's specifically designed to address Issue #4666 where users on older TensorRT versions (like 8.2.1.8 in JetPack 4.6.1) cannot convert ONNX models containing GridSample operators.

## Background

GridSample was introduced as a native TensorRT layer in version 8.5 GA (November 2022). Users on older versions, particularly those on Jetson platforms with JetPack 4.6.1 (TensorRT 8.2.1.8), need this plugin to support models with GridSample operations.

## Features

- **Interpolation Modes:**
  - Bilinear (default)
  - Nearest neighbor
  - Bicubic (basic implementation)

- **Padding Modes:**
  - Zeros (default) - out-of-bounds values are filled with zeros
  - Border/Clamp - out-of-bounds coordinates are clamped to image boundaries
  - Reflection - out-of-bounds coordinates are reflected

- **Data Types:**
  - FP32 (float)
  - FP16 (half precision)

- **Additional Options:**
  - `align_corners` - controls coordinate normalization

## Building the Plugin

### Prerequisites

- TensorRT 8.2.x or compatible version
- CUDA 10.2 or later
- CMake 3.13 or later
- C++11 compatible compiler

### Build Instructions

1. **Build as part of TensorRT-OSS:**

```bash
cd /path/to/TensorRT
mkdir -p build && cd build
cmake .. -DTRT_LIB_DIR=/path/to/tensorrt/lib -DTRT_OUT_DIR=`pwd`/out
make -j$(nproc)
```

The plugin will be compiled into `libnvinfer_plugin.so`.

2. **Build standalone (if needed):**

```bash
cd plugin/gridSamplePlugin
mkdir build && cd build
cmake ..
make
```

## Usage

### 1. Register the Plugin

In your C++ application:

```cpp
#include "NvInferPlugin.h"

// Initialize plugin library
initLibNvInferPlugins(&gLogger, "");
```

In Python:

```python
import tensorrt as trt
import ctypes

# Load plugin library
ctypes.CDLL("libnvinfer_plugin.so")

# Initialize plugins
trt.init_libnvinfer_plugins(None, "")
```

### 2. Using with ONNX Parser

The plugin will automatically be used when parsing ONNX models with GridSample operators if you're using TensorRT < 8.5.

```python
import tensorrt as trt
import ctypes

# Load plugins
ctypes.CDLL("libnvinfer_plugin.so")
trt.init_libnvinfer_plugins(None, "")

# Create builder and network
builder = trt.Builder(logger)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
parser = trt.OnnxParser(network, logger)

# Parse ONNX model
with open("model.onnx", "rb") as f:
    parser.parse(f.read())

# Build engine
config = builder.create_builder_config()
engine = builder.build_engine(network, config)
```

### 3. Using with trtexec

```bash
trtexec --onnx=model.onnx \
        --saveEngine=model.trt \
        --plugins=libnvinfer_plugin.so \
        --fp16  # Optional: enable FP16 mode
```

### 4. Manual Plugin Creation (Advanced)

If you need to manually add the GridSample layer:

```cpp
#include "NvInferPlugin.h"

// Get plugin creator
auto creator = getPluginRegistry()->getPluginCreator("GridSample_TRT", "1");

// Set plugin attributes
std::vector<nvinfer1::PluginField> pluginFields;
int interpolationMode = 0; // 0=bilinear, 1=nearest, 2=bicubic
int paddingMode = 0;       // 0=zeros, 1=border, 2=reflection
int alignCorners = 0;      // 0=false, 1=true

pluginFields.emplace_back("interpolation_mode", &interpolationMode, PluginFieldType::kINT32, 1);
pluginFields.emplace_back("padding_mode", &paddingMode, PluginFieldType::kINT32, 1);
pluginFields.emplace_back("align_corners", &alignCorners, PluginFieldType::kINT32, 1);

nvinfer1::PluginFieldCollection fc;
fc.nbFields = pluginFields.size();
fc.fields = pluginFields.data();

// Create plugin
auto plugin = creator->createPlugin("grid_sample", &fc);

// Add to network
auto layer = network->addPluginV2(&inputs[0], 2, *plugin);
```

## Plugin Parameters

| Parameter | Type | Values | Default | Description |
|-----------|------|--------|---------|-------------|
| `interpolation_mode` | int32 | 0=bilinear, 1=nearest, 2=bicubic | 0 | Interpolation method |
| `padding_mode` | int32 | 0=zeros, 1=border, 2=reflection | 0 | Out-of-bounds handling |
| `align_corners` | int32 | 0=false, 1=true | 0 | Coordinate normalization mode |

## Input/Output Specifications

### Inputs

1. **Input Tensor**: Shape `[N, C, H_in, W_in]`
   - N: Batch size
   - C: Number of channels
   - H_in: Input height
   - W_in: Input width

2. **Grid Tensor**: Shape `[N, H_out, W_out, 2]`
   - N: Batch size (must match input)
   - H_out: Output height
   - W_out: Output width
   - 2: (x, y) coordinates in normalized space [-1, 1]

### Output

- **Output Tensor**: Shape `[N, C, H_out, W_out]`
  - Same batch size and channels as input
  - Spatial dimensions match grid dimensions

## Coordinate System

The grid uses normalized coordinates in the range [-1, 1]:
- (-1, -1) corresponds to the top-left corner
- (1, 1) corresponds to the bottom-right corner

When `align_corners=True`:
- Coordinates are mapped to pixel centers
- Formula: `pixel = ((coord + 1) / 2) * (size - 1)`

When `align_corners=False`:
- Coordinates are mapped to pixel edges
- Formula: `pixel = ((coord + 1) * size - 1) / 2`

## Example: PyTorch to TensorRT Conversion

```python
import torch
import torch.nn.functional as F
import tensorrt as trt
import ctypes

# Load TensorRT plugins
ctypes.CDLL("libnvinfer_plugin.so")
trt.init_libnvinfer_plugins(None, "")

# Create a simple model with GridSample
class GridSampleModel(torch.nn.Module):
    def forward(self, input, grid):
        return F.grid_sample(input, grid, mode='bilinear', 
                           padding_mode='zeros', align_corners=False)

model = GridSampleModel()
model.eval()

# Export to ONNX
input_tensor = torch.randn(1, 3, 224, 224)
grid_tensor = torch.randn(1, 112, 112, 2)

torch.onnx.export(
    model,
    (input_tensor, grid_tensor),
    "grid_sample_model.onnx",
    input_names=['input', 'grid'],
    output_names=['output'],
    opset_version=16
)

# Convert to TensorRT
logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
parser = trt.OnnxParser(network, logger)

with open("grid_sample_model.onnx", "rb") as f:
    if not parser.parse(f.read()):
        for error in range(parser.num_errors):
            print(parser.get_error(error))
        exit(1)

config = builder.create_builder_config()
config.max_workspace_size = 1 << 30  # 1GB

# Build engine
engine = builder.build_engine(network, config)

# Serialize and save
with open("grid_sample_model.trt", "wb") as f:
    f.write(engine.serialize())

print("Successfully converted model with GridSample!")
```

## Troubleshooting

### Plugin Not Found

**Error:** `Could not find plugin: GridSample_TRT version: 1`

**Solution:**
1. Ensure `libnvinfer_plugin.so` is built and accessible
2. Call `initLibNvInferPlugins()` before parsing ONNX
3. Use `--plugins` flag with trtexec

### Incorrect Output

**Issue:** Output doesn't match PyTorch

**Checklist:**
1. Verify `align_corners` parameter matches PyTorch setting
2. Check interpolation mode (bilinear vs nearest)
3. Verify padding mode matches
4. Ensure grid coordinates are in [-1, 1] range

### Performance Issues

**Tips:**
1. Use FP16 mode if your hardware supports it
2. Ensure input tensors are properly aligned
3. Consider batch size - larger batches improve GPU utilization

## Limitations

1. **4D Tensors Only:** Currently supports only 4D input tensors (NCHW format)
2. **Bicubic Interpolation:** Basic implementation, may differ slightly from PyTorch
3. **No 5D Support:** 3D GridSample (volumetric) is not supported

## Performance

The plugin is optimized for:
- Efficient memory access patterns
- Coalesced global memory reads
- Minimal divergence in CUDA kernels

Expected performance on Jetson platforms:
- FP32: ~0.5-2ms for 224x224 input (depending on Jetson model)
- FP16: ~0.3-1ms for 224x224 input

## Contributing

If you encounter issues or have improvements:
1. Check existing issues on GitHub
2. Provide ONNX model and error logs
3. Include TensorRT version and platform details

## License

Apache License 2.0 - See LICENSE file for details

## References

- [TensorRT Documentation](https://docs.nvidia.com/deeplearning/tensorrt/)
- [ONNX GridSample Operator](https://github.com/onnx/onnx/blob/main/docs/Operators.md#GridSample)
- [PyTorch grid_sample](https://pytorch.org/docs/stable/generated/torch.nn.functional.grid_sample.html)
- [Issue #4666](https://github.com/NVIDIA/TensorRT/issues/4666)
