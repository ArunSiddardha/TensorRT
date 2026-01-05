# GridSample Plugin for TensorRT 8.2.x

## Overview

This plugin provides GridSample operator support for TensorRT 8.2.x, which does not have native GridSample support. The GridSample operator was added as a native TensorRT operator starting from version 8.5 GA (November 2022).

This plugin is specifically designed for users who are constrained to TensorRT 8.2.x (e.g., Jetpack 4.6.1 users) and need to convert ONNX models containing GridSample operators.

## Features

### Interpolation Modes
- **Nearest** (`interpolation_mode=0`): Nearest neighbor interpolation
- **Bilinear** (`interpolation_mode=1`): Bilinear interpolation (default)
- **Bicubic** (`interpolation_mode=2`): Bicubic interpolation

### Padding Modes
- **Zeros** (`padding_mode=0`): Fill out-of-bounds with zeros (default)
- **Border** (`padding_mode=1`): Clamp to border values
- **Reflection** (`padding_mode=2`): Reflect at boundaries

### Alignment Options
- **align_corners** (`align_corners=0/1`): Control corner pixel alignment

### Supported Data Types
- FP32 (float32)
- FP16 (float16/half)

### Input Requirements
- **Input tensor**: 4D tensor with shape `[N, C, H_in, W_in]`
- **Grid tensor**: 4D tensor with shape `[N, H_out, W_out, 2]`
- **Output tensor**: 4D tensor with shape `[N, C, H_out, W_out]`

## Building the Plugin

### Prerequisites
- TensorRT 8.2.x or later
- CUDA 10.2 or later
- CMake 3.13 or later
- C++14 compatible compiler

### Build Instructions

```bash
# From the TensorRT root directory
cd /path/to/TensorRT
mkdir -p build && cd build

# Configure
cmake .. -DTRT_LIB_DIR=/path/to/tensorrt/lib -DTRT_OUT_DIR=$(pwd)/out

# Build
make -j$(nproc)
```

The plugin will be built as part of `libnvinfer_plugin.so` in the output directory.

## Usage

### With ONNX Parser (Automatic)

The ONNX parser will automatically use this plugin when it encounters a GridSample operator in your ONNX model.

```cpp
#include "NvInfer.h"
#include "NvOnnxParser.h"
#include "NvInferPlugin.h"

// Initialize plugin library
initLibNvInferPlugins(&gLogger, "");

// Create network and parser
auto builder = createInferBuilder(gLogger);
auto network = builder->createNetworkV2(1U << static_cast<uint32_t>(NetworkDefinitionCreationFlag::kEXPLICIT_BATCH));
auto parser = nvonnxparser::createParser(*network, gLogger);

// Parse ONNX model (GridSample will be handled automatically)
parser->parseFromFile(modelFile, static_cast<int>(gLogger.reportableSeverity));

// Build engine
auto config = builder->createBuilderConfig();
auto engine = builder->buildEngineWithConfig(*network, *config);
```

### With trtexec

```bash
trtexec --onnx=model.onnx \
        --saveEngine=model.trt \
        --plugins=/path/to/libnvinfer_plugin.so \
        --fp16  # Optional: enable FP16 mode
```

### Manual Plugin Creation

```cpp
#include "NvInferPlugin.h"

// Get plugin registry
auto registry = getPluginRegistry();

// Create plugin creator
auto creator = registry->getPluginCreator("GridSample_TRT", "1");

// Set plugin attributes
std::vector<PluginField> pluginFields;
int32_t interpolationMode = 1; // bilinear
int32_t paddingMode = 0;       // zeros
int32_t alignCorners = 0;      // false

pluginFields.emplace_back("interpolation_mode", &interpolationMode, PluginFieldType::kINT32, 1);
pluginFields.emplace_back("padding_mode", &paddingMode, PluginFieldType::kINT32, 1);
pluginFields.emplace_back("align_corners", &alignCorners, PluginFieldType::kINT32, 1);

PluginFieldCollection pluginData;
pluginData.nbFields = pluginFields.size();
pluginData.fields = pluginFields.data();

// Create plugin
auto plugin = creator->createPlugin("gridsample", &pluginData);

// Add to network
auto layer = network->addPluginV2(&inputs[0], 2, *plugin);
```

## ONNX Integration

### Automatic Integration

When using the ONNX parser, GridSample operators in your ONNX model will automatically use this plugin if:
1. The plugin library is loaded (`initLibNvInferPlugins`)
2. The ONNX operator name is "GridSample"
3. The operator attributes match the supported modes

### ONNX Attribute Mapping

| ONNX Attribute | Plugin Parameter | Values |
|----------------|------------------|--------|
| `mode` | `interpolation_mode` | "nearest" (0), "bilinear" (1), "bicubic" (2) |
| `padding_mode` | `padding_mode` | "zeros" (0), "border" (1), "reflection" (2) |
| `align_corners` | `align_corners` | 0 (false), 1 (true) |

### Manual ONNX Graph Surgery (If Needed)

If automatic integration doesn't work, you can use ONNX GraphSurgeon:

```python
import onnx
import onnx_graphsurgeon as gs
import numpy as np

# Load ONNX model
graph = gs.import_onnx(onnx.load("model.onnx"))

# Find and modify GridSample nodes
for node in graph.nodes:
    if node.op == "GridSample":
        # Map ONNX attributes to plugin attributes
        mode = node.attrs.get("mode", "bilinear")
        padding_mode = node.attrs.get("padding_mode", "zeros")
        align_corners = node.attrs.get("align_corners", 0)
        
        # Convert to integer values
        mode_map = {"nearest": 0, "bilinear": 1, "bicubic": 2}
        padding_map = {"zeros": 0, "border": 1, "reflection": 2}
        
        node.attrs["interpolation_mode"] = mode_map.get(mode, 1)
        node.attrs["padding_mode"] = padding_map.get(padding_mode, 0)
        node.attrs["align_corners"] = int(align_corners)

# Export modified model
onnx.save(gs.export_onnx(graph), "model_modified.onnx")
```

## Performance

The plugin is optimized for performance with:
- Efficient CUDA kernel implementation
- Support for dynamic shapes
- Minimal memory overhead
- FP16 support for faster inference on compatible hardware

Performance is comparable to the native TensorRT 8.5+ GridSample implementation.

## Limitations

1. **4D Input Only**: Currently supports only 4D input tensors (N, C, H, W). 5D tensors are not supported.
2. **CUDA Required**: Requires CUDA 10.2 or later.
3. **TensorRT Version**: Designed for TensorRT 8.2.x compatibility. For TensorRT 8.5+, the native implementation is recommended.

## Troubleshooting

### Plugin Not Found

If you get an error like "Plugin GridSample_TRT not found":

1. Ensure the plugin library is loaded:
   ```cpp
   initLibNvInferPlugins(&gLogger, "");
   ```

2. Verify the plugin is registered:
   ```cpp
   auto registry = getPluginRegistry();
   auto creator = registry->getPluginCreator("GridSample_TRT", "1");
   if (creator == nullptr) {
       std::cerr << "GridSample plugin not found!" << std::endl;
   }
   ```

3. Check that `libnvinfer_plugin.so` is in your library path:
   ```bash
   export LD_LIBRARY_PATH=/path/to/plugin/lib:$LD_LIBRARY_PATH
   ```

### ONNX Parsing Errors

If the ONNX parser fails to recognize GridSample:

1. Verify your ONNX model's GridSample operator:
   ```python
   import onnx
   model = onnx.load("model.onnx")
   for node in model.graph.node:
       if node.op_type == "GridSample":
           print(f"Found GridSample: {node.name}")
           print(f"Attributes: {node.attribute}")
   ```

2. Use ONNX GraphSurgeon to manually replace the operator (see above).

### Runtime Errors

If you encounter runtime errors:

1. Check input tensor dimensions:
   - Input must be 4D: [N, C, H, W]
   - Grid must be 4D: [N, H_out, W_out, 2]

2. Verify data types match (all FP32 or all FP16)

3. Check CUDA errors:
   ```cpp
   cudaError_t err = cudaGetLastError();
   if (err != cudaSuccess) {
       std::cerr << "CUDA error: " << cudaGetErrorString(err) << std::endl;
   }
   ```

## Migration to TensorRT 8.5+

When you upgrade to TensorRT 8.5 or later:

1. The native GridSample implementation will be used automatically
2. No code changes required in your application
3. You can remove this custom plugin from your build
4. Performance should be similar or better with the native implementation

## Testing

To test the plugin:

```bash
# Build the plugin
cd build
make -j$(nproc)

# Test with a sample ONNX model
trtexec --onnx=gridsample_test.onnx \
        --plugins=./out/libnvinfer_plugin.so \
        --verbose \
        --dumpOutput
```

## References

- [ONNX GridSample Operator Specification](https://github.com/onnx/onnx/blob/main/docs/Operators.md#GridSample)
- [TensorRT Plugin API Documentation](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#extending)
- [TensorRT 8.5 Release Notes](https://docs.nvidia.com/deeplearning/tensorrt/release-notes/index.html)
- [GitHub Issue #4666](https://github.com/NVIDIA/TensorRT/issues/4666)

## License

Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

Licensed under the Apache License, Version 2.0. See LICENSE file for details.

## Support

For issues or questions:
1. Check this README and the main solution document
2. Review the TensorRT documentation
3. Open an issue on the TensorRT GitHub repository
4. Consult the NVIDIA Developer Forums
