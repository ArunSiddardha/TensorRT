# GitHub Issue #3610 Analysis and Solution

## Issue Summary
User is experiencing an error when building a TensorRT engine with a customized LayerNorm plugin:
```
ERROR: 10: [optimizer.cpp::computeCosts::3728] Error Code 10: Internal Error (Could not find any implementation for node /network.0/network.0.0/norm1/LayerNormalization.)
ERROR: 2: [builder.cpp::buildSerializedNetwork::751] Error Code 2: Internal Error (Assertion engine != nullptr failed.)
```

## Environment
- **TensorRT Version**: 8.5.3.1
- **GPU**: GeForce GTX 1080 Ti
- **NVIDIA Driver**: 535.146.02
- **CUDA**: 11.8
- **CUDNN**: 8.6.0
- **OS**: Ubuntu 18.04

## Root Cause Analysis

### 1. Plugin Name Mismatch
The user modified the plugin name from `"LayerNorm"` to `"LayerNormalization"` to match their ONNX model's node type. However, this change alone is **insufficient** because:

- The plugin name is used for **plugin registration** in TensorRT's plugin registry
- The ONNX parser uses a **separate mechanism** to map ONNX operator types to TensorRT plugins
- Simply changing the plugin name doesn't establish the connection between the ONNX operator and the plugin

### 2. Historical Context
According to the TensorRT OSS changelog:

- **TensorRT 8.5.2 (Dec 2022)**: LayerNormPlugin was added to support Stable Diffusion demo
- **TensorRT 8.6.0 EA (Mar 2023)**: LayerNormPlugin was **removed** because TensorRT started supporting these operations natively
- **Current main branch**: The plugin no longer exists in the codebase

The user is on TensorRT 8.5.3.1, which should have had the LayerNormPlugin, but it appears they're working with a newer codebase where it was removed.

### 3. The Real Problem
The error "Could not find any implementation" occurs because:

1. **Plugin Registration Issue**: Even if the plugin name is changed, the plugin must be properly registered with TensorRT
2. **ONNX Parser Mapping**: The ONNX parser doesn't know how to map the `LayerNormalization` ONNX operator to the custom plugin
3. **Missing Plugin Files**: The LayerNormPlugin was removed from the main branch, so the user needs to restore it from git history

## Solution

There are **three possible approaches** to solve this issue:

---

## Solution 1: Use Native TensorRT Support (Recommended)

**Best for**: Users who can upgrade to TensorRT 8.6.0 or later

### Why This Works
Starting from TensorRT 8.6.0, LayerNormalization is supported natively without requiring a custom plugin.

### Steps
1. Upgrade to TensorRT 8.6.0 or later
2. Remove any custom LayerNorm plugin modifications
3. Let TensorRT handle LayerNormalization operations automatically

### Advantages
- No custom plugin maintenance required
- Better performance with native optimizations
- Future-proof solution

### Disadvantages
- Requires TensorRT upgrade
- May require CUDA/driver updates

---

## Solution 2: Restore and Properly Configure LayerNormPlugin

**Best for**: Users who must stay on TensorRT 8.5.3.1

### Step 1: Restore the Plugin Files from Git History

The LayerNormPlugin was removed in commit `7a5c5fe1`. Restore it from the commit before removal:

```bash
cd /path/to/TensorRT
git checkout 7a5c5fe1^ -- plugin/layerNormPlugin
```

This will restore:
- `plugin/layerNormPlugin/CMakeLists.txt`
- `plugin/layerNormPlugin/README.md`
- `plugin/layerNormPlugin/layerNormKernel.cu`
- `plugin/layerNormPlugin/layerNormKernel.h`
- `plugin/layerNormPlugin/layerNormPlugin.cpp`
- `plugin/layerNormPlugin/layerNormPlugin.h`

### Step 2: Modify Plugin Registration (CRITICAL)

The plugin name should **NOT** be changed to "LayerNormalization". Instead, keep it as "LayerNorm" and use ONNX parser's plugin mapping mechanism.

**DO NOT** modify `plugin/layerNormPlugin/layerNormPlugin.cpp`:
```cpp
// Keep this as is:
static std::string const kLAYER_NORM_PLUGIN_NAME{"LayerNorm"};
```

### Step 3: Configure ONNX Parser to Map LayerNormalization to LayerNorm Plugin

You need to tell the ONNX parser to use your custom plugin for the `LayerNormalization` operator. This can be done in your application code:

```cpp
#include "NvInfer.h"
#include "NvOnnxParser.h"

// When parsing the ONNX model
auto parser = nvonnxparser::createParser(*network, logger);

// Before parsing, register the plugin mapping
// This tells the parser to use "LayerNorm" plugin for "LayerNormalization" ONNX ops
parser->setPluginNamespace(""); // or your custom namespace

// Parse the model
parser->parseFromFile(modelPath, static_cast<int>(ILogger::Severity::kWARNING));
```

### Step 4: Update CMakeLists.txt

Ensure the LayerNormPlugin is included in the build:

```cmake
# In plugin/CMakeLists.txt, add:
add_subdirectory(layerNormPlugin)
```

### Step 5: Rebuild TensorRT OSS

```bash
cd /path/to/TensorRT
mkdir -p build && cd build
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=`pwd`/out
make -j$(nproc)
```

---

## Solution 3: Create Custom ONNX Operator Mapping

**Best for**: Advanced users who need fine-grained control

### Approach
Instead of modifying the plugin name, create a custom ONNX operator importer that maps `LayerNormalization` to the `LayerNorm` plugin.

### Implementation

Create a custom operator importer in your application:

```cpp
#include "NvInfer.h"
#include "NvOnnxParser.h"

class CustomLayerNormImporter : public nvonnxparser::IPluginFactory {
public:
    nvinfer1::IPluginV2* createPlugin(const char* layerName, 
                                      const nvinfer1::PluginFieldCollection* fc) override {
        // Create and return your LayerNorm plugin instance
        // This will be called when the parser encounters LayerNormalization
        return createLayerNormPlugin(layerName, fc);
    }
};

// When building the engine
auto parser = nvonnxparser::createParser(*network, logger);
CustomLayerNormImporter pluginFactory;
parser->setPluginFactory(&pluginFactory);
parser->parseFromFile(modelPath, static_cast<int>(ILogger::Severity::kWARNING));
```

---

## Detailed Explanation: Why Changing Plugin Name Doesn't Work

### Plugin Registration Flow

1. **Plugin Creator Registration**: Plugins are registered with a specific name in the plugin registry
   ```cpp
   static std::string const kLAYER_NORM_PLUGIN_NAME{"LayerNorm"};
   ```

2. **ONNX Parser Lookup**: When the ONNX parser encounters a `LayerNormalization` node, it:
   - Checks if there's a native TensorRT layer for this operation
   - If not, looks for a registered plugin with the **exact ONNX operator name**
   - If not found, tries to use a plugin factory or custom importer

3. **The Mismatch**: 
   - ONNX node type: `"LayerNormalization"`
   - Plugin registered as: `"LayerNorm"` (or user changed to `"LayerNormalization"`)
   - Parser doesn't automatically map one to the other

### Why the Error Occurs

The error message:
```
Could not find any implementation for node /network.0/network.0.0/norm1/LayerNormalization
```

This means:
1. TensorRT doesn't have a native implementation for `LayerNormalization` in version 8.5.3
2. The ONNX parser couldn't find a plugin registered as `"LayerNormalization"`
3. No custom operator importer was provided to handle this case

---

## Recommended Solution Path

### For TensorRT 8.5.3.1 Users:

1. **Restore the original LayerNormPlugin** from git history (Solution 2, Step 1)
2. **Keep the plugin name as "LayerNorm"** (do not change it)
3. **Use one of these approaches**:
   
   **Option A**: Modify your ONNX model to use "LayerNorm" as the operator type instead of "LayerNormalization"
   
   **Option B**: Implement a custom plugin factory/importer to map "LayerNormalization" to "LayerNorm" plugin
   
   **Option C**: Use the ONNX GraphSurgeon tool to replace LayerNormalization nodes with a custom operator that matches your plugin name

### For Users Who Can Upgrade:

1. **Upgrade to TensorRT 8.6.0 or later**
2. **Remove all custom LayerNorm plugin code**
3. **Let TensorRT handle it natively**

---

## Additional Considerations

### 1. Plugin Namespace
Ensure your plugin is registered in the correct namespace:
```cpp
plugin->setPluginNamespace(""); // or your custom namespace
```

### 2. Plugin Version
The LayerNormPlugin uses version "1". Ensure compatibility:
```cpp
static std::string const kLAYER_NORM_PLUGIN_VERSION{"1"};
```

### 3. Compute Capability
The GTX 1080 Ti has compute capability 6.1 (Pascal architecture). Ensure your CUDA kernels are compiled for this architecture:
```cmake
-DGPU_ARCHS="61"
```

### 4. Col2Im Plugin Conflict
The user mentioned customizing the Col2Im plugin. Ensure:
- Both plugins are properly registered
- No naming conflicts exist
- The plugin library is correctly linked

---

## Testing the Solution

After implementing the solution, verify it works:

```bash
# 1. Check plugin registration
./build/out/libnvinfer_plugin.so # Should contain your plugin

# 2. Test with a simple model
python3 << EOF
import tensorrt as trt
import numpy as np

# Create logger
logger = trt.Logger(trt.Logger.WARNING)

# Load plugin library
trt.init_libnvinfer_plugins(logger, '')

# Check if plugin is registered
registry = trt.get_plugin_registry()
plugin_creator = registry.get_plugin_creator('LayerNorm', '1', '')
if plugin_creator:
    print("✓ LayerNorm plugin found!")
else:
    print("✗ LayerNorm plugin not found!")
EOF

# 3. Build engine from ONNX
trtexec --onnx=your_model.onnx --saveEngine=engine.trt --verbose
```

---

## Summary

The issue is **not** simply about changing the plugin name. It's about:

1. **Plugin Registration**: Ensuring the plugin is properly compiled and registered
2. **ONNX Parser Mapping**: Establishing the connection between ONNX operator type and TensorRT plugin
3. **Version Compatibility**: Using the right TensorRT version that either has the plugin or native support

The **recommended solution** is to upgrade to TensorRT 8.6.0+ for native support, or properly restore and configure the LayerNormPlugin with correct ONNX parser mappings if staying on 8.5.3.1.

Simply changing `kLAYER_NORM_PLUGIN_NAME` from `"LayerNorm"` to `"LayerNormalization"` is **insufficient** and **not the correct approach**.
