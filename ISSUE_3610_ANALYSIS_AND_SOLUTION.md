# GitHub Issue #3610 - Analysis and Solution

## Issue Summary
User is experiencing an error when building a TensorRT engine with a custom ONNX model containing `LayerNormalization` nodes:
```
ERROR: 10: [optimizer.cpp::computeCosts::3728] Error Code 10: Internal Error (Could not find any implementation for node /network.0/network.0.0/norm1/LayerNormalization.)
```

## Root Cause Analysis

### 1. Plugin Lifecycle
The `LayerNormPlugin` was:
- **Added**: TensorRT 8.5.2 (December 2022) - commit `27e9608b`
- **Removed**: TensorRT 8.6.0 EA (March 2023) - commit `7a5c5fe1`
- **Reason for removal**: TensorRT 8.6.0+ supports LayerNormalization natively without requiring plugins

### 2. The Actual Problem
The user is using **TensorRT 8.5.3.1**, which should have the LayerNorm plugin, but:

1. **Plugin Name Mismatch**: The original plugin name is `"LayerNorm"` but ONNX uses `"LayerNormalization"` as the operator type
2. **Incomplete Plugin Registration**: Simply changing the plugin name string is insufficient - the plugin must be properly registered with the ONNX parser
3. **Missing Plugin Implementation**: The error indicates TensorRT cannot find ANY implementation, suggesting either:
   - The plugin wasn't properly compiled/linked
   - The plugin wasn't registered with the plugin registry
   - The ONNX parser doesn't know to use this plugin for LayerNormalization ops

## Why the User's Approach Didn't Work

The user modified:
```cpp
- static std::string const kLAYER_NORM_PLUGIN_NAME{"LayerNorm"};
+ static std::string const kLAYER_NORM_PLUGIN_NAME{"LayerNormalization"};
```

**This is insufficient because:**
1. The plugin name is used for plugin registry lookup, not ONNX operator matching
2. ONNX parser needs explicit mapping from ONNX operator type to TensorRT plugin
3. The plugin creator's name must also match for proper registration

## Solutions

### Solution 1: Upgrade to TensorRT 8.6.0+ (RECOMMENDED)
**Best approach**: Upgrade to TensorRT 8.6.0 or later where LayerNormalization is natively supported.

**Advantages:**
- No custom plugin needed
- Better performance (native implementation)
- Official support and maintenance
- No compilation required

**Steps:**
1. Upgrade TensorRT to version 8.6.0 or later
2. Rebuild your engine without any custom plugins
3. The LayerNormalization operator will be handled automatically

### Solution 2: Use the Plugin with Proper ONNX Mapping (For TensorRT 8.5.x)
If you must stay on TensorRT 8.5.3.1, you need to properly map the ONNX operator to the plugin.

#### Option A: Modify ONNX Model
Change the ONNX model's operator type from `LayerNormalization` to `LayerNorm`:

```python
import onnx
from onnx import helper

# Load your model
model = onnx.load("your_model.onnx")

# Find and rename LayerNormalization nodes to LayerNorm
for node in model.graph.node:
    if node.op_type == "LayerNormalization":
        node.op_type = "LayerNorm"

# Save modified model
onnx.save(model, "your_model_modified.onnx")
```

#### Option B: Create Custom ONNX Parser Plugin Mapping
If you have access to modify the ONNX parser, add a mapping:

1. **Keep the original plugin name** (revert your change):
```cpp
static std::string const kLAYER_NORM_PLUGIN_NAME{"LayerNorm"};
```

2. **Add ONNX operator mapping** in the parser (if you have parser source access):
```cpp
// In the ONNX parser's operator import registry
DEFINE_BUILTIN_OP_IMPORTER(LayerNormalization)
{
    // Map to LayerNorm plugin
    return importLayerNorm(ctx, node, inputs);
}
```

#### Option C: Use Plugin with Domain Specification
Modify your ONNX model to use a custom domain and explicitly reference the plugin:

```python
import onnx
from onnx import helper

# Create LayerNorm node with custom domain
layer_norm_node = helper.make_node(
    'LayerNorm',  # Use plugin name
    inputs=['input', 'scale', 'bias'],
    outputs=['output'],
    domain='com.nvidia.tensorrt',  # Custom domain
    epsilon=1e-5,
    axis=-1
)
```

### Solution 3: Restore and Properly Build the Plugin (For Current Main Branch)
If you're working with the current TensorRT OSS main branch (10.x), the plugin was removed. To restore it:

#### Step 1: Retrieve the Plugin from Git History
```bash
cd TensorRT
git checkout 7a5c5fe1^ -- plugin/layerNormPlugin
```

#### Step 2: Update CMakeLists.txt
Add to `plugin/CMakeLists.txt`:
```cmake
add_subdirectory(layerNormPlugin)
```

#### Step 3: Register the Plugin
Ensure the plugin is registered in `plugin/api/inferPlugin.cpp`:
```cpp
#include "layerNormPlugin/layerNormPlugin.h"

// In initLibNvInferPlugins function:
initializePlugin<nvinfer1::plugin::LayerNormPluginCreator>(logger, libNamespace);
```

#### Step 4: Build
```bash
mkdir -p build && cd build
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=`pwd`/out
make -j$(nproc)
```

## Verification Steps

After implementing any solution:

1. **Verify Plugin Registration**:
```cpp
auto* registry = getPluginRegistry();
auto* creator = registry->getPluginCreator("LayerNorm", "1");
if (creator) {
    std::cout << "Plugin registered successfully" << std::endl;
}
```

2. **Check Available Plugins**:
```bash
trtexec --help | grep -i layer
```

3. **Test Engine Building**:
```bash
trtexec --onnx=your_model.onnx --saveEngine=engine.trt --verbose
```

## Additional Considerations

### For TensorRT 8.5.3.1 Users:
- The plugin should already be in your TensorRT installation
- Check if `libnvinfer_plugin.so` contains the LayerNorm plugin:
  ```bash
  nm -D libnvinfer_plugin.so | grep LayerNorm
  ```
- Ensure you're linking against the plugin library:
  ```cpp
  #include "NvInferPlugin.h"
  initLibNvInferPlugins(&logger, "");
  ```

### Common Pitfalls:
1. **Not initializing plugin library**: Always call `initLibNvInferPlugins()` before building engines
2. **Version mismatch**: Ensure TensorRT runtime version matches the version used to build plugins
3. **Missing plugin library**: Verify `libnvinfer_plugin.so` is in your library path
4. **Incorrect plugin name**: Plugin name in registry must match exactly

## Recommended Action Plan

**For the user reporting this issue:**

1. **Immediate Fix** (if possible): Upgrade to TensorRT 8.6.0+
   - This is the cleanest solution
   - No custom code needed
   - Better performance

2. **If stuck on 8.5.3.1**: Modify your ONNX model
   - Change `LayerNormalization` to `LayerNorm` in the ONNX graph
   - Revert your plugin name change
   - Ensure plugin library is properly initialized

3. **Verify Setup**:
   ```cpp
   #include "NvInferPlugin.h"
   
   // In your code before building engine:
   initLibNvInferPlugins(&gLogger, "");
   ```

## References

- TensorRT 8.5.2 Release Notes: LayerNorm plugin added
- TensorRT 8.6.0 EA Release Notes: Native LayerNormalization support
- Commit `27e9608b`: Added LayerNormPlugin
- Commit `7a5c5fe1`: Removed SD plugins including LayerNorm
- ONNX LayerNormalization spec: https://github.com/onnx/onnx/blob/main/docs/Operators.md#LayerNormalization
