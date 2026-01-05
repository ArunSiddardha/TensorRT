# Fix Guide for GitHub Issue #3610: LayerNormalization Plugin Error

## Problem Summary

When using TensorRT 8.5.3.1 with an ONNX model containing `LayerNormalization` operators, you encounter the error:

```
ERROR: 10: [optimizer.cpp::computeCosts::3728] Error Code 10: Internal Error 
(Could not find any implementation for node /network.0/network.0.0/norm1/LayerNormalization.)
```

## Root Cause

The error occurs because:

1. **Plugin Name Mismatch**: Simply changing the plugin name constant from `"LayerNorm"` to `"LayerNormalization"` is insufficient
2. **Missing ONNX Operator Mapping**: TensorRT's ONNX parser doesn't know how to map the ONNX `LayerNormalization` operator to your custom plugin
3. **Version Differences**: TensorRT 8.5 has different plugin APIs compared to TensorRT 10.x

## Solutions (Choose One)

### Solution 1: Modify Your ONNX Model (Easiest - Recommended for TensorRT 8.5)

Instead of modifying TensorRT, modify your ONNX model to use a custom operator name that matches your plugin.

**Python Script to Modify ONNX Model:**

```python
import onnx
from onnx import helper

def rename_layernorm_operators(input_model_path, output_model_path, new_op_name="LayerNorm"):
    """
    Rename LayerNormalization operators in an ONNX model.
    
    Args:
        input_model_path: Path to input ONNX model
        output_model_path: Path to save modified ONNX model
        new_op_name: New operator name (default: "LayerNorm")
    """
    # Load the model
    model = onnx.load(input_model_path)
    
    # Track changes
    changes_made = 0
    
    # Iterate through all nodes in the graph
    for node in model.graph.node:
        if node.op_type == "LayerNormalization":
            print(f"Found LayerNormalization node: {node.name}")
            node.op_type = new_op_name
            # Keep the domain empty for standard plugins
            node.domain = ""
            changes_made += 1
            print(f"  -> Renamed to: {new_op_name}")
    
    print(f"\nTotal changes made: {changes_made}")
    
    # Verify the model is still valid
    try:
        onnx.checker.check_model(model)
        print("Model validation: PASSED")
    except Exception as e:
        print(f"Model validation: FAILED - {e}")
        return False
    
    # Save the modified model
    onnx.save(model, output_model_path)
    print(f"Modified model saved to: {output_model_path}")
    return True

# Usage
if __name__ == "__main__":
    input_path = "your_model.onnx"
    output_path = "your_model_modified.onnx"
    
    success = rename_layernorm_operators(input_path, output_path)
    if success:
        print("\nYou can now use the modified model with TensorRT!")
```

**Usage:**

```bash
python modify_onnx_model.py
```

Then use the modified model with TensorRT:

```bash
trtexec --onnx=your_model_modified.onnx --saveEngine=model.trt --plugins=libnvinfer_plugin.so
```

### Solution 2: Use TensorRT's Native LayerNormalization Support

TensorRT 8.5+ has native support for LayerNormalization. You should NOT need a custom plugin unless you have specific requirements.

**Check if native support works:**

```bash
# Try building without any plugin modifications
trtexec --onnx=your_model.onnx --saveEngine=model.trt --verbose
```

If this works, you don't need a custom plugin at all!

### Solution 3: Create a Proper Plugin with ONNX Operator Mapping (Advanced)

For TensorRT 8.5, you need to:

1. **Keep the plugin name as is** or use a custom namespace
2. **Register the plugin properly**
3. **Ensure the ONNX parser can find it**

**Modified Plugin Code for TensorRT 8.5:**

```cpp
// In your layerNormPlugin.cpp file
namespace
{
// Use the ONNX operator name
constexpr char const* kLAYER_NORM_PLUGIN_NAME{"LayerNormalization"};
constexpr char const* kLAYER_NORM_VERSION{"1"};
// Empty namespace for ONNX standard operators
constexpr char const* kLAYER_NORM_PLUGIN_NAMESPACE{""};
} // namespace

// Make sure to register the plugin
REGISTER_TENSORRT_PLUGIN(LayerNormalizationPluginCreator);
```

**Important Notes for TensorRT 8.5:**

- Use `IPluginV2DynamicExt` interface (not `IPluginV3` which is for TensorRT 10+)
- Ensure your plugin library is loaded before parsing the ONNX model
- The plugin name must exactly match the ONNX operator name

### Solution 4: Upgrade to TensorRT 10.x (For New Projects)

If you're starting a new project, consider upgrading to TensorRT 10.x, which has:

- Better ONNX operator support
- Improved plugin APIs (`IPluginV3`)
- Native LayerNormalization implementation
- The new plugin implementation provided in this repository

## Implementation for TensorRT 10.x (This Repository)

This repository now includes a complete `LayerNormalization` plugin implementation for TensorRT 10.x:

**Files Added:**
- `plugin/layerNormalizationPlugin/layerNormalizationPlugin.h`
- `plugin/layerNormalizationPlugin/layerNormalizationPlugin.cpp`
- `plugin/layerNormalizationPlugin/layerNormalizationKernel.cu`
- `plugin/layerNormalizationPlugin/CMakeLists.txt`
- `plugin/layerNormalizationPlugin/README.md`

**Building:**

```bash
cd TensorRT
mkdir -p build && cd build
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=`pwd`/out
make -j$(nproc)
```

**Testing:**

```bash
# The plugin will be automatically included in libnvinfer_plugin.so
trtexec --onnx=model_with_layernorm.onnx \
        --saveEngine=model.trt \
        --plugins=./out/libnvinfer_plugin.so \
        --verbose
```

## Verification Steps

After applying any solution, verify it works:

1. **Check Plugin Registration:**

```cpp
#include "NvInferPlugin.h"

// Initialize plugins
initLibNvInferPlugins(&gLogger, "");

// List all registered plugins
auto* registry = getPluginRegistry();
int32_t numCreators = 0;
auto** creators = registry->getPluginCreatorList(&numCreators);

for (int32_t i = 0; i < numCreators; ++i)
{
    std::cout << "Plugin: " << creators[i]->getPluginName() 
              << " Version: " << creators[i]->getPluginVersion() << std::endl;
}
```

2. **Test with trtexec:**

```bash
trtexec --onnx=your_model.onnx \
        --saveEngine=model.trt \
        --verbose \
        --dumpLayerInfo \
        --exportLayerInfo=layers.json
```

Check `layers.json` to see if LayerNormalization layers are properly recognized.

3. **Enable Verbose Logging:**

```bash
export TRT_LOGGER_VERBOSITY=VERBOSE
trtexec --onnx=your_model.onnx --saveEngine=model.trt
```

## Common Mistakes to Avoid

1. ❌ **Don't just change the plugin name constant** - This doesn't establish ONNX operator mapping
2. ❌ **Don't forget to load the plugin library** - Call `initLibNvInferPlugins()` before parsing
3. ❌ **Don't mix TensorRT versions** - Plugin APIs differ between 8.5 and 10.x
4. ❌ **Don't assume the plugin is needed** - TensorRT may have native support
5. ❌ **Don't use the wrong plugin interface** - Use `IPluginV2DynamicExt` for 8.5, `IPluginV3` for 10.x

## Debugging Tips

If you still encounter issues:

1. **Check TensorRT Version:**
```bash
dpkg -l | grep tensorrt  # On Ubuntu
```

2. **Verify Plugin Library:**
```bash
nm -D libnvinfer_plugin.so | grep LayerNorm
```

3. **Check ONNX Model:**
```python
import onnx
model = onnx.load("your_model.onnx")
for node in model.graph.node:
    if "Norm" in node.op_type:
        print(f"Node: {node.name}, Type: {node.op_type}, Domain: {node.domain}")
```

4. **Enable TensorRT Logging:**
```cpp
class Logger : public nvinfer1::ILogger
{
    void log(Severity severity, const char* msg) noexcept override
    {
        if (severity <= Severity::kVERBOSE)
            std::cout << msg << std::endl;
    }
} gLogger;
```

## Additional Resources

- [TensorRT Plugin API Documentation](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#add_custom_layer)
- [ONNX LayerNormalization Operator Spec](https://github.com/onnx/onnx/blob/main/docs/Operators.md#LayerNormalization)
- [TensorRT ONNX Parser](https://github.com/onnx/onnx-tensorrt)
- [TensorRT Release Notes](https://docs.nvidia.com/deeplearning/tensorrt/release-notes/index.html)

## Summary

**For TensorRT 8.5 users (like the issue reporter):**
- **Best Solution**: Modify your ONNX model to use "LayerNorm" instead of "LayerNormalization" (Solution 1)
- **Alternative**: Check if TensorRT's native support works (Solution 2)

**For TensorRT 10.x users:**
- Use the new `LayerNormalization` plugin provided in this repository
- The plugin is automatically built and registered

**Key Takeaway**: The error occurs because of a mismatch between the ONNX operator name and what TensorRT expects. The easiest fix is to align the names rather than trying to modify TensorRT's internals.
