# Fix for GitHub Issue #3610: LayerNormalization Plugin Error

## Quick Summary

**Problem**: TensorRT 8.5.3.1 fails to build engine with error:
```
ERROR: Could not find any implementation for node /network.0/network.0.0/norm1/LayerNormalization.
```

**Root Cause**: Mismatch between ONNX operator name (`LayerNormalization`) and TensorRT plugin name (`LayerNorm`)

**Quick Fix**: Use the provided Python script to rename operators in your ONNX model

## Files Provided

1. **ISSUE_3610_ANALYSIS_AND_SOLUTION.md** - Detailed analysis and multiple solution approaches
2. **fix_layernorm_onnx.py** - Python script to fix ONNX models automatically
3. **layernorm_plugin_example.cpp** - C++ example showing proper plugin usage
4. **This README** - Quick start guide

## Quick Start Guide

### Option 1: Fix Your ONNX Model (Recommended for TensorRT 8.5.x)

#### Step 1: Install Dependencies
```bash
pip install onnx
```

#### Step 2: Fix Your Model
```bash
python fix_layernorm_onnx.py your_model.onnx your_model_fixed.onnx
```

#### Step 3: Use the Fixed Model
```cpp
#include "NvInferPlugin.h"

// Initialize plugins BEFORE building engine
initLibNvInferPlugins(&logger, "");

// Now build your engine with the fixed ONNX model
// ... rest of your code
```

### Option 2: Upgrade TensorRT (Best Long-term Solution)

Upgrade to **TensorRT 8.6.0 or later** where `LayerNormalization` is natively supported:

```bash
# No plugin needed, no model modification required
# Just use your original ONNX model directly
```

**Benefits:**
- No custom plugins needed
- Better performance
- Official support
- No code changes required

## Detailed Usage

### Using the Python Fix Script

#### Basic Usage
```bash
python fix_layernorm_onnx.py input.onnx output.onnx
```

#### Verbose Mode (see what's being changed)
```bash
python fix_layernorm_onnx.py input.onnx output.onnx --verbose
```

#### Analyze Only (don't modify)
```bash
python fix_layernorm_onnx.py input.onnx --info-only
```

### Using the C++ Example

#### Compile
```bash
g++ -std=c++14 layernorm_plugin_example.cpp -o layernorm_example \
    -I/path/to/TensorRT/include \
    -L/path/to/TensorRT/lib \
    -lnvinfer -lnvonnxparser -lnvinfer_plugin
```

#### Run
```bash
./layernorm_example your_model_fixed.onnx output_engine.trt
```

The example will:
1. Initialize the plugin library
2. Verify LayerNorm plugin is registered
3. List all available plugins
4. Build the engine from your ONNX model
5. Save the engine to a file

## Understanding the Problem

### Why This Happens

1. **ONNX Standard**: Uses operator name `LayerNormalization`
2. **TensorRT 8.5.x Plugin**: Named `LayerNorm` (different!)
3. **TensorRT 8.6.0+**: Native support for `LayerNormalization` (no plugin needed)

### Timeline

- **TensorRT 8.5.2** (Dec 2022): LayerNorm plugin added
- **TensorRT 8.5.3** (Jan 2023): Plugin still present
- **TensorRT 8.6.0 EA** (Mar 2023): Plugin removed, native support added
- **TensorRT 8.6.0+**: LayerNormalization works out of the box

### Why Simply Renaming the Plugin Doesn't Work

The user tried:
```cpp
// This alone is NOT sufficient!
static std::string const kLAYER_NORM_PLUGIN_NAME{"LayerNormalization"};
```

**This fails because:**
1. Plugin name is for registry lookup, not ONNX operator matching
2. ONNX parser needs explicit mapping from operator to plugin
3. Requires recompiling TensorRT from source
4. More complex than just fixing the ONNX model

## Verification Steps

### 1. Check if Plugin is Available

```bash
# Check if plugin library has LayerNorm
nm -D /path/to/libnvinfer_plugin.so | grep LayerNorm
```

### 2. Verify Plugin Registration in Code

```cpp
#include "NvInferPlugin.h"

initLibNvInferPlugins(&logger, "");

auto* registry = getPluginRegistry();
auto* creator = registry->getPluginCreator("LayerNorm", "1");

if (creator) {
    std::cout << "LayerNorm plugin is registered!" << std::endl;
} else {
    std::cout << "LayerNorm plugin NOT found!" << std::endl;
}
```

### 3. Test Engine Building

```bash
trtexec --onnx=your_model_fixed.onnx \
        --saveEngine=engine.trt \
        --verbose \
        --workspace=4096
```

## Common Issues and Solutions

### Issue 1: "Plugin not found" even after initialization

**Cause**: Using TensorRT version without LayerNorm plugin

**Solution**: 
- Check TensorRT version: Must be 8.5.2 or 8.5.3
- OR upgrade to 8.6.0+ and use original ONNX model

### Issue 2: "Assertion status == kSTATUS_SUCCESS failed"

**Cause**: Plugin found but can't execute (wrong parameters, unsupported config)

**Solution**:
- Check epsilon value (should be small, e.g., 1e-5)
- Verify axis parameter matches your model
- Check input tensor shapes

### Issue 3: Model still fails after fixing

**Cause**: Plugin library not initialized or not linked

**Solution**:
```cpp
// Add this at the start of your program
#include "NvInferPlugin.h"
initLibNvInferPlugins(&logger, "");
```

And link with:
```bash
-lnvinfer_plugin
```

### Issue 4: Different error after fixing ONNX model

**Cause**: Other unsupported operators in the model

**Solution**:
- Check TensorRT operator support for your version
- Use `trtexec` with `--verbose` to see which operator fails
- Consider using Polygraphy for debugging: `polygraphy inspect model model.onnx`

## Best Practices

### For TensorRT 8.5.x Users

1. **Always initialize plugins first**:
   ```cpp
   initLibNvInferPlugins(&logger, "");
   ```

2. **Fix ONNX models** using the provided script

3. **Verify plugin registration** before building engines

4. **Use verbose logging** during development

### For New Projects

1. **Use TensorRT 8.6.0+** - native LayerNormalization support
2. **No plugins needed** - cleaner code
3. **Better performance** - optimized native implementation

## Testing Your Fix

### Test Script
```python
import tensorrt as trt

# Initialize plugins
trt.init_libnvinfer_plugins(None, "")

# Get plugin registry
registry = trt.get_plugin_registry()

# Check for LayerNorm plugin
creator = registry.get_plugin_creator("LayerNorm", "1")

if creator:
    print("✓ LayerNorm plugin is available")
else:
    print("✗ LayerNorm plugin NOT found")
    print("\nAvailable plugins:")
    for i in range(registry.num_creators):
        c = registry.get_creator(i)
        print(f"  - {c.name} v{c.plugin_version}")
```

## Additional Resources

### Documentation
- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
- [TensorRT Plugin API](https://docs.nvidia.com/deeplearning/tensorrt/api/c_api/classnvinfer1_1_1_i_plugin_v2.html)
- [ONNX Operators](https://github.com/onnx/onnx/blob/main/docs/Operators.md)

### Tools
- **trtexec**: Command-line tool for testing TensorRT
- **Polygraphy**: NVIDIA's debugging tool for TensorRT
- **Netron**: Visualize ONNX models

### Getting Help
- [TensorRT Forums](https://forums.developer.nvidia.com/c/ai/tensorrt/)
- [TensorRT GitHub Issues](https://github.com/NVIDIA/TensorRT/issues)

## Summary

| TensorRT Version | LayerNormalization Support | Action Required |
|-----------------|---------------------------|-----------------|
| 8.5.1 and earlier | ❌ Not supported | Upgrade or use custom plugin |
| 8.5.2 - 8.5.3 | ⚠️ Via LayerNorm plugin | Fix ONNX model (rename operator) |
| 8.6.0 and later | ✅ Native support | No action needed |

**Recommended**: Upgrade to TensorRT 8.6.0+ for the best experience.

## License

These fix scripts and examples are provided as-is for helping resolve GitHub Issue #3610.
Follow the TensorRT license for any TensorRT-related code.
