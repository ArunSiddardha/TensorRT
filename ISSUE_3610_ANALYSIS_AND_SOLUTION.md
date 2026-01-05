# GitHub Issue #3610 - Analysis and Solution

## Issue Summary
**Error**: `Could not find any implementation for node /network.0/network.0.0/norm1/LayerNormalization`

**User Environment**:
- TensorRT Version: 8.5.3.1
- CUDA: 11.8
- cuDNN: 8.6.0
- GPU: GeForce GTX 1080 Ti
- OS: Ubuntu 18.04

## Root Cause Analysis

### 1. Historical Context
The `LayerNormPlugin` had the following lifecycle in TensorRT OSS:

- **TensorRT 8.5.2 (Dec 2022)**: `LayerNormPlugin` was **added** to support Stable Diffusion demo
  - Location: `plugin/layerNormPlugin/layerNormPlugin.cpp`
  - Plugin name: `"LayerNorm"`
  
- **TensorRT 8.6.0 EA (Mar 2023)**: `LayerNormPlugin` was **removed**
  - Reason: TensorRT core added native support for LayerNormalization
  - The ONNX parser now uses `INetworkDefinition::addNormalization()` instead of plugins

### 2. The User's Mistake

The user attempted to modify the plugin name from `"LayerNorm"` to `"LayerNormalization"`:

```cpp
// User's attempted change (INCORRECT APPROACH)
- static std::string const kLAYER_NORM_PLUGIN_NAME{"LayerNorm"};
+ static std::string const kLAYER_NORM_PLUGIN_NAME{"LayerNormalization"};
```

**Why this doesn't work**:
1. The ONNX operator name is `LayerNormalization`, but the plugin name was `LayerNorm`
2. The ONNX parser in TensorRT 8.5.x did NOT use the LayerNormPlugin for ONNX LayerNormalization nodes
3. Instead, the ONNX parser used TensorRT's native `addNormalization()` layer
4. Changing the plugin name doesn't help because the ONNX parser wasn't looking for a plugin in the first place

### 3. The Real Problem

Looking at the ONNX parser code (from current TensorRT):

```cpp
// parsers/onnx/onnxOpImporters.cpp
DEFINE_BUILTIN_OP_IMPORTER(LayerNormalization)
{
    // ... code to prepare inputs ...
    
    // Uses TensorRT's native normalization layer
    auto* layer = N_CHECK(ctx->network()->addNormalization(*input, *scale, *bias, axesMask));
    layer->setEpsilon(epsilon);
    // ...
}
```

The ONNX parser uses TensorRT's **native normalization layer**, not a plugin. The error message indicates that TensorRT's optimizer cannot find a suitable implementation (tactic) for this layer on the user's hardware/configuration.

## Why The Error Occurs

The error `Could not find any implementation for node` typically occurs when:

1. **Unsupported data type**: The layer uses a data type not supported by available tactics
2. **Unsupported dimensions**: The input dimensions are incompatible with available implementations
3. **Hardware limitations**: The GPU doesn't support required operations (unlikely for GTX 1080 Ti)
4. **Custom plugin interference**: A custom plugin (like the modified Col2Im) may have corrupted the plugin registry
5. **Build configuration issues**: Missing or incompatible TensorRT libraries after recompilation

## Solutions

### Solution 1: Use TensorRT 8.6.0 or Later (RECOMMENDED)

**Upgrade to TensorRT 8.6.0+** where LayerNormalization support is more mature and stable.

**Benefits**:
- Better native support for LayerNormalization
- No need for custom plugins
- Better optimization and performance
- Active support and bug fixes

**Steps**:
1. Download TensorRT 8.6.1 or later from NVIDIA Developer Zone
2. Rebuild your custom Col2Im plugin against the new TensorRT version
3. Rebuild your engine

### Solution 2: Debug the Current Setup (TensorRT 8.5.3.1)

If you must stay on TensorRT 8.5.3.1, investigate these potential issues:

#### A. Check Plugin Registry Corruption

Your custom Col2Im plugin modification may have corrupted the plugin registry. Verify:

```cpp
// In your application code, before building the engine:
#include "NvInferPlugin.h"

// Initialize the plugin library
initLibNvInferPlugins(&gLogger, "");

// List all registered plugins (debugging)
auto* registry = getPluginRegistry();
std::cout << "Registered plugins:" << std::endl;
// Iterate and print plugin names
```

#### B. Verify TensorRT Library Consistency

After recompiling TensorRT with your custom Col2Im plugin:

```bash
# Ensure all TensorRT libraries are from the same build
ldd /path/to/your/application | grep nvinfer

# Check that libnvinfer_plugin.so is your custom-built version
ls -la /usr/lib/x86_64-linux-gnu/libnvinfer_plugin.so*

# Verify library versions match
strings /usr/lib/x86_64-linux-gnu/libnvinfer.so.8 | grep "8.5.3"
strings /usr/lib/x86_64-linux-gnu/libnvinfer_plugin.so.8 | grep "8.5.3"
```

#### C. Enable Verbose Logging

```cpp
// In your engine building code
config->setProfilingVerbosity(nvinfer1::ProfilingVerbosity::kDETAILED);

// Set logger to VERBOSE
class Logger : public nvinfer1::ILogger {
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kVERBOSE) {
            std::cout << msg << std::endl;
        }
    }
} gLogger;
```

#### D. Try Different Builder Configurations

```cpp
// Increase workspace size
config->setMaxWorkspaceSize(4ULL << 30); // 4GB

// Try different precision modes
config->setFlag(nvinfer1::BuilderFlag::kFP16);

// Disable tactics that might be problematic
// (This requires TensorRT 8.6+, not available in 8.5.3)
```

#### E. Inspect the ONNX Model

```python
import onnx
import onnx.helper as helper

model = onnx.load("your_model.onnx")

# Find LayerNormalization nodes
for node in model.graph.node:
    if node.op_type == "LayerNormalization":
        print(f"Node: {node.name}")
        print(f"  Inputs: {node.input}")
        print(f"  Outputs: {node.output}")
        print(f"  Attributes: {node.attribute}")
        
        # Check input shapes
        for input_name in node.input:
            for value_info in model.graph.value_info:
                if value_info.name == input_name:
                    print(f"  Input shape: {value_info.type.tensor_type.shape}")
```

Check for:
- Unusual data types (INT8, UINT8, etc.)
- Dynamic dimensions that might cause issues
- Attributes that might not be supported

### Solution 3: Create a Custom LayerNormalization Plugin (WORKAROUND)

If native support is failing, create a custom plugin as a workaround:

#### Step 1: Create the Plugin Structure

Since the `layerNormPlugin` directory doesn't exist in the current codebase, you would need to:

1. Check out TensorRT OSS version 8.5.2 or 8.5.3 where the plugin existed
2. Copy the `plugin/layerNormPlugin` directory
3. Modify it for your needs

However, **this is not recommended** because:
- The plugin was removed for good reasons (native support is better)
- It adds maintenance burden
- It may not solve the underlying issue

### Solution 4: Simplify the Model

If the LayerNormalization is causing issues, consider:

1. **Export with different opset**: Try ONNX opset 13 or 14 instead of newer versions
2. **Fuse operations**: Some frameworks can fuse LayerNorm with adjacent operations
3. **Replace with equivalent ops**: Decompose LayerNorm into basic operations

```python
# Example: Export with specific opset
torch.onnx.export(
    model,
    dummy_input,
    "model.onnx",
    opset_version=13,  # Try different opset versions
    # ...
)
```

## Recommended Action Plan

1. **Immediate**: Verify your custom-built TensorRT libraries are correctly installed and consistent
2. **Short-term**: Enable verbose logging and inspect the exact error details
3. **Long-term**: Upgrade to TensorRT 8.6.1+ or current version (10.x) for better support

## Additional Notes

### For Current TensorRT Versions (10.x)

The current TensorRT OSS (version 10.14+) handles LayerNormalization through:

1. **ONNX Parser**: `parsers/onnx/onnxOpImporters.cpp` - `DEFINE_BUILTIN_OP_IMPORTER(LayerNormalization)`
2. **Native Layer**: Uses `INetworkDefinition::addNormalization()`
3. **No Plugin Required**: The operation is fully supported natively

### Related Plugins Still Available

If you need similar functionality, these plugins are still available:
- `skipLayerNormPlugin`: Combines skip connection with layer normalization (for BERT-like models)
- `embLayerNormPlugin`: Embedding + LayerNorm fusion (for BERT-like models)
- `groupNormalizationPlugin`: Group normalization (different from layer norm)

## Conclusion

The user's approach of renaming the plugin is incorrect because:
1. The ONNX parser doesn't use the LayerNormPlugin for LayerNormalization nodes
2. The plugin was removed in TensorRT 8.6.0 because native support was added
3. The real issue is likely related to the custom TensorRT build or configuration

**Recommended solution**: Upgrade to TensorRT 8.6.1+ or investigate the custom build configuration for issues.
