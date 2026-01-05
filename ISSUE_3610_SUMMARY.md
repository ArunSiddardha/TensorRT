# Issue #3610 - Quick Summary

## The Problem

User is getting this error when building TensorRT engine:
```
ERROR: Could not find any implementation for node /network.0/network.0.0/norm1/LayerNormalization
```

## What the User Did (INCORRECT)

The user modified `plugin/layerNormPlugin/layerNormPlugin.cpp`:
```cpp
- static std::string const kLAYER_NORM_PLUGIN_NAME{"LayerNorm"};
+ static std::string const kLAYER_NORM_PLUGIN_NAME{"LayerNormalization"};
```

## Why This Doesn't Work

1. **The plugin doesn't exist in current TensorRT**: `LayerNormPlugin` was removed in TensorRT 8.6.0 (March 2023)
2. **The ONNX parser doesn't use this plugin**: Even in TensorRT 8.5.x, the ONNX parser uses native `addNormalization()` layer, not a plugin
3. **Wrong approach**: Renaming a plugin doesn't change how the ONNX parser handles LayerNormalization nodes

## The Real Issue

The error indicates TensorRT's optimizer cannot find a suitable implementation (tactic) for the LayerNormalization layer. This is likely caused by:

1. **Custom TensorRT build issues**: The user recompiled TensorRT with a custom Col2Im plugin, which may have:
   - Corrupted the plugin registry
   - Created library version mismatches
   - Introduced build configuration problems

2. **Library inconsistency**: Mixed TensorRT library versions after custom compilation

3. **Configuration issues**: Unsupported data types or dimensions in the model

## The Solution

### Option 1: Upgrade TensorRT (RECOMMENDED)

Upgrade to **TensorRT 8.6.1 or later** (current is 10.14+):
- Better LayerNormalization support
- More stable and optimized
- Active development and bug fixes

### Option 2: Fix Current Setup

If staying on TensorRT 8.5.3.1:

1. **Verify library consistency**:
```bash
# Check all libraries are from same version
ldd your_app | grep nvinfer
strings /usr/lib/x86_64-linux-gnu/libnvinfer.so.8 | grep "8.5.3"
strings /usr/lib/x86_64-linux-gnu/libnvinfer_plugin.so.8 | grep "8.5.3"
```

2. **Test with standard TensorRT build first**:
   - Before adding custom Col2Im plugin
   - Verify LayerNormalization works
   - Then add custom plugin

3. **Enable verbose logging**:
```cpp
// Use VERBOSE logger
class Logger : public nvinfer1::ILogger {
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kVERBOSE) {
            std::cout << msg << std::endl;
        }
    }
};

// Set detailed profiling
config->setProfilingVerbosity(nvinfer1::ProfilingVerbosity::kDETAILED);
```

4. **Check plugin initialization**:
```cpp
// Initialize plugins before building
initLibNvInferPlugins(&logger, "");
```

### Option 3: Model Modifications

If the issue persists:

1. **Try different ONNX opset**:
```python
torch.onnx.export(model, dummy_input, "model.onnx", opset_version=13)
```

2. **Verify model structure**:
```python
import onnx
model = onnx.load("model.onnx")
# Check LayerNormalization nodes for unusual configurations
```

## Key Takeaways

1. ❌ **Don't** rename plugin names expecting it to fix ONNX operator support
2. ❌ **Don't** assume plugins are used for all ONNX operators
3. ✅ **Do** verify library consistency after custom builds
4. ✅ **Do** test with standard TensorRT before adding custom plugins
5. ✅ **Do** consider upgrading to newer TensorRT versions

## How LayerNormalization Actually Works

### In TensorRT 8.5.x:
- ONNX parser uses **native** `INetworkDefinition::addNormalization()`
- No plugin involved
- Supported natively by TensorRT core

### In TensorRT 8.6.0+:
- Same as 8.5.x but with better optimization
- LayerNormPlugin was removed (no longer needed)
- Native support is more efficient

## Code Reference

In `parsers/onnx/onnxOpImporters.cpp`:
```cpp
DEFINE_BUILTIN_OP_IMPORTER(LayerNormalization)
{
    // ... prepare inputs ...
    
    // Uses NATIVE TensorRT layer, NOT a plugin
    auto* layer = N_CHECK(ctx->network()->addNormalization(*input, *scale, *bias, axesMask));
    layer->setEpsilon(epsilon);
    
    // ...
}
```

## Testing

Use the diagnostic script provided in `ISSUE_3610_DEBUGGING_GUIDE.md` to:
1. Check TensorRT version
2. Verify plugin registry
3. Test LayerNormalization support
4. Analyze your ONNX model

## Need More Help?

1. Run the diagnostic script and share output
2. Provide verbose TensorRT logs
3. Share ONNX model structure (especially LayerNormalization nodes)
4. Verify all library versions match

## Files Created

1. `ISSUE_3610_ANALYSIS_AND_SOLUTION.md` - Detailed analysis
2. `ISSUE_3610_DEBUGGING_GUIDE.md` - Diagnostic tools and code
3. `ISSUE_3610_SUMMARY.md` - This quick reference (you are here)
