# Solution for GitHub Issue #3610

## Issue: "Could not find any implementation for node LayerNormalization"

This repository contains a comprehensive analysis and solution for TensorRT GitHub Issue #3610, where users encounter errors when building engines with LayerNormalization operations.

## Quick Links

- **[Summary](ISSUE_3610_SUMMARY.md)** - Quick overview of the problem and solution
- **[Action Plan](ISSUE_3610_ACTION_PLAN.md)** - Step-by-step guide to fix the issue
- **[Debugging Guide](ISSUE_3610_DEBUGGING_GUIDE.md)** - Diagnostic tools and code
- **[Detailed Analysis](ISSUE_3610_ANALYSIS_AND_SOLUTION.md)** - In-depth technical analysis

## TL;DR

### The Problem
User modified `plugin/layerNormPlugin/layerNormPlugin.cpp` to rename the plugin from `"LayerNorm"` to `"LayerNormalization"`, expecting this would fix the error. **This approach is incorrect.**

### Why It's Wrong
1. The `LayerNormPlugin` doesn't exist in current TensorRT (removed in 8.6.0)
2. The ONNX parser uses **native** `addNormalization()` layer, not a plugin
3. Renaming a plugin doesn't change how ONNX operators are handled

### The Real Issue
The error is caused by:
- Corrupted TensorRT installation after custom plugin build
- Library version mismatches
- Configuration issues with the model or build environment

### The Solution
1. **Immediate**: Verify TensorRT installation consistency
2. **Short-term**: Test without custom plugin, rebuild if necessary
3. **Long-term**: Upgrade to TensorRT 8.6.1+ or current version (10.x)

## Quick Start

### 1. Run Diagnostic Test

```bash
# Save this as diagnose.py
cat > diagnose.py << 'EOF'
#!/usr/bin/env python3
import tensorrt as trt
import numpy as np

print(f"TensorRT Version: {trt.__version__}")

logger = trt.Logger(trt.Logger.WARNING)
trt.init_libnvinfer_plugins(logger, namespace="")

builder = trt.Builder(logger)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))

input_tensor = network.add_input(name="input", dtype=trt.float32, shape=(1, 10, 768))

scale = np.ones((768,), dtype=np.float32)
bias = np.zeros((768,), dtype=np.float32)

scale_const = network.add_constant(shape=(768,), weights=trt.Weights(scale))
bias_const = network.add_constant(shape=(768,), weights=trt.Weights(bias))

norm_layer = network.add_normalization(
    input_tensor,
    scale_const.get_output(0),
    bias_const.get_output(0),
    1 << 2
)
norm_layer.epsilon = 1e-5
network.mark_output(norm_layer.get_output(0))

config = builder.create_builder_config()
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)

engine = builder.build_serialized_network(network, config)

if engine:
    print("✓ SUCCESS: LayerNormalization is supported")
else:
    print("✗ FAILED: TensorRT installation has issues")
EOF

python3 diagnose.py
```

### 2. Interpret Results

- **✓ SUCCESS**: Your TensorRT works, issue is model-specific → See [Debugging Guide](ISSUE_3610_DEBUGGING_GUIDE.md)
- **✗ FAILED**: TensorRT installation is broken → See [Action Plan](ISSUE_3610_ACTION_PLAN.md)

## Common Scenarios

### Scenario 1: Custom Plugin Build Broke TensorRT

**Symptoms**:
- Standard operations fail after building custom plugin
- Library version mismatches

**Solution**:
```bash
# Test with original TensorRT libraries
sudo cp /path/to/original/TensorRT-8.5.3.1/lib/libnvinfer_plugin.so.8.5.3 \
        /usr/lib/x86_64-linux-gnu/
sudo ldconfig

# If this fixes it, rebuild your plugin correctly
# See Action Plan for detailed steps
```

### Scenario 2: Model-Specific Issue

**Symptoms**:
- Diagnostic test passes
- Only your specific model fails

**Solution**:
```python
# Try different ONNX opset
torch.onnx.export(model, dummy_input, "model.onnx", opset_version=13)

# Enable verbose logging
logger.min_severity = trt.Logger.VERBOSE

# Increase workspace
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
```

### Scenario 3: Need to Upgrade

**Symptoms**:
- Using TensorRT 8.5.x
- Want better performance and stability

**Solution**:
Upgrade to TensorRT 8.6.1+ or current version (10.14+)
- Better LayerNormalization support
- More optimizations
- Bug fixes

## Understanding LayerNormalization in TensorRT

### How It Works (TensorRT 8.5.x and later)

```
ONNX Model (LayerNormalization op)
         ↓
ONNX Parser (onnxOpImporters.cpp)
         ↓
TensorRT Native Layer (addNormalization)
         ↓
TensorRT Optimizer (finds best tactic)
         ↓
Engine
```

**Key Point**: No plugin is involved. It's all native TensorRT.

### Historical Context

| Version | LayerNormalization Support |
|---------|---------------------------|
| TensorRT 8.5.2 | Native support + LayerNormPlugin (for Stable Diffusion) |
| TensorRT 8.5.3 | Same as 8.5.2 |
| TensorRT 8.6.0+ | Native support only (plugin removed) |
| TensorRT 10.x | Enhanced native support |

## Files in This Solution

1. **ISSUE_3610_README.md** (this file)
   - Overview and quick start guide

2. **ISSUE_3610_SUMMARY.md**
   - Quick reference
   - Key takeaways
   - What not to do

3. **ISSUE_3610_ACTION_PLAN.md**
   - Step-by-step troubleshooting
   - Decision tree
   - Timeline estimates

4. **ISSUE_3610_DEBUGGING_GUIDE.md**
   - Diagnostic scripts (Python and C++)
   - Common issues and solutions
   - Compilation instructions

5. **ISSUE_3610_ANALYSIS_AND_SOLUTION.md**
   - Detailed technical analysis
   - Root cause explanation
   - Multiple solution approaches

## Key Takeaways

### ❌ Don't Do This
- Don't rename plugin names expecting it to fix ONNX operator support
- Don't assume all ONNX operators use plugins
- Don't mix TensorRT library versions
- Don't skip testing after custom builds

### ✅ Do This
- Verify library consistency after custom builds
- Test with standard TensorRT before adding custom plugins
- Use verbose logging to understand errors
- Consider upgrading to newer TensorRT versions
- Follow the diagnostic steps systematically

## Getting Help

If you're still stuck after following this guide:

1. **Gather Information**:
   ```bash
   # TensorRT version
   python3 -c "import tensorrt as trt; print(trt.__version__)"
   
   # CUDA version
   nvcc --version
   
   # GPU info
   nvidia-smi
   
   # Library versions
   ldd /usr/lib/x86_64-linux-gnu/libnvinfer.so.8
   ```

2. **Run Diagnostics**:
   - Execute `diagnose.py` and save output
   - Enable verbose logging in your application
   - Analyze your ONNX model structure

3. **Provide Context**:
   - What you've tried from this guide
   - Diagnostic output
   - Verbose TensorRT logs
   - Model structure (if possible)

## Additional Resources

- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
- [TensorRT Release Notes](https://docs.nvidia.com/deeplearning/tensorrt/release-notes/)
- [ONNX-TensorRT GitHub](https://github.com/onnx/onnx-tensorrt)
- [TensorRT OSS GitHub](https://github.com/NVIDIA/TensorRT)

## Contributing

If you found this solution helpful or have additional insights:
- Share your experience in the GitHub issue
- Contribute improvements to this documentation
- Help others facing similar issues

## License

This documentation follows the same Apache 2.0 license as TensorRT OSS.

---

**Last Updated**: January 2026  
**TensorRT Version Covered**: 8.5.x - 10.14.x  
**Status**: Active
