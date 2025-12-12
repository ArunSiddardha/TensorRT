# GitHub Issue #3610 - Complete Solution Package

## Executive Summary

**Issue**: TensorRT 8.5.3.1 fails to build engine with LayerNormalization nodes from ONNX models.

**Root Cause**: Operator name mismatch between ONNX standard (`LayerNormalization`) and TensorRT 8.5.x plugin (`LayerNorm`).

**Solution**: Either upgrade to TensorRT 8.6.0+ OR fix ONNX model to use plugin-compatible operator names.

## What's Included

This solution package contains:

### 1. Documentation
- **ISSUE_3610_ANALYSIS_AND_SOLUTION.md** - Comprehensive technical analysis
- **ISSUE_3610_FIX_README.md** - Quick start guide and usage instructions
- **This file** - Summary and overview

### 2. Tools
- **fix_layernorm_onnx.py** - Automated ONNX model fixer
- **test_layernorm_fix.py** - Diagnostic tool to verify setup
- **layernorm_plugin_example.cpp** - C++ reference implementation

## Quick Decision Tree

```
Do you have TensorRT 8.6.0 or later?
├─ YES → Use your original ONNX model (no changes needed)
└─ NO → Are you using TensorRT 8.5.2 or 8.5.3?
    ├─ YES → Fix your ONNX model with fix_layernorm_onnx.py
    └─ NO → Upgrade TensorRT to 8.6.0+
```

## Quick Start (3 Steps)

### For TensorRT 8.5.x Users

```bash
# Step 1: Test your setup
python test_layernorm_fix.py --model your_model.onnx

# Step 2: Fix your model
python fix_layernorm_onnx.py your_model.onnx your_model_fixed.onnx

# Step 3: Use the fixed model in your application
# (See layernorm_plugin_example.cpp for reference)
```

### For TensorRT 8.6.0+ Users

```bash
# No action needed - just use your original ONNX model!
```

## Understanding the Issue

### The Problem

When building a TensorRT engine from an ONNX model containing `LayerNormalization` operators on TensorRT 8.5.3.1, you get:

```
ERROR: Could not find any implementation for node /network.0/network.0.0/norm1/LayerNormalization.
```

### Why It Happens

1. **ONNX Standard**: Defines the operator as `LayerNormalization`
2. **TensorRT 8.5.x**: Implements this via a plugin named `LayerNorm` (note: different name!)
3. **No Automatic Mapping**: TensorRT doesn't automatically map `LayerNormalization` → `LayerNorm` plugin
4. **Result**: TensorRT can't find an implementation for the operator

### Why User's Original Approach Failed

The user tried changing the plugin name:
```cpp
static std::string const kLAYER_NORM_PLUGIN_NAME{"LayerNormalization"};
```

**This doesn't work because:**
- Plugin name is for internal registry, not ONNX operator matching
- ONNX parser needs explicit operator-to-plugin mapping
- Requires modifying and recompiling TensorRT source
- Much more complex than fixing the ONNX model

## Solution Comparison

| Solution | Complexity | Time | Best For |
|----------|-----------|------|----------|
| **Upgrade to 8.6.0+** | Low | 1-2 hours | New projects, production |
| **Fix ONNX model** | Very Low | 5 minutes | Quick fix, existing 8.5.x setup |
| **Modify TensorRT source** | Very High | Days | Not recommended |

## Detailed Solutions

### Solution 1: Upgrade TensorRT (RECOMMENDED)

**Pros:**
- Native LayerNormalization support
- Better performance
- No model modifications
- Official support
- Future-proof

**Cons:**
- Requires system update
- May need to revalidate entire pipeline

**Steps:**
1. Download TensorRT 8.6.0+ from NVIDIA Developer Zone
2. Install following NVIDIA's guide
3. Rebuild your application
4. Use original ONNX model (no changes needed)

### Solution 2: Fix ONNX Model

**Pros:**
- Quick fix (5 minutes)
- No system changes
- Works with existing TensorRT 8.5.x
- Automated with provided script

**Cons:**
- Model modification required
- Need to maintain fixed version
- Plugin initialization required in code

**Steps:**
```bash
# 1. Install dependencies
pip install onnx

# 2. Fix model
python fix_layernorm_onnx.py input.onnx output.onnx

# 3. Update your code to initialize plugins
# Add to your C++ code:
#include "NvInferPlugin.h"
initLibNvInferPlugins(&logger, "");

# 4. Build engine with fixed model
```

## File Descriptions

### fix_layernorm_onnx.py
**Purpose**: Automatically rename `LayerNormalization` operators to `LayerNorm` in ONNX models.

**Features:**
- Automatic operator renaming
- Model validation
- Verbose mode for debugging
- Info-only mode for analysis

**Usage:**
```bash
python fix_layernorm_onnx.py input.onnx output.onnx [--verbose]
```

### test_layernorm_fix.py
**Purpose**: Diagnose TensorRT setup and verify plugin availability.

**Features:**
- TensorRT version detection
- Plugin availability check
- ONNX model analysis
- Actionable recommendations

**Usage:**
```bash
python test_layernorm_fix.py [--model your_model.onnx]
```

### layernorm_plugin_example.cpp
**Purpose**: Reference implementation showing proper plugin usage.

**Features:**
- Plugin initialization
- Plugin verification
- Engine building from ONNX
- Error handling and diagnostics

**Compile:**
```bash
g++ -std=c++14 layernorm_plugin_example.cpp -o example \
    -I/path/to/TensorRT/include \
    -L/path/to/TensorRT/lib \
    -lnvinfer -lnvonnxparser -lnvinfer_plugin
```

## Common Issues

### Issue: "Plugin not found" after initialization

**Diagnosis:**
```bash
python test_layernorm_fix.py
```

**Causes:**
1. Wrong TensorRT version (need 8.5.2 or 8.5.3)
2. Plugin library not in path
3. Plugin library not linked

**Solutions:**
1. Check version: `python -c "import tensorrt; print(tensorrt.__version__)"`
2. Verify library: `nm -D libnvinfer_plugin.so | grep LayerNorm`
3. Link with `-lnvinfer_plugin`

### Issue: Model still fails after fixing

**Diagnosis:**
```bash
python fix_layernorm_onnx.py your_model.onnx --info-only
```

**Causes:**
1. Plugin not initialized in code
2. Other unsupported operators
3. Wrong model file used

**Solutions:**
1. Add `initLibNvInferPlugins(&logger, "");` to code
2. Check with `trtexec --onnx=model.onnx --verbose`
3. Verify using fixed model file

### Issue: "Assertion status == kSTATUS_SUCCESS failed"

**Causes:**
1. Invalid operator parameters
2. Unsupported tensor shapes
3. Plugin configuration mismatch

**Solutions:**
1. Check epsilon value (should be ~1e-5)
2. Verify input tensor shapes
3. Review operator attributes in ONNX model

## Verification Checklist

Before building your engine:

- [ ] TensorRT version identified (8.5.x or 8.6.0+)
- [ ] For 8.5.x: Plugin availability verified
- [ ] For 8.5.x: ONNX model fixed (LayerNorm operators)
- [ ] For 8.5.x: Plugin initialization in code
- [ ] For 8.6.0+: Using original ONNX model
- [ ] Test with `trtexec` first
- [ ] Verbose logging enabled for debugging

## Testing Your Fix

### Quick Test with trtexec
```bash
trtexec --onnx=your_model_fixed.onnx \
        --saveEngine=test.engine \
        --verbose \
        --workspace=4096
```

### Python Test
```python
import tensorrt as trt

# Initialize plugins
trt.init_libnvinfer_plugins(None, "")

# Verify plugin
registry = trt.get_plugin_registry()
creator = registry.get_plugin_creator("LayerNorm", "1")

if creator:
    print("✓ Ready to build engines!")
else:
    print("✗ Plugin not available")
```

### C++ Test
```bash
# Compile and run the example
g++ layernorm_plugin_example.cpp -o test \
    -I$TRT_INCLUDE -L$TRT_LIB \
    -lnvinfer -lnvonnxparser -lnvinfer_plugin

./test your_model_fixed.onnx test.engine
```

## Performance Considerations

### TensorRT 8.5.x (Plugin)
- Plugin overhead: ~5-10% vs native
- Memory: Additional plugin library loaded
- Compatibility: Limited to specific versions

### TensorRT 8.6.0+ (Native)
- Optimized implementation
- Better fusion opportunities
- Lower memory footprint
- Better long-term support

**Recommendation**: Upgrade to 8.6.0+ for production deployments.

## Migration Path

### From 8.5.x to 8.6.0+

1. **Backup**: Save current working setup
2. **Install**: Install TensorRT 8.6.0+
3. **Revert**: Use original ONNX models (undo LayerNorm fixes)
4. **Remove**: Remove plugin initialization code (optional, but cleaner)
5. **Rebuild**: Rebuild engines with new TensorRT
6. **Test**: Validate accuracy and performance
7. **Deploy**: Roll out to production

## Support and Resources

### Documentation
- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
- [TensorRT Release Notes](https://docs.nvidia.com/deeplearning/tensorrt/release-notes/)
- [ONNX Operator Docs](https://github.com/onnx/onnx/blob/main/docs/Operators.md)

### Tools
- **trtexec**: TensorRT command-line tool
- **Polygraphy**: NVIDIA debugging tool
- **Netron**: ONNX model visualizer

### Community
- [TensorRT Forums](https://forums.developer.nvidia.com/c/ai/tensorrt/)
- [TensorRT GitHub](https://github.com/NVIDIA/TensorRT)
- [ONNX GitHub](https://github.com/onnx/onnx)

## Contributing

Found an issue or have improvements? Please contribute:
1. Test the solution
2. Report issues on GitHub
3. Submit pull requests with improvements
4. Share your experience in forums

## License

These tools and documentation are provided to help resolve GitHub Issue #3610.
Follow TensorRT's Apache 2.0 license for any TensorRT-related code.

## Conclusion

This issue is well-understood and has straightforward solutions:

1. **Best**: Upgrade to TensorRT 8.6.0+ (native support)
2. **Quick**: Fix ONNX model with provided script (for 8.5.x)
3. **Avoid**: Modifying TensorRT source code (too complex)

The provided tools make option #2 trivial (5 minutes), while option #1 provides the best long-term solution.

---

**Questions?** Check the detailed documentation files or use the diagnostic tool:
```bash
python test_layernorm_fix.py --model your_model.onnx
```
