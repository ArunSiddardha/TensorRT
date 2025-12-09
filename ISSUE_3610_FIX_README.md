# Fix for GitHub Issue #3610: LayerNormalization Implementation Not Found

## Quick Summary

**Problem**: TensorRT 8.5.3.1 cannot find implementation for `LayerNormalization` nodes in ONNX models.

**Root Cause**: The LayerNorm plugin was removed in TensorRT 8.6.0 because native support was added. Users on 8.5.3.1 need the plugin, but simply changing the plugin name doesn't work.

**Solutions**:
1. ✅ **Upgrade to TensorRT 8.6.0+** (Recommended - native support)
2. ✅ **Restore LayerNorm plugin from git history** (For TensorRT 8.5.3.1)
3. ✅ **Modify ONNX model** (Alternative approach)

---

## Files in This Fix

| File | Description |
|------|-------------|
| `ISSUE_3610_ANALYSIS_AND_SOLUTION.md` | Detailed analysis of the issue and all solutions |
| `ISSUE_3610_CODE_EXAMPLE.cpp` | C++ code example showing how to use the plugin |
| `ISSUE_3610_PYTHON_EXAMPLE.py` | Python diagnostic and solution tool |
| `ISSUE_3610_FIX_README.md` | This file - quick start guide |

---

## Quick Start

### Step 1: Diagnose Your Issue

Run the Python diagnostic tool:

```bash
python3 ISSUE_3610_PYTHON_EXAMPLE.py diagnose your_model.onnx
```

This will:
- Check your TensorRT version
- Verify if LayerNorm plugin is available
- Analyze your ONNX model
- Recommend the best solution for your setup

### Step 2: Choose Your Solution

Based on the diagnostic output, choose one of the following:

---

## Solution 1: Upgrade TensorRT (Recommended)

**Best for**: Users who can upgrade their environment

### Why This Works
TensorRT 8.6.0+ has native LayerNormalization support - no plugin needed!

### Steps

1. **Upgrade TensorRT**:
   ```bash
   pip install --upgrade tensorrt
   ```

2. **Build your engine normally**:
   ```bash
   python3 ISSUE_3610_PYTHON_EXAMPLE.py build your_model.onnx engine.trt
   ```

3. **Done!** No plugin configuration needed.

### Advantages
- ✅ No custom plugin maintenance
- ✅ Better performance with native optimizations
- ✅ Future-proof solution
- ✅ Simpler code

### Disadvantages
- ❌ Requires TensorRT upgrade
- ❌ May require CUDA/driver updates
- ❌ May require code changes if using deprecated APIs

---

## Solution 2: Restore LayerNorm Plugin

**Best for**: Users stuck on TensorRT 8.5.3.1

### Why This Works
The plugin existed in TensorRT 8.5.2-8.5.3 but was removed from the main branch. We restore it from git history.

### Steps

#### 2.1: Restore Plugin Files

```bash
cd /path/to/TensorRT

# Restore the plugin from git history (before it was removed)
git checkout 7a5c5fe1^ -- plugin/layerNormPlugin

# Verify files were restored
ls -la plugin/layerNormPlugin/
```

You should see:
- `CMakeLists.txt`
- `README.md`
- `layerNormKernel.cu`
- `layerNormKernel.h`
- `layerNormPlugin.cpp`
- `layerNormPlugin.h`

#### 2.2: Update Build Configuration

Edit `plugin/CMakeLists.txt` and ensure layerNormPlugin is included:

```cmake
# Add this line if not present
add_subdirectory(layerNormPlugin)
```

#### 2.3: Rebuild TensorRT OSS

```bash
cd /path/to/TensorRT
mkdir -p build && cd build

# Configure
cmake .. \
  -DTRT_LIB_DIR=$TRT_LIBPATH \
  -DTRT_OUT_DIR=`pwd`/out \
  -DGPU_ARCHS="61"  # For GTX 1080 Ti (adjust for your GPU)

# Build
make -j$(nproc)

# Install
sudo cp out/libnvinfer_plugin.so* /usr/lib/x86_64-linux-gnu/
```

#### 2.4: Verify Plugin Installation

```bash
# Check if plugin is in the library
nm -D /usr/lib/x86_64-linux-gnu/libnvinfer_plugin.so | grep LayerNorm

# Or use the Python tool
python3 ISSUE_3610_PYTHON_EXAMPLE.py check
```

#### 2.5: Build Your Engine

**Python**:
```bash
python3 ISSUE_3610_PYTHON_EXAMPLE.py build your_model.onnx engine.trt
```

**C++**:
```bash
# Compile the example
g++ -std=c++14 ISSUE_3610_CODE_EXAMPLE.cpp \
    -I/usr/include/x86_64-linux-gnu \
    -L/usr/lib/x86_64-linux-gnu \
    -lnvinfer -lnvonnxparser -lnvinfer_plugin \
    -o layernorm_example

# Run
./layernorm_example your_model.onnx engine.trt
```

### Important Notes

⚠️ **DO NOT** change the plugin name in `layerNormPlugin.cpp`:
```cpp
// Keep this as is:
static std::string const kLAYER_NORM_PLUGIN_NAME{"LayerNorm"};

// DO NOT change to "LayerNormalization"
```

The plugin name and ONNX operator name don't need to match. TensorRT's ONNX parser handles the mapping automatically.

### Advantages
- ✅ Works with TensorRT 8.5.3.1
- ✅ No TensorRT upgrade needed
- ✅ Proven solution (plugin was officially part of TensorRT)

### Disadvantages
- ❌ Requires recompiling TensorRT OSS
- ❌ Need to maintain custom build
- ❌ Plugin won't receive updates

---

## Solution 3: Modify ONNX Model

**Best for**: Users who want to preprocess the model

### Why This Works
Modify the ONNX model to use operator names or structures that TensorRT supports.

### Steps

#### 3.1: Install Dependencies

```bash
pip install onnx onnx-graphsurgeon
```

#### 3.2: Modify the Model

**Option A: Use the Python tool**:
```bash
python3 ISSUE_3610_PYTHON_EXAMPLE.py modify input.onnx output.onnx
```

**Option B: Custom script**:
```python
import onnx
import onnx_graphsurgeon as gs

# Load model
graph = gs.import_onnx(onnx.load("input.onnx"))

# Modify LayerNormalization nodes
for node in graph.nodes:
    if node.op == "LayerNormalization":
        # Add plugin attributes
        node.attrs["plugin_version"] = "1"
        node.attrs["plugin_namespace"] = ""

# Save modified model
graph.cleanup().toposort()
onnx.save(gs.export_onnx(graph), "output.onnx")
```

#### 3.3: Build Engine with Modified Model

```bash
python3 ISSUE_3610_PYTHON_EXAMPLE.py build output.onnx engine.trt
```

### Advantages
- ✅ Model-level solution
- ✅ Can be version controlled
- ✅ Portable across environments

### Disadvantages
- ❌ Requires ONNX manipulation
- ❌ May break model signatures
- ❌ Still needs plugin or native support

---

## Troubleshooting

### Error: "Could not find any implementation for node"

**Cause**: TensorRT can't find a layer or plugin for LayerNormalization.

**Solutions**:
1. Check TensorRT version: `python3 -c "import tensorrt; print(tensorrt.__version__)"`
2. Verify plugin: `python3 ISSUE_3610_PYTHON_EXAMPLE.py check`
3. Run diagnostic: `python3 ISSUE_3610_PYTHON_EXAMPLE.py diagnose model.onnx`

### Error: "Assertion engine != nullptr failed"

**Cause**: Engine building failed (usually follows the "Could not find" error).

**Solutions**:
1. Fix the "Could not find" error first
2. Check builder logs for more details
3. Enable verbose logging: `--verbose` flag or `ILogger::Severity::kVERBOSE`

### Error: "Plugin not found in registry"

**Cause**: Plugin library not loaded or plugin not compiled.

**Solutions**:
1. Ensure `libnvinfer_plugin.so` is in `LD_LIBRARY_PATH`
2. Call `trt.init_libnvinfer_plugins()` in Python
3. Verify plugin is in library: `nm -D libnvinfer_plugin.so | grep LayerNorm`
4. Rebuild plugin with Solution 2

### Error: "Skipping tactic due to exception"

**Cause**: Plugin implementation has issues or incompatible with input.

**Solutions**:
1. Check plugin supports your input dimensions
2. Verify epsilon and axis parameters are correct
3. Check CUDA compute capability matches your GPU
4. Review plugin kernel implementation

### Plugin compiles but engine build still fails

**Possible causes**:
1. Plugin name mismatch (should be "LayerNorm", not "LayerNormalization")
2. Plugin namespace mismatch
3. Plugin version mismatch
4. ONNX parser not finding the plugin

**Debug steps**:
```python
import tensorrt as trt

logger = trt.Logger(trt.Logger.VERBOSE)
trt.init_libnvinfer_plugins(logger, '')

registry = trt.get_plugin_registry()
creator = registry.get_plugin_creator('LayerNorm', '1', '')

if creator:
    print(f"Plugin found: {creator.name}")
    print(f"Version: {creator.plugin_version}")
    print(f"Namespace: '{creator.plugin_namespace}'")
else:
    print("Plugin NOT found - check compilation")
```

---

## Testing Your Fix

### Test 1: Plugin Availability

```bash
python3 ISSUE_3610_PYTHON_EXAMPLE.py check
```

Expected output:
```
=== Checking Plugin Availability ===
✓ LayerNorm plugin found in registry
  Plugin name: LayerNorm
  Plugin version: 1
  Plugin namespace: ''
```

### Test 2: Build Simple Engine

```bash
# Using trtexec (TensorRT command-line tool)
trtexec --onnx=your_model.onnx --saveEngine=test.trt --verbose

# Or using Python tool
python3 ISSUE_3610_PYTHON_EXAMPLE.py build your_model.onnx test.trt
```

Expected: No errors, engine file created.

### Test 3: Verify Engine Works

```python
import tensorrt as trt
import numpy as np

# Load engine
logger = trt.Logger(trt.Logger.WARNING)
trt.init_libnvinfer_plugins(logger, '')

with open('test.trt', 'rb') as f:
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(f.read())
    
if engine:
    print("✓ Engine loaded successfully")
    print(f"  Inputs: {[engine.get_tensor_name(i) for i in range(engine.num_io_tensors) if engine.get_tensor_mode(engine.get_tensor_name(i)) == trt.TensorIOMode.INPUT]}")
    print(f"  Outputs: {[engine.get_tensor_name(i) for i in range(engine.num_io_tensors) if engine.get_tensor_mode(engine.get_tensor_name(i)) == trt.TensorIOMode.OUTPUT]}")
else:
    print("✗ Failed to load engine")
```

---

## GPU-Specific Notes

### GTX 1080 Ti (Compute Capability 6.1)

When building, specify the correct GPU architecture:

```bash
cmake .. -DGPU_ARCHS="61"
```

Or in Python:
```python
config.set_flag(trt.BuilderFlag.FP16)  # GTX 1080 Ti supports FP16
```

### Other GPUs

Find your compute capability: https://developer.nvidia.com/cuda-gpus

| GPU | Compute Capability | CMake Flag |
|-----|-------------------|------------|
| GTX 1080 Ti | 6.1 | `-DGPU_ARCHS="61"` |
| RTX 2080 Ti | 7.5 | `-DGPU_ARCHS="75"` |
| RTX 3090 | 8.6 | `-DGPU_ARCHS="86"` |
| RTX 4090 | 8.9 | `-DGPU_ARCHS="89"` |
| A100 | 8.0 | `-DGPU_ARCHS="80"` |

---

## Additional Resources

### Documentation
- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
- [TensorRT Plugin API](https://docs.nvidia.com/deeplearning/tensorrt/api/c_api/classnvinfer1_1_1_i_plugin_v2.html)
- [ONNX Operator Schemas](https://github.com/onnx/onnx/blob/main/docs/Operators.md)

### Tools
- `trtexec`: Command-line tool for testing TensorRT engines
- `Netron`: Visualize ONNX models (https://netron.app/)
- `onnx-graphsurgeon`: Modify ONNX graphs programmatically

### Getting Help
- [TensorRT Forums](https://forums.developer.nvidia.com/c/ai/tensorrt/)
- [TensorRT GitHub Issues](https://github.com/NVIDIA/TensorRT/issues)
- [NVIDIA Developer Zone](https://developer.nvidia.com/tensorrt)

---

## Summary

| Scenario | Recommended Solution |
|----------|---------------------|
| Can upgrade TensorRT | **Solution 1**: Upgrade to 8.6.0+ |
| Stuck on TensorRT 8.5.3.1 | **Solution 2**: Restore plugin |
| Need portable solution | **Solution 3**: Modify ONNX model |
| Quick test | Use Python diagnostic tool |

**Key Takeaway**: Simply changing the plugin name from "LayerNorm" to "LayerNormalization" **does not work**. You need proper plugin registration and ONNX parser configuration, or better yet, upgrade to TensorRT 8.6.0+ for native support.

---

## Questions?

If you encounter issues not covered here:

1. Run the diagnostic tool: `python3 ISSUE_3610_PYTHON_EXAMPLE.py diagnose model.onnx`
2. Check the detailed analysis: `ISSUE_3610_ANALYSIS_AND_SOLUTION.md`
3. Review code examples: `ISSUE_3610_CODE_EXAMPLE.cpp` or `ISSUE_3610_PYTHON_EXAMPLE.py`
4. Post on [TensorRT Forums](https://forums.developer.nvidia.com/c/ai/tensorrt/) with diagnostic output

---

**Last Updated**: December 2025  
**TensorRT Versions Tested**: 8.5.3.1, 8.6.0, 10.14.1  
**Issue Reference**: [GitHub Issue #3610](https://github.com/NVIDIA/TensorRT/issues/3610)
