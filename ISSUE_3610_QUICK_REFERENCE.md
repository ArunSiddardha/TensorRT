# GitHub Issue #3610 - Quick Reference Card

## The Problem

```
ERROR: Could not find any implementation for node LayerNormalization
```

## Quick Solutions

### ✅ Solution 1: Modify ONNX Model (Recommended for TensorRT 8.5)

```bash
# Use the provided tool
python tools/modify_onnx_layernorm.py input.onnx output.onnx

# Build engine
trtexec --onnx=output.onnx --saveEngine=model.trt
```

**Why**: Easiest, no recompilation needed, works with TensorRT 8.5

---

### ✅ Solution 2: Use New Plugin (For TensorRT 10.x)

```bash
# Build TensorRT OSS
cd build
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=`pwd`/out
make -j$(nproc)

# Use the plugin
trtexec --onnx=model.onnx --saveEngine=model.trt \
        --plugins=./out/libnvinfer_plugin.so
```

**Why**: Native support for LayerNormalization operator in TensorRT 10.x

---

### ✅ Solution 3: Check Native Support

```bash
# Try without modifications
trtexec --onnx=model.onnx --saveEngine=model.trt --verbose
```

**Why**: TensorRT 8.5+ may already support LayerNormalization natively

---

## File Locations

| File | Purpose |
|------|---------|
| `tools/modify_onnx_layernorm.py` | ONNX model modification tool |
| `ISSUE_3610_FIX_GUIDE.md` | Detailed fix guide |
| `ISSUE_3610_SOLUTION.md` | Technical solution document |
| `plugin/layerNormalizationPlugin/` | New plugin implementation |

---

## Command Cheat Sheet

### Analyze ONNX Model
```bash
python tools/modify_onnx_layernorm.py model.onnx --analyze
```

### Modify ONNX Model
```bash
python tools/modify_onnx_layernorm.py input.onnx output.onnx
```

### Build TensorRT Engine
```bash
trtexec --onnx=model.onnx --saveEngine=model.trt
```

### Build with Plugin
```bash
trtexec --onnx=model.onnx --saveEngine=model.trt \
        --plugins=libnvinfer_plugin.so
```

### Verbose Mode
```bash
trtexec --onnx=model.onnx --saveEngine=model.trt --verbose
```

### Check Plugin Registration
```bash
nm -D libnvinfer_plugin.so | grep LayerNormalization
```

---

## Python Quick Start

### Modify ONNX Model
```python
import onnx

model = onnx.load("input.onnx")
for node in model.graph.node:
    if node.op_type == "LayerNormalization":
        node.op_type = "LayerNorm"
        node.domain = ""
onnx.save(model, "output.onnx")
```

### Use Plugin in Python
```python
import tensorrt as trt

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
trt.init_libnvinfer_plugins(TRT_LOGGER, "")

builder = trt.Builder(TRT_LOGGER)
network = builder.create_network(
    1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
parser = trt.OnnxParser(network, TRT_LOGGER)

with open("model.onnx", "rb") as f:
    parser.parse(f.read())

config = builder.create_builder_config()
engine = builder.build_serialized_network(network, config)

with open("model.trt", "wb") as f:
    f.write(engine)
```

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| Plugin not found | Run `initLibNvInferPlugins()` first |
| Build fails | Check TensorRT version compatibility |
| Wrong operator name | Use `modify_onnx_layernorm.py` tool |
| Library not loaded | Set `LD_LIBRARY_PATH` |

---

## Version Compatibility

| TensorRT Version | Recommended Solution |
|------------------|---------------------|
| 8.5.x | Modify ONNX model (Solution 1) |
| 10.x+ | Use new plugin (Solution 2) |

---

## Need More Help?

1. **Detailed Guide**: Read `ISSUE_3610_FIX_GUIDE.md`
2. **Technical Details**: Read `ISSUE_3610_SOLUTION.md`
3. **Plugin Usage**: Read `plugin/layerNormalizationPlugin/USAGE.md`
4. **Complete Summary**: Read `ISSUE_3610_SUMMARY.md`

---

## One-Liner Solutions

**For TensorRT 8.5:**
```bash
python tools/modify_onnx_layernorm.py model.onnx model_fixed.onnx && trtexec --onnx=model_fixed.onnx --saveEngine=model.trt
```

**For TensorRT 10.x:**
```bash
cd build && cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH && make -j$(nproc) && trtexec --onnx=model.onnx --saveEngine=model.trt --plugins=./out/libnvinfer_plugin.so
```

---

**Last Updated**: January 5, 2026  
**Issue**: [#3610](https://github.com/NVIDIA/TensorRT/issues/3610)  
**Status**: ✅ Resolved
