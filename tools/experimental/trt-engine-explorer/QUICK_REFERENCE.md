# Quick Reference: Attention Fusion and Quantization Detection

## What's New?

TensorRT Engine Explorer (trex) now automatically detects and displays:
- ✅ **Myelin fusion** - Graph compiler optimizations
- ✅ **FlashAttention** - Optimized attention implementations
- ✅ **Quantization modes** - Explicit (QDQ) and implicit quantization

## Quick Start

### View in Tooltip (Jupyter)
```python
from trex import EnginePlan

plan = EnginePlan("engine.graph.json")
graph = plan.get_graph()
graph.render("engine_graph")  # Hover over nodes to see info
```

### Programmatic Access
```python
layer = plan.layers[index]
info = layer._detect_attention_info()

# Check what's detected
if 'fusion_type' in info:
    print(f"Fused by: {info['fusion_type']}")
if 'attention_impl' in info:
    print(f"Uses: {info['attention_impl']}")
if 'quantization' in info:
    print(f"Quantization: {info['quantization']}")
```

## Detection Patterns

| Feature | Detection Method | Example Values |
|---------|-----------------|----------------|
| **Myelin Fusion** | LayerType/ParameterType | `Myelin`, `kgen` |
| **FlashAttention** | TacticName contains | `flash`, `fmha` |
| **Fused Attention** | TacticName contains | `fused` + `attention` |
| **Attention (opt)** | TacticName contains | `attention`, `mha`, `qkv` |
| **Explicit Quant** | Origin field | `QDQ` |
| **Implicit Quant** | Layer precision | `INT8`, `FP8`, `INT4`, `FP4` |

## Example Tooltip Output

```
=== ATTENTION/FUSION INFO ===
Fusion: Myelin
Implementation: FlashAttention
Quantization: Implicit (FP8)
=============================
LayerType:Myelin
Name:fused_attention_layer_0
TacticName:ampere_fmha_v2_fp16_256_64_kernel_sm80
...
```

## Common Use Cases

### 1. Verify FlashAttention Usage
```python
flash_count = sum(1 for layer in plan.layers 
                  if layer._detect_attention_info().get('attention_impl') == 'FlashAttention')
print(f"FlashAttention layers: {flash_count}")
```

### 2. Check Quantization Coverage
```python
quantized = [layer for layer in plan.layers 
             if 'quantization' in layer._detect_attention_info()]
print(f"Quantized layers: {len(quantized)}/{len(plan.layers)}")
```

### 3. Find Myelin-Fused Layers
```python
fused = [layer for layer in plan.layers 
         if 'fusion_type' in layer._detect_attention_info()]
print(f"Myelin-fused layers: {len(fused)}")
```

## Building Engines for Best Results

### With Python API
```python
config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
```

### With trtexec
```bash
trtexec --onnx=model.onnx \
        --profilingVerbosity=detailed \
        --exportLayerInfo=model.graph.json
```

## Troubleshooting

| Issue | Solution |
|-------|----------|
| No attention info shown | Build engine with `ProfilingVerbosity.DETAILED` |
| TacticName missing | Ensure engine was built with detailed profiling |
| Quantization not detected | Check if layer actually uses low precision |

## More Information

- **Full Documentation**: [ATTENTION_FUSION_INFO.md](ATTENTION_FUSION_INFO.md)
- **Examples**: [example_usage.py](example_usage.py)
- **Tests**: [test_attention_simple.py](test_attention_simple.py)

## Related GitHub Issue

This feature addresses [GitHub Issue #3243](https://github.com/NVIDIA/TensorRT/issues/3243):
"[question] Myelin: attention fusion and FlashAttention"
