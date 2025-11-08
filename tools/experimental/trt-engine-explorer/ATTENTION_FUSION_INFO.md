# Attention Fusion and Quantization Information in TensorRT Engine Explorer

## Overview

This document describes the enhanced tooltip functionality in TensorRT Engine Explorer (trex) that provides visibility into attention fusion, FlashAttention usage, and quantization modes for layers in TensorRT engine plans.

## Issue Background

GitHub Issue #3243 requested better visibility into:
1. Whether attention operations use FlashAttention or other fused implementations
2. Whether quantization is being used (explicit or implicit modes)
3. When operations are fused by Myelin (TensorRT's graph compiler)

## Solution

The `Layer.tooltip()` method in `trex/layer.py` has been enhanced to automatically detect and display this information when hovering over layers in the engine graph visualization.

## Features

### 1. Myelin Fusion Detection

The tooltip now detects when a layer has been fused by Myelin (TensorRT's kernel generator):

```
=== ATTENTION/FUSION INFO ===
Fusion: Myelin
=============================
```

**Detection Logic:**
- Checks if `LayerType` or `ParameterType` equals `'Myelin'` or `'kgen'`
- Myelin-fused layers typically show improved performance through kernel fusion

### 2. FlashAttention and Fused Attention Detection

The tooltip identifies attention implementation types based on the tactic name:

```
=== ATTENTION/FUSION INFO ===
Implementation: FlashAttention
=============================
```

**Detection Logic:**
- Analyzes the `TacticName` field in the layer metadata
- Detects the following patterns:
  - **FlashAttention**: Contains 'flash' or 'fmha' (Fused Multi-Head Attention)
  - **Fused Attention**: Contains both 'fused' and 'attention'
  - **Optimized Attention**: Contains 'attention', 'mha', or 'qkv'

### 3. Quantization Mode Detection

The tooltip shows whether and how quantization is applied:

```
=== ATTENTION/FUSION INFO ===
Quantization: Explicit (QDQ)
=============================
```

or

```
=== ATTENTION/FUSION INFO ===
Quantization: Implicit (INT8)
=============================
```

**Detection Logic:**
- **Explicit Quantization (QDQ)**: Detected when `Origin` field equals `'QDQ'`
  - Uses explicit Quantize/Dequantize operations
  - Typically from Quantization-Aware Training (QAT)
- **Implicit Quantization**: Detected when layer precision is INT8, FP8, INT4, or FP4
  - TensorRT automatically handles quantization
  - Common with Post-Training Quantization (PTQ)
- **Metadata-based**: Checks layer metadata for quantization keywords

## Example Tooltip Output

### Complete Example with All Features

```
=== ATTENTION/FUSION INFO ===
Fusion: Myelin
Implementation: FlashAttention
Quantization: Implicit (FP8)
=============================
LayerType:Myelin
Name:fused_attention_layer_0
Origin:ONNX
Precision:FP8
TacticName:ampere_fmha_v2_fp16_256_64_kernel_sm80
TacticValue:0x1234567890abcdef
```

### Attention Layer without Fusion

```
=== ATTENTION/FUSION INFO ===
Implementation: Attention (optimized)
Quantization: Explicit (QDQ)
=============================
LayerType:MatrixMultiply
Name:attention_qkv_matmul
Origin:QDQ
Precision:INT8
TacticName:sm80_xmma_gemm_qkv_kernel
```

### Regular Layer (No Special Info)

For layers without attention or fusion characteristics, the tooltip shows only the standard layer information without the special header section.

## Usage

### In Jupyter Notebooks

When using trex in Jupyter notebooks, hover over any layer node in the engine graph visualization to see the enhanced tooltip:

```python
import trex
from trex import EnginePlan

# Load engine plan
plan = EnginePlan("path/to/engine.graph.json")

# Create graph visualization
graph = plan.to_dot()
graph.render("engine_graph", format="svg")
```

### Programmatic Access

You can also access the attention information programmatically:

```python
# Get layer information
layer = plan.layers[layer_index]

# Get the enhanced tooltip
tooltip_text = layer.tooltip()
print(tooltip_text)

# Access detection method directly
attention_info = layer._detect_attention_info()
if 'attention_impl' in attention_info:
    print(f"This layer uses: {attention_info['attention_impl']}")
if 'quantization' in attention_info:
    print(f"Quantization mode: {attention_info['quantization']}")
```

## Technical Details

### Supported TensorRT Versions

This enhancement works with TensorRT 8.x, 9.x, and 10.x engine plans that have been exported with:
- `ProfilingVerbosity::kDETAILED` for maximum information
- At minimum `ProfilingVerbosity::kLAYER_NAMES_ONLY` for basic detection

### Building Engines with Detailed Information

To get the most detailed tooltip information, build your TensorRT engines with detailed profiling:

```python
import tensorrt as trt

config = builder.create_builder_config()
config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
```

Or with trtexec:

```bash
trtexec --onnx=model.onnx \
        --saveEngine=model.engine \
        --profilingVerbosity=detailed \
        --exportLayerInfo=model.graph.json
```

### Limitations

1. **Tactic Name Availability**: FlashAttention detection requires the `TacticName` field, which is only available with detailed profiling verbosity
2. **Myelin Layers**: Some Myelin-fused layers may not expose all internal operations
3. **Quantization Detection**: Implicit quantization detection relies on precision information; some mixed-precision scenarios may not be fully captured

## Performance Implications

### FlashAttention

When the tooltip shows `Implementation: FlashAttention`, this indicates:
- Memory-efficient attention computation
- Reduced memory bandwidth requirements
- Typically 2-4x faster than standard attention on supported GPUs
- Requires Ampere (SM80) or newer architecture

### Myelin Fusion

When the tooltip shows `Fusion: Myelin`, this indicates:
- Multiple operations fused into a single kernel
- Reduced kernel launch overhead
- Improved memory locality
- Better utilization of GPU resources

### Quantization

Quantization modes have different performance characteristics:
- **FP8**: ~2x speedup on Hopper (H100) and newer
- **INT8**: ~2-4x speedup on Turing and newer
- **INT4/FP4**: ~4-8x speedup on Ada Lovelace and newer
- **Explicit (QDQ)**: Better accuracy preservation, slight overhead
- **Implicit**: Faster, but may have accuracy trade-offs

## Related Documentation

- [TensorRT Engine Inspector](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#engine-inspector)
- [TensorRT Quantization](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#working-with-int8)
- [FlashAttention Paper](https://arxiv.org/abs/2205.14135)
- [TensorRT Myelin Documentation](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#myelin)

## Contributing

If you find issues or have suggestions for improving the attention/fusion detection logic, please:
1. Open an issue on the [TensorRT GitHub repository](https://github.com/NVIDIA/TensorRT/issues)
2. Provide example engine plans that demonstrate the issue
3. Include the TensorRT version and GPU architecture used

## Changelog

### Version 1.0 (2025-11-08)
- Initial implementation of attention fusion detection
- Added FlashAttention identification
- Added quantization mode detection (explicit and implicit)
- Added Myelin fusion detection
- Enhanced tooltip display with dedicated info section
