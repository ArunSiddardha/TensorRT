# Attention Fusion and Quantization Information in TensorRT Engine Explorer

## Overview

This document describes the enhanced tooltip functionality in TensorRT Engine Explorer (trex) that provides visibility into attention fusion, FlashAttention usage, and quantization modes for layers in TensorRT engine plans.

## Issue Background

GitHub Issue #3243 requested better visibility into:
1. Whether attention operations use **FlashAttention** or other fused attention implementations
2. Whether **quantization** is being used (explicit or implicit modes)
3. When attention ops are fused by **Myelin** (TensorRT's graph compiler)

## Solution

The `Layer.tooltip()` method in `trex/layer.py` has been enhanced to automatically detect and display this information when hovering over layers in the engine graph visualization.

## Features

### 1. Myelin Fusion Detection

The tooltip now detects when a layer has been fused by Myelin (TensorRT's graph compiler) by checking:
- `LayerType == 'Myelin'`
- `ParameterType == 'Myelin'`
- `LayerType == 'kgen'` (kernel generator)

**Example tooltip output:**
```
=== ATTENTION/FUSION INFO ===
Fusion: Myelin
=============================
```

### 2. FlashAttention and Fused Attention Detection

The tooltip analyzes the `TacticName` field to identify attention implementations:

- **FlashAttention**: Detected when tactic name contains "flash" or "fmha" (Fused Multi-Head Attention)
- **Fused Attention**: Detected when tactic name contains both "fused" and "attention"
- **Optimized Attention**: Detected when tactic name contains "attention", "mha", or "qkv"

**Example tooltip output:**
```
=== ATTENTION/FUSION INFO ===
Implementation: FlashAttention
=============================
```

### 3. Quantization Mode Detection

The tooltip detects three types of quantization:

#### Explicit Quantization (QDQ)
Detected when `Origin == 'QDQ'`, indicating explicit Quantize/Dequantize nodes.

**Example:**
```
=== ATTENTION/FUSION INFO ===
Quantization: Explicit (QDQ)
=============================
```

#### Implicit Quantization
Detected when the layer uses low-precision data types (INT8, FP8, INT4, FP4) without explicit QDQ nodes.

**Example:**
```
=== ATTENTION/FUSION INFO ===
Quantization: Implicit (INT8)
=============================
```

#### Metadata-based Quantization
Detected when layer metadata contains quantization-related information.

**Example:**
```
=== ATTENTION/FUSION INFO ===
Quantization: Enabled (see metadata)
=============================
```

### 4. Combined Information

When multiple features are detected, they are all displayed together:

**Example tooltip output:**
```
=== ATTENTION/FUSION INFO ===
Fusion: Myelin
Implementation: FlashAttention
Quantization: Implicit (FP8)
=============================
LayerType:Myelin
Name:fused_attention_layer_0
Origin:ONNX
TacticName:ampere_fmha_v2_fp16_256_64_kernel_sm80
...
```

## Usage

### Viewing in Jupyter Notebooks

When using trex in Jupyter notebooks, hover over any layer node in the engine graph visualization to see the enhanced tooltip information.

```python
import trex
from trex import EnginePlan

# Load engine plan
plan = EnginePlan("path/to/engine.graph.json")

# Create graph visualization
graph = plan.get_graph()
graph.render("engine_graph")  # Tooltips will be visible in the SVG output
```

### Programmatic Access

You can also access the attention information programmatically:

```python
# Get layer information
layer = plan.layers[layer_index]

# Get the enhanced tooltip
tooltip_text = layer.tooltip()
print(tooltip_text)

# Or access the detection method directly
attention_info = layer._detect_attention_info()
if 'attention_impl' in attention_info:
    print(f"This layer uses: {attention_info['attention_impl']}")
if 'quantization' in attention_info:
    print(f"Quantization mode: {attention_info['quantization']}")
```

## Implementation Details

### Detection Logic

The `_detect_attention_info()` method performs the following checks:

1. **Fusion Detection**: Checks `LayerType` and `ParameterType` for Myelin/kgen indicators
2. **Attention Implementation**: Analyzes `TacticName` using case-insensitive pattern matching
3. **Quantization Mode**: 
   - Checks `Origin` field for QDQ markers
   - Examines layer precision (INT8, FP8, INT4, FP4)
   - Scans metadata for quantization keywords

### Code Structure

```python
def _detect_attention_info(self):
    """Detect and extract attention-related information from layer metadata."""
    info = {}
    
    # Fusion detection
    if layer_type in ['Myelin', 'kgen']:
        info['fusion_type'] = 'Myelin'
    
    # Attention implementation detection
    if 'flash' in tactic_name.lower():
        info['attention_impl'] = 'FlashAttention'
    
    # Quantization detection
    if origin == 'QDQ':
        info['quantization'] = 'Explicit (QDQ)'
    elif precision in ['INT8', 'FP8']:
        info['quantization'] = f'Implicit ({precision})'
    
    return info
```

## Benefits

1. **Performance Debugging**: Quickly identify which layers use optimized attention implementations
2. **Quantization Verification**: Confirm that quantization is being applied as expected
3. **Fusion Analysis**: Understand which operations have been fused by Myelin
4. **Model Optimization**: Make informed decisions about model optimization strategies

## Requirements

- TensorRT 8.2 or later (for JSON engine plan export)
- Engine built with `ProfilingVerbosity::kDETAILED` for complete information
- trex package installed

## Building Engines with Detailed Information

To get the most detailed tooltip information, build your TensorRT engine with detailed profiling:

```python
import tensorrt as trt

# Create builder config
config = builder.create_builder_config()

# Set profiling verbosity to DETAILED
config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED

# Build engine
engine = builder.build_serialized_network(network, config)
```

Or with trtexec:
```bash
trtexec --onnx=model.onnx \
        --saveEngine=model.engine \
        --profilingVerbosity=detailed \
        --exportLayerInfo=model.graph.json
```

## Limitations

1. **Tactic Name Availability**: Some information depends on the tactic name being present in the engine plan
2. **Profiling Verbosity**: Detailed information requires building engines with `ProfilingVerbosity::kDETAILED`
3. **Pattern Matching**: Detection relies on naming conventions in TensorRT tactics, which may change between versions

## Future Enhancements

Potential future improvements:
- Detection of specific FlashAttention versions (v1, v2, v3)
- Identification of attention head count and dimensions
- Detection of sparse attention patterns
- Integration with performance metrics to show speedup from fusion

## Related Documentation

- [TensorRT Engine Inspector](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#engine-inspector)
- [TensorRT Quantization](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#working-with-int8)
- [TensorRT Myelin](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#myelin)
- [trex Tutorial Notebook](notebooks/tutorial.ipynb)

## Contributing

If you encounter attention implementations or quantization modes that are not properly detected, please:
1. Open an issue with the engine plan JSON snippet
2. Include the TensorRT version and GPU architecture
3. Describe the expected detection behavior

## License

This enhancement is part of the TensorRT OSS project and follows the same Apache 2.0 license.
