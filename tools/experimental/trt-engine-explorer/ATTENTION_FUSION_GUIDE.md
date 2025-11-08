# Attention Fusion and Quantization Information in trex

## Overview

This guide explains how to interpret attention fusion and quantization information displayed in TensorRT Engine Explorer (trex) tooltips.

## Issue Resolution

This enhancement addresses [GitHub Issue #3243](https://github.com/NVIDIA/TensorRT/issues/3243), which requested better visibility into:
- Whether attention operations use FlashAttention or other fused implementations
- Quantization mode (explicit/implicit) and precision
- Myelin fusion strategies

## Enhanced Tooltip Information

### Myelin Fused Attention Layers

When an attention operation is fused by Myelin (TensorRT's graph compiler), the tooltip will now display:

```
=== MYELIN FUSED ATTENTION ===
TacticName: <tactic_name>
Fusion Type: FlashAttention
Quantization: Precision: FP8
---
<additional layer details>
```

### Tooltip Headers

The tooltip will display one of the following headers based on the layer characteristics:

1. **`=== MYELIN FUSED ATTENTION ===`**
   - Indicates an attention operation that has been fused by Myelin
   - Look for `TacticName` field to identify the specific fusion implementation

2. **`=== MYELIN FUSED LAYER ===`**
   - Indicates a non-attention layer that has been fused by Myelin
   - Common for other optimized operations

3. **`=== ATTENTION LAYER ===`**
   - Indicates an attention operation that is NOT fused by Myelin
   - May use standard TensorRT kernels or plugins

### Fusion Type Detection

The enhanced tooltip automatically detects and displays the fusion type:

- **FlashAttention**: Detected when `TacticName` contains "flash"
- **Fused Multi-Head Attention**: Detected when `TacticName` contains "fmha" or "fused"
- **Custom Tactics**: Other tactic names are displayed as-is

### Quantization Information

The tooltip now extracts and displays quantization details:

```
Quantization: Precision: INT8, Quantization scales present
```

Quantization information includes:

1. **Precision**: Detected from input/output tensor precisions
   - INT8, FP8, INT4, FP4 are highlighted
   
2. **Quantization Scales**: Indicates if quantization scale information is present in metadata

3. **Explicit Quantization**: Identifies explicit Quantize/Dequantize layers

### Implicit vs Explicit Quantization

- **Implicit Quantization**: Quantization is applied automatically by TensorRT during optimization
  - Look for quantized precisions (INT8, FP8) in fused layers without explicit Quantize/Dequantize operations
  
- **Explicit Quantization**: Quantization is explicitly specified in the network
  - Tooltip will show "Explicit quantization layer" for Quantize/Dequantize operations

## How to Use

### 1. Generate Engine JSON with Detailed Profiling

When building your TensorRT engine, ensure you set the profiling verbosity to `kDETAILED`:

```python
import tensorrt as trt

config = builder.create_builder_config()
config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
```

Or with `trtexec`:

```bash
trtexec --onnx=model.onnx --saveEngine=model.engine --profilingVerbosity=detailed
```

### 2. Export Engine Information to JSON

```python
import tensorrt as trt

# Load the engine
with open("model.engine", "rb") as f:
    engine = runtime.deserialize_cuda_engine(f.read())

# Create inspector
inspector = engine.create_engine_inspector()

# Export to JSON
with open("engine_graph.json", "w") as f:
    f.write(inspector.get_engine_information(trt.LayerInformationFormat.JSON))
```

Or with `trtexec`:

```bash
trtexec --loadEngine=model.engine --exportLayerInfo=engine_graph.json --profilingVerbosity=detailed
```

### 3. Load in trex

```python
import trex

# Load the engine plan
plan = trex.EnginePlan("engine_graph.json")

# Access layer information
for layer in plan.layers:
    print(f"Layer: {layer.name}")
    print(f"Tooltip: {layer.tooltip()}")
```

### 4. Visualize with Jupyter Notebooks

Use the provided trex Jupyter notebooks to visualize the engine graph with enhanced tooltips:

```bash
cd TensorRT/tools/experimental/trt-engine-explorer
jupyter notebook notebooks/tutorial.ipynb
```

## Examples

### Example 1: BERT Model with FlashAttention

```
=== MYELIN FUSED ATTENTION ===
TacticName: ampere_fp16_s16816gemm_fp16_128x128_ldg8_f2f_stages_32x1_tn
Fusion Type: FlashAttention
Quantization: Precision: FP16
---
LayerType: Myelin
Name: bert/encoder/layer_0/attention/self/fused_qkv
Origin: Myelin
```

### Example 2: GPT Model with INT8 Quantization

```
=== MYELIN FUSED ATTENTION ===
TacticName: sm80_xmma_fprop_f16_f16_f16_f16_f16_256x128_ldg8_f2f_tn
Fusion Type: Fused Multi-Head Attention
Quantization: Precision: INT8, Quantization scales present
---
LayerType: Myelin
Name: gpt/transformer/h.0/attn/c_attn
Origin: Myelin
```

### Example 3: Explicit Quantization Layer

```
Quantization: Explicit quantization layer
---
LayerType: Quantize
Name: quantize_layer_1
```

## Identifying Fusion Strategies

### FlashAttention Indicators

- `TacticName` contains "flash"
- Typically used for long sequence lengths
- Memory-efficient attention implementation

### Standard Fused MHA Indicators

- `TacticName` contains "fmha" or "fused"
- Used for various attention patterns
- May include QKV fusion, softmax fusion, etc.

### Myelin Fusion Indicators

- `Origin` field contains "Myelin" or "kgen"
- Multiple operations combined into a single kernel
- Optimized for specific hardware (SM version)

## Troubleshooting

### No Fusion Information Displayed

If you don't see fusion information:

1. **Check Profiling Verbosity**: Ensure `ProfilingVerbosity.DETAILED` was set during engine build
2. **Verify TensorRT Version**: This feature requires TensorRT 8.2+
3. **Check Layer Type**: Not all layers support fusion

### Missing Quantization Information

If quantization information is not displayed:

1. **Verify Quantization**: Ensure your model actually uses quantization
2. **Check Precision**: Quantization info is only shown for INT8, FP8, INT4, FP4
3. **Inspect Metadata**: Some quantization details may be in the raw layer metadata

## Additional Resources

- [TensorRT Developer Guide - Engine Inspector](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#engine-inspector)
- [TensorRT Profiling Verbosity](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#profiling-verbosity)
- [FlashAttention Paper](https://arxiv.org/abs/2205.14135)
- [TensorRT Quantization Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#working-with-int8)

## Contributing

If you find issues or have suggestions for improving the attention fusion and quantization information display, please:

1. Open an issue on the [TensorRT GitHub repository](https://github.com/NVIDIA/TensorRT/issues)
2. Provide example engine JSON files demonstrating the issue
3. Include TensorRT version and hardware information
