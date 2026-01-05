# NHWC Layout Optimization for Mixed CNN-Transformer Graphs

## Overview

This sample demonstrates how to enforce NHWC (Channel Last) layout for convolutions in mixed CNN-Transformer graphs on NVIDIA Blackwell GPUs with TensorRT 10.10+. This addresses the issue where TensorRT defaults CNN stages to NCHW while Transformer and 3D Deconvolution stages naturally operate in NHWC, causing expensive reformat operations.

## Problem Statement

**Architecture**: RGB Input → Backbone (CNN) → BiFPN (CNN) → Transformer → 3D Deconvolution

**Issue**: 
- TensorRT defaults Backbone and BiFPN to NCHW (Channel First)
- Transformer and Deconv3D naturally operate in NHWC (Channel Last)
- This mismatch introduces "Reformat" (transpose) nodes causing latency overhead
- Blackwell Tensor Cores are highly efficient with NHWC interleaved data

**Goal**: Achieve a zero-reformat pipeline by enforcing NHWC throughout the entire graph.

## Solutions Provided

This sample provides **four complementary approaches** to enforce NHWC layout:

### 1. **IAlgorithmSelector-Based Tactic Selection** (`nhwc_algorithm_selector.py`)
   - Custom algorithm selector that filters tactics to prefer NHWC formats
   - Works at the builder level to influence tactic selection
   - Most native TensorRT approach for TensorRT 10.x

### 2. **ONNX GraphSurgeon Layout Manipulation** (`onnx_layout_manipulator.py`)
   - Inserts strategic Transpose nodes to guide TensorRT toward NHWC
   - Pre-processes ONNX models before TensorRT import
   - Useful when builder-level control is insufficient

### 3. **Timing Cache Manipulation** (`timing_cache_nhwc_optimizer.py`)
   - Filters timing cache to remove NCHW tactics
   - Forces builder to select NHWC alternatives
   - Effective for reproducible builds

### 4. **Builder Configuration Best Practices** (`nhwc_builder_config.py`)
   - Optimal builder flags and settings for NHWC preference
   - Hardware-specific optimizations for Blackwell
   - Integration with TensorRT Model Optimizer Q/DQ nodes

## Requirements

- TensorRT 10.10 or later
- NVIDIA RTX 5070 (Blackwell) or compatible GPU
- Python 3.8+
- CUDA 12.x or 13.x
- Dependencies:
  ```bash
  pip install tensorrt onnx onnx-graphsurgeon numpy
  ```

## Usage

### Quick Start - Complete Pipeline

```bash
python complete_nhwc_pipeline.py \
    --onnx model.onnx \
    --output engine.trt \
    --method all \
    --fp16 \
    --workspace 8192
```

### Individual Methods

#### 1. Using IAlgorithmSelector

```python
from nhwc_algorithm_selector import NHWCAlgorithmSelector

# Create builder and config
builder = trt.Builder(logger)
config = builder.create_builder_config()

# Set NHWC algorithm selector
selector = NHWCAlgorithmSelector()
config.set_algorithm_selector(selector)

# Build engine
engine = builder.build_serialized_network(network, config)
```

#### 2. Using ONNX GraphSurgeon

```bash
python onnx_layout_manipulator.py \
    --input model.onnx \
    --output model_nhwc.onnx \
    --strategy insert_transposes
```

#### 3. Using Timing Cache Optimization

```python
from timing_cache_nhwc_optimizer import filter_timing_cache_for_nhwc

# Load and filter timing cache
filtered_cache = filter_timing_cache_for_nhwc("timing.cache")
config.set_timing_cache(filtered_cache, ignore_mismatch=False)
```

#### 4. Using Optimal Builder Configuration

```python
from nhwc_builder_config import configure_builder_for_nhwc

# Apply NHWC-optimized configuration
configure_builder_for_nhwc(config, precision="fp16", dla_core=None)
```

## Technical Details

### NHWC vs NCHW Formats

- **NCHW (Channel First)**: [Batch, Channel, Height, Width]
  - Traditional format for CNNs
  - Better for older GPU architectures
  
- **NHWC (Channel Last)**: [Batch, Height, Width, Channel]
  - Native format for Tensor Cores on modern GPUs
  - Better memory coalescing for Transformers
  - Preferred for Blackwell architecture

### How IAlgorithmSelector Works

The `IAlgorithmSelector` interface allows you to:
1. Inspect all available tactics for each layer
2. Filter tactics based on I/O tensor formats
3. Select tactics that use NHWC formats
4. Reject tactics that would introduce reformats

### Q/DQ Node Considerations

When using TensorRT Model Optimizer with Q/DQ (Quantize/Dequantize) nodes:
- Q/DQ nodes can restrict tactic selection
- Use `kPREFER_PRECISION_CONSTRAINTS` flag carefully
- Ensure Q/DQ placement doesn't force NCHW
- Consider FP8 quantization for Blackwell

### CUTLASS Integration

TensorRT 10.10 on Blackwell automatically uses CUTLASS kernels when:
- NHWC format is selected
- Appropriate compute capability (SM 100/120)
- Convolution parameters are compatible

No custom plugin is needed - TensorRT handles this automatically.

## Performance Expectations

### Before Optimization (NCHW → NHWC → NCHW)
- Multiple reformat nodes: ~5-15% overhead
- Memory bandwidth waste
- Reduced fusion opportunities

### After Optimization (NHWC throughout)
- Zero reformat nodes
- 10-20% latency improvement
- Better kernel fusion
- Optimal Tensor Core utilization

## Validation

To verify NHWC enforcement:

```bash
# Build engine with profiling
python complete_nhwc_pipeline.py --onnx model.onnx --output engine.trt --method all

# Inspect engine
trtexec --loadEngine=engine.trt --dumpLayerInfo --exportLayerInfo=layers.json

# Check for reformat layers
python validate_nhwc.py --layer-info layers.json
```

## Troubleshooting

### Issue: Still seeing Reformat nodes

**Solutions**:
1. Combine multiple methods (IAlgorithmSelector + GraphSurgeon)
2. Check if specific layers don't support NHWC
3. Use timing cache filtering
4. Verify GPU compute capability

### Issue: Build time is very long

**Solutions**:
1. Use timing cache from previous builds
2. Reduce `avg_timing_iterations`
3. Disable cuDNN tactics if not needed
4. Use `kDISABLE_TIMING_CACHE` only for first build

### Issue: Accuracy degradation

**Solutions**:
1. Verify Q/DQ node placement
2. Use FP16 instead of INT8 initially
3. Check calibration data for INT8
4. Ensure proper scale factors

## Advanced Topics

### Custom Plugin Development

If native TensorRT doesn't support NHWC for specific operations:

```cpp
// Custom plugin with NHWC support
class NHWCConvPlugin : public IPluginV3 {
    // Implement with CUTLASS NHWC kernels
};
```

### Torch-TensorRT Integration

For PyTorch models, use Torch-TensorRT with NHWC hints:

```python
import torch_tensorrt

compiled_model = torch_tensorrt.compile(
    model,
    inputs=[torch_tensorrt.Input(shape=[1, 224, 224, 3])],
    enabled_precisions={torch.float16},
    workspace_size=1 << 30,
)
```

## References

- [TensorRT Developer Guide - Data Formats](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#data-format-desc)
- [TensorRT Best Practices - Algorithm Selection](https://docs.nvidia.com/deeplearning/tensorrt/best-practices/index.html#algorithm-select)
- [CUTLASS Documentation](https://github.com/NVIDIA/cutlass)
- [TensorRT Model Optimizer](https://github.com/NVIDIA/TensorRT-Model-Optimizer)

## Contributing

For issues or improvements, please refer to the main [TensorRT OSS Contributing Guide](../../../CONTRIBUTING.md).

## License

This sample is provided under the Apache 2.0 license. See [LICENSE](../../../LICENSE) for details.
