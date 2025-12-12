# ONNX to TensorRT Setup Examples

This directory contains examples and guides for setting up TensorRT with ONNX support on NVIDIA GPUs with SM 7.5 or higher compute capability.

## Quick Start

### 1. Install TensorRT with ONNX Support

The easiest way to get started:

```bash
pip install tensorrt onnx onnxruntime numpy
```

### 2. Verify Installation

```bash
python3 -c "import tensorrt as trt; print(f'TensorRT version: {trt.__version__}')"
```

### 3. Run the Example

```bash
python3 onnx_to_tensorrt_example.py
```

## Files in This Directory

- **`onnx_to_tensorrt_example.py`**: Complete example showing how to:
  - Check GPU compute capability
  - Create a simple ONNX model
  - Convert ONNX to TensorRT engine
  - Build both FP32 and FP16 engines
  - Understand the conversion process

## Supported GPU Architectures (SM 7.5+)

| Compute Capability | GPU Examples |
|-------------------|--------------|
| SM 7.5 | RTX 2060/2070/2080/2080 Ti, Quadro RTX 5000/6000/8000, T4 |
| SM 8.0 | A100, A30 |
| SM 8.6 | RTX 3060/3070/3080/3090, A10, A40 |
| SM 8.7 | Jetson AGX Orin |
| SM 8.9 | RTX 4060/4070/4080/4090, L4, L40 |
| SM 9.0 | H100, H200 |
| SM 10.0 | Blackwell series |
| SM 11.0 | Next-gen (CUDA 13.0+) |
| SM 12.0 | RTX 5060/5070/5080/5090 |

## Example Usage

### Basic ONNX to TensorRT Conversion

```python
import tensorrt as trt

# Create logger
logger = trt.Logger(trt.Logger.WARNING)

# Create builder
builder = trt.Builder(logger)

# Create network with explicit batch
network = builder.create_network(
    1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
)

# Create ONNX parser
parser = trt.OnnxParser(network, logger)

# Parse ONNX model
with open('model.onnx', 'rb') as f:
    parser.parse(f.read())

# Create builder config
config = builder.create_builder_config()
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1GB

# Enable FP16 for SM 7.5+ GPUs
config.set_flag(trt.BuilderFlag.FP16)

# Build engine
engine = builder.build_serialized_network(network, config)

# Save engine
with open('model.trt', 'wb') as f:
    f.write(engine)
```

### Using trtexec Command Line Tool

```bash
# Convert ONNX to TensorRT
trtexec --onnx=model.onnx \
        --saveEngine=model.trt \
        --fp16 \
        --workspace=4096 \
        --verbose

# Benchmark the engine
trtexec --loadEngine=model.trt \
        --iterations=100 \
        --avgRuns=10
```

### Using Polygraphy

```bash
# Install Polygraphy
pip install colored polygraphy --extra-index-url https://pypi.ngc.nvidia.com

# Convert and compare
polygraphy run model.onnx \
    --onnxrt \
    --trt \
    --workspace 1G \
    --fp16 \
    --save-engine=model.trt
```

## Performance Optimization Tips

### 1. Use FP16 Precision (Recommended for SM 7.5+)

FP16 provides ~2x speedup with minimal accuracy loss:

```python
config.set_flag(trt.BuilderFlag.FP16)
```

### 2. Use INT8 Quantization (Best Performance)

INT8 provides ~4x speedup but requires calibration:

```python
config.set_flag(trt.BuilderFlag.INT8)
config.int8_calibrator = your_calibrator
```

### 3. Optimize for Specific Batch Sizes

For dynamic shapes, create optimization profiles:

```python
profile = builder.create_optimization_profile()
profile.set_shape("input", 
                  min=(1, 3, 224, 224),
                  opt=(8, 3, 224, 224),
                  max=(16, 3, 224, 224))
config.add_optimization_profile(profile)
```

### 4. Increase Workspace Size

More workspace allows TensorRT to find better optimizations:

```python
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)  # 4GB
```

## Common ONNX Models

### ResNet-50

```bash
# Download model
wget https://github.com/onnx/models/raw/main/vision/classification/resnet/model/resnet50-v1-7.onnx

# Convert to TensorRT
trtexec --onnx=resnet50-v1-7.onnx \
        --saveEngine=resnet50.trt \
        --fp16 \
        --workspace=4096
```

### BERT

```bash
# Download model (example)
# wget <bert_model_url>

# Convert with dynamic shapes
trtexec --onnx=bert.onnx \
        --saveEngine=bert.trt \
        --fp16 \
        --minShapes=input_ids:1x128,attention_mask:1x128 \
        --optShapes=input_ids:8x128,attention_mask:8x128 \
        --maxShapes=input_ids:16x128,attention_mask:16x128
```

## Troubleshooting

### Issue: "Unsupported ONNX opset version"

**Solution**: Update TensorRT or convert ONNX model to supported opset:

```python
import onnx
from onnx import version_converter

model = onnx.load('model.onnx')
converted_model = version_converter.convert_version(model, 13)
onnx.save(converted_model, 'model_opset13.onnx')
```

### Issue: "Out of memory during engine build"

**Solution**: Reduce workspace size or build on a machine with more GPU memory:

```python
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 512 << 20)  # 512MB
```

### Issue: "Layer not supported by TensorRT"

**Solution**: Check TensorRT operator support or use a plugin:

```bash
# Check which ops are supported
polygraphy inspect capability model.onnx
```

## Additional Resources

- **TensorRT Documentation**: https://docs.nvidia.com/deeplearning/tensorrt/
- **ONNX Model Zoo**: https://github.com/onnx/models
- **TensorRT Samples**: ../samples/python/
- **Full Setup Guide**: ../TENSORRT_SETUP_GUIDE.md

## Getting Help

If you encounter issues:

1. Check the [TensorRT Release Notes](https://docs.nvidia.com/deeplearning/tensorrt/release-notes/)
2. Search [TensorRT GitHub Issues](https://github.com/NVIDIA/TensorRT/issues)
3. Ask on [NVIDIA Developer Forums](https://forums.developer.nvidia.com/c/ai/tensorrt/)

## License

These examples are provided under the Apache 2.0 license. See the LICENSE file in the repository root for details.
