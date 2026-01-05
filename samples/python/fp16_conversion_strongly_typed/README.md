# FP16 Conversion with Strongly Typed Networks

This sample demonstrates the recommended approach for converting TensorRT models from FP32 to FP16 in TensorRT 10.12 and later versions, addressing GitHub Issue #4656.

## Table of Contents

- [Introduction](#introduction)
- [What Changed in TensorRT 10.12](#what-changed-in-tensorrt-1012)
- [Migration Guide](#migration-guide)
- [Running the Sample](#running-the-sample)
- [Key Concepts](#key-concepts)
- [Best Practices](#best-practices)
- [FAQ](#faq)

## Introduction

Starting with TensorRT 10.12, the `BuilderFlag.FP16` flag has been deprecated in favor of **strongly typed networks**. This new approach provides more fine-grained control over tensor precision and is the recommended way to handle mixed precision models.

This sample demonstrates:
1. The legacy approach using `BuilderFlag.FP16` (deprecated but still functional in 10.13)
2. The new strongly typed approach (recommended for 10.12+)
3. How to keep specific layers (embeddings, classifiers) in FP32 while using FP16 for compute-intensive layers

## What Changed in TensorRT 10.12

### Deprecated APIs
- `BuilderFlag.FP16` - Deprecated in TensorRT 10.12
- `BuilderFlag.INT8` - Deprecated in TensorRT 10.12
- `BuilderFlag.FP8` - Deprecated in TensorRT 10.12
- `BuilderFlag.BF16` - Deprecated in TensorRT 10.12
- `BuilderFlag.OBEY_PRECISION_CONSTRAINTS` - Deprecated in TensorRT 10.12
- `BuilderFlag.PREFER_PRECISION_CONSTRAINTS` - Deprecated in TensorRT 10.12
- `ILayer.precision` - Deprecated in TensorRT 10.12
- `ILayer.set_output_type()` - Deprecated in TensorRT 10.12

### New Recommended Approach
- Use `NetworkDefinitionCreationFlag.STRONGLY_TYPED` when creating networks
- Set tensor data types explicitly using `tensor.dtype`
- Use cast layers to transition between precisions

### Why the Change?
The strongly typed approach provides:
- **Better control**: Explicit control over each tensor's precision
- **Type safety**: Clearer type inference and validation
- **Flexibility**: Easier to implement complex mixed-precision strategies
- **Future-proof**: Aligns with modern deep learning framework conventions

## Migration Guide

### Before (Legacy Approach - Deprecated)

```python
import tensorrt as trt

builder = trt.Builder(logger)
network = builder.create_network_v2(0)

# Add layers...
input_tensor = network.add_input(name="input", dtype=trt.float32, shape=(1, 128))
# ... add more layers ...

# Enable FP16 (DEPRECATED)
config = builder.create_builder_config()
config.set_flag(trt.BuilderFlag.FP16)

engine = builder.build_serialized_network(network, config)
```

### After (Strongly Typed Approach - Recommended)

```python
import tensorrt as trt

builder = trt.Builder(logger)

# Create network with STRONGLY_TYPED flag
network = builder.create_network_v2(
    1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
)

# Add input with explicit dtype
input_tensor = network.add_input(name="input", dtype=trt.float32, shape=(1, 128))

# Example: Embedding layer in FP32
embedding_weights = np.random.randn(128, 256).astype(np.float32)
embedding_const = network.add_constant(shape=(128, 256), weights=trt.Weights(embedding_weights))
embedding_const.get_output(0).dtype = trt.float32

embedding = network.add_matrix_multiply(
    input_tensor,
    trt.MatrixOperation.NONE,
    embedding_const.get_output(0),
    trt.MatrixOperation.NONE
)
embedding.get_output(0).dtype = trt.float32  # Keep in FP32

# Cast to FP16 for compute-intensive layers
cast_to_fp16 = network.add_cast(embedding.get_output(0), trt.float16)

# Hidden layer in FP16
hidden_weights = np.random.randn(256, 512).astype(np.float16)
hidden_const = network.add_constant(shape=(256, 512), weights=trt.Weights(hidden_weights))
hidden_const.get_output(0).dtype = trt.float16

hidden = network.add_matrix_multiply(
    cast_to_fp16.get_output(0),
    trt.MatrixOperation.NONE,
    hidden_const.get_output(0),
    trt.MatrixOperation.NONE
)
hidden.get_output(0).dtype = trt.float16  # Use FP16

# Cast back to FP32 for classifier
cast_to_fp32 = network.add_cast(hidden.get_output(0), trt.float32)

# Classifier in FP32
classifier_weights = np.random.randn(512, 10).astype(np.float32)
classifier_const = network.add_constant(shape=(512, 10), weights=trt.Weights(classifier_weights))
classifier_const.get_output(0).dtype = trt.float32

classifier = network.add_matrix_multiply(
    cast_to_fp32.get_output(0),
    trt.MatrixOperation.NONE,
    classifier_const.get_output(0),
    trt.MatrixOperation.NONE
)
classifier.get_output(0).dtype = trt.float32  # Keep in FP32

network.mark_output(classifier.get_output(0))

# No need for BuilderFlag.FP16
config = builder.create_builder_config()
engine = builder.build_serialized_network(network, config)
```

## Running the Sample

### Prerequisites
- TensorRT 10.12 or later (tested with 10.13)
- Python 3.8+
- NumPy

### Installation
```bash
# Install TensorRT Python package
pip install tensorrt

# Navigate to the sample directory
cd samples/python/fp16_conversion_strongly_typed
```

### Running the Example
```bash
python fp16_conversion_example.py
```

### Expected Output
The script will demonstrate both the legacy and strongly typed approaches, showing:
- Tensor data types at each layer
- Successful engine building with both methods
- Warnings about deprecated APIs
- Summary of migration steps

## Key Concepts

### 1. Strongly Typed Networks

Create a network with the `STRONGLY_TYPED` flag:
```python
network = builder.create_network_v2(
    1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
)
```

### 2. Explicit Tensor Data Types

Set the data type for each tensor explicitly:
```python
# For layer outputs
layer.get_output(0).dtype = trt.float16

# For constants
constant.get_output(0).dtype = trt.float32

# For inputs
input_tensor = network.add_input(name="input", dtype=trt.float32, shape=...)
```

### 3. Cast Layers

Use cast layers to transition between precisions:
```python
# Cast from FP32 to FP16
cast_to_fp16 = network.add_cast(fp32_tensor, trt.float16)

# Cast from FP16 to FP32
cast_to_fp32 = network.add_cast(fp16_tensor, trt.float32)
```

### 4. Mixed Precision Strategy

A typical mixed precision strategy for transformer models:
- **FP32**: Embeddings, layer norms, classifiers, attention softmax
- **FP16**: Matrix multiplications, convolutions, most activations

## Best Practices

### 1. Keep Embeddings in FP32
Embedding layers often have large vocabulary sizes and benefit from FP32 precision:
```python
embedding.get_output(0).dtype = trt.float32
```

### 2. Keep Classifiers in FP32
Final classification layers should use FP32 for numerical stability:
```python
classifier.get_output(0).dtype = trt.float32
```

### 3. Use FP16 for Compute-Intensive Layers
Matrix multiplications and convolutions benefit most from FP16:
```python
matmul.get_output(0).dtype = trt.float16
conv.get_output(0).dtype = trt.float16
```

### 4. Be Careful with Reductions
Operations like softmax, layer norm, and reduce operations may need FP32:
```python
softmax.get_output(0).dtype = trt.float32
layer_norm.get_output(0).dtype = trt.float32
```

### 5. Test Accuracy
Always validate model accuracy after converting to mixed precision:
- Compare outputs with FP32 baseline
- Check for numerical instability
- Monitor loss curves during training/fine-tuning

## FAQ

### Q: Does BuilderFlag.FP16 still work in TensorRT 10.13?
**A:** Yes, it still works but is deprecated. You should migrate to strongly typed networks for future compatibility.

### Q: What happened to `layerOutputTypes` function?
**A:** The `layerOutputTypes` function was removed in TensorRT 10.12. Use the strongly typed approach with explicit `tensor.dtype` settings instead.

### Q: Can I mix the old and new approaches?
**A:** No, you should use either the legacy approach (without `STRONGLY_TYPED` flag) or the new approach (with `STRONGLY_TYPED` flag), but not both.

### Q: How do I convert an existing ONNX model to FP16?
**A:** When parsing an ONNX model with strongly typed networks:
```python
network = builder.create_network_v2(
    1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
)
parser = trt.OnnxParser(network, logger)
parser.parse_from_file("model.onnx")

# After parsing, iterate through layers and set dtypes
for i in range(network.num_layers):
    layer = network.get_layer(i)
    for j in range(layer.num_outputs):
        # Set to FP16 for compute layers, FP32 for others
        if should_use_fp16(layer):
            layer.get_output(j).dtype = trt.float16
        else:
            layer.get_output(j).dtype = trt.float32
```

### Q: What about INT8 quantization?
**A:** The same strongly typed approach applies to INT8. Use `trt.int8` as the dtype and set up calibration as needed.

### Q: How do I debug precision issues?
**A:** 
1. Print tensor dtypes during network construction
2. Use TensorRT's debug tensors to inspect intermediate values
3. Compare layer-by-layer outputs with FP32 baseline
4. Use Polygraphy for automated precision debugging

### Q: Can I use this with PyTorch or TensorFlow models?
**A:** Yes, the strongly typed approach works with models from any framework. Export to ONNX first, then apply the techniques shown in this sample.

## Additional Resources

- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html)
- [TensorRT Python API Documentation](https://docs.nvidia.com/deeplearning/tensorrt/api/python_api/index.html)
- [TensorRT Release Notes](https://docs.nvidia.com/deeplearning/tensorrt/release-notes/index.html)
- [Polygraphy Tool](https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy) - For debugging and precision analysis

## License

This sample is licensed under the Apache License 2.0. See the LICENSE file for details.
