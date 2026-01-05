# Solution for GitHub Issue #4656: FP16 Conversion in TensorRT 10.12+

## Issue Summary

**Question:** What is the recommended way to convert a ModernBERT model from FP32 to FP16 while keeping embedding and classifier layers in FP32?

**Context:**
- `BuilderFlag.FP16` is deprecated in TensorRT 10.12
- `layerOutputTypes` function was removed in TensorRT 10.12
- Documentation mentions "strong typing superseded" but lacks examples
- User is on TensorRT 10.13 where `BuilderFlag.FP16` still works but is deprecated

## Answer

### TL;DR

**The recommended approach in TensorRT 10.12+ is to use strongly typed networks with explicit tensor dtype settings.**

Instead of:
```python
config.set_flag(trt.BuilderFlag.FP16)  # DEPRECATED
```

Use:
```python
# Create network with STRONGLY_TYPED flag
network = builder.create_network_v2(
    1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
)

# Set tensor dtypes explicitly
layer.get_output(0).dtype = trt.float16  # or trt.float32
```

## Detailed Solution

### 1. Why BuilderFlag.FP16 is Deprecated

TensorRT 10.12 introduced **strongly typed networks** which provide:
- **Fine-grained control**: Set precision per tensor, not globally
- **Type safety**: Explicit type inference and validation
- **Flexibility**: Easier to implement complex mixed-precision strategies
- **Future-proof**: Aligns with modern deep learning frameworks

### 2. Migration Steps

#### Step 1: Create Network with STRONGLY_TYPED Flag

```python
import tensorrt as trt

builder = trt.Builder(logger)

# OLD (deprecated):
# network = builder.create_network_v2(0)

# NEW (recommended):
network = builder.create_network_v2(
    1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
)
```

#### Step 2: Set Input Tensor Data Types

```python
# Explicitly specify input dtype
input_tensor = network.add_input(
    name="input",
    dtype=trt.float32,  # or trt.int32 for token IDs
    shape=(1, 128)
)
```

#### Step 3: Set Layer Output Data Types

```python
# For each layer, explicitly set output dtype
layer = network.add_matrix_multiply(...)
layer.get_output(0).dtype = trt.float16  # Use FP16 for compute

# For constants (like weights)
const_layer = network.add_constant(shape=..., weights=...)
const_layer.get_output(0).dtype = trt.float16
```

#### Step 4: Use Cast Layers for Precision Transitions

```python
# Cast from FP32 to FP16
cast_to_fp16 = network.add_cast(fp32_tensor, trt.float16)

# Cast from FP16 to FP32
cast_to_fp32 = network.add_cast(fp16_tensor, trt.float32)
```

#### Step 5: Remove BuilderFlag.FP16

```python
config = builder.create_builder_config()
# No need for: config.set_flag(trt.BuilderFlag.FP16)
```

### 3. ModernBERT Mixed Precision Strategy

For transformer models like ModernBERT, use this precision strategy:

#### Keep in FP32 (Numerical Stability):
- ✅ **Embedding layers** - Large vocabulary, needs precision
- ✅ **Classifier/output layers** - Final predictions need accuracy
- ✅ **LayerNorm operations** - Sensitive to precision
- ✅ **Softmax operations** - Especially in attention mechanisms
- ✅ **Reduction operations** - Can accumulate errors

#### Use FP16 (Performance):
- ✅ **QKV projections** - Matrix multiplications in attention
- ✅ **Attention output projections** - More matrix multiplications
- ✅ **Feed-forward layers** - Compute-intensive operations
- ✅ **Most activations** - ReLU, GELU, etc.

### 4. Complete Example

```python
import tensorrt as trt
import numpy as np

# Create builder and network
builder = trt.Builder(trt.Logger(trt.Logger.INFO))
network = builder.create_network_v2(
    1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
)

# Input: token IDs
input_ids = network.add_input(name="input_ids", dtype=trt.int32, shape=(1, 128))

# Embedding layer (FP32)
vocab_size, hidden_size = 30522, 768
embedding_weights = np.random.randn(vocab_size, hidden_size).astype(np.float32)
embedding_const = network.add_constant(
    shape=(vocab_size, hidden_size),
    weights=trt.Weights(embedding_weights)
)
embedding_const.get_output(0).dtype = trt.float32

embedding = network.add_gather(embedding_const.get_output(0), input_ids, axis=0)
embedding.get_output(0).dtype = trt.float32

# Cast to FP16 for transformer blocks
cast_to_fp16 = network.add_cast(embedding.get_output(0), trt.float16)

# Transformer block (FP16)
qkv_weights = np.random.randn(hidden_size, hidden_size * 3).astype(np.float16)
qkv_const = network.add_constant(
    shape=(hidden_size, hidden_size * 3),
    weights=trt.Weights(qkv_weights)
)
qkv_const.get_output(0).dtype = trt.float16

qkv = network.add_matrix_multiply(
    cast_to_fp16.get_output(0),
    trt.MatrixOperation.NONE,
    qkv_const.get_output(0),
    trt.MatrixOperation.NONE
)
qkv.get_output(0).dtype = trt.float16

# ... more transformer layers in FP16 ...

# Cast back to FP32 for classifier
cast_to_fp32 = network.add_cast(qkv.get_output(0), trt.float32)

# Classifier layer (FP32)
num_classes = 2
classifier_weights = np.random.randn(hidden_size, num_classes).astype(np.float32)
classifier_const = network.add_constant(
    shape=(hidden_size, num_classes),
    weights=trt.Weights(classifier_weights)
)
classifier_const.get_output(0).dtype = trt.float32

classifier = network.add_matrix_multiply(
    cast_to_fp32.get_output(0),
    trt.MatrixOperation.NONE,
    classifier_const.get_output(0),
    trt.MatrixOperation.NONE
)
classifier.get_output(0).dtype = trt.float32

# Mark output
network.mark_output(classifier.get_output(0))

# Build engine (no BuilderFlag.FP16 needed)
config = builder.create_builder_config()
engine = builder.build_serialized_network(network, config)
```

### 5. Converting Existing ONNX Models

If you have an ONNX model and want to apply mixed precision:

```python
import tensorrt as trt

builder = trt.Builder(trt.Logger(trt.Logger.INFO))

# Create network with STRONGLY_TYPED flag
network = builder.create_network_v2(
    1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
)

# Parse ONNX model
parser = trt.OnnxParser(network, trt.Logger(trt.Logger.INFO))
with open("model.onnx", "rb") as f:
    parser.parse(f.read())

# Apply mixed precision strategy
for i in range(network.num_layers):
    layer = network.get_layer(i)
    layer_name = layer.name.lower()
    
    # Determine precision based on layer name/type
    if any(pattern in layer_name for pattern in ["embedding", "classifier", "layernorm", "softmax"]):
        # Keep in FP32
        for j in range(layer.num_outputs):
            layer.get_output(j).dtype = trt.float32
    elif layer.type in [trt.LayerType.MATRIX_MULTIPLY, trt.LayerType.CONVOLUTION]:
        # Use FP16 for compute layers
        for j in range(layer.num_outputs):
            layer.get_output(j).dtype = trt.float16
    else:
        # Default to FP32 for safety
        for j in range(layer.num_outputs):
            layer.get_output(j).dtype = trt.float32

# Build engine
config = builder.create_builder_config()
engine = builder.build_serialized_network(network, config)
```

## Code Examples Provided

We've created comprehensive examples in the TensorRT repository:

### Location
```
samples/python/fp16_conversion_strongly_typed/
├── README.md                      # Detailed documentation
├── fp16_conversion_example.py     # Basic example with both approaches
├── modernbert_fp16_example.py     # Advanced transformer example
└── requirements.txt               # Dependencies
```

### Running the Examples

```bash
cd samples/python/fp16_conversion_strongly_typed

# Install dependencies
pip install -r requirements.txt

# Run basic example
python3 fp16_conversion_example.py

# Run ModernBERT example
python3 modernbert_fp16_example.py
```

## FAQ

### Q: Does BuilderFlag.FP16 still work in TensorRT 10.13?
**A:** Yes, it still works but is deprecated. You should migrate to strongly typed networks for future compatibility.

### Q: What happened to layerOutputTypes?
**A:** It was removed in TensorRT 10.12. Use `tensor.dtype` instead to set output types explicitly.

### Q: Can I use both approaches?
**A:** No, use either legacy (without `STRONGLY_TYPED`) or new (with `STRONGLY_TYPED`), not both.

### Q: Will my existing code break?
**A:** No, deprecated APIs still work in 10.13, but you should migrate soon as they may be removed in future versions.

### Q: What about INT8 quantization?
**A:** The same strongly typed approach applies. Use `trt.int8` as the dtype.

## Performance Expectations

With proper mixed precision implementation:
- **2-3x speedup** on compute-intensive layers
- **50% reduction** in memory usage for activations
- **Minimal accuracy loss** (<0.1% typically)
- **Better throughput** for batch inference

## Validation Checklist

After converting to mixed precision:
- [ ] Compare outputs with FP32 baseline
- [ ] Check for NaN/Inf values in activations
- [ ] Validate accuracy on test set
- [ ] Monitor numerical stability
- [ ] Profile performance improvements

## Additional Resources

- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html)
- [TensorRT Python API](https://docs.nvidia.com/deeplearning/tensorrt/api/python_api/index.html)
- [TensorRT Release Notes](https://docs.nvidia.com/deeplearning/tensorrt/release-notes/index.html)

## Summary

The migration from `BuilderFlag.FP16` to strongly typed networks is straightforward:

1. ✅ Add `STRONGLY_TYPED` flag when creating network
2. ✅ Set `tensor.dtype` explicitly for each layer output
3. ✅ Use cast layers to transition between precisions
4. ✅ Keep embeddings and classifiers in FP32
5. ✅ Use FP16 for compute-intensive layers
6. ✅ Remove `BuilderFlag.FP16` from config

This approach gives you fine-grained control over precision and is the recommended way forward in TensorRT 10.12+.
