# Quick Reference: FP16 Conversion in TensorRT 10.12+

## One-Minute Guide

### Old Way (Deprecated)
```python
network = builder.create_network_v2(0)
config = builder.create_builder_config()
config.set_flag(trt.BuilderFlag.FP16)  # ❌ DEPRECATED
```

### New Way (Recommended)
```python
# 1. Create strongly typed network
network = builder.create_network_v2(
    1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
)

# 2. Set tensor dtypes explicitly
layer.get_output(0).dtype = trt.float16  # or trt.float32

# 3. Use cast layers for transitions
cast = network.add_cast(tensor, trt.float16)
```

## Common Patterns

### Pattern 1: Keep Layer in FP32
```python
layer = network.add_matrix_multiply(...)
layer.get_output(0).dtype = trt.float32
```

### Pattern 2: Use FP16 for Compute
```python
# Weights in FP16
weights = np.random.randn(256, 512).astype(np.float16)
const = network.add_constant(shape=(256, 512), weights=trt.Weights(weights))
const.get_output(0).dtype = trt.float16

# Layer output in FP16
layer = network.add_matrix_multiply(...)
layer.get_output(0).dtype = trt.float16
```

### Pattern 3: Cast Between Precisions
```python
# FP32 → FP16
cast_to_fp16 = network.add_cast(fp32_tensor, trt.float16)

# FP16 → FP32
cast_to_fp32 = network.add_cast(fp16_tensor, trt.float32)
```

## Precision Strategy Cheat Sheet

| Layer Type | Recommended Precision | Reason |
|------------|----------------------|---------|
| Embeddings | FP32 | Numerical stability |
| Classifiers | FP32 | Accuracy critical |
| LayerNorm | FP32 | Sensitive to precision |
| Softmax | FP32 | Numerical stability |
| MatMul/Conv | FP16 | Performance gain |
| Activations | FP16 | Performance gain |
| Feed-forward | FP16 | Performance gain |

## Typical Transformer Flow

```python
# 1. Embedding (FP32)
embedding.get_output(0).dtype = trt.float32

# 2. Cast to FP16
cast_to_fp16 = network.add_cast(embedding.get_output(0), trt.float16)

# 3. Transformer blocks (FP16)
for layer in transformer_layers:
    layer.get_output(0).dtype = trt.float16

# 4. Cast back to FP32
cast_to_fp32 = network.add_cast(last_layer.get_output(0), trt.float32)

# 5. Classifier (FP32)
classifier.get_output(0).dtype = trt.float32
```

## Troubleshooting

### Issue: "Cannot set dtype on non-strongly-typed network"
**Solution:** Add `STRONGLY_TYPED` flag when creating network:
```python
network = builder.create_network_v2(
    1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
)
```

### Issue: "Type mismatch between layers"
**Solution:** Add cast layer between incompatible types:
```python
cast = network.add_cast(input_tensor, target_dtype)
```

### Issue: "NaN values in output"
**Solution:** Keep sensitive operations in FP32:
- Softmax
- LayerNorm
- Reductions
- Final outputs

## Migration Checklist

- [ ] Replace `create_network_v2(0)` with `create_network_v2(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))`
- [ ] Remove `config.set_flag(trt.BuilderFlag.FP16)`
- [ ] Set `dtype` for all layer outputs
- [ ] Add cast layers where needed
- [ ] Keep embeddings in FP32
- [ ] Keep classifiers in FP32
- [ ] Use FP16 for compute layers
- [ ] Test accuracy vs FP32 baseline

## Performance Tips

1. **Minimize casts**: Group FP16 operations together
2. **Profile first**: Identify compute-intensive layers
3. **Test accuracy**: Validate on representative data
4. **Use FP16 for large matmuls**: Biggest performance gains
5. **Keep small ops in FP32**: Overhead not worth it

## See Also

- `README.md` - Full documentation
- `fp16_conversion_example.py` - Basic example
- `modernbert_fp16_example.py` - Advanced transformer example
