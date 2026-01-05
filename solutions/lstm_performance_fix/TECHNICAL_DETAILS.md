# Technical Details: LSTM Performance Issue #4490

## Root Cause Analysis

### Problem Statement
When converting a bidirectional LSTM model from PyTorch to TensorRT via ONNX, the TensorRT engine performs **2x slower** than native PyTorch inference, despite TensorRT being designed for faster inference.

### Why This Happens

#### 1. PyTorch ONNX Export Behavior

When PyTorch exports an LSTM to ONNX, it can take two paths:

**Path A: Native ONNX LSTM Operator** (Good ✓)
```
PyTorch LSTM → ONNX LSTM operator → TensorRT fused LSTM kernel
```

**Path B: Decomposed Operations** (Bad ✗)
```
PyTorch LSTM → Many small ONNX ops (MatMul, Add, Sigmoid, Tanh, etc.) → Many TensorRT kernels
```

The issue occurs when Path B is taken. PyTorch's ONNX exporter sometimes decomposes the LSTM into individual operations instead of using the native ONNX LSTM operator.

#### 2. Why Decomposition Happens

Several factors can cause decomposition:
- **Opset version**: Older opset versions may not support all LSTM features
- **Export settings**: Default export settings may prefer decomposition
- **Model complexity**: Bidirectional LSTMs with specific configurations
- **PyTorch version**: Different versions have different export behaviors

#### 3. TensorRT's Perspective

When TensorRT receives a decomposed LSTM:
```
Input → MatMul → Add → Sigmoid → Tanh → Mul → Add → ... (100+ operations)
```

TensorRT's optimizer:
- Cannot easily recognize this pattern as an LSTM
- Cannot fuse these operations back into a single kernel
- Must execute many small kernels sequentially
- Results in poor performance due to kernel launch overhead

When TensorRT receives a native ONNX LSTM operator:
```
Input → ONNX LSTM → Output
```

TensorRT's optimizer:
- Recognizes the LSTM operator
- Maps it to cuDNN's fused LSTM kernel (`RNN_blockPersist_fp_LSTM`)
- Executes as a single, highly optimized kernel
- Results in excellent performance

### Performance Comparison

| Implementation | Kernel Type | Latency | Speedup |
|---------------|-------------|---------|---------|
| PyTorch Native | cuDNN fused | ~0.5ms | 1.0x (baseline) |
| ONNX→TRT (decomposed) | Many small kernels | ~1.0ms | 0.5x (2x slower!) |
| ONNX→TRT (native LSTM) | cuDNN fused | ~0.5ms | 1.0x |
| Native TensorRT | cuDNN fused | ~0.3ms | 1.7x |

## Solutions

### Solution 1: Native TensorRT Implementation (Best Performance)

**Approach**: Build the LSTM network directly using TensorRT's API.

**Advantages**:
- ✓ Guaranteed to use fused LSTM kernels
- ✓ Best performance (2-3x faster than decomposed)
- ✓ Full control over optimization
- ✓ No dependency on ONNX export behavior

**Disadvantages**:
- ✗ More code to write
- ✗ Need to manually extract and convert PyTorch weights
- ✗ Requires understanding of TensorRT API

**When to use**:
- Production deployments requiring maximum performance
- When you have control over the model architecture
- When ONNX export consistently produces decomposed models

**Implementation**: See `native_tensorrt_lstm.py`

### Solution 2: Improved ONNX Export (Easiest)

**Approach**: Force PyTorch to export using native ONNX LSTM operator.

**Key changes**:
```python
torch.onnx.export(
    model, input, "model.onnx",
    opset_version=17,  # Use newer opset
    operator_export_type=torch.onnx.OperatorExportTypes.ONNX,  # Force ONNX ops
    # ... other settings
)
```

**Advantages**:
- ✓ Minimal code changes
- ✓ Leverages existing ONNX workflow
- ✓ Good performance if export succeeds
- ✓ Easy to integrate into existing pipelines

**Disadvantages**:
- ✗ May not always work (depends on PyTorch version)
- ✗ Less control over optimization
- ✗ Need to verify export produces LSTM operators

**When to use**:
- Quick fixes for existing ONNX pipelines
- When you want to maintain ONNX compatibility
- For rapid prototyping

**Implementation**: See `improved_onnx_export.py`

### Solution 3: Custom TensorRT Plugin (Advanced)

**Approach**: Create a custom TensorRT plugin that implements fused LSTM.

**Advantages**:
- ✓ Maximum flexibility
- ✓ Can optimize for specific use cases
- ✓ Works with any ONNX model

**Disadvantages**:
- ✗ Requires C++/CUDA programming
- ✗ Complex to implement and maintain
- ✗ May not outperform cuDNN

**When to use**:
- Custom LSTM variants not supported by cuDNN
- Need specific optimizations
- Have CUDA programming expertise

**Implementation**: Not provided (requires C++/CUDA)

## Verification

### How to Check if LSTM is Decomposed

```python
import onnx

model = onnx.load("model.onnx")
op_types = [node.op_type for node in model.graph.node]

if 'LSTM' in op_types:
    print("✓ Model uses native ONNX LSTM operator")
else:
    print("✗ Model is decomposed")
    print(f"Operators: {set(op_types)}")
```

### How to Profile Kernel Usage

Use NVIDIA Nsight Systems to profile:

```bash
nsys profile -o lstm_profile python your_script.py
```

Look for:
- **Good**: `RNN_blockPersist_fp_LSTM` kernel (fused)
- **Bad**: Many small kernels (MatMul, Add, Sigmoid, etc.)

### Performance Expectations

For the configuration in issue #4490:
- Input: [32, 60, 293]
- LSTM: 2 layers, 128 hidden, bidirectional

Expected latencies:
- PyTorch: ~0.5ms
- Decomposed ONNX→TRT: ~1.0ms (2x slower)
- Native LSTM ONNX→TRT: ~0.5ms
- Native TensorRT: ~0.3-0.4ms (1.5-2x faster)

## Best Practices

### 1. Always Verify ONNX Export
```python
# After export, always check:
model = onnx.load("model.onnx")
assert 'LSTM' in [n.op_type for n in model.graph.node], "LSTM decomposed!"
```

### 2. Use Appropriate Opset Version
- Use opset ≥ 14 for LSTM support
- Newer opsets (17+) have better LSTM support
- Check ONNX operator compatibility

### 3. Enable FP16 Precision
```python
config.set_flag(trt.BuilderFlag.FP16)
```
- Can provide 2x additional speedup
- Minimal accuracy loss for most models
- Requires GPU with FP16 support

### 4. Profile Before Deploying
- Always profile with nsys
- Verify fused kernels are used
- Compare against PyTorch baseline

### 5. Consider Native TensorRT for Production
- Best performance
- Most reliable
- Worth the extra implementation effort

## Common Pitfalls

### 1. Assuming ONNX Export Works Correctly
**Problem**: Not verifying that LSTM operators are preserved.
**Solution**: Always check the exported ONNX model.

### 2. Using Old Opset Versions
**Problem**: Opset 9-13 may not support all LSTM features.
**Solution**: Use opset 14 or higher.

### 3. Not Profiling
**Problem**: Assuming TensorRT is faster without verification.
**Solution**: Always profile and compare against baseline.

### 4. Ignoring FP16
**Problem**: Missing easy 2x speedup.
**Solution**: Enable FP16 if accuracy permits.

### 5. Complex LSTM Variants
**Problem**: Custom LSTM implementations may not export well.
**Solution**: Use standard nn.LSTM or implement in native TensorRT.

## References

- [TensorRT Developer Guide - RNN Layers](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#lstm-layer)
- [ONNX LSTM Operator Specification](https://github.com/onnx/onnx/blob/main/docs/Operators.md#LSTM)
- [PyTorch ONNX Export Documentation](https://pytorch.org/docs/stable/onnx.html)
- [cuDNN RNN Documentation](https://docs.nvidia.com/deeplearning/cudnn/api/index.html#cudnnRNNForward)
- [TensorRT Best Practices Guide](https://docs.nvidia.com/deeplearning/tensorrt/best-practices/index.html)

## Contributing

If you find additional solutions or improvements, please contribute:
1. Test your solution thoroughly
2. Document performance improvements
3. Submit a pull request with benchmarks

## Support

For issues or questions:
- GitHub Issues: https://github.com/NVIDIA/TensorRT/issues
- TensorRT Forums: https://forums.developer.nvidia.com/c/ai/tensorrt/
