# LSTM Performance Fix for Issue #4490

This directory contains solutions to fix the LSTM performance issue where TensorRT is slower than PyTorch.

## Solutions Provided

### 1. Native TensorRT Implementation (`native_tensorrt_lstm.py`)
- Builds LSTM network directly using TensorRT API
- Uses fused LSTM kernels for optimal performance
- **Expected speedup**: 2-3x faster than decomposed ONNX approach

### 2. Improved ONNX Export (`improved_onnx_export.py`)
- Exports PyTorch LSTM using native ONNX LSTM operator
- Ensures TensorRT receives proper LSTM operations
- **Expected speedup**: 1.5-2x faster than decomposed approach

### 3. Benchmark Script (`benchmark_lstm.py`)
- Compares performance of different approaches
- Provides detailed profiling information
- Validates correctness of implementations

## Quick Start

### Option 1: Use Native TensorRT (Best Performance)

```bash
python native_tensorrt_lstm.py
```

This will:
1. Create an LSTM network using TensorRT's native API
2. Build an optimized engine with fused LSTM kernels
3. Run inference and report performance

### Option 2: Improve ONNX Export

```bash
python improved_onnx_export.py
```

This will:
1. Export PyTorch LSTM to ONNX using the native LSTM operator
2. Convert to TensorRT with proper LSTM fusion
3. Compare performance with the original approach

### Option 3: Run Full Benchmark

```bash
python benchmark_lstm.py
```

This will compare:
- PyTorch native inference
- Original ONNX → TensorRT (decomposed)
- Improved ONNX → TensorRT (native LSTM op)
- Native TensorRT implementation

## Expected Results

| Method | Latency (ms) | Speedup vs Original |
|--------|--------------|---------------------|
| PyTorch Native | ~0.5 | Baseline |
| Original ONNX→TRT | ~1.0 | 0.5x (slower) |
| Improved ONNX→TRT | ~0.5-0.6 | 1.7-2x |
| Native TensorRT | ~0.3-0.4 | 2.5-3x |

## Technical Details

### Why Native TensorRT is Faster

1. **Fused Kernels**: Uses `RNN_blockPersist_fp_LSTM` kernel
2. **Optimized Memory Layout**: Better memory access patterns
3. **Reduced Kernel Launches**: Single kernel vs many small kernels
4. **Better Instruction Scheduling**: GPU-optimized execution

### ONNX Export Improvements

The key changes in the improved ONNX export:
- Use `torch.onnx.export` with `operator_export_type=torch.onnx.OperatorExportTypes.ONNX`
- Ensure LSTM is exported as a single ONNX LSTM operator
- Use appropriate opset version (≥14) that supports LSTM

## Troubleshooting

### Issue: TensorRT still slow after ONNX export fix
**Solution**: Verify the ONNX model contains LSTM operators:
```bash
python -c "import onnx; model = onnx.load('model.onnx'); print([node.op_type for node in model.graph.node])"
```
You should see 'LSTM' in the output.

### Issue: Native TensorRT implementation errors
**Solution**: Ensure you have TensorRT 10.x installed:
```bash
python -c "import tensorrt; print(tensorrt.__version__)"
```

### Issue: Performance not improved
**Solution**: 
1. Check GPU is being used (not CPU fallback)
2. Verify batch size and sequence length match your use case
3. Enable FP16 precision for additional speedup
4. Profile with `nsys` to verify fused kernels are used

## Additional Resources

- [TensorRT LSTM Documentation](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#lstm-layer)
- [ONNX LSTM Operator Spec](https://github.com/onnx/onnx/blob/main/docs/Operators.md#LSTM)
- [TensorRT Best Practices](https://docs.nvidia.com/deeplearning/tensorrt/best-practices/index.html)
