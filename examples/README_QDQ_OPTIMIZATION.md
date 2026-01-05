# QDQ ONNX INT8 Optimization Examples

This directory contains example scripts for building and benchmarking TensorRT engines from QDQ (Quantize-Dequantize) ONNX models to achieve optimal INT8 performance.

## Problem Statement

When using quantization tools like NVIDIA's Model Optimizer (mtq.quantize) to create QDQ ONNX models, the resulting TensorRT engines may not show expected INT8 performance improvements. This is typically because the engine is not properly configured to utilize the INT8 precision defined in the QDQ nodes.

## Solution Overview

The key to achieving good INT8 performance with QDQ ONNX models is:

1. **TensorRT 10.x+**: Use **strongly-typed mode** when building engines
2. **TensorRT 8.x/9.x**: Use **precision constraints** flags
3. **Always verify** INT8 kernel usage after building

## Files in This Directory

- `qdq_engine_builder.py` - Build TensorRT engines from QDQ ONNX models
- `qdq_engine_benchmark.py` - Benchmark and verify INT8 usage in engines
- `README_QDQ_OPTIMIZATION.md` - This file

## Quick Start

### 1. Build Engine from QDQ ONNX

```bash
# For TensorRT 10.x+ (recommended)
python qdq_engine_builder.py \
    --onnx model_qdq.onnx \
    --engine model_int8.engine \
    --fp16

# For TensorRT 8.x/9.x
python qdq_engine_builder.py \
    --onnx model_qdq.onnx \
    --engine model_int8.engine \
    --fp16 \
    --legacy
```

### 2. Verify INT8 Usage

```bash
python qdq_engine_benchmark.py \
    --engine model_int8.engine \
    --verbose
```

### 3. Benchmark Performance

```bash
# Benchmark single engine
python qdq_engine_benchmark.py \
    --engine model_int8.engine \
    --iterations 100

# Compare INT8 vs FP16
python qdq_engine_benchmark.py \
    --engine model_int8.engine \
    --compare model_fp16.engine \
    --iterations 100
```

## Detailed Usage

### qdq_engine_builder.py

Build TensorRT engines from QDQ ONNX models with proper configuration.

**Arguments:**
- `--onnx` (required): Path to input QDQ ONNX model
- `--engine` (required): Path to output TensorRT engine file
- `--fp16`: Enable FP16 mode for mixed INT8/FP16 precision (recommended)
- `--workspace`: Workspace size in GB (default: 4)
- `--legacy`: Use legacy build method for TensorRT 8.x/9.x
- `--verbose`: Enable verbose logging
- `--skip-check`: Skip QDQ node verification

**Examples:**

```bash
# Basic INT8 engine
python qdq_engine_builder.py \
    --onnx rfdetr_qdq.onnx \
    --engine rfdetr_int8.engine

# Mixed INT8/FP16 (recommended for best compatibility)
python qdq_engine_builder.py \
    --onnx rfdetr_qdq.onnx \
    --engine rfdetr_int8_fp16.engine \
    --fp16

# With larger workspace for complex models
python qdq_engine_builder.py \
    --onnx rfdetr_qdq.onnx \
    --engine rfdetr_int8.engine \
    --fp16 \
    --workspace 8

# Verbose mode for debugging
python qdq_engine_builder.py \
    --onnx rfdetr_qdq.onnx \
    --engine rfdetr_int8.engine \
    --fp16 \
    --verbose
```

### qdq_engine_benchmark.py

Benchmark TensorRT engines and verify INT8 kernel usage.

**Arguments:**
- `--engine` (required): Path to TensorRT engine file
- `--compare`: Path to second engine for comparison
- `--iterations`: Number of benchmark iterations (default: 100)
- `--warmup`: Number of warmup iterations (default: 10)
- `--inspect-only`: Only inspect engine, skip benchmarking
- `--verbose`: Enable verbose output

**Examples:**

```bash
# Inspect engine and verify INT8 usage
python qdq_engine_benchmark.py \
    --engine rfdetr_int8.engine \
    --inspect-only \
    --verbose

# Benchmark single engine
python qdq_engine_benchmark.py \
    --engine rfdetr_int8.engine \
    --iterations 100

# Compare INT8 vs FP16 performance
python qdq_engine_benchmark.py \
    --engine rfdetr_int8.engine \
    --compare rfdetr_fp16.engine \
    --iterations 100

# Quick benchmark with fewer iterations
python qdq_engine_benchmark.py \
    --engine rfdetr_int8.engine \
    --iterations 10 \
    --warmup 5
```

## Using trtexec (Alternative)

You can also use the `trtexec` command-line tool:

```bash
# Build engine with strongly-typed mode (TensorRT 10.x+)
trtexec --onnx=model_qdq.onnx \
        --saveEngine=model_int8.engine \
        --stronglyTyped \
        --fp16 \
        --workspace=4096 \
        --verbose

# Benchmark engine
trtexec --loadEngine=model_int8.engine \
        --iterations=100 \
        --avgRuns=100 \
        --verbose

# Inspect engine layers
trtexec --loadEngine=model_int8.engine \
        --dumpLayerInfo \
        --exportLayerInfo=layer_info.json
```

## Expected Results

With proper configuration, you should see:

1. **Engine Size**: INT8 engine ~50% the size of FP16 engine
2. **Performance**: 1.5-3x speedup over FP16 (varies by GPU architecture)
3. **INT8 Layers**: Engine inspector should show INT8 kernels being used

### Performance by GPU Architecture

- **Turing (RTX 20xx)**: 1.5-2x speedup
- **Ampere (A100, RTX 30xx)**: 2-2.5x speedup
- **Ada (RTX 40xx)**: 2-3x speedup
- **Hopper (H100)**: 2.5-3x speedup

## Troubleshooting

### Issue: No INT8 layers detected

**Symptoms:**
- Engine inspector shows no INT8 layers
- Performance similar to FP16 engine
- Engine size not significantly smaller

**Solutions:**

1. **Verify QDQ nodes in ONNX model:**
   ```bash
   python -c "
   import onnx
   model = onnx.load('model.onnx')
   qdq_nodes = [n for n in model.graph.node if n.op_type in ['QuantizeLinear', 'DequantizeLinear']]
   print(f'Found {len(qdq_nodes)} QDQ nodes')
   "
   ```

2. **Use strongly-typed mode (TensorRT 10.x+):**
   ```bash
   python qdq_engine_builder.py --onnx model.onnx --engine model.engine --fp16
   ```

3. **Use precision constraints (TensorRT 8.x/9.x):**
   ```bash
   python qdq_engine_builder.py --onnx model.onnx --engine model.engine --fp16 --legacy
   ```

4. **Check TensorRT version:**
   ```bash
   python -c "import tensorrt as trt; print(trt.__version__)"
   ```

### Issue: Build fails with "no implementation found"

**Solutions:**

1. Enable FP16 fallback:
   ```bash
   python qdq_engine_builder.py --onnx model.onnx --engine model.engine --fp16
   ```

2. Increase workspace size:
   ```bash
   python qdq_engine_builder.py --onnx model.onnx --engine model.engine --workspace 8
   ```

3. Check GPU compute capability:
   ```bash
   nvidia-smi --query-gpu=compute_cap --format=csv
   ```
   INT8 requires compute capability 6.1+ (Pascal or newer)

### Issue: Dynamic shapes not working

**Solution:**

The builder script uses default dynamic shape profiles. For custom shapes, modify the script or use trtexec:

```bash
trtexec --onnx=model.onnx \
        --saveEngine=model.engine \
        --stronglyTyped \
        --fp16 \
        --minShapes=input:1x3x224x224 \
        --optShapes=input:4x3x224x224 \
        --maxShapes=input:8x3x224x224
```

## Best Practices

1. **Always enable FP16** with INT8 for mixed precision support
2. **Verify INT8 usage** after building with the benchmark script
3. **Use strongly-typed mode** on TensorRT 10.x+ for best results
4. **Increase workspace size** for complex models (8GB or more)
5. **Benchmark on target hardware** - performance varies by GPU
6. **Check QDQ model quality** - ensure proper quantization

## Additional Resources

- [TensorRT Documentation](https://docs.nvidia.com/deeplearning/tensorrt/)
- [NVIDIA Model Optimizer](https://github.com/NVIDIA/TensorRT-Model-Optimizer)
- [TensorRT Best Practices](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#best-practices)
- [INT8 Quantization Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#working-with-int8)

## Support

For issues related to:
- **TensorRT**: [TensorRT GitHub Issues](https://github.com/NVIDIA/TensorRT/issues)
- **Model Optimizer**: [Model Optimizer GitHub](https://github.com/NVIDIA/TensorRT-Model-Optimizer)
- **This example**: See `ISSUE_4554_ANALYSIS_AND_SOLUTION.md` in the repository root

## License

SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
