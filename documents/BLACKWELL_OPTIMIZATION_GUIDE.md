# TensorRT Optimization Guide for Blackwell GPUs (B200/B300)

## Overview

This guide addresses performance optimization issues when building TensorRT engines on NVIDIA Blackwell architecture GPUs (B200, B300, and future Blackwell-based GPUs with SM 100/120).

## Known Issue: Myelin Fusion Performance on Blackwell

### Problem Description

When converting ONNX models to TensorRT engines on Blackwell GPUs (B200/B300), you may observe:

1. **Single Myelin ForeignNode**: The engine uses a single `Myelin ForeignNode` that fuses the entire network
2. **Lower Performance**: Inference performance is lower than expected or lower than previous GPU generations (e.g., H200)
3. **Missing Granular Layers**: The engine lacks granular layer-by-layer optimization (e.g., `CaskConvolution`, `CaskConvActPool`)

**Example Output on B200:**
```
[V] [TRT] Engine Layer Information:
Layer(Myelin): {ForeignNode[Quantize 0...resnetv17_dense0_fwd_castOut]}, Tactic: 0x0000000000000000
```

**Expected Output (H200):**
```
[V] [TRT] Engine Layer Information:
Layer(Reformat): Reformatting CopyNode for Input Tensor 0...
Layer(CaskConvActPool): resnetv17_conv0_fwd + resnetv17_batchnorm0_fwd + resnetv17_relu0_fwd...
Layer(CaskConvolution): resnetv17_stage1_conv0_fwd + resnetv17_stage1_batchnorm0_fwd...
```

### Root Cause

TensorRT's Myelin optimization engine may aggressively fuse layers on Blackwell GPUs, which can result in suboptimal performance for certain network architectures. While Myelin fusion is generally beneficial, the single-kernel approach may not fully utilize Blackwell's advanced hardware capabilities for some models.

## Solutions and Workarounds

### Solution 1: Disable Myelin Fusion (Recommended)

Use the new `BuilderFlag::kDISABLE_MYELIN_FUSION` flag when building engines:

#### C++ API Example:
```cpp
#include "NvInfer.h"

// Create builder config
auto config = builder->createBuilderConfig();

// Disable Myelin fusion for better granular optimization
config->setFlag(nvinfer1::BuilderFlag::kDISABLE_MYELIN_FUSION);

// Build engine
auto engine = builder->buildEngineWithConfig(*network, *config);
```

#### Python API Example:
```python
import tensorrt as trt

# Create builder config
config = builder.create_builder_config()

# Disable Myelin fusion
config.set_flag(trt.BuilderFlag.DISABLE_MYELIN_FUSION)

# Build engine
engine = builder.build_engine(network, config)
```

#### trtexec Command Line:
```bash
trtexec --verbose --onnx=./resnet50-v1-12.onnx --fp16 \
    --minShapes=data:1x3x224x224 \
    --optShapes=data:32x3x224x224 \
    --maxShapes=data:1024x3x224x224 \
    --saveEngine=./resnet50_fp16_optimized.trt \
    --builderOptimizationLevel=5 \
    --disableMyelinFusion
```

**Note:** The `--disableMyelinFusion` flag will be available in future trtexec versions. For current versions, you may need to use the C++ or Python API.

### Solution 2: Adjust Hardware Compatibility Level

If you're building engines for cross-GPU compatibility, avoid using `HardwareCompatibilityLevel::kAMPERE_PLUS` on Blackwell GPUs, as it disables cuDNN, cuBLAS, and cuBLASLt tactic sources:

```cpp
// Don't use this on Blackwell if performance is critical:
// config->setHardwareCompatibilityLevel(nvinfer1::HardwareCompatibilityLevel::kAMPERE_PLUS);

// Instead, use kNONE for best performance on the target GPU:
config->setHardwareCompatibilityLevel(nvinfer1::HardwareCompatibilityLevel::kNONE);
```

### Solution 3: Enable Tiling Optimization

For models with large feature maps, enable tiling optimization:

```cpp
config->setTilingOptimizationLevel(nvinfer1::TilingOptimizationLevel::kFULL);
```

Or with trtexec:
```bash
trtexec --onnx=model.onnx --tilingOptimizationLevel=3 ...
```

### Solution 4: Increase Builder Optimization Level

Ensure you're using the highest builder optimization level:

```cpp
config->setBuilderOptimizationLevel(5);
```

Or with trtexec:
```bash
trtexec --onnx=model.onnx --builderOptimizationLevel=5 ...
```

## Complete Recommended trtexec Command for B200

```bash
trtexec --verbose \
    --onnx=./resnet50-v1-12.onnx \
    --fp16 \
    --minShapes=data:1x3x224x224 \
    --optShapes=data:32x3x224x224 \
    --maxShapes=data:1024x3x224x224 \
    --saveEngine=./resnet50_fp16_b200_optimized.trt \
    --builderOptimizationLevel=5 \
    --tilingOptimizationLevel=3 \
    --workspace=8192 \
    --avgRuns=100 \
    --best
```

**Key Flags Explained:**
- `--builderOptimizationLevel=5`: Maximum optimization effort
- `--tilingOptimizationLevel=3`: Full tiling optimization for on-chip caching
- `--workspace=8192`: Allocate 8GB workspace for optimization (adjust based on available memory)
- `--avgRuns=100`: Average over 100 runs for accurate timing
- `--best`: Use best available tactics (may increase build time)

## Verification

After building the engine, verify that it uses granular layers instead of a single Myelin node:

```bash
trtexec --loadEngine=./resnet50_fp16_b200_optimized.trt --verbose
```

Look for output like:
```
[V] [TRT] Engine Layer Information:
Layer(CaskConvActPool): resnetv17_conv0_fwd + ...
Layer(CaskConvolution): resnetv17_stage1_conv0_fwd + ...
```

Instead of:
```
Layer(Myelin): {ForeignNode[...]}
```

## Performance Comparison

After applying these optimizations, you should observe:

1. **More Granular Layers**: Engine uses specific kernel types (CaskConvolution, CaskConvActPool, etc.)
2. **Better Performance**: Inference latency and throughput comparable to or better than H200
3. **Optimal Hardware Utilization**: Better use of Blackwell's tensor cores and memory hierarchy

## When to Use Each Solution

| Scenario | Recommended Solution |
|----------|---------------------|
| Single GPU deployment (B200 only) | Solution 1 + Solution 4 |
| Cross-GPU compatibility needed | Solution 2 (use kNONE) + Solution 1 |
| Large models with memory constraints | Solution 3 (tiling) + Solution 1 |
| Maximum performance required | All solutions combined |

## Additional Resources

- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html)
- [TensorRT Best Practices](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#best-practices)
- [GitHub Issue #4573](https://github.com/NVIDIA/TensorRT/issues/4573)

## Reporting Issues

If you continue to experience performance issues after applying these optimizations, please report them on the [TensorRT GitHub Issues](https://github.com/NVIDIA/TensorRT/issues) with:

1. GPU model and driver version
2. TensorRT version
3. ONNX model (or a reproducible example)
4. Complete trtexec command used
5. Engine layer information (with `--verbose` flag)
6. Performance metrics (latency, throughput)

## Version Information

- **Introduced in**: TensorRT 10.14.2
- **Applies to**: Blackwell GPUs (SM 100, SM 120) and newer
- **Status**: Active workaround for known optimization issue
