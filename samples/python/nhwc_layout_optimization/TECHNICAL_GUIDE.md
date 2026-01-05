# Technical Guide: NHWC Layout Optimization in TensorRT

## Table of Contents

1. [Understanding the Problem](#understanding-the-problem)
2. [Technical Background](#technical-background)
3. [Solution Architecture](#solution-architecture)
4. [Implementation Details](#implementation-details)
5. [Performance Analysis](#performance-analysis)
6. [Troubleshooting](#troubleshooting)
7. [Advanced Topics](#advanced-topics)

## Understanding the Problem

### The Issue

When building TensorRT engines for mixed CNN-Transformer architectures on Blackwell GPUs (e.g., RTX 5070), TensorRT may select different tensor layouts for different stages:

- **CNN stages** (Backbone, BiFPN): Default to **NCHW** (Channel First)
- **Transformer stages**: Naturally operate in **NHWC** (Channel Last)
- **3D Deconvolution**: Naturally operates in **NHWC**

This layout mismatch introduces **Reformat** (transpose) operations between stages, causing:
- Increased latency (5-15% overhead)
- Memory bandwidth waste
- Broken kernel fusion opportunities
- Suboptimal Tensor Core utilization

### Why NHWC on Blackwell?

Blackwell Tensor Cores are optimized for NHWC data layout:
- Better memory coalescing
- Native support in CUTLASS kernels
- Reduced register pressure
- Improved occupancy for Transformer operations

## Technical Background

### Tensor Layouts

#### NCHW (Channel First)
```
Dimensions: [Batch, Channel, Height, Width]
Memory layout: BBBB CCCC HHHH WWWW
Example: [1, 3, 224, 224]
```

**Advantages:**
- Traditional CNN format
- Better for older GPU architectures
- Some frameworks default to this

**Disadvantages:**
- Poor memory coalescing for modern GPUs
- Suboptimal for Tensor Cores
- Requires reformats for Transformers

#### NHWC (Channel Last)
```
Dimensions: [Batch, Height, Width, Channel]
Memory layout: BHWC BHWC BHWC BHWC
Example: [1, 224, 224, 3]
```

**Advantages:**
- Optimal for Tensor Cores
- Better memory coalescing
- Native format for Transformers
- Preferred by CUTLASS

**Disadvantages:**
- Some legacy code expects NCHW
- May require model conversion

### TensorRT Tactic Selection

TensorRT's builder evaluates multiple **tactics** (implementations) for each layer:
- Different algorithms (e.g., Winograd, FFT, Direct convolution)
- Different data formats (NCHW, NHWC, vectorized variants)
- Different precision modes (FP32, FP16, INT8, FP8)

The builder selects tactics based on:
1. **Timing**: Measured execution time
2. **Constraints**: Precision requirements, I/O formats
3. **Compatibility**: Hardware capabilities

**Problem**: Without guidance, the builder may select NCHW for CNNs and NHWC for Transformers, introducing reformats.

## Solution Architecture

### Four-Pronged Approach

Our solution provides four complementary techniques:

```
┌─────────────────────────────────────────────────────────────┐
│                    ONNX Model (Input)                        │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│  1. ONNX GraphSurgeon: Insert strategic transposes          │
│     - Guides TensorRT toward NHWC                            │
│     - Pre-processing step                                    │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│  2. Builder Configuration: Optimal flags and settings        │
│     - PREFER_PRECISION_CONSTRAINTS                           │
│     - DIRECT_IO                                              │
│     - Large workspace                                        │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│  3. IAlgorithmSelector: Filter tactics for NHWC              │
│     - Runtime tactic filtering                               │
│     - Most powerful approach                                 │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│  4. Timing Cache: Remove NCHW tactics                        │
│     - Persistent optimization                                │
│     - Faster rebuilds                                        │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│              TensorRT Engine (NHWC Optimized)                │
└─────────────────────────────────────────────────────────────┘
```

### When to Use Each Technique

| Technique | Use Case | Effectiveness | Complexity |
|-----------|----------|---------------|------------|
| **IAlgorithmSelector** | Always recommended | ⭐⭐⭐⭐⭐ | Medium |
| **Builder Config** | Always recommended | ⭐⭐⭐⭐ | Low |
| **ONNX Manipulation** | When selector insufficient | ⭐⭐⭐ | Medium |
| **Timing Cache** | For reproducible builds | ⭐⭐⭐ | High |

**Recommendation**: Start with IAlgorithmSelector + Builder Config. Add ONNX manipulation if needed.

## Implementation Details

### 1. IAlgorithmSelector Implementation

The `IAlgorithmSelector` interface allows custom tactic filtering:

```python
class NHWCAlgorithmSelector(trt.IAlgorithmSelector):
    def select_algorithms(self, context, choices):
        # Filter tactics by format
        nhwc_tactics = []
        for idx, algorithm in enumerate(choices):
            io_info = algorithm.algorithm_io_info
            
            # Check if all I/O uses NHWC
            if self._is_all_nhwc(io_info):
                nhwc_tactics.append(idx)
        
        # Return NHWC tactics, or fallback
        return nhwc_tactics if nhwc_tactics else list(range(len(choices)))
```

**Key Points:**
- Called for each layer during build
- Can inspect all available tactics
- Returns indices of acceptable tactics
- TensorRT picks fastest from returned list

### 2. Builder Configuration

Critical flags for NHWC optimization:

```python
# Maintain format consistency
config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)

# Reduce reformats
config.set_flag(trt.BuilderFlag.DIRECT_IO)

# Ensure valid tactics
config.set_flag(trt.BuilderFlag.REJECT_EMPTY_ALGORITHMS)

# Enable FP16/FP8 for Blackwell
config.set_flag(trt.BuilderFlag.FP16)  # or FP8
```

### 3. ONNX GraphSurgeon

Strategic transpose insertion:

```python
# Insert NCHW→NHWC before Conv
transpose_in = gs.Node(
    op="Transpose",
    attrs={"perm": [0, 2, 3, 1]},  # NCHW → NHWC
    inputs=[conv_input],
    outputs=[nhwc_tensor]
)

# Insert NHWC→NCHW after Conv
transpose_out = gs.Node(
    op="Transpose",
    attrs={"perm": [0, 3, 1, 2]},  # NHWC → NCHW
    inputs=[nhwc_tensor],
    outputs=[conv_output]
)
```

**Strategy**: Surround Conv layers with transposes to "trick" TensorRT into NHWC.

### 4. Timing Cache Manipulation

**Note**: This is experimental and requires TensorRT internals knowledge.

Concept:
1. Build engine once with all tactics
2. Extract timing cache
3. Filter out NCHW tactics
4. Rebuild with filtered cache

## Performance Analysis

### Expected Improvements

| Scenario | Before | After | Improvement |
|----------|--------|-------|-------------|
| **CNN-only** | NCHW | NHWC | 5-10% |
| **Transformer-only** | Mixed | NHWC | 2-5% |
| **Mixed CNN-Transformer** | Many reformats | Zero reformats | 10-20% |
| **3D Deconv** | NCHW→NHWC | NHWC | 15-25% |

### Measuring Success

Use the validation script:

```bash
python validate_nhwc.py --engine engine.trt
```

**Success Criteria:**
- ✅ 0 reformat layers: Perfect
- ✅ 1-2 reformat layers: Excellent
- ⚠️ 3-5 reformat layers: Good
- ❌ 6+ reformat layers: Needs work

### Profiling

Use `trtexec` for detailed profiling:

```bash
trtexec --loadEngine=engine.trt \
        --dumpLayerInfo \
        --exportLayerInfo=layers.json \
        --exportProfile=profile.json
```

Analyze:
- Layer execution times
- Format transitions
- Memory bandwidth usage

## Troubleshooting

### Issue 1: Still Seeing Reformat Layers

**Diagnosis:**
```bash
python validate_nhwc.py --engine engine.trt
```

**Solutions:**
1. Use stricter algorithm selector:
   ```python
   selector = NHWCAlgorithmSelector(strict_nhwc=True)
   ```

2. Combine all methods:
   ```bash
   python complete_nhwc_pipeline.py --onnx model.onnx --method all
   ```

3. Check specific layers:
   - Some operations may not support NHWC
   - Consider custom plugins

### Issue 2: Build Fails with Strict Mode

**Cause**: Some layers don't have NHWC tactics.

**Solutions:**
1. Use non-strict mode:
   ```python
   selector = NHWCAlgorithmSelector(strict_nhwc=False)
   ```

2. Identify problematic layers:
   - Enable verbose mode
   - Check which layers fail
   - Consider alternatives or plugins

### Issue 3: Accuracy Degradation

**Cause**: Precision issues with format conversions.

**Solutions:**
1. Verify Q/DQ node placement
2. Use FP16 instead of INT8 initially
3. Check calibration data
4. Ensure proper scale factors

### Issue 4: Performance Regression

**Cause**: NHWC may be slower for some specific operations.

**Solutions:**
1. Use timing-aware selector:
   ```python
   selector = NHWCAlgorithmSelectorWithTiming()
   ```

2. Profile specific layers
3. Consider hybrid approach (NHWC for most, NCHW for specific layers)

## Advanced Topics

### Custom CUTLASS Plugins

For operations without native NHWC support:

```cpp
// Custom CUTLASS-based plugin
class NHWCConvPlugin : public IPluginV3 {
    // Use CUTLASS NHWC kernels
    cutlass::conv::device::ImplicitGemmConvolution<
        cutlass::layout::TensorNHWC,  // Input layout
        cutlass::layout::TensorNHWC,  // Output layout
        // ... other template parameters
    > conv_op;
};
```

### Torch-TensorRT Integration

For PyTorch models:

```python
import torch_tensorrt

# Compile with NHWC hints
compiled_model = torch_tensorrt.compile(
    model,
    inputs=[torch_tensorrt.Input(
        shape=[1, 224, 224, 3],  # NHWC shape
        format=torch.channels_last  # NHWC format
    )],
    enabled_precisions={torch.float16},
)
```

### Q/DQ Node Placement

For quantized models, ensure Q/DQ nodes don't force NCHW:

```python
# Good: Q/DQ after transpose
Input → Transpose(NCHW→NHWC) → Quantize → Conv → Dequantize

# Bad: Q/DQ before transpose (may force NCHW)
Input → Quantize → Transpose(NCHW→NHWC) → Conv → Dequantize
```

### FP8 on Blackwell

FP8 has excellent NHWC support on Blackwell:

```python
config.set_flag(trt.BuilderFlag.FP8)
# FP8 naturally prefers NHWC on Blackwell
```

Benefits:
- Native Tensor Core support
- Better than INT8 for NHWC
- Minimal accuracy loss
- Optimal for mixed precision

### Multi-GPU Considerations

For multi-GPU deployments:

```python
# Ensure consistent layout across GPUs
for gpu_id in range(num_gpus):
    with cuda.Device(gpu_id):
        engine = build_engine_with_nhwc(...)
```

### Dynamic Shapes

NHWC works with dynamic shapes:

```python
# Set optimization profile with NHWC
profile = builder.create_optimization_profile()
profile.set_shape("input", 
    min=[1, 224, 224, 3],   # NHWC
    opt=[8, 224, 224, 3],
    max=[32, 224, 224, 3]
)
config.add_optimization_profile(profile)
```

## Conclusion

NHWC layout optimization is crucial for achieving optimal performance on Blackwell GPUs with mixed CNN-Transformer architectures. By combining:

1. **IAlgorithmSelector** for tactic filtering
2. **Builder configuration** for optimal settings
3. **ONNX manipulation** when needed
4. **Timing cache** for reproducibility

You can achieve zero-reformat pipelines with 10-20% performance improvements.

## References

- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
- [CUTLASS Documentation](https://github.com/NVIDIA/cutlass)
- [TensorRT Model Optimizer](https://github.com/NVIDIA/TensorRT-Model-Optimizer)
- [Blackwell Architecture Whitepaper](https://www.nvidia.com/en-us/data-center/technologies/blackwell-architecture/)
