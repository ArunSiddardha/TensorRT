# TensorRT Builder Optimization Guide

## Overview

TensorRT provides multiple builder optimization levels that control how aggressively the engine builder searches for optimal kernel implementations. This guide explains each optimization level and provides recommendations for different GPU architectures.

## Builder Optimization Levels

The builder optimization level can be set using the `--builderOptimizationLevel` flag in `trtexec` or via the `IBuilderConfig::setBuilderOptimizationLevel()` API.

### Level 0: Fastest Compilation
- **Description**: Enables the fastest compilation by disabling dynamic kernel generation
- **Behavior**: Selects the first tactic that succeeds in execution
- **Timing Cache**: Does not respect timing cache
- **Use Case**: Quick prototyping, debugging, or when build time is critical
- **Trade-off**: Minimal optimization, potentially lower runtime performance

### Level 1: Heuristic-Based Selection (Top Tactics)
- **Description**: Available tactics are sorted by heuristics, but only the top tactics are tested
- **Behavior**: Tests a limited set of promising tactics
- **Dynamic Kernels**: If generated, uses low compile optimization
- **Use Case**: Faster builds with some optimization
- **Trade-off**: Better than Level 0, but may miss optimal tactics

### Level 2: Heuristic-Based Selection (Fastest Tactics)
- **Description**: Available tactics are sorted by heuristics, and the fastest tactics are tested
- **Behavior**: Tests more tactics than Level 1, focusing on speed
- **Use Case**: Balanced build time and runtime performance
- **Trade-off**: Moderate build time, good runtime performance

### Level 3: Static vs Dynamic Decision (Default)
- **Description**: Apply heuristics to decide between static precompiled kernels and dynamic compilation
- **Behavior**: Intelligently chooses between pre-compiled and dynamically generated kernels
- **Use Case**: General-purpose optimization (default setting)
- **Trade-off**: Good balance for most use cases
- **Note**: This is the default optimization level

### Level 4: Always Compile Dynamic Kernels
- **Description**: Always compiles a dynamic kernel for each layer
- **Behavior**: Forces dynamic kernel generation without comparing to static kernels
- **Use Case**: Newer GPU architectures where dynamic kernels may outperform static ones
- **Trade-off**: Longer build time, potentially better runtime performance on newer GPUs

### Level 5: Dynamic + Static Comparison (Maximum Optimization)
- **Description**: Always compiles dynamic kernels AND compares them to static kernels
- **Behavior**: Generates dynamic kernels and benchmarks them against all available static kernels
- **Use Case**: Maximum performance optimization, especially for newer GPU architectures
- **Trade-off**: Longest build time, best runtime performance
- **Recommendation**: Use for production deployments on newer GPUs

## Architecture-Specific Recommendations

### Blackwell Architecture (SM 100, SM 120) - B200, B100
**Recommended Optimization Level**: 4 or 5

Blackwell GPUs benefit significantly from dynamic kernel compilation due to:
- New tensor core capabilities
- Enhanced memory hierarchy
- Improved instruction scheduling

**Symptoms of suboptimal optimization**:
- Entire network compiled into a single Myelin `ForeignNode`
- Lower performance compared to previous generation GPUs
- Verbose output shows minimal layer-by-layer optimization

**Recommended Command**:
```bash
trtexec --onnx=model.onnx --fp16 \
    --builderOptimizationLevel=5 \
    --saveEngine=model.engine
```

### Hopper Architecture (SM 90) - H100, H200
**Recommended Optimization Level**: 3 or 4

Hopper GPUs work well with the default optimization level, but Level 4 can provide additional benefits:
- Better utilization of Transformer Engine
- Optimized FP8 operations
- Enhanced async copy capabilities

**Recommended Command**:
```bash
trtexec --onnx=model.onnx --fp16 \
    --builderOptimizationLevel=3 \
    --saveEngine=model.engine
```

### Ada Lovelace Architecture (SM 89) - RTX 40 Series
**Recommended Optimization Level**: 3

Ada GPUs work well with default settings. Consider Level 4 for:
- Large models with complex operations
- When maximum performance is required

### Ampere Architecture (SM 80, SM 86, SM 87) - A100, RTX 30 Series
**Recommended Optimization Level**: 3

Ampere GPUs are well-optimized with default settings.

### Older Architectures (SM 75 and below)
**Recommended Optimization Level**: 2 or 3

Older architectures have mature static kernel libraries and may not benefit significantly from higher optimization levels.

## Performance Troubleshooting

### Issue: Lower Performance on Newer GPUs

**Symptoms**:
- Engine builds quickly but runs slower than expected
- Verbose output shows Myelin compiling entire network into single node
- Performance worse than older GPU generation

**Solution**:
1. Increase builder optimization level to 4 or 5:
   ```bash
   trtexec --onnx=model.onnx --builderOptimizationLevel=5 --saveEngine=model.engine
   ```

2. Enable verbose logging to inspect layer compilation:
   ```bash
   trtexec --onnx=model.onnx --builderOptimizationLevel=5 --verbose --saveEngine=model.engine
   ```

3. Use timing cache to speed up subsequent builds:
   ```bash
   trtexec --onnx=model.onnx --builderOptimizationLevel=5 \
       --timingCacheFile=timing.cache --saveEngine=model.engine
   ```

### Issue: Long Build Times

**Symptoms**:
- Engine building takes excessive time
- Need faster iteration during development

**Solution**:
1. Use lower optimization level during development:
   ```bash
   trtexec --onnx=model.onnx --builderOptimizationLevel=1 --saveEngine=model_dev.engine
   ```

2. Use higher optimization level for production:
   ```bash
   trtexec --onnx=model.onnx --builderOptimizationLevel=5 --saveEngine=model_prod.engine
   ```

3. Leverage timing cache to avoid re-timing:
   ```bash
   trtexec --onnx=model.onnx --builderOptimizationLevel=5 \
       --timingCacheFile=timing.cache --saveEngine=model.engine
   ```

## Best Practices

1. **Development vs Production**:
   - Development: Use Level 1-2 for fast iteration
   - Production: Use Level 4-5 for maximum performance

2. **Timing Cache**:
   - Always use `--timingCacheFile` to cache tactic timing results
   - Reuse timing cache across similar models to speed up builds

3. **Architecture-Specific Builds**:
   - Build separate engines for different GPU architectures
   - Use higher optimization levels for newer architectures

4. **Validation**:
   - Always benchmark the final engine with your workload
   - Compare different optimization levels to find the best trade-off

5. **Verbose Logging**:
   - Use `--verbose` to understand what optimizations are being applied
   - Check for Myelin compilation patterns on newer GPUs

## Related Flags

- `--maxTactics`: Set maximum number of tactics to time (default: -1, unlimited)
- `--timingCacheFile`: Path to timing cache file
- `--best`: Enable all precisions (fp32, fp16, int8) - does NOT set optimization level
- `--workspace`: Set workspace size for layer implementations

## References

- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
- [TensorRT Best Practices](https://docs.nvidia.com/deeplearning/tensorrt/best-practices/)
- [GitHub Issue #4573](https://github.com/NVIDIA/TensorRT/issues/4573)

## Version Information

This guide applies to TensorRT 10.14 and later versions.
