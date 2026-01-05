# Mixed Precision Configuration Guide for TensorRT

This guide explains how to properly configure mixed-precision engines in TensorRT using `trtexec`, especially after the fix for GitHub Issue #4645.

## Table of Contents

1. [Understanding Mixed Precision](#understanding-mixed-precision)
2. [Command-Line Options](#command-line-options)
3. [Common Use Cases](#common-use-cases)
4. [Wildcard Pattern Matching](#wildcard-pattern-matching)
5. [Best Practices](#best-practices)
6. [Troubleshooting](#troubleshooting)

## Understanding Mixed Precision

Mixed precision allows you to run different layers of your neural network at different numerical precisions (FP32, FP16, INT8, etc.) to balance:

- **Performance**: FP16 operations are typically faster on modern GPUs
- **Accuracy**: Some layers are sensitive to reduced precision
- **Memory**: Lower precision uses less memory bandwidth

### Key Concepts

- **Layer Precision**: The precision used for the layer's internal computation
- **Output Type**: The data type of the layer's output tensor
- **Precision Constraints**: How strictly TensorRT should follow your precision specifications

## Command-Line Options

### Basic Precision Flags

```bash
--fp16                    # Enable FP16 kernels globally
--int8                    # Enable INT8 quantization
--bf16                    # Enable BF16 (Brain Float 16)
--noTF32                  # Disable TF32 (Tensor Float 32) for more precise FP32
```

### Precision Constraint Modes

```bash
--precisionConstraints=<mode>
```

Where `<mode>` can be:
- **none** (default): TensorRT ignores layer precision settings and optimizes freely
- **obey**: TensorRT strictly follows your precision specifications
- **prefer**: TensorRT tries to follow your specifications but may deviate for performance

### Layer-Specific Precision Control

```bash
--layerPrecisions=<spec>      # Control layer computation precision
--layerOutputTypes=<spec>     # Control layer output data types
```

Specification format:
```
<spec> ::= <layer_spec>[,<layer_spec>]*
<layer_spec> ::= <layer_name>:<precision>
<layer_name> ::= exact_name | pattern_with_*
<precision> ::= fp32 | fp16 | bf16 | int32 | int8
```

## Common Use Cases

### Use Case 1: Pure FP32 Engine (Baseline)

Build a pure FP32 engine for maximum accuracy:

```bash
trtexec \
  --onnx=model.onnx \
  --saveEngine=engine_fp32.trt \
  --noTF32 \
  --profilingVerbosity=detailed
```

**When to use**: 
- Establishing accuracy baseline
- Maximum precision required
- Debugging precision issues

### Use Case 2: Pure FP16 Engine (Maximum Performance)

Build a pure FP16 engine for maximum performance:

```bash
trtexec \
  --onnx=model.onnx \
  --saveEngine=engine_fp16.trt \
  --fp16 \
  --noTF32 \
  --profilingVerbosity=detailed
```

**When to use**:
- Maximum performance needed
- Model is not sensitive to FP16 precision
- Inference latency is critical

### Use Case 3: FP32 Default with Selective FP16 (Recommended)

Start with FP32 and selectively enable FP16 for non-sensitive layers:

```bash
trtexec \
  --onnx=model.onnx \
  --saveEngine=engine_mixed.trt \
  --fp16 \
  --precisionConstraints=obey \
  --layerPrecisions="*:fp32,/layer1:fp16,/layer2:fp16" \
  --layerOutputTypes="*:fp32,/layer1:fp16,/layer2:fp16" \
  --noTF32 \
  --profilingVerbosity=detailed
```

**When to use**:
- Some layers are precision-sensitive
- Want to optimize performance while maintaining accuracy
- Image restoration, super-resolution, or other quality-critical tasks

**How it works**:
1. `--fp16` enables FP16 kernels globally
2. `*:fp32` sets all layers to FP32 by default
3. Specific layers are overridden to FP16
4. Specs are processed left-to-right (later specs override earlier ones)

### Use Case 4: FP16 Default with Selective FP32 (Alternative)

Start with FP16 and selectively force sensitive layers to FP32:

```bash
trtexec \
  --onnx=model.onnx \
  --saveEngine=engine_mixed.trt \
  --fp16 \
  --precisionConstraints=obey \
  --layerPrecisions="*:fp16,/sensitive_layer1:fp32,/sensitive_layer2:fp32" \
  --layerOutputTypes="*:fp16,/sensitive_layer1:fp32,/sensitive_layer2:fp32" \
  --noTF32 \
  --profilingVerbosity=detailed
```

**When to use**:
- Most layers work well with FP16
- Only a few layers need FP32
- Want maximum performance with minimal accuracy loss

## Wildcard Pattern Matching

### Wildcard Syntax

Layer names can contain **at most one wildcard** (`*`) character:

```bash
# Valid patterns
"*:fp32"                          # All layers
"/encoder/*:fp16"                 # All layers starting with /encoder/
"*/conv*:fp32"                    # All layers with /conv in the name
"/decoder/*/attention:fp16"       # Specific pattern match

# Invalid patterns (multiple wildcards)
"*/*:fp32"                        # ERROR: Multiple wildcards not supported
```

### Pattern Matching Rules

1. **Exact match** takes precedence over wildcard match
2. **First matching pattern** is used if multiple wildcards match
3. **Left-to-right processing**: Later specifications override earlier ones

### Examples

```bash
# Example 1: All FP32 except specific layers
--layerPrecisions="*:fp32,/conv1:fp16,/conv2:fp16"

# Example 2: Pattern-based selection
--layerPrecisions="*:fp32,/encoder/*:fp16"

# Example 3: Multiple patterns (left-to-right)
--layerPrecisions="/encoder/*:fp16,/decoder/*:fp32,/decoder/final:fp16"
# Result: encoder layers are FP16, decoder layers are FP32, except /decoder/final which is FP16
```

## Best Practices

### 1. Always Use Both Flags Together

For full control, specify both `--layerPrecisions` and `--layerOutputTypes`:

```bash
--layerPrecisions="*:fp32,/layer1:fp16" \
--layerOutputTypes="*:fp32,/layer1:fp16"
```

**Why**: 
- `--layerPrecisions` controls computation precision
- `--layerOutputTypes` controls output tensor format
- Mismatched settings can cause implicit conversions

### 2. Use `--precisionConstraints=obey` for Strict Control

```bash
--precisionConstraints=obey
```

**Why**: Without this, TensorRT may ignore your precision specifications for optimization.

### 3. Disable TF32 for Consistent FP32 Behavior

```bash
--noTF32
```

**Why**: TF32 can introduce small numerical differences in FP32 computations on Ampere+ GPUs.

### 4. Enable Verbose Logging for Debugging

```bash
--profilingVerbosity=detailed \
--dumpLayerInfo \
--exportLayerInfo=layers.json
```

**Why**: Helps verify that layers are set to the correct precision.

### 5. Identify Sensitive Layers Systematically

**Workflow**:

1. Build pure FP32 engine (baseline)
2. Build pure FP16 engine
3. Compare outputs to identify differences
4. Build mixed engine with FP32 default
5. Selectively enable FP16 for non-sensitive layers
6. Iterate until you find the best performance/accuracy balance

**Script to help**:

```bash
# Get all layer names
trtexec --onnx=model.onnx --dumpLayerInfo 2>&1 | grep "Layer(" > layers.txt

# Test each layer individually
for layer in $(cat layers.txt); do
    trtexec --onnx=model.onnx \
      --fp16 \
      --precisionConstraints=obey \
      --layerPrecisions="*:fp32,$layer:fp16" \
      --layerOutputTypes="*:fp32,$layer:fp16" \
      --saveEngine=test_$layer.trt
    # Run inference and compare outputs
done
```

### 6. Verify Your Configuration

After building, verify the precision settings:

```bash
# Check build log for precision settings
grep "Set layer" build.log | head -20

# Count layers by precision
grep "Set layer .* to precision fp32" build.log | wc -l
grep "Set layer .* to precision fp16" build.log | wc -l

# Check for skipped layers
grep "Skipped setting" build.log
```

## Troubleshooting

### Problem: Wildcard `*:fp32` Doesn't Work

**Symptoms**: 
- Using `--layerPrecisions="*:fp32"` but layers are still FP16
- Outputs don't match pure FP32 engine

**Solution**: 
- Ensure you're using TensorRT with the fix for Issue #4645
- Use both `--layerPrecisions` and `--layerOutputTypes`
- Set `--precisionConstraints=obey`

**Example**:
```bash
# Correct usage
trtexec --onnx=model.onnx --fp16 \
  --precisionConstraints=obey \
  --layerPrecisions="*:fp32" \
  --layerOutputTypes="*:fp32"
```

### Problem: Some Layers Ignored

**Symptoms**:
- Log shows "Skipped setting precision for layer..."
- Not all layers are set to the specified precision

**Reasons**:
1. **Shape tensors**: Layers operating on shape tensors must use INT32
2. **Non-activation types**: Layers with INT32/BOOL/INT64 inputs/outputs
3. **Constant layers**: Constant layers with non-activation type weights

**Solution**: This is expected behavior. These layers cannot use FP16/FP32.

### Problem: Outputs Still Different from FP32

**Possible causes**:

1. **TF32 enabled**: Add `--noTF32`
2. **Reformat layers**: Internal reformat layers may use different precision
3. **Tactics**: Different tactics may be selected. Try:
   ```bash
   --tacticSources=-CUDNN,+CUBLAS
   ```
4. **Calibration**: If using INT8, calibration affects results
5. **Hardware differences**: Different GPUs may produce slightly different results

### Problem: Build Fails with Precision Constraints

**Error**: "Cannot set precision for layer..."

**Solutions**:
1. Check if the layer type supports the requested precision
2. Try `--precisionConstraints=prefer` instead of `obey`
3. Remove precision constraints for problematic layers
4. Check TensorRT documentation for layer-specific limitations

### Problem: Performance Not Improved

**Possible causes**:

1. **Too many FP32 layers**: Profile to find bottlenecks
2. **Memory bandwidth bound**: Precision may not help
3. **Small batch size**: FP16 benefits are more visible with larger batches
4. **CPU overhead**: Ensure GPU is the bottleneck

**Profiling**:
```bash
trtexec --loadEngine=engine.trt \
  --profilingVerbosity=detailed \
  --dumpProfile \
  --exportProfile=profile.json
```

## Advanced Topics

### Combining with INT8 Quantization

```bash
trtexec --onnx=model.onnx \
  --fp16 \
  --int8 \
  --precisionConstraints=obey \
  --layerPrecisions="*:int8,/sensitive1:fp32,/sensitive2:fp16" \
  --calib=calibration.cache
```

### Using with Dynamic Shapes

```bash
trtexec --onnx=model.onnx \
  --fp16 \
  --precisionConstraints=obey \
  --layerPrecisions="*:fp32,/encoder/*:fp16" \
  --minShapes=input:1x3x224x224 \
  --optShapes=input:4x3x224x224 \
  --maxShapes=input:8x3x224x224
```

### Layer Device Types (GPU/DLA)

```bash
trtexec --onnx=model.onnx \
  --fp16 \
  --useDLACore=0 \
  --layerDeviceTypes="*:DLA,/final_layer:GPU" \
  --layerPrecisions="*:fp16"
```

## Testing Your Configuration

Use the provided test scripts:

```bash
# Bash script
./test_mixed_precision_fix.sh model.onnx

# Python script
python3 test_mixed_precision_fix.py model.onnx
```

These scripts will:
1. Build pure FP32 engine (baseline)
2. Build mixed precision engine with all layers forced to FP32
3. Build mixed precision engine with selective FP16 layers
4. Analyze and compare the results

## References

- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
- [TensorRT Best Practices](https://docs.nvidia.com/deeplearning/tensorrt/best-practices/)
- [GitHub Issue #4645](https://github.com/NVIDIA/TensorRT/issues/4645)
- [ISSUE_4645_FIX.md](./ISSUE_4645_FIX.md) - Detailed fix documentation

## Summary

**Key Takeaways**:

1. ✅ Use `--fp16` to enable FP16 kernels globally
2. ✅ Use `--precisionConstraints=obey` for strict control
3. ✅ Use `*:fp32` to set all layers to FP32 by default
4. ✅ Override specific layers with comma-separated specs
5. ✅ Always specify both `--layerPrecisions` and `--layerOutputTypes`
6. ✅ Use `--noTF32` for consistent FP32 behavior
7. ✅ Verify with verbose logging and layer info dumps
8. ✅ Test systematically to find the best performance/accuracy balance

**Recommended Command Template**:

```bash
trtexec \
  --onnx=<model.onnx> \
  --saveEngine=<output.trt> \
  --fp16 \
  --precisionConstraints=obey \
  --layerPrecisions="*:fp32,<layer1>:fp16,<layer2>:fp16" \
  --layerOutputTypes="*:fp32,<layer1>:fp16,<layer2>:fp16" \
  --noTF32 \
  --profilingVerbosity=detailed \
  --dumpLayerInfo \
  --exportLayerInfo=<layers.json>
```

Replace `<model.onnx>`, `<output.trt>`, `<layer1>`, `<layer2>`, and `<layers.json>` with your specific values.
