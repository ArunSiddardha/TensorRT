# Frequently Asked Questions (FAQ)

## General Questions

### Q1: What is NHWC and why does it matter?

**A:** NHWC (Channel Last) is a tensor layout format where dimensions are ordered as [Batch, Height, Width, Channel]. On modern GPUs like Blackwell, NHWC provides:
- Better memory coalescing
- Optimal Tensor Core utilization
- Reduced reformat operations
- 10-20% performance improvement for mixed architectures

### Q2: Will this work on GPUs other than Blackwell?

**A:** Yes! While optimized for Blackwell (RTX 5070, etc.), NHWC benefits apply to:
- **Hopper** (H100, H200): Excellent NHWC support
- **Ada** (RTX 4090, L40): Good NHWC support
- **Ampere** (A100, RTX 3090): Moderate benefits
- **Older GPUs**: May see minimal or no benefit

### Q3: Do I need to modify my ONNX model?

**A:** Not necessarily. The IAlgorithmSelector approach works with unmodified ONNX models. ONNX manipulation is only needed if the algorithm selector alone doesn't achieve zero reformats.

### Q4: Is this compatible with quantized models (INT8/FP8)?

**A:** Yes! In fact, FP8 on Blackwell has excellent NHWC support. For INT8, ensure Q/DQ nodes don't force NCHW layout. Use the `configure_for_quantized_model()` function.

## Technical Questions

### Q5: How does IAlgorithmSelector work?

**A:** IAlgorithmSelector is a TensorRT interface that lets you filter available tactics (implementations) for each layer. Our implementation:
1. Inspects all tactics for a layer
2. Checks input/output tensor formats
3. Filters to prefer NHWC formats
4. Returns acceptable tactics to TensorRT
5. TensorRT picks the fastest from your selection

### Q6: What if a layer doesn't support NHWC?

**A:** Use non-strict mode (default):
```python
selector = NHWCAlgorithmSelector(strict_nhwc=False)
```
This allows fallback to NCHW for layers without NHWC support. The selector will still prefer NHWC where available.

### Q7: Can I use this with dynamic shapes?

**A:** Yes! NHWC works perfectly with dynamic shapes. Just ensure your optimization profiles use NHWC dimensions:
```python
profile.set_shape("input",
    min=[1, 224, 224, 3],   # NHWC
    opt=[8, 224, 224, 3],
    max=[32, 224, 224, 3]
)
```

### Q8: Does this work with TensorRT Model Optimizer?

**A:** Yes! TensorRT Model Optimizer (formerly pytorch-quantization) works well with NHWC. Just ensure:
- Q/DQ nodes are placed after any necessary transposes
- Use `PREFER_PRECISION_CONSTRAINTS` flag
- Consider FP8 for Blackwell

### Q9: How do I verify NHWC optimization worked?

**A:** Use the validation script:
```bash
python validate_nhwc.py --engine engine.trt
```
Look for:
- Zero or minimal reformat layers
- NHWC format in layer information
- Expected performance improvements

### Q10: What's the difference between the three selector modes?

**A:**
- **standard**: Prefers NHWC, falls back to NCHW if needed (recommended)
- **strict**: Only allows NHWC tactics (may fail if NHWC unavailable)
- **timing_aware**: Considers both format and performance (most sophisticated)

## Performance Questions

### Q11: How much speedup should I expect?

**A:** Depends on your architecture:
- **Mixed CNN-Transformer**: 10-20% improvement
- **CNN-only**: 5-10% improvement
- **Transformer-only**: 2-5% improvement
- **3D Deconvolution**: 15-25% improvement

### Q12: Why is my build time so long?

**A:** NHWC optimization requires evaluating more tactics. To speed up:
1. Use timing cache from previous builds
2. Reduce `avg_timing_iterations` (but may affect accuracy)
3. Disable cuDNN tactics if not needed
4. Use `--workspace` to provide adequate memory

### Q13: I'm seeing performance regression, not improvement. Why?

**A:** Possible causes:
1. **Specific operations slower in NHWC**: Use timing-aware selector
2. **Insufficient workspace**: Increase workspace size
3. **Wrong precision**: Try FP16 or FP8 instead of FP32
4. **GPU not optimized for NHWC**: Check GPU architecture

### Q14: Does this affect accuracy?

**A:** No, layout changes are mathematically equivalent. If you see accuracy issues:
1. Check Q/DQ node placement (for quantized models)
2. Verify calibration data (for INT8)
3. Ensure proper scale factors
4. Try FP16 first before INT8

## Troubleshooting

### Q15: Build fails with "No valid tactics found"

**A:** This happens in strict mode when a layer has no NHWC tactics. Solutions:
1. Use non-strict mode: `strict_nhwc=False`
2. Identify the problematic layer (enable verbose mode)
3. Consider a custom plugin for that layer
4. Use ONNX manipulation to work around it

### Q16: Still seeing many reformat layers after optimization

**A:** Try combining all methods:
```bash
python complete_nhwc_pipeline.py --onnx model.onnx --method all
```

Also:
1. Check if specific layers don't support NHWC
2. Use stricter algorithm selector settings
3. Verify builder configuration flags
4. Consider custom plugins for problematic layers

### Q17: Engine works but crashes during inference

**A:** This is usually not related to NHWC. Check:
1. Input/output tensor formats match expectations
2. Memory allocation is correct
3. CUDA context is properly initialized
4. No out-of-bounds access

### Q18: How do I debug which layers are causing reformats?

**A:** Enable verbose mode and use validation:
```python
selector = NHWCAlgorithmSelector(verbose=True)
```

Then:
```bash
python validate_nhwc.py --engine engine.trt
```

This shows exactly which layers have reformats.

## Integration Questions

### Q19: Can I use this with Torch-TensorRT?

**A:** Yes! Torch-TensorRT can leverage NHWC:
```python
compiled_model = torch_tensorrt.compile(
    model,
    inputs=[torch_tensorrt.Input(
        shape=[1, 224, 224, 3],
        format=torch.channels_last
    )],
)
```

### Q20: Does this work with NVIDIA Triton Inference Server?

**A:** Yes! Build your engine with NHWC optimization, then deploy to Triton as usual. The engine format is transparent to Triton.

### Q21: Can I use this with TensorFlow models?

**A:** Yes! Convert TensorFlow to ONNX first:
```python
import tf2onnx
onnx_model = tf2onnx.convert.from_keras(tf_model)
```
Then apply NHWC optimization to the ONNX model.

### Q22: What about PyTorch models?

**A:** Export to ONNX first:
```python
torch.onnx.export(model, dummy_input, "model.onnx")
```
Then use our NHWC optimization pipeline.

## Advanced Questions

### Q23: Can I write custom NHWC plugins?

**A:** Yes! Use CUTLASS for NHWC kernels:
```cpp
class NHWCConvPlugin : public IPluginV3 {
    // Use CUTLASS NHWC convolution
    cutlass::conv::device::ImplicitGemmConvolution<
        cutlass::layout::TensorNHWC,
        cutlass::layout::TensorNHWC,
        // ...
    > conv_op;
};
```

### Q24: How does this interact with DLA?

**A:** DLA (Deep Learning Accelerator) has its own format preferences. If using DLA:
```python
config.default_device_type = trt.DeviceType.DLA
config.DLA_core = 0
config.set_flag(trt.BuilderFlag.GPU_FALLBACK)
```
NHWC optimization will apply to GPU fallback layers.

### Q25: Can I mix NHWC and NCHW in the same engine?

**A:** Yes, but not recommended. TensorRT will insert reformats at boundaries. For best performance, use consistent layout throughout.

### Q26: Does this work with sparse models?

**A:** Yes! Structured sparsity works well with NHWC on Blackwell. Use TensorRT Model Optimizer for sparsity + NHWC.

### Q27: How do I handle 3D convolutions?

**A:** 3D convolutions benefit greatly from NHWC (actually NDHWC). The same techniques apply:
```python
# NDHWC: [Batch, Depth, Height, Width, Channel]
selector = NHWCAlgorithmSelector()  # Works for 3D too
```

### Q28: What about grouped convolutions?

**A:** Grouped convolutions support NHWC. The algorithm selector handles them automatically.

## Best Practices

### Q29: What's the recommended workflow?

**A:**
1. Start with IAlgorithmSelector + Builder Config
2. Build and validate
3. If reformats remain, add ONNX manipulation
4. Save timing cache for future builds
5. Profile and iterate

### Q30: Should I always use NHWC?

**A:** Use NHWC when:
- ✅ Using Blackwell, Hopper, or Ada GPUs
- ✅ Mixed CNN-Transformer architectures
- ✅ Transformer-heavy models
- ✅ 3D convolutions

Consider NCHW when:
- ❌ Using older GPUs (pre-Ampere)
- ❌ Legacy code requires NCHW
- ❌ Specific operations are faster in NCHW

## Getting Help

### Q31: Where can I get more help?

**A:**
- Read the [Technical Guide](TECHNICAL_GUIDE.md)
- Check [TensorRT Documentation](https://docs.nvidia.com/deeplearning/tensorrt/)
- Post on [TensorRT Forums](https://forums.developer.nvidia.com/c/ai/tensorrt/)
- File issues on [GitHub](https://github.com/NVIDIA/TensorRT/issues)

### Q32: How do I report bugs?

**A:** File an issue on GitHub with:
1. TensorRT version
2. GPU model
3. ONNX model (or minimal reproducer)
4. Build command and output
5. Validation results

### Q33: Can I contribute improvements?

**A:** Yes! See [CONTRIBUTING.md](../../../CONTRIBUTING.md) for guidelines. We welcome:
- Bug fixes
- Performance improvements
- Additional examples
- Documentation improvements

## Future Directions

### Q34: Will this be integrated into TensorRT core?

**A:** Some aspects may be integrated in future TensorRT versions. This sample demonstrates best practices with current APIs.

### Q35: What about other layout formats (NDHWC, etc.)?

**A:** The same principles apply. Our code can be extended to support:
- NDHWC (5D tensors)
- Other vectorized formats
- Custom layouts

### Q36: Will there be automatic NHWC selection in the future?

**A:** TensorRT is continuously improving automatic layout selection. This sample shows how to guide it today.
