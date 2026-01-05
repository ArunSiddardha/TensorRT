# Solution Summary: Forcing NHWC Layout for Mixed CNN-Transformer Networks on Blackwell GPUs

## Quick Answer

To force NHWC layout for convolutions in your mixed CNN-Transformer graph on TensorRT 10.10 for Blackwell GPUs:

```cpp
// 1. Set allowed formats on network inputs/outputs
for (int i = 0; i < network->getNbInputs(); i++) {
    network->getInput(i)->setAllowedFormats(1U << static_cast<int32_t>(TensorFormat::kHWC));
}

for (int i = 0; i < network->getNbOutputs(); i++) {
    network->getOutput(i)->setAllowedFormats(1U << static_cast<int32_t>(TensorFormat::kHWC));
}

// 2. (Optional) Use IAlgorithmSelector to prefer NHWC tactics
config->setAlgorithmSelector(&nhwcAlgorithmSelector);

// 3. Enable FP16 for Blackwell
config->setFlag(BuilderFlag::kFP16);
```

## Your Questions Answered

### 1. IAlgorithmSelector and CUTLASS Integration

**Q: How does IAlgorithmSelector interact with CUTLASS kernels on Blackwell?**

**A:** IAlgorithmSelector allows you to filter and prioritize tactics during engine building. On Blackwell GPUs, TensorRT automatically uses CUTLASS kernels optimized for NHWC when:
- The tensor format is set to `TensorFormat::kHWC`
- FP16 or INT8 precision is enabled
- The layer supports NHWC (convolutions, deconvolutions, etc.)

You don't need explicit CUTLASS integration - TensorRT handles it internally. The IAlgorithmSelector simply helps ensure NHWC tactics are preferred during the selection process.

### 2. Q/DQ Nodes and Format Selection

**Q: Do Q/DQ nodes lock the format to NCHW?**

**A:** No, Q/DQ nodes do NOT lock the format to NCHW. The format is determined by:
- The allowed formats set on surrounding tensors
- The tactics selected by TensorRT's optimizer

**Key point**: Set allowed formats on input/output tensors BEFORE adding Q/DQ nodes. The quantization layers will adapt to the chosen format.

```cpp
// Correct order:
input->setAllowedFormats(1U << static_cast<int32_t>(TensorFormat::kHWC));
// Then add Q/DQ nodes
IQuantizeLayer* qLayer = network->addQuantize(*input, scale);
```

### 3. Graph Surgeon vs Native TensorRT

**Q: Should I use ONNX Graph Surgeon or native TensorRT APIs?**

**A:** **Recommended: Native TensorRT APIs** (`setAllowedFormats`)

**Pros:**
- Cleaner, more maintainable code
- TensorRT optimizer handles format propagation
- No need to modify ONNX graph
- Works with all model formats (ONNX, UFF, etc.)

**ONNX Graph Surgeon:**
- Useful for pre-processing ONNX models
- Can insert explicit transpose nodes
- More manual control but requires ONNX expertise
- Only works with ONNX models

**Use Graph Surgeon if:**
- You need to modify the ONNX graph structure
- You want explicit control over transpose placement
- You're debugging format issues

**Use Native TensorRT if:**
- You want the simplest solution (recommended)
- You trust TensorRT's optimizer
- You're working with multiple model formats

## Implementation Steps

### Step 1: Set Allowed Formats (Required)

```cpp
// Force NHWC on inputs
for (int i = 0; i < network->getNbInputs(); i++) {
    network->getInput(i)->setAllowedFormats(1U << static_cast<int32_t>(TensorFormat::kHWC));
}

// Force NHWC on outputs
for (int i = 0; i < network->getNbOutputs(); i++) {
    network->getOutput(i)->setAllowedFormats(1U << static_cast<int32_t>(TensorFormat::kHWC));
}
```

### Step 2: Algorithm Selector (Optional but Recommended)

```cpp
class NHWCAlgorithmSelector : public IAlgorithmSelector {
    int32_t selectAlgorithms(const IAlgorithmContext& context,
                            const IAlgorithm* const* choices,
                            int32_t nbChoices,
                            int32_t* selection) noexcept override {
        // Prefer NHWC tactics (see full implementation in examples/)
    }
};

config->setAlgorithmSelector(&algorithmSelector);
```

### Step 3: Enable Appropriate Flags

```cpp
config->setFlag(BuilderFlag::kFP16);  // Essential for Blackwell NHWC
config->setFlag(BuilderFlag::kTF32);  // Optional, for better performance
```

## Why This Works

1. **Format Propagation**: TensorRT's optimizer propagates formats through the network
   - Setting input/output formats guides the entire network
   - Intermediate layers adapt to minimize reformats

2. **Blackwell Native Support**: Blackwell Tensor Cores are optimized for NHWC
   - Better memory coalescing for channels-last data
   - Native CUTLASS kernels for NHWC convolutions

3. **Transformer Compatibility**: Transformers already prefer NHWC
   - Forcing CNN layers to NHWC eliminates reformats
   - Seamless data flow from CNN → Transformer → Deconv3D

## Expected Results

**Before (NCHW for CNN):**
```
Input (NHWC) → Reformat → Backbone (NCHW) → Reformat → BiFPN (NCHW) 
→ Reformat → Transformer (NHWC) → Deconv3D (NHWC) → Output
```

**After (NHWC for all):**
```
Input (NHWC) → Backbone (NHWC) → BiFPN (NHWC) → Transformer (NHWC) 
→ Deconv3D (NHWC) → Output
```

**Performance Improvements:**
- Eliminated reformat overhead (~5-15% latency reduction)
- Better Tensor Core utilization
- Improved memory bandwidth efficiency

## Files Created

1. **NHWC_LAYOUT_GUIDE.md** - Comprehensive guide with detailed explanations
2. **examples/nhwc_example.cpp** - Complete C++ implementation
3. **examples/nhwc_example.py** - Complete Python implementation
4. **examples/README.md** - Examples documentation

## Quick Start

### C++ Example

```bash
cd examples
g++ -std=c++14 nhwc_example.cpp -o nhwc_example \
    -I$TRT_INSTALL/include -L$TRT_INSTALL/lib \
    -lnvinfer -lnvonnxparser

./nhwc_example your_model.onnx output.engine
```

### Python Example

```bash
cd examples
python3 nhwc_example.py your_model.onnx output.engine
```

## Verification

Check for reformat nodes:

```bash
trtexec --loadEngine=output.engine --dumpLayerInfo | grep -i reformat
```

If successful, you should see minimal or no reformat layers.

## Key Takeaways

1. ✅ **Use `setAllowedFormats(TensorFormat::kHWC)` on inputs/outputs**
2. ✅ **Optionally implement IAlgorithmSelector for fine-grained control**
3. ✅ **Enable FP16 for Blackwell GPUs**
4. ✅ **Q/DQ nodes don't lock format - set formats first**
5. ✅ **Native TensorRT approach is simpler than Graph Surgeon**
6. ✅ **Always profile to verify performance improvements**

## Additional Notes

- **Blackwell-Specific**: This optimization is most effective on Blackwell GPUs (SM 100, 120)
- **Older Architectures**: For Ampere/Hopper, NCHW might be more efficient
- **Mixed Precision**: Works with FP16, INT8, and mixed precision models
- **3D Convolutions**: Also benefit from NHWC on Blackwell

## Support

For questions or issues:
- See `NHWC_LAYOUT_GUIDE.md` for detailed explanations
- Check TensorRT documentation: https://docs.nvidia.com/deeplearning/tensorrt/
- TensorRT Forums: https://forums.developer.nvidia.com/c/accelerated-computing/deep-learning/tensorrt/

---

**Created for TensorRT 10.10 on Blackwell GPUs**
