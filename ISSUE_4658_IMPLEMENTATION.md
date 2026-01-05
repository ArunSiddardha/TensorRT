# Implementation Guide for Issue #4658 Fix

## Overview

This document describes the implementation of a fix for Issue #4658, which addresses the failure of TensorRT 10.8.0 to convert ONNX models containing quantized ConvTranspose operations.

## Problem Statement

TensorRT cannot build engines from ONNX models that contain the pattern:
```
Weight → QuantizeLinear → ConvTranspose
```

This results in errors:
- `Error[9]: Skipping tactic ... due to exception Assertion vol == 1 failed`
- `Error[10]: Could not find any implementation for node ... + QuantizeLinear + ConvTranspose`

## Solution Approach

The fix implements a **parser-level workaround** that:
1. Detects when ConvTranspose weights come from a QuantizeLinear node
2. Bypasses the quantization and uses the original FP32/FP16 weights
3. Logs a warning to inform users about the limitation
4. Allows the engine to build successfully

This is a pragmatic solution that trades off INT8 precision for ConvTranspose layers in exchange for successful model deployment.

## Implementation Details

### 1. Helper Function: `bypassQuantizeLinearForConvTranspose`

**Location**: `parsers/onnx/onnxOpImporters.cpp` (before `getWeightsFromIdentityOrConstant`)

**Purpose**: Detects and bypasses QuantizeLinear nodes for ConvTranspose weights

**Algorithm**:
```cpp
TensorOrWeights bypassQuantizeLinearForConvTranspose(
    ImporterContext* ctx, 
    TensorOrWeights& input, 
    ::ONNX_NAMESPACE::NodeProto const& node, 
    size_t nodeIdx,
    bool& wasQuantized)
{
    // 1. Check if input is a tensor (not already weights)
    if (!input.is_tensor()) return input;
    
    // 2. Build a map of tensor outputs to their producing layers
    std::unordered_map<nvinfer1::ITensor*, nvinfer1::ILayer*> tensorToLayerMap;
    for each layer in network:
        for each output of layer:
            tensorToLayerMap[output] = layer
    
    // 3. Check if input tensor comes from a Quantize layer
    if (producingLayer->getType() == nvinfer1::LayerType::kQUANTIZE):
        // 4. Get the unquantized input to the QuantizeLinear node
        unquantizedTensor = producingLayer->getInput(0)
        
        // 5. Extract weights from the unquantized tensor
        unquantizedWeights = getWeightsFromIdentityOrConstant(network, unquantizedTensor)
        
        // 6. If successful, return unquantized weights with warning
        if (unquantizedWeights.values != nullptr):
            wasQuantized = true
            LOG_WARNING("Using FP32/FP16 weights for ConvTranspose...")
            return TensorOrWeights{unquantizedWeights}
    
    // 7. Return original input if no quantization detected
    return input
}
```

### 2. Modified ConvTranspose Importer

**Location**: `parsers/onnx/onnxOpImporters.cpp` (DEFINE_BUILTIN_OP_IMPORTER(ConvTranspose))

**Changes**:

#### Change 1: Detect and bypass quantization for kernel weights
```cpp
// OLD CODE:
nvinfer1::ITensor* kernelTensorPtr = inputs.at(1).is_tensor() ? 
    &convertToTensor(inputs.at(1), ctx) : nullptr;

// NEW CODE:
bool kernelWasQuantized = false;
TensorOrWeights kernelInput = bypassQuantizeLinearForConvTranspose(
    ctx, inputs.at(1), node, nodeIdx, kernelWasQuantized);

nvinfer1::ITensor* kernelTensorPtr = nullptr;
if (kernelInput.is_tensor())
{
    kernelTensorPtr = &kernelInput.tensor();
}
```

#### Change 2: Use potentially unquantized kernel shape
```cpp
// OLD CODE:
auto kernelShape = inputs.at(1).shape();

// NEW CODE:
auto kernelShape = kernelInput.shape();
```

#### Change 3: Use potentially unquantized kernel weights
```cpp
// OLD CODE:
auto const kernelWeights = kernelTensorPtr ? 
    nvinfer1::Weights{inputType, nullptr, 0} : inputs.at(1).weights();

// NEW CODE:
auto const kernelWeights = kernelTensorPtr ? 
    nvinfer1::Weights{inputType, nullptr, 0} : kernelInput.weights();
```

#### Change 4: Set weights name from potentially unquantized input
```cpp
// OLD CODE:
ctx->network()->setWeightsName(kernelWeights, inputs.at(1).weights().getName());

// NEW CODE:
ctx->network()->setWeightsName(kernelWeights, kernelInput.weights().getName());
```

## Code Flow Diagram

```
ONNX Model Import
    │
    ├─> Parse ConvTranspose Node
    │       │
    │       ├─> Get Input Tensor (activation)
    │       │
    │       ├─> Get Kernel Weights (input[1])
    │       │       │
    │       │       ├─> Call bypassQuantizeLinearForConvTranspose()
    │       │       │       │
    │       │       │       ├─> Is input a tensor? ──No──> Return as-is
    │       │       │       │                         │
    │       │       │       Yes                       │
    │       │       │       │                         │
    │       │       │       ├─> Build layer map      │
    │       │       │       │                         │
    │       │       │       ├─> Find producing layer │
    │       │       │       │                         │
    │       │       │       ├─> Is it Quantize layer?│
    │       │       │       │       │                 │
    │       │       │       │      Yes               No
    │       │       │       │       │                 │
    │       │       │       │       ├─> Get unquantized input
    │       │       │       │       │                 │
    │       │       │       │       ├─> Extract weights
    │       │       │       │       │                 │
    │       │       │       │       ├─> Log warning  │
    │       │       │       │       │                 │
    │       │       │       │       └─> Return unquantized weights
    │       │       │       │                         │
    │       │       │       └─────────────────────────┘
    │       │       │
    │       │       └─> Use kernelInput (potentially unquantized)
    │       │
    │       ├─> Create Deconvolution Layer
    │       │
    │       └─> Return output tensor
    │
    └─> Continue parsing...
```

## Testing

### Test Case 1: Basic Quantized ConvTranspose
```python
import torch
import torch.nn as nn
from pytorch_quantization import nn as quant_nn

class TestModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_trans = quant_nn.QuantConvTranspose2d(64, 32, 4, stride=2, padding=1)
    
    def forward(self, x):
        return self.conv_trans(x)

# Export to ONNX
model = TestModel()
torch.onnx.export(model, torch.randn(1, 64, 16, 16), "test_quant_convtrans.onnx")

# Convert with trtexec
# trtexec --onnx=test_quant_convtrans.onnx --saveEngine=test.engine
# Expected: Success with warning about using FP32/FP16 weights
```

### Test Case 2: Mixed Quantization (Conv + ConvTranspose)
```python
class MixedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = quant_nn.QuantConv2d(32, 64, 3, padding=1)  # Quantized
        self.conv_trans = quant_nn.QuantConvTranspose2d(64, 32, 4, stride=2, padding=1)  # Will use FP weights
    
    def forward(self, x):
        x = self.conv(x)
        x = self.conv_trans(x)
        return x

# Expected: Conv uses INT8, ConvTranspose uses FP32/FP16
```

### Test Case 3: U-Net Architecture
```python
class SimpleUNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Encoder
        self.enc1 = quant_nn.QuantConv2d(3, 64, 3, padding=1)
        self.enc2 = quant_nn.QuantConv2d(64, 128, 3, padding=1)
        
        # Decoder
        self.dec1 = quant_nn.QuantConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = quant_nn.QuantConvTranspose2d(64, 3, 2, stride=2)
    
    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        
        # Decoder
        d1 = self.dec1(e2)
        d2 = self.dec2(d1)
        return d2

# Expected: Encoder uses INT8, Decoder ConvTranspose uses FP32/FP16
```

## Validation Checklist

- [ ] Engine builds successfully for models with quantized ConvTranspose
- [ ] Warning message is logged when quantization is bypassed
- [ ] Output accuracy is acceptable (compare with ONNX Runtime)
- [ ] Performance is acceptable (measure latency and throughput)
- [ ] No regression for non-quantized ConvTranspose layers
- [ ] No regression for other quantized layers (Conv, Linear, etc.)
- [ ] Works with different kernel sizes (2x2, 3x3, 4x4)
- [ ] Works with different strides (1, 2, 4)
- [ ] Works with grouped convolutions (groups > 1)
- [ ] Works on multiple GPU architectures (Ampere, Ada, Hopper)

## Expected Behavior

### Before Fix
```
[E] Error[9]: Skipping tactic 0xa4ae2d82115c3e83 due to exception Assertion vol == 1 failed.
[E] Error[10]: Could not find any implementation for node ... + QuantizeLinear + ConvTranspose
[E] Engine could not be created from network
[E] Building engine failed
```

### After Fix
```
[W] ConvTranspose layer 'dec_layers.0.upsample.conv_trans' has quantized weights. 
    TensorRT does not support quantized ConvTranspose operations. 
    Using FP32/FP16 weights instead. This may impact model accuracy.
[I] Engine built successfully
[I] Serialized engine saved to fp32.engine
```

## Performance Impact

### Expected Changes
- **Latency**: Minimal increase (1-5%) due to FP32/FP16 ConvTranspose vs INT8
- **Throughput**: Minimal decrease (1-5%)
- **Memory**: Slight increase due to FP32/FP16 weights vs INT8
- **Accuracy**: Depends on model, typically <1% difference

### Measurement
```bash
# Before (fails to build)
trtexec --onnx=model_quan.onnx --saveEngine=engine.trt

# After (builds successfully)
trtexec --onnx=model_quan.onnx --saveEngine=engine.trt --verbose

# Compare with ONNX Runtime
polygraphy run model_quan.onnx --onnxrt --trt --atol 1e-3 --rtol 1e-3
```

## Limitations

1. **Accuracy Trade-off**: ConvTranspose layers will use FP32/FP16 instead of INT8, which may impact accuracy
2. **Performance**: ConvTranspose layers will be slower than INT8 (but still faster than full FP32 model)
3. **Not a Complete Solution**: This is a workaround, not a full implementation of INT8 ConvTranspose support
4. **Silent Fallback**: Users may not notice the warning and assume full INT8 quantization

## Future Work

### Short-term (Next Release)
1. Add parser flag to control this behavior: `kALLOW_FP_CONVTRANSPOSE_IN_QUANTIZED_MODELS`
2. Update documentation to clearly explain the limitation
3. Add FAQ entry for this issue

### Long-term (Future Releases)
1. Implement proper INT8 ConvTranspose support in TensorRT core
2. Add kernel implementations for quantized transposed convolution
3. Update tactic selection to handle quantized ConvTranspose
4. Support grouped quantized ConvTranspose

## References

- [Issue #4658](https://github.com/NVIDIA/TensorRT/issues/4658): Original issue report
- [Issue #1934](https://github.com/NVIDIA/TensorRT/issues/1934): Grouped Quantized Transposed Conv
- [Issue #751](https://github.com/onnx/onnx-tensorrt/issues/751): Building TensorRT 8 engine from ONNX quantized model fails
- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html)
- [ONNX ConvTranspose Spec](https://github.com/onnx/onnx/blob/master/docs/Operators.md#ConvTranspose)

## Changelog Entry

Add to `parsers/onnx/docs/Changelog.md`:

```markdown
# TensorRT 10.15 GA Release - 2025-XX-XX

## Fixed
- Fixed Issue #4658: Added workaround for quantized ConvTranspose operations. 
  When a ConvTranspose layer has quantized weights (QuantizeLinear node), 
  the parser now automatically uses FP32/FP16 weights instead and logs a warning. 
  This allows models with quantized ConvTranspose to build successfully, 
  though the ConvTranspose layers will not benefit from INT8 quantization.
```

## Documentation Updates

### 1. Update `docs/operators.md`
```markdown
| ConvTranspose | Y | FP32, FP16, BF16 | INT8 quantization not supported. Quantized weights will be automatically converted to FP32/FP16. |
```

### 2. Add FAQ Entry in `docs/faq.md`
```markdown
## Q: Why does my quantized ConvTranspose layer use FP32/FP16 instead of INT8?

A: TensorRT does not currently support INT8 quantization for ConvTranspose (transposed convolution) operations. 
When the ONNX parser detects a quantized ConvTranspose layer, it automatically uses the original FP32/FP16 weights 
and logs a warning. This allows your model to build successfully, though the ConvTranspose layers will not benefit 
from INT8 quantization.

**Workarounds:**
1. Exclude ConvTranspose layers from quantization during model export
2. Use alternative upsampling methods (Upsample + Conv instead of ConvTranspose)
3. Accept the mixed-precision approach (INT8 for most layers, FP16 for ConvTranspose)

**Related Issues:** #4658, #1934, #751
```

## Approval and Review

### Code Review Checklist
- [ ] Code follows TensorRT coding guidelines
- [ ] No memory leaks or resource leaks
- [ ] Error handling is appropriate
- [ ] Warning messages are clear and actionable
- [ ] No performance regression for non-quantized models
- [ ] Documentation is updated
- [ ] Tests are added

### Approval Required From
- [ ] TensorRT ONNX Parser Team Lead
- [ ] TensorRT Quantization Team
- [ ] TensorRT QA Team

## Deployment

### Build and Test
```bash
# Build TensorRT with the fix
cd /path/to/TensorRT
mkdir -p build && cd build
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=`pwd`/out
make -j$(nproc)

# Run tests
ctest -R onnx

# Test with sample model
trtexec --onnx=test_quant_convtrans.onnx --saveEngine=test.engine --verbose
```

### Release Notes
Include in TensorRT 10.15 (or next release) release notes:
- Fixed issue with quantized ConvTranspose operations failing to build
- Added automatic fallback to FP32/FP16 for ConvTranspose weights when quantization is detected
- Users will see a warning when this fallback occurs
