# RMSNormalization Implementation for TensorRT ONNX Parser

## Overview

This document describes the implementation of ONNX opset 23 RMSNormalization operator support in the TensorRT ONNX parser.

## Issue Reference

- **GitHub Issue**: #4639
- **Title**: request: Add ONNX opset 23 RMSNormalization support to TensorRT ONNX parser
- **Type**: Feature Request
- **Module**: ONNX Parser

## Background

RMSNormalization (Root Mean Square Normalization) is a normalization technique used in modern Transformer variants. It was introduced in the paper "Root Mean Square Layer Normalization" (https://arxiv.org/pdf/1910.07467).

Unlike LayerNormalization, RMSNormalization does not subtract the mean, making it computationally more efficient while maintaining similar performance characteristics.

## ONNX Specification

### Operator: RMSNormalization (Opset 23)

**Inputs:**
- `X` (T): Input tensor
- `scale` (T): Scale tensor (must be unidirectionally broadcastable to X)

**Outputs:**
- `Y` (T): Output tensor (same shape as X)

**Attributes:**
- `axis` (int, default=-1): The first normalization dimension. If rank(X) is r, axis' allowed range is [-r, r).
- `epsilon` (float, default=1e-5): The epsilon value to avoid division by zero.
- `stash_type` (int, default=1): Type for intermediate computation (1=FLOAT, 2=FLOAT16, 3=BFLOAT16).

**Formula:**
```
Y = X / sqrt(mean(X^2, axes) + epsilon) * scale
```
where `axes = [axis, ..., rank(X)-1]`

## Implementation Details

### Files Modified

1. **parsers/onnx/onnxOpImporters.cpp**
   - Added `DEFINE_BUILTIN_OP_IMPORTER(RMSNormalization)` function
   - Location: Between `Resize` and `Reshape` operators (alphabetical order)

2. **parsers/onnx/onnxOpCheckers.cpp**
   - Added `DEFINE_OP_EMPTY_CHECKER(RMSNormalization)` function
   - Location: Between `Reshape` and `ReverseSequence` operators (alphabetical order)

### Implementation Approach

Since TensorRT's `INormalizationLayer` computes LayerNorm (with mean subtraction and variance), we implement RMSNormalization using a composition of basic TensorRT operations:

1. **Square the input**: `X^2 = X * X`
2. **Compute mean**: `mean(X^2)` over specified axes with keepDims=true
3. **Add epsilon**: `mean(X^2) + epsilon`
4. **Compute square root**: `sqrt(mean(X^2) + epsilon)` = RMS
5. **Normalize**: `X / RMS`
6. **Scale**: `(X / RMS) * scale`

### TensorRT Layers Used

- `IElementWiseLayer` (PROD): For squaring and scaling operations
- `IReduceLayer` (AVG): For computing mean of squared values
- `IConstantLayer`: For epsilon constant
- `IElementWiseLayer` (SUM): For adding epsilon
- `IUnaryLayer` (SQRT): For computing square root
- `IElementWiseLayer` (DIV): For normalization

### Key Features

1. **Data Type Support**: Handles FLOAT, FLOAT16, and BFLOAT16 data types
2. **Broadcasting**: Properly broadcasts scale tensor to match input dimensions
3. **Compute Precision**: Respects `stash_type` attribute for intermediate computations
4. **Strongly Typed Mode**: Supports TensorRT's strongly typed network mode
5. **Axis Handling**: Correctly handles negative axis values and validates axis range

## Code Structure

### RMSNormalization Importer

```cpp
DEFINE_BUILTIN_OP_IMPORTER(RMSNormalization)
{
    // 1. Parse inputs and attributes
    auto* input = &convertToTensor(inputs.at(0), ctx);
    auto* scale = &convertToTensor(inputs.at(1), ctx);
    
    OnnxAttrs attrs(node, ctx);
    float epsilon = attrs.get("epsilon", 1e-5f);
    int32_t axis = attrs.get("axis", -1);
    nvinfer1::DataType computeType = nvinfer1::DataType::kFLOAT;
    convertDtype(attrs.get<int32_t>("stash_type", 1), &computeType);
    
    // 2. Validate and convert axis
    int32_t const nbDims = input->getDimensions().nbDims;
    convertAxis(axis, nbDims, node, nodeIdx);
    
    // 3. Compute X^2
    auto* squareLayer = N_CHECK(ctx->network()->addElementWise(
        *input, *input, nvinfer1::ElementWiseOperation::kPROD));
    auto* xSquared = N_CHECK(squareLayer->getOutput(0));
    
    // 4. Compute mean(X^2) over specified axes
    uint32_t reduceAxes = 0;
    for (int32_t i = axis; i < nbDims; i++)
    {
        reduceAxes |= 1 << i;
    }
    auto* reduceMeanLayer = N_CHECK(ctx->network()->addReduce(
        *xSquared, nvinfer1::ReduceOperation::kAVG, reduceAxes, true));
    auto* meanSquared = N_CHECK(reduceMeanLayer->getOutput(0));
    
    // 5. Add epsilon (with proper data type)
    nvinfer1::IConstantLayer* epsilonLayer;
    auto dt = input->getType();
    if (dt == DataType::kHALF)
        epsilonLayer = addConstantScalar(ctx, 
            static_cast<half_float::half>(epsilon), 
            ::ONNX_NAMESPACE::TensorProto::FLOAT16);
    else if (dt == DataType::kBF16)
        epsilonLayer = addConstantScalar(ctx, 
            static_cast<BFloat16>(epsilon), 
            ::ONNX_NAMESPACE::TensorProto::BFLOAT16);
    else
        epsilonLayer = addConstantScalar(ctx, epsilon, 
            ::ONNX_NAMESPACE::TensorProto::FLOAT);
    
    auto* epsilonTensor = N_CHECK(epsilonLayer->getOutput(0));
    auto* addEpsilonLayer = N_CHECK(ctx->network()->addElementWise(
        *meanSquared, *epsilonTensor, nvinfer1::ElementWiseOperation::kSUM));
    auto* meanSquaredPlusEpsilon = N_CHECK(addEpsilonLayer->getOutput(0));
    
    // 6. Compute sqrt
    auto* sqrtLayer = N_CHECK(ctx->network()->addUnary(
        *meanSquaredPlusEpsilon, nvinfer1::UnaryOperation::kSQRT));
    auto* rms = N_CHECK(sqrtLayer->getOutput(0));
    
    // 7. Normalize: X / RMS
    auto* divLayer = N_CHECK(ctx->network()->addElementWise(
        *input, *rms, nvinfer1::ElementWiseOperation::kDIV));
    auto* normalized = N_CHECK(divLayer->getOutput(0));
    
    // 8. Scale: normalized * scale (with broadcasting)
    broadcastTensors(ctx, normalized, scale);
    auto* scaleLayer = N_CHECK(ctx->network()->addElementWise(
        *normalized, *scale, nvinfer1::ElementWiseOperation::kPROD));
    auto* output = N_CHECK(scaleLayer->getOutput(0));
    
    // 9. Set compute precision if not strongly typed
    auto const stronglyTyped = ctx->isStronglyTyped();
    if (!stronglyTyped)
    {
        squareLayer->setPrecision(computeType);
        reduceMeanLayer->setPrecision(computeType);
        addEpsilonLayer->setPrecision(computeType);
        sqrtLayer->setPrecision(computeType);
        divLayer->setPrecision(computeType);
        scaleLayer->setPrecision(computeType);
    }
    
    ctx->registerLayer(scaleLayer, node);
    return {{output}};
}
```

## Testing

### Test Script

A Python test script (`test_rmsnormalization.py`) is provided to:
1. Create an ONNX model with RMSNormalization operator
2. Compute reference output using NumPy
3. Validate the ONNX model structure
4. Provide instructions for TensorRT testing

### Running Tests

```bash
# Install dependencies
pip install onnx numpy

# Run test script
python test_rmsnormalization.py

# Test with TensorRT (after building with updated parser)
trtexec --onnx=rmsnorm_test.onnx --saveEngine=rmsnorm.engine
```

## Building TensorRT with RMSNormalization Support

### Prerequisites
- TensorRT 10.14.1.48 or later
- CUDA 12.9 or 13.0
- CMake 3.31+
- GCC/G++ compiler

### Build Instructions

```bash
# Clone TensorRT OSS repository
git clone -b main https://github.com/nvidia/TensorRT TensorRT
cd TensorRT
git submodule update --init --recursive

# Apply the RMSNormalization patch (these changes)
# Files modified:
#   - parsers/onnx/onnxOpImporters.cpp
#   - parsers/onnx/onnxOpCheckers.cpp

# Build
mkdir -p build && cd build
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=`pwd`/out
make -j$(nproc)

# Install
# The built parser library will be in build/out/
```

## Validation

### Expected Behavior

1. **Model Loading**: ONNX models with RMSNormalization operator (opset 23) should load without errors
2. **Inference**: The operator should produce numerically correct results matching the ONNX specification
3. **Performance**: The implementation should leverage TensorRT's optimizations for element-wise and reduction operations

### Verification Steps

1. Create an ONNX model with RMSNormalization
2. Load the model using TensorRT ONNX parser
3. Build a TensorRT engine
4. Run inference and compare outputs with reference implementation
5. Verify performance meets expectations

## Compatibility

- **ONNX Opset**: 23 and later
- **TensorRT Version**: 10.14.1.48+
- **Data Types**: FLOAT32, FLOAT16, BFLOAT16
- **Platforms**: Linux x86_64, Linux aarch64, Windows x86_64

## Performance Considerations

1. **Fusion Opportunities**: TensorRT may fuse multiple operations in the RMSNormalization implementation
2. **Memory Layout**: Optimal performance when normalization axes are contiguous in memory
3. **Precision**: Using FLOAT16 or BFLOAT16 can improve performance on supported hardware

## Known Limitations

None identified. The implementation follows ONNX specification and TensorRT best practices.

## Future Enhancements

1. **Native Layer**: If TensorRT adds a native RMSNormalization layer in the future, the importer could be updated to use it
2. **Optimization**: Additional pattern matching could be added to detect and optimize RMSNorm patterns in the graph

## References

1. [ONNX RMSNormalization Specification](https://onnx.ai/onnx/operators/onnx__RMSNormalization.html)
2. [Root Mean Square Layer Normalization Paper](https://arxiv.org/pdf/1910.07467)
3. [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html)
4. [TensorRT ONNX Parser](https://github.com/onnx/onnx-tensorrt)

## Author

Implementation for GitHub Issue #4639

## License

Apache 2.0 (consistent with TensorRT OSS license)
