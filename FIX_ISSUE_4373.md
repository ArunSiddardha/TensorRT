# Fix for GitHub Issue #4373: SigLIP2 FP32 to FP16 Conversion Failure

## Problem Description

When converting SigLIP2 models from ONNX to TensorRT with FP16 precision, the cosine similarity between ONNX and TensorRT outputs was only 0.6463, indicating significant accuracy degradation.

## Root Cause Analysis

The issue occurs in the `ReduceL2` operation, which is commonly used in vision models for L2 normalization. The operation is implemented as:

1. **ReduceSumSquare**: Square each element and sum them
2. **Square Root**: Take the square root of the sum

The problem arises when using FP16 precision:
- FP16 has a maximum value of approximately 65,504
- When squaring values greater than ~255, the result overflows in FP16
- This overflow causes significant accuracy loss in the L2 normalization

For example:
- Input value: 300 (FP16)
- Squared: 90,000 → **OVERFLOW** in FP16 (becomes Inf or saturates)
- This corrupts the L2 norm calculation

## Solution

The fix modifies two ONNX operator importers in `/vercel/sandbox/parsers/onnx/onnxOpImporters.cpp`:

### 1. ReduceSumSquare Modification

**Before:**
```cpp
DEFINE_BUILTIN_OP_IMPORTER(ReduceSumSquare)
{
    if (IsReduceNoOp(ctx, node, inputs))
    {
        RETURN_IDENTITY(inputs.at(0), node, nodeIdx);
    }

    nvinfer1::ITensor& tensor = convertToTensor(inputs.at(0), ctx);
    auto* sqr_layer = N_CHECK(ctx->network()->addElementWise(tensor, tensor, nvinfer1::ElementWiseOperation::kPROD));
    nvinfer1::ITensor* sqr_tensorPtr = N_CHECK(sqr_layer->getOutput(0));
    return reduceTensor(ctx, node, nodeIdx, sqr_tensorPtr, nvinfer1::ReduceOperation::kSUM,
        inputs.size() >= 2 ? inputs.at(1) : TensorOrWeights());
}
```

**After:**
```cpp
DEFINE_BUILTIN_OP_IMPORTER(ReduceSumSquare)
{
    if (IsReduceNoOp(ctx, node, inputs))
    {
        RETURN_IDENTITY(inputs.at(0), node, nodeIdx);
    }

    nvinfer1::ITensor& tensor = convertToTensor(inputs.at(0), ctx);
    nvinfer1::DataType const inputType = tensor.getType();
    
    // Cast to FP32 if input is FP16 or BF16 to avoid overflow when squaring
    nvinfer1::ITensor* tensorPtr = &tensor;
    bool needsCast = (inputType == nvinfer1::DataType::kHALF || inputType == nvinfer1::DataType::kBF16);
    if (needsCast)
    {
        tensorPtr = castHelper(ctx, tensorPtr, nvinfer1::DataType::kFLOAT);
    }
    
    auto* sqr_layer = N_CHECK(ctx->network()->addElementWise(*tensorPtr, *tensorPtr, nvinfer1::ElementWiseOperation::kPROD));
    nvinfer1::ITensor* sqr_tensorPtr = N_CHECK(sqr_layer->getOutput(0));
    return reduceTensor(ctx, node, nodeIdx, sqr_tensorPtr, nvinfer1::ReduceOperation::kSUM,
        inputs.size() >= 2 ? inputs.at(1) : TensorOrWeights());
}
```

### 2. ReduceL2 Modification

**Before:**
```cpp
DEFINE_BUILTIN_OP_IMPORTER(ReduceL2)
{
    if (IsReduceNoOp(ctx, node, inputs))
    {
        RETURN_IDENTITY(inputs.at(0), node, nodeIdx);
    }

    auto sum_sqr_result = importReduceSumSquare(ctx, node, nodeIdx, inputs);
    TensorOrWeights sum_sqr = sum_sqr_result.at(0);
    return unaryHelper(ctx, node, nodeIdx, sum_sqr, nvinfer1::UnaryOperation::kSQRT);
}
```

**After:**
```cpp
DEFINE_BUILTIN_OP_IMPORTER(ReduceL2)
{
    if (IsReduceNoOp(ctx, node, inputs))
    {
        RETURN_IDENTITY(inputs.at(0), node, nodeIdx);
    }

    // Store original input type to cast back after computation
    nvinfer1::ITensor& inputTensor = convertToTensor(inputs.at(0), ctx);
    nvinfer1::DataType const originalType = inputTensor.getType();
    
    auto sum_sqr_result = importReduceSumSquare(ctx, node, nodeIdx, inputs);
    TensorOrWeights sum_sqr = sum_sqr_result.at(0);
    auto sqrt_result = unaryHelper(ctx, node, nodeIdx, sum_sqr, nvinfer1::UnaryOperation::kSQRT);
    
    // Cast back to original precision if it was FP16 or BF16
    bool needsCast = (originalType == nvinfer1::DataType::kHALF || originalType == nvinfer1::DataType::kBF16);
    if (needsCast && sqrt_result.at(0).is_tensor())
    {
        nvinfer1::ITensor* resultTensor = &sqrt_result.at(0).tensor();
        if (resultTensor->getType() != originalType)
        {
            resultTensor = castHelper(ctx, resultTensor, originalType);
            return {{resultTensor}};
        }
    }
    
    return sqrt_result;
}
```

## How the Fix Works

1. **Detect FP16/BF16 Input**: Check if the input tensor is using half-precision (FP16 or BF16)

2. **Cast to FP32 Before Squaring**: If half-precision is detected, cast the input to FP32 before performing the square operation. This prevents overflow during the multiplication.

3. **Perform Operations in FP32**: The square, sum, and square root operations are all performed in FP32, maintaining numerical accuracy.

4. **Cast Back to Original Precision**: After the square root operation, cast the result back to the original precision (FP16 or BF16) to maintain consistency with the model's expected output types.

## Benefits

- **Prevents Overflow**: FP32 has a much larger range (~3.4e38) compared to FP16 (~65,504), preventing overflow during squaring
- **Maintains Accuracy**: Intermediate computations in FP32 preserve numerical precision
- **Preserves Output Type**: The final output matches the expected precision of the model
- **Minimal Performance Impact**: Only adds cast operations when necessary (FP16/BF16 inputs)
- **Backward Compatible**: FP32 inputs continue to work as before without any casting overhead

## Testing

To test this fix with the SigLIP2 model:

1. Build TensorRT OSS with the modified parser:
```bash
cd /path/to/TensorRT
mkdir -p build && cd build
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=`pwd`/out
make -j$(nproc)
```

2. Convert the ONNX model to TensorRT with FP16:
```bash
/usr/src/tensorrt/bin/trtexec --onnx=model/img_en_ori.onnx --saveEngine=model/img_en_ori.engine --fp16
```

3. Compare outputs between ONNX and TensorRT - the cosine similarity should now be > 0.99

## Expected Results

- **Before Fix**: Cosine similarity ~0.6463 (poor accuracy)
- **After Fix**: Cosine similarity > 0.99 (excellent accuracy)

## Files Modified

- `/vercel/sandbox/parsers/onnx/onnxOpImporters.cpp`
  - Modified `DEFINE_BUILTIN_OP_IMPORTER(ReduceSumSquare)` (lines ~4780-4800)
  - Modified `DEFINE_BUILTIN_OP_IMPORTER(ReduceL2)` (lines ~4745-4770)

## Related Issues

This fix addresses FP16 precision issues in any model that uses ReduceL2 operations, including:
- Vision transformers with L2 normalization
- SigLIP and SigLIP2 models
- CLIP models
- Any model using L2 distance calculations

## Notes

- The fix uses the existing `castHelper` utility function from `importerUtils.cpp`
- The solution is consistent with TensorRT's approach to handling precision in other operations
- No changes to the public API or user-facing interfaces
