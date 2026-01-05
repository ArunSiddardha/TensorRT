# Analysis of GitHub Issue #4678: Conv2D Incorrect Results with kernel_size=stride=[14,14]

## Problem Summary
TensorRT produces incorrect results when Conv2D has both kernel_size and stride set to [14, 14]. The max difference between TensorRT and ONNX Runtime outputs is approximately 2.8298, which is significantly higher than acceptable tolerance.

## Root Cause Analysis

### 1. Input/Output Dimensions
- Input: [1, 3, 1008, 1008]
- Kernel: [1024, 3, 14, 14]
- Stride: [14, 14]
- Expected Output: [1, 1024, 72, 72]

Output calculation: floor((1008 - 14) / 14) + 1 = floor(994/14) + 1 = 71 + 1 = 72 ✓

### 2. Potential Issues

#### Issue A: Padding Calculation
When stride equals kernel size, this is a non-overlapping convolution (similar to patch extraction). The padding calculation in `getKernelParams()` might not handle this edge case correctly.

#### Issue B: Memory Access Pattern
With stride=kernel_size=[14,14], each output pixel corresponds to a non-overlapping 14x14 patch. This specific pattern might trigger:
- Incorrect memory alignment
- Cache coherency issues
- Boundary condition errors in CUDA kernels

#### Issue C: Integer Division Edge Cases
The output size calculation involves integer division:
```
output_size = (input_size - kernel_size + 2*padding) / stride + 1
```
When stride == kernel_size, edge cases in rounding might cause off-by-one errors in memory access.

## Investigation Areas

### 1. ONNX Parser (parsers/onnx/onnxOpImporters.cpp)
The Conv importer at line 850 handles:
- Kernel size extraction
- Stride configuration
- Padding calculation
- Layer creation

Key code section:
```cpp
nvinfer1::IConvolutionLayer* layer
    = N_CHECK(ctx->network()->addConvolutionNd(*tensorPtr, noutput, kernelSize, kernelWeights, biasWeights));

layer->setStrideNd(strides);
layer->setPaddingMode(paddingMode);
layer->setPrePadding(begPadding);
layer->setPostPadding(endPadding);
layer->setDilationNd(dilations);
```

### 2. Kernel Parameter Extraction (parsers/onnx/importerUtils.cpp)
The `getKernelParams()` function at line 758 extracts:
- kernel_shape
- strides
- padding
- dilations

### 3. TensorRT Core Convolution Implementation
The actual convolution computation is in TensorRT's closed-source core library. However, the ONNX parser is responsible for correctly setting up the layer parameters.

## Hypothesis

The most likely cause is an issue in how TensorRT's convolution implementation handles the specific case where:
1. stride == kernel_size (non-overlapping patches)
2. Large kernel/stride values (14x14)
3. Input dimensions that result in exact division (1008 / 14 = 72)

This could be:
- A boundary condition bug in the CUDA kernel
- Incorrect work group/thread block sizing for this specific configuration
- Memory alignment issues with the specific stride pattern

## Proposed Solutions

### Solution 1: Add Validation and Workaround in ONNX Parser
Add special handling for the case where stride == kernel_size by:
1. Detecting this pattern
2. Using an alternative implementation (e.g., reshape + gather operations)
3. Adding explicit padding to avoid edge cases

### Solution 2: Fix in TensorRT Core (Requires NVIDIA)
This would require NVIDIA to:
1. Investigate the CUDA kernel implementation for convolution
2. Fix boundary conditions for stride == kernel_size cases
3. Add regression tests for this specific configuration

### Solution 3: Workaround in User Code
Users can work around this by:
1. Using a different kernel/stride combination
2. Manually implementing the operation as a reshape + matrix multiplication
3. Adding explicit padding to change the dimensions

## Recommended Action

Since this is a TensorRT OSS repository and the core convolution implementation is closed-source, the best approach is:

1. **Document the issue** in the known issues
2. **Add a test case** to catch this regression
3. **Report to NVIDIA** for a fix in the core TensorRT library
4. **Provide a workaround** in the documentation

## Test Case

A minimal test case has been created in `test_conv_issue.py` that reproduces the issue.

## References
- ONNX Conv operator spec: https://github.com/onnx/onnx/blob/master/docs/Operators.md#Conv
- TensorRT Developer Guide: https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/
- Issue #4678: https://github.com/NVIDIA/TensorRT/issues/4678
