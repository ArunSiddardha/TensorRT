# Quick Fix for Issue #4649: enqueueV3() Returns False

## TL;DR - The Problem

Your engine has **3 IO tensors** but you're only setting addresses for **2 of them**:
- ✅ `input` - address set
- ❌ `onnx::Softmax_504` - **address NOT set** ← This is the problem!
- ✅ `output` - address set

**Result:** `enqueueV3()` returns `false` because not all tensor addresses are set.

## Quick Fix (Minimal Changes)

Replace this section in your code:

```cpp
// ❌ OLD CODE (BROKEN)
int inputIndex = -1, outputIndex = -1;
for (int i = 0; i < nbBindings; ++i) {
    auto name = mEngine->getIOTensorName(i);
    if (mEngine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT)
        inputIndex = i;
    else if (mEngine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kOUTPUT)
        outputIndex = i;
}

// Only allocates memory for 2 tensors
void* input_mem = ...;
void* output_mem = ...;

// Only sets addresses for 2 tensors
context->setTensorAddress(input_name, input_mem);
context->setTensorAddress(output_name, output_mem);
```

With this:

```cpp
// ✅ NEW CODE (FIXED)
std::vector<std::string> inputNames;
std::vector<std::string> outputNames;

for (int i = 0; i < nbBindings; ++i) {
    auto name = mEngine->getIOTensorName(i);
    if (mEngine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT)
        inputNames.push_back(name);
    else if (mEngine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kOUTPUT)
        outputNames.push_back(name);
}

// Allocate memory for ALL outputs
std::vector<void*> output_mems;
for (const auto& output_name : outputNames) {
    auto shape = context->getTensorShape(output_name.c_str());
    size_t size = getMemorySize(shape, sizeof(float));
    void* mem;
    cudaMalloc(&mem, size);
    output_mems.push_back(mem);
}

// Set addresses for ALL tensors
context->setTensorAddress(inputNames[0].c_str(), input_mem);
for (size_t i = 0; i < outputNames.size(); ++i) {
    context->setTensorAddress(outputNames[i].c_str(), output_mems[i]);
}
```

## Add Validation (Recommended)

Add this **before** calling `enqueueV3()`:

```cpp
// Validate that all shapes are properly set
int32_t nbInsufficientlySpecified = context->inferShapes(0, nullptr);
if (nbInsufficientlySpecified != 0) {
    std::cerr << "ERROR: " << nbInsufficientlySpecified 
              << " tensor(s) not properly configured" << std::endl;
    return false;
}
```

## Why This Happens

`enqueueV3()` requires **ALL** IO tensors to have their addresses set:

1. ✅ All input tensors must have addresses set via `setTensorAddress()`
2. ✅ All output tensors must have addresses set via `setTensorAddress()`
3. ✅ All input shapes must be set via `setInputShape()` (for dynamic shapes)

If **any** of these conditions are not met, `enqueueV3()` returns `false`.

## Your Specific Case

Your model has these tensors:
```
nbBindings name: input              ← Input tensor
nbBindings name: onnx::Softmax_504  ← Intermediate output (YOU MISSED THIS!)
nbBindings name: output             ← Final output
```

The `onnx::Softmax_504` tensor is an **output tensor** that needs memory allocated and its address set, even if you don't care about its values.

## Complete Minimal Fix

Here's the absolute minimum change needed:

```cpp
// After your existing code that sets input_mem and output_mem...

// Find and allocate the missing tensor
for (int i = 0; i < nbBindings; ++i) {
    auto name = mEngine->getIOTensorName(i);
    if (std::string(name) == "onnx::Softmax_504") {
        auto shape = context->getTensorShape(name);
        size_t size = getMemorySize(shape, sizeof(float));
        void* softmax_mem;
        cudaMalloc(&softmax_mem, size);
        context->setTensorAddress(name, softmax_mem);
        break;
    }
}

// Now enqueueV3() should work
bool status = context->enqueueV3(stream);
```

## Verification

After the fix, you should see:
```
status: 1  ← SUCCESS! (was 0 before)
```

## Don't Forget Cleanup

Remember to free ALL allocated memory:
```cpp
cudaFree(input_mem);
cudaFree(output_mem);
cudaFree(softmax_mem);  // Don't forget this!
```

## See Also

- `ISSUE_4649_SOLUTION.md` - Detailed explanation and best practices
- `ISSUE_4649_FIXED_EXAMPLE.cpp` - Complete working example with proper error handling
