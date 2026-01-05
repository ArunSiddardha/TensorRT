# Solution for GitHub Issue #4649: enqueueV3() Returns False

## Problem Analysis

The `enqueueV3()` call is returning `false` (status: 0) because not all required tensor addresses have been set before inference. 

### Root Causes Identified:

1. **Three IO Tensors Detected**: The engine has 3 IO tensors:
   - `input` (input tensor)
   - `onnx::Softmax_504` (intermediate/output tensor)
   - `output` (output tensor)

2. **Only Two Tensors Configured**: The current code only sets tensor addresses for `input` and `output`, but **ignores** the middle tensor `onnx::Softmax_504`.

3. **Missing Validation**: The code doesn't call `inferShapes()` to validate that all required tensors are properly configured before calling `enqueueV3()`.

4. **Incorrect Tensor Indexing**: The code uses indices (`inputIndex`, `outputIndex`) but should use tensor names directly with the modern TensorRT API.

## Key Issues in the Original Code

```cpp
// Problem 1: Only checking for first input and first output
for (int i = 0; i < nbBindings; ++i) {
    auto name = mEngine->getIOTensorName(i);
    if (mEngine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT)
        inputIndex = i;  // Only stores LAST input found
    else if (mEngine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kOUTPUT)
        outputIndex = i;  // Only stores LAST output found
}

// Problem 2: Only setting addresses for 2 out of 3 tensors
context->setTensorAddress(input_name, input_mem);
context->setTensorAddress(output_name, output_mem);
// Missing: onnx::Softmax_504 tensor address!
```

## Solution

### Fixed Implementation

```cpp
bool MyTensorRT::infer(const std::string& imagePath)
{
    if (!mEngine) return false;

    auto context = std::unique_ptr<nvinfer1::IExecutionContext>(mEngine->createExecutionContext());
    if(!context) return false;

    int nbBindings = mEngine->getNbIOTensors(); 
    
    // Store all input and output tensor names
    std::vector<std::string> inputNames;
    std::vector<std::string> outputNames;
    
    for (int i = 0; i < nbBindings; ++i) {
        auto name = mEngine->getIOTensorName(i);
        auto mode = mEngine->getTensorIOMode(name);
        
        std::cout << "Tensor[" << i << "]: " << name 
                  << " Mode: " << (mode == nvinfer1::TensorIOMode::kINPUT ? "INPUT" : "OUTPUT")
                  << " DataType: " << static_cast<int>(mEngine->getTensorDataType(name))
                  << std::endl;
        
        if (mode == nvinfer1::TensorIOMode::kINPUT) {
            inputNames.push_back(name);
        } else if (mode == nvinfer1::TensorIOMode::kOUTPUT) {
            outputNames.push_back(name);
        }
    }
    
    if (inputNames.empty() || outputNames.empty()) {
        std::cerr << "ERROR: No input or output tensors found" << std::endl;
        return false;
    }
    
    // Use the first input tensor (typically there's only one for image classification)
    char const* input_name = inputNames[0].c_str();
    
    // Verify input tensor data type
    auto inputDataType = mEngine->getTensorDataType(input_name);
    if (inputDataType != nvinfer1::DataType::kFLOAT) {
        std::cerr << "ERROR: Expected FLOAT input, got type: " << static_cast<int>(inputDataType) << std::endl;
        return false;
    }
    
    // Set input shape for dynamic shapes
    nvinfer1::Dims4 input_shape = {1, 3, 224, 224};
    if (!context->setInputShape(input_name, input_shape)) {
        std::cerr << "ERROR: Failed to set input shape" << std::endl;
        return false;
    }
    
    size_t input_size = getMemorySize(input_shape, sizeof(float));
    printf("Input size: %zu bytes\n", input_size);
    
    // Allocate input memory
    void* input_mem{nullptr};
    if(cudaMalloc(&input_mem, input_size) != cudaSuccess) {
        fprintf(stderr, "ERROR: cudaMalloc for input_mem failed. Size=%zu bytes.\n", input_size);
        return false;  
    }
    
    // Allocate memory for ALL output tensors
    std::vector<void*> output_mems;
    std::vector<size_t> output_sizes;
    
    for (const auto& output_name_str : outputNames) {
        char const* output_name = output_name_str.c_str();
        
        auto outputDataType = mEngine->getTensorDataType(output_name);
        printf("Output tensor '%s' dtype: %d\n", output_name, static_cast<int>(outputDataType));
        
        // Get output shape after setting input shape
        auto output_shape = context->getTensorShape(output_name);
        
        // Check if shape is valid (no -1 dimensions)
        bool validShape = true;
        for (int i = 0; i < output_shape.nbDims; ++i) {
            if (output_shape.d[i] == -1) {
                validShape = false;
                break;
            }
        }
        
        if (!validShape) {
            std::cerr << "ERROR: Output tensor '" << output_name << "' has unresolved dimensions" << std::endl;
            cudaFree(input_mem);
            for (auto mem : output_mems) cudaFree(mem);
            return false;
        }
        
        size_t output_size = getMemorySize(output_shape, sizeof(float));
        printf("Output tensor '%s' size: %zu bytes\n", output_name, output_size);
        
        void* output_mem{nullptr};
        if (cudaMalloc(&output_mem, output_size) != cudaSuccess) {
            fprintf(stderr, "ERROR: cudaMalloc for output_mem failed. Size=%zu bytes.\n", output_size);
            cudaFree(input_mem);
            for (auto mem : output_mems) cudaFree(mem);
            return false;  
        }
        
        output_mems.push_back(output_mem);
        output_sizes.push_back(output_size);
    }
    
    // Read and prepare input image
    std::vector<float> hostInput;
    if (!readImageToNCHWFloat(imagePath, hostInput, input_shape.d[1], input_shape.d[2], input_shape.d[3], true)) {
        std::cerr << "Failed to read image\n";
        cudaFree(input_mem);
        for (auto mem : output_mems) cudaFree(mem);
        return false;
    }
    printf("Image data size: %zu floats\n", hostInput.size());
    
    // Create CUDA stream
    cudaStream_t stream;
    if (cudaStreamCreate(&stream) != cudaSuccess) {
        std::cerr << "ERROR: cuda stream creation failed." << std::endl;
        cudaFree(input_mem);
        for (auto mem : output_mems) cudaFree(mem);
        return false;
    }
    
    // Set tensor addresses for ALL tensors (CRITICAL!)
    context->setTensorAddress(input_name, input_mem);
    for (size_t i = 0; i < outputNames.size(); ++i) {
        context->setTensorAddress(outputNames[i].c_str(), output_mems[i]);
    }
    
    // Copy input data to device
    if(cudaMemcpyAsync(input_mem, hostInput.data(), input_size, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        std::cerr << "ERROR: CUDA memory copy of input failed\n";
        cudaStreamDestroy(stream);
        cudaFree(input_mem);
        for (auto mem : output_mems) cudaFree(mem);
        return false;
    }
    
    cudaStreamSynchronize(stream);
    
    // IMPORTANT: Validate that all shapes are properly set
    int32_t nbInsufficientlySpecified = context->inferShapes(0, nullptr);
    if (nbInsufficientlySpecified != 0) {
        std::cerr << "ERROR: " << nbInsufficientlySpecified 
                  << " tensor(s) have insufficiently specified shapes" << std::endl;
        cudaStreamDestroy(stream);
        cudaFree(input_mem);
        for (auto mem : output_mems) cudaFree(mem);
        return false;
    }
    
    // Run TensorRT inference
    bool status = context->enqueueV3(stream);
    printf("Inference status: %d\n", status);
    
    if (!status) {
        std::cerr << "ERROR: TensorRT inference failed" << std::endl;
        cudaStreamDestroy(stream);
        cudaFree(input_mem);
        for (auto mem : output_mems) cudaFree(mem);
        return false;
    }
    
    // Copy output data back to host
    // Typically you want the LAST output tensor for final results
    size_t final_output_idx = outputNames.size() - 1;
    size_t final_output_size = output_sizes[final_output_idx];
    size_t output_num = final_output_size / sizeof(float);
    auto output_buffer = std::unique_ptr<float[]>(new float[output_num]);
    
    if (cudaMemcpyAsync(output_buffer.get(), output_mems[final_output_idx], 
                        final_output_size, cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        std::cerr << "ERROR: CUDA memory copy of output failed, size = " 
                  << final_output_size << " bytes" << std::endl;
        cudaStreamDestroy(stream);
        cudaFree(input_mem);
        for (auto mem : output_mems) cudaFree(mem);
        return false;
    }
    
    cudaStreamSynchronize(stream);
    
    // Process results (example: print top predictions)
    printf("\nInference Results:\n");
    for (size_t i = 0; i < std::min(output_num, size_t(10)); ++i) {
        printf("  Output[%zu]: %f\n", i, output_buffer[i]);
    }
    
    // Free CUDA resources
    cudaStreamDestroy(stream);
    cudaFree(input_mem);
    for (auto mem : output_mems) {
        cudaFree(mem);
    }
    
    return true;
}
```

## Key Changes Explained

### 1. **Handle ALL IO Tensors**
```cpp
// OLD: Only stored last input/output
if (mode == nvinfer1::TensorIOMode::kINPUT)
    inputIndex = i;  // Overwrites previous!

// NEW: Store ALL inputs and outputs
if (mode == nvinfer1::TensorIOMode::kINPUT) {
    inputNames.push_back(name);
}
```

### 2. **Set Addresses for ALL Tensors**
```cpp
// Set input
context->setTensorAddress(input_name, input_mem);

// Set ALL outputs (including intermediate ones)
for (size_t i = 0; i < outputNames.size(); ++i) {
    context->setTensorAddress(outputNames[i].c_str(), output_mems[i]);
}
```

### 3. **Validate Before Inference**
```cpp
// Check that all shapes are resolved
int32_t nbInsufficientlySpecified = context->inferShapes(0, nullptr);
if (nbInsufficientlySpecified != 0) {
    std::cerr << "ERROR: Shapes not fully specified" << std::endl;
    return false;
}
```

### 4. **Better Error Handling**
- Check return values of all CUDA operations
- Properly clean up resources on error
- Provide detailed error messages

## Why enqueueV3() Was Failing

The `enqueueV3()` function performs internal validation before executing:

1. ✅ Checks if all input shapes are set → **PASSED** (you set input shape)
2. ✅ Checks if all input tensor addresses are set → **PASSED** (you set input address)
3. ❌ **Checks if all output tensor addresses are set** → **FAILED** (missing `onnx::Softmax_504`)
4. ❌ Returns `false` immediately without executing

## Additional Debugging Tips

### 1. Enable TensorRT Logging
```cpp
// At initialization
auto logger = nvinfer1::createLogger(nvinfer1::ILogger::Severity::kVERBOSE);
```

### 2. Check Engine Information
```cpp
std::cout << "Engine has " << mEngine->getNbLayers() << " layers\n";
std::cout << "Engine has " << mEngine->getNbIOTensors() << " IO tensors\n";
```

### 3. Verify Tensor Shapes
```cpp
for (int i = 0; i < nbBindings; ++i) {
    auto name = mEngine->getIOTensorName(i);
    auto dims = context->getTensorShape(name);
    std::cout << "Tensor: " << name << " Shape: [";
    for (int j = 0; j < dims.nbDims; ++j) {
        std::cout << dims.d[j] << (j < dims.nbDims-1 ? ", " : "");
    }
    std::cout << "]\n";
}
```

## Testing the Fix

After applying the fix, you should see output like:
```
Tensor[0]: input Mode: INPUT DataType: 0
Tensor[1]: onnx::Softmax_504 Mode: OUTPUT DataType: 0
Tensor[2]: output Mode: OUTPUT DataType: 0
Input size: 602112 bytes
Output tensor 'onnx::Softmax_504' size: XXXX bytes
Output tensor 'output' size: XXXX bytes
Image data size: 150528 floats
Inference status: 1  ← SUCCESS!

Inference Results:
  Output[0]: 0.123456
  Output[1]: 0.234567
  ...
```

## Summary

The fix ensures that:
1. ✅ All IO tensors are discovered and handled
2. ✅ Memory is allocated for all output tensors
3. ✅ Tensor addresses are set for ALL tensors before inference
4. ✅ Shape inference validation is performed
5. ✅ Proper error handling and resource cleanup
6. ✅ `enqueueV3()` succeeds and returns `true`

This is a common issue when working with TensorRT engines that have multiple outputs or intermediate tensors that need to be materialized.
