# Solution for GitHub Issue #4649: enqueueV3() Returns False

## Problem Analysis

The `enqueueV3()` call is returning `false`, indicating that TensorRT failed to enqueue the inference kernels. Based on analysis of the provided code and TensorRT documentation, there are **several critical issues**:

### Root Causes Identified:

1. **Multiple Output Tensors Not Handled**: The engine has 3 IO tensors:
   - `input` (INPUT)
   - `onnx::Softmax_504` (OUTPUT)
   - `output` (OUTPUT)
   
   The code only sets tensor addresses for ONE input and ONE output, but there are **TWO outputs** that need memory addresses set.

2. **Missing `allInputDimensionsSpecified()` Check**: Before calling `enqueueV3()`, you must verify that all dynamic input dimensions have been properly specified.

3. **Incorrect Tensor Iteration Logic**: The code uses indices (`inputIndex`, `outputIndex`) but should iterate through ALL tensors and handle each one appropriately.

4. **Missing Error Checking**: No validation that `setTensorAddress()` calls succeeded.

5. **Potential Memory Alignment Issues**: TensorRT requires 256-byte alignment for tensor addresses, but this isn't verified.

## Detailed Solution

Here's the corrected implementation:

```cpp
bool MyTensorRT::infer(const std::string& imagePath)
{
    if (!mEngine) {
        std::cerr << "ERROR: Engine is null" << std::endl;
        return false;
    }

    auto context = std::unique_ptr<nvinfer1::IExecutionContext>(mEngine->createExecutionContext());
    if(!context) {
        std::cerr << "ERROR: Failed to create execution context" << std::endl;
        return false;
    }

    // Get all IO tensors
    int nbBindings = mEngine->getNbIOTensors();
    std::cout << "Total IO tensors: " << nbBindings << std::endl;
    
    // Store tensor information
    struct TensorInfo {
        std::string name;
        nvinfer1::TensorIOMode mode;
        nvinfer1::Dims dims;
        nvinfer1::DataType dtype;
        size_t size;
        void* deviceMem;
    };
    
    std::vector<TensorInfo> tensors;
    std::string inputTensorName;
    
    // Iterate through all tensors and collect information
    for (int i = 0; i < nbBindings; ++i) {
        TensorInfo info;
        info.name = mEngine->getIOTensorName(i);
        info.mode = mEngine->getTensorIOMode(info.name.c_str());
        info.dtype = mEngine->getTensorDataType(info.name.c_str());
        
        std::cout << "Tensor[" << i << "]: " << info.name 
                  << " | Mode: " << (info.mode == nvinfer1::TensorIOMode::kINPUT ? "INPUT" : "OUTPUT")
                  << " | DataType: " << static_cast<int>(info.dtype) << std::endl;
        
        tensors.push_back(info);
        
        if (info.mode == nvinfer1::TensorIOMode::kINPUT) {
            inputTensorName = info.name;
        }
    }
    
    if (inputTensorName.empty()) {
        std::cerr << "ERROR: No input tensor found" << std::endl;
        return false;
    }
    
    // Set input shape for dynamic dimensions
    nvinfer1::Dims4 input_shape = {1, 3, 224, 224};
    if (!context->setInputShape(inputTensorName.c_str(), input_shape)) {
        std::cerr << "ERROR: Failed to set input shape for " << inputTensorName << std::endl;
        return false;
    }
    
    // CRITICAL: Check if all input dimensions are specified
    if (!context->allInputDimensionsSpecified()) {
        std::cerr << "ERROR: Not all input dimensions are specified" << std::endl;
        return false;
    }
    
    // Now get the actual dimensions after setting input shape
    for (auto& tensor : tensors) {
        if (tensor.mode == nvinfer1::TensorIOMode::kINPUT) {
            tensor.dims = input_shape;
        } else {
            // For outputs, get the inferred shape
            tensor.dims = context->getTensorShape(tensor.name.c_str());
        }
        
        // Calculate size
        tensor.size = 1;
        for (int j = 0; j < tensor.dims.nbDims; ++j) {
            if (tensor.dims.d[j] <= 0) {
                std::cerr << "ERROR: Invalid dimension for tensor " << tensor.name 
                          << " at index " << j << ": " << tensor.dims.d[j] << std::endl;
                return false;
            }
            tensor.size *= tensor.dims.d[j];
        }
        
        // Multiply by data type size
        size_t dtypeSize = 0;
        switch(tensor.dtype) {
            case nvinfer1::DataType::kFLOAT: dtypeSize = sizeof(float); break;
            case nvinfer1::DataType::kHALF: dtypeSize = sizeof(uint16_t); break;
            case nvinfer1::DataType::kINT8: dtypeSize = sizeof(int8_t); break;
            case nvinfer1::DataType::kINT32: dtypeSize = sizeof(int32_t); break;
            case nvinfer1::DataType::kBOOL: dtypeSize = sizeof(bool); break;
            default:
                std::cerr << "ERROR: Unsupported data type for tensor " << tensor.name << std::endl;
                return false;
        }
        tensor.size *= dtypeSize;
        
        std::cout << "Tensor " << tensor.name << " size: " << tensor.size << " bytes" << std::endl;
    }
    
    // Allocate device memory for ALL tensors
    for (auto& tensor : tensors) {
        if (cudaMalloc(&tensor.deviceMem, tensor.size) != cudaSuccess) {
            std::cerr << "ERROR: cudaMalloc failed for tensor " << tensor.name 
                      << ", size=" << tensor.size << " bytes" << std::endl;
            // Clean up previously allocated memory
            for (auto& t : tensors) {
                if (t.deviceMem != nullptr) {
                    cudaFree(t.deviceMem);
                }
            }
            return false;
        }
        std::cout << "Allocated " << tensor.size << " bytes for " << tensor.name << std::endl;
    }
    
    // Create CUDA stream
    cudaStream_t stream;
    if (cudaStreamCreate(&stream) != cudaSuccess) {
        std::cerr << "ERROR: cuda stream creation failed" << std::endl;
        for (auto& tensor : tensors) {
            cudaFree(tensor.deviceMem);
        }
        return false;
    }
    
    // Set tensor addresses for ALL tensors
    for (const auto& tensor : tensors) {
        if (!context->setTensorAddress(tensor.name.c_str(), tensor.deviceMem)) {
            std::cerr << "ERROR: Failed to set tensor address for " << tensor.name << std::endl;
            cudaStreamDestroy(stream);
            for (auto& t : tensors) {
                cudaFree(t.deviceMem);
            }
            return false;
        }
        std::cout << "Set tensor address for " << tensor.name << std::endl;
    }
    
    // Load and copy input data
    std::vector<float> hostInput;
    if (!readImageToNCHWFloat(imagePath, hostInput, input_shape.d[1], 
                               input_shape.d[2], input_shape.d[3], true)) {
        std::cerr << "ERROR: Failed to read image" << std::endl;
        cudaStreamDestroy(stream);
        for (auto& tensor : tensors) {
            cudaFree(tensor.deviceMem);
        }
        return false;
    }
    
    // Find input tensor and copy data
    for (const auto& tensor : tensors) {
        if (tensor.mode == nvinfer1::TensorIOMode::kINPUT) {
            if (hostInput.size() * sizeof(float) != tensor.size) {
                std::cerr << "ERROR: Input size mismatch. Expected " << tensor.size 
                          << " bytes, got " << (hostInput.size() * sizeof(float)) << " bytes" << std::endl;
                cudaStreamDestroy(stream);
                for (auto& t : tensors) {
                    cudaFree(t.deviceMem);
                }
                return false;
            }
            
            if (cudaMemcpyAsync(tensor.deviceMem, hostInput.data(), tensor.size, 
                               cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                std::cerr << "ERROR: CUDA memory copy of input failed" << std::endl;
                cudaStreamDestroy(stream);
                for (auto& t : tensors) {
                    cudaFree(t.deviceMem);
                }
                return false;
            }
            std::cout << "Copied input data to device" << std::endl;
            break;
        }
    }
    
    // Synchronize before inference
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        std::cerr << "ERROR: CUDA stream synchronization failed before inference" << std::endl;
        cudaStreamDestroy(stream);
        for (auto& tensor : tensors) {
            cudaFree(tensor.deviceMem);
        }
        return false;
    }
    
    // Run TensorRT inference
    std::cout << "Calling enqueueV3..." << std::endl;
    bool status = context->enqueueV3(stream);
    
    if (!status) {
        std::cerr << "ERROR: TensorRT inference failed (enqueueV3 returned false)" << std::endl;
        std::cerr << "Possible reasons:" << std::endl;
        std::cerr << "  1. Not all tensor addresses were set correctly" << std::endl;
        std::cerr << "  2. Input dimensions don't match engine expectations" << std::endl;
        std::cerr << "  3. Memory alignment issues (requires 256-byte alignment)" << std::endl;
        std::cerr << "  4. CUDA errors occurred during kernel launch" << std::endl;
        
        // Check for CUDA errors
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            std::cerr << "  CUDA Error: " << cudaGetErrorString(err) << std::endl;
        }
        
        cudaStreamDestroy(stream);
        for (auto& tensor : tensors) {
            cudaFree(tensor.deviceMem);
        }
        return false;
    }
    
    std::cout << "enqueueV3 succeeded!" << std::endl;
    
    // Synchronize after inference
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        std::cerr << "ERROR: CUDA stream synchronization failed after inference" << std::endl;
        cudaStreamDestroy(stream);
        for (auto& tensor : tensors) {
            cudaFree(tensor.deviceMem);
        }
        return false;
    }
    
    // Copy ALL output tensors back to host
    for (const auto& tensor : tensors) {
        if (tensor.mode == nvinfer1::TensorIOMode::kOUTPUT) {
            size_t output_num = tensor.size / sizeof(float);
            auto output_buffer = std::unique_ptr<float[]>(new float[output_num]);
            
            if (cudaMemcpyAsync(output_buffer.get(), tensor.deviceMem, tensor.size, 
                               cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                std::cerr << "ERROR: CUDA memory copy of output " << tensor.name 
                          << " failed" << std::endl;
                cudaStreamDestroy(stream);
                for (auto& t : tensors) {
                    cudaFree(t.deviceMem);
                }
                return false;
            }
            
            std::cout << "Copied output " << tensor.name << " to host" << std::endl;
            
            // Print first few values for debugging
            std::cout << "First 10 values of " << tensor.name << ": ";
            for (size_t i = 0; i < std::min(size_t(10), output_num); ++i) {
                std::cout << output_buffer[i] << " ";
            }
            std::cout << std::endl;
        }
    }
    
    // Final synchronization
    cudaStreamSynchronize(stream);
    
    // Clean up
    cudaStreamDestroy(stream);
    for (auto& tensor : tensors) {
        cudaFree(tensor.deviceMem);
    }
    
    std::cout << "Inference completed successfully!" << std::endl;
    return true;
}
```

## Key Changes Made:

1. **Handle ALL IO Tensors**: The code now iterates through all tensors and allocates memory for each one, including multiple outputs.

2. **Added `allInputDimensionsSpecified()` Check**: This critical check ensures all dynamic dimensions are set before calling `enqueueV3()`.

3. **Proper Error Handling**: Every CUDA call and TensorRT API call is checked for errors with detailed error messages.

4. **Set Addresses for ALL Tensors**: The code now calls `setTensorAddress()` for every tensor (input and all outputs).

5. **Better Debugging Output**: Added comprehensive logging to help identify issues.

6. **Memory Cleanup**: Proper cleanup of all allocated resources in error cases.

7. **Dimension Validation**: Checks that all dimensions are positive before calculating sizes.

## Additional Debugging Tips:

### 1. Enable TensorRT Logging
```cpp
// At the start of your program
auto logger = nvinfer1::createInferLogger(nvinfer1::ILogger::Severity::kVERBOSE);
```

### 2. Check CUDA Errors
```cpp
// After enqueueV3 fails
cudaError_t err = cudaGetLastError();
if (err != cudaSuccess) {
    std::cerr << "CUDA Error: " << cudaGetErrorString(err) << std::endl;
}
```

### 3. Verify Engine Build
Make sure your engine was built correctly:
```cpp
// When building the engine
config->setFlag(nvinfer1::BuilderFlag::kDEBUG);
```

### 4. Check Optimization Profiles
If using dynamic shapes, ensure you've set an optimization profile:
```cpp
// Before inference
context->setOptimizationProfileAsync(0, stream);
```

### 5. Verify Memory Alignment
TensorRT requires 256-byte alignment:
```cpp
// Use cudaMalloc which provides proper alignment
// Or if using custom allocators:
void* aligned_ptr;
cudaMalloc(&aligned_ptr, size); // Automatically aligned
```

## Common Causes of enqueueV3() Failure:

1. ❌ **Not all tensor addresses set** - Must set addresses for ALL inputs and outputs
2. ❌ **Missing output tensors** - Your model has 2 outputs, both need memory
3. ❌ **Dynamic dimensions not specified** - Must call `setInputShape()` and verify with `allInputDimensionsSpecified()`
4. ❌ **Wrong tensor names** - Use exact names from `getIOTensorName()`
5. ❌ **Memory alignment issues** - Use `cudaMalloc()` for proper alignment
6. ❌ **CUDA errors** - Check with `cudaGetLastError()`
7. ❌ **Invalid dimensions** - Negative or zero dimensions in shape

## Testing the Fix:

After implementing these changes, you should see output like:
```
Total IO tensors: 3
Tensor[0]: input | Mode: INPUT | DataType: 0
Tensor[1]: onnx::Softmax_504 | Mode: OUTPUT | DataType: 0
Tensor[2]: output | Mode: OUTPUT | DataType: 0
Allocated memory for all tensors...
Set tensor address for input
Set tensor address for onnx::Softmax_504
Set tensor address for output
Calling enqueueV3...
enqueueV3 succeeded!
Inference completed successfully!
```

## References:

- TensorRT Documentation: [IExecutionContext::enqueueV3()](https://docs.nvidia.com/deeplearning/tensorrt/api/c_api/classnvinfer1_1_1_i_execution_context.html)
- Sample code: `/vercel/sandbox/samples/common/sampleInference.cpp`
- BERT inference example: `/vercel/sandbox/demo/BERT/infer_c/bert_infer.h`
