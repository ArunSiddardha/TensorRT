/*
 * Fixed Implementation for GitHub Issue #4649
 * 
 * This file demonstrates the correct way to handle TensorRT inference
 * with multiple output tensors using enqueueV3().
 * 
 * Key fixes:
 * 1. Handle ALL IO tensors (not just first input/output)
 * 2. Allocate memory for ALL output tensors
 * 3. Set tensor addresses for ALL tensors
 * 4. Validate shapes before inference using inferShapes()
 * 5. Proper error handling and resource cleanup
 */

#include <NvInfer.h>
#include <cuda_runtime.h>
#include <iostream>
#include <memory>
#include <vector>
#include <string>
#include <algorithm>

// Helper function to calculate memory size from dimensions
size_t getMemorySize(const nvinfer1::Dims& dims, size_t elementSize)
{
    size_t size = elementSize;
    for (int i = 0; i < dims.nbDims; ++i) {
        size *= dims.d[i];
    }
    return size;
}

// Placeholder for image reading function
// Replace with your actual implementation
bool readImageToNCHWFloat(const std::string& imagePath, std::vector<float>& output,
                          int channels, int height, int width, bool normalize)
{
    // Your image reading implementation here
    // This is just a placeholder
    output.resize(channels * height * width);
    std::fill(output.begin(), output.end(), 0.5f);
    return true;
}

class MyTensorRT
{
public:
    MyTensorRT() : mEngine(nullptr) {}
    
    // Load engine from file (implement this based on your needs)
    bool loadEngine(const std::string& enginePath);
    
    // Fixed inference function
    bool infer(const std::string& imagePath);
    
private:
    nvinfer1::ICudaEngine* mEngine;
};

bool MyTensorRT::infer(const std::string& imagePath)
{
    if (!mEngine) {
        std::cerr << "ERROR: Engine is null" << std::endl;
        return false;
    }

    // Create execution context
    auto context = std::unique_ptr<nvinfer1::IExecutionContext>(mEngine->createExecutionContext());
    if(!context) {
        std::cerr << "ERROR: Failed to create execution context" << std::endl;
        return false;
    }

    int nbBindings = mEngine->getNbIOTensors(); 
    std::cout << "Total IO tensors: " << nbBindings << std::endl;
    
    // Store all input and output tensor names
    std::vector<std::string> inputNames;
    std::vector<std::string> outputNames;
    
    // Iterate through all IO tensors and categorize them
    for (int i = 0; i < nbBindings; ++i) {
        auto name = mEngine->getIOTensorName(i);
        auto mode = mEngine->getTensorIOMode(name);
        auto dataType = mEngine->getTensorDataType(name);
        
        std::cout << "Tensor[" << i << "]: " << name 
                  << " | Mode: " << (mode == nvinfer1::TensorIOMode::kINPUT ? "INPUT" : "OUTPUT")
                  << " | DataType: " << static_cast<int>(dataType)
                  << std::endl;
        
        if (mode == nvinfer1::TensorIOMode::kINPUT) {
            inputNames.push_back(name);
        } else if (mode == nvinfer1::TensorIOMode::kOUTPUT) {
            outputNames.push_back(name);
        }
    }
    
    // Validate that we have at least one input and one output
    if (inputNames.empty()) {
        std::cerr << "ERROR: No input tensors found" << std::endl;
        return false;
    }
    
    if (outputNames.empty()) {
        std::cerr << "ERROR: No output tensors found" << std::endl;
        return false;
    }
    
    std::cout << "Found " << inputNames.size() << " input(s) and " 
              << outputNames.size() << " output(s)" << std::endl;
    
    // ========================================================================
    // STEP 1: Configure Input Tensor
    // ========================================================================
    
    // Use the first input tensor (typically there's only one for image classification)
    char const* input_name = inputNames[0].c_str();
    
    // Verify input tensor data type
    auto inputDataType = mEngine->getTensorDataType(input_name);
    if (inputDataType != nvinfer1::DataType::kFLOAT) {
        std::cerr << "ERROR: Expected FLOAT input, got type: " 
                  << static_cast<int>(inputDataType) << std::endl;
        return false;
    }
    
    // Set input shape for dynamic shapes (adjust dimensions as needed)
    nvinfer1::Dims4 input_shape = {1, 3, 224, 224};
    if (!context->setInputShape(input_name, input_shape)) {
        std::cerr << "ERROR: Failed to set input shape for '" << input_name << "'" << std::endl;
        return false;
    }
    
    size_t input_size = getMemorySize(input_shape, sizeof(float));
    std::cout << "Input '" << input_name << "' size: " << input_size << " bytes" << std::endl;
    
    // Allocate input memory on GPU
    void* input_mem{nullptr};
    if(cudaMalloc(&input_mem, input_size) != cudaSuccess) {
        std::cerr << "ERROR: cudaMalloc for input_mem failed. Size=" << input_size << " bytes" << std::endl;
        return false;  
    }
    
    // ========================================================================
    // STEP 2: Configure ALL Output Tensors (CRITICAL FIX!)
    // ========================================================================
    
    std::vector<void*> output_mems;
    std::vector<size_t> output_sizes;
    
    for (const auto& output_name_str : outputNames) {
        char const* output_name = output_name_str.c_str();
        
        auto outputDataType = mEngine->getTensorDataType(output_name);
        std::cout << "Output tensor '" << output_name << "' dtype: " 
                  << static_cast<int>(outputDataType) << std::endl;
        
        // Get output shape after setting input shape
        auto output_shape = context->getTensorShape(output_name);
        
        // Check if shape is valid (no -1 dimensions)
        bool validShape = true;
        std::cout << "Output tensor '" << output_name << "' shape: [";
        for (int i = 0; i < output_shape.nbDims; ++i) {
            std::cout << output_shape.d[i];
            if (i < output_shape.nbDims - 1) std::cout << ", ";
            if (output_shape.d[i] == -1) {
                validShape = false;
            }
        }
        std::cout << "]" << std::endl;
        
        if (!validShape) {
            std::cerr << "ERROR: Output tensor '" << output_name 
                      << "' has unresolved dimensions (-1)" << std::endl;
            cudaFree(input_mem);
            for (auto mem : output_mems) cudaFree(mem);
            return false;
        }
        
        // Calculate output size based on data type
        size_t elementSize = sizeof(float); // Adjust if using different data types
        size_t output_size = getMemorySize(output_shape, elementSize);
        std::cout << "Output tensor '" << output_name << "' size: " 
                  << output_size << " bytes" << std::endl;
        
        // Allocate output memory on GPU
        void* output_mem{nullptr};
        if (cudaMalloc(&output_mem, output_size) != cudaSuccess) {
            std::cerr << "ERROR: cudaMalloc for output_mem failed. Size=" 
                      << output_size << " bytes" << std::endl;
            cudaFree(input_mem);
            for (auto mem : output_mems) cudaFree(mem);
            return false;  
        }
        
        output_mems.push_back(output_mem);
        output_sizes.push_back(output_size);
    }
    
    // ========================================================================
    // STEP 3: Prepare Input Data
    // ========================================================================
    
    std::vector<float> hostInput;
    if (!readImageToNCHWFloat(imagePath, hostInput, 
                              input_shape.d[1], input_shape.d[2], input_shape.d[3], true)) {
        std::cerr << "ERROR: Failed to read image from '" << imagePath << "'" << std::endl;
        cudaFree(input_mem);
        for (auto mem : output_mems) cudaFree(mem);
        return false;
    }
    
    std::cout << "Image data loaded: " << hostInput.size() << " floats" << std::endl;
    
    // Verify input size matches
    if (hostInput.size() * sizeof(float) != input_size) {
        std::cerr << "ERROR: Input data size mismatch. Expected " << input_size 
                  << " bytes, got " << (hostInput.size() * sizeof(float)) << " bytes" << std::endl;
        cudaFree(input_mem);
        for (auto mem : output_mems) cudaFree(mem);
        return false;
    }
    
    // ========================================================================
    // STEP 4: Create CUDA Stream
    // ========================================================================
    
    cudaStream_t stream;
    if (cudaStreamCreate(&stream) != cudaSuccess) {
        std::cerr << "ERROR: CUDA stream creation failed" << std::endl;
        cudaFree(input_mem);
        for (auto mem : output_mems) cudaFree(mem);
        return false;
    }
    
    // ========================================================================
    // STEP 5: Set Tensor Addresses for ALL Tensors (CRITICAL!)
    // ========================================================================
    
    std::cout << "\nSetting tensor addresses..." << std::endl;
    
    // Set input tensor address
    context->setTensorAddress(input_name, input_mem);
    std::cout << "  Set address for input: " << input_name << std::endl;
    
    // Set ALL output tensor addresses
    for (size_t i = 0; i < outputNames.size(); ++i) {
        context->setTensorAddress(outputNames[i].c_str(), output_mems[i]);
        std::cout << "  Set address for output: " << outputNames[i] << std::endl;
    }
    
    // ========================================================================
    // STEP 6: Copy Input Data to Device
    // ========================================================================
    
    if(cudaMemcpyAsync(input_mem, hostInput.data(), input_size, 
                       cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        std::cerr << "ERROR: CUDA memory copy of input failed" << std::endl;
        cudaStreamDestroy(stream);
        cudaFree(input_mem);
        for (auto mem : output_mems) cudaFree(mem);
        return false;
    }
    
    cudaStreamSynchronize(stream);
    std::cout << "Input data copied to device" << std::endl;
    
    // ========================================================================
    // STEP 7: Validate Shapes (IMPORTANT!)
    // ========================================================================
    
    std::cout << "\nValidating tensor shapes..." << std::endl;
    int32_t nbInsufficientlySpecified = context->inferShapes(0, nullptr);
    
    if (nbInsufficientlySpecified > 0) {
        std::cerr << "ERROR: " << nbInsufficientlySpecified 
                  << " tensor(s) have insufficiently specified shapes" << std::endl;
        
        // Get names of problematic tensors
        std::vector<char const*> tensorNames(nbInsufficientlySpecified);
        context->inferShapes(nbInsufficientlySpecified, tensorNames.data());
        
        std::cerr << "Insufficiently specified tensors:" << std::endl;
        for (int32_t i = 0; i < nbInsufficientlySpecified; ++i) {
            std::cerr << "  - " << tensorNames[i] << std::endl;
        }
        
        cudaStreamDestroy(stream);
        cudaFree(input_mem);
        for (auto mem : output_mems) cudaFree(mem);
        return false;
    } else if (nbInsufficientlySpecified < 0) {
        std::cerr << "ERROR: inferShapes() returned error code: " 
                  << nbInsufficientlySpecified << std::endl;
        cudaStreamDestroy(stream);
        cudaFree(input_mem);
        for (auto mem : output_mems) cudaFree(mem);
        return false;
    }
    
    std::cout << "All tensor shapes are properly specified ✓" << std::endl;
    
    // ========================================================================
    // STEP 8: Run Inference
    // ========================================================================
    
    std::cout << "\nRunning inference..." << std::endl;
    bool status = context->enqueueV3(stream);
    
    std::cout << "Inference status: " << (status ? "SUCCESS ✓" : "FAILED ✗") << std::endl;
    
    if (!status) {
        std::cerr << "ERROR: TensorRT inference failed (enqueueV3 returned false)" << std::endl;
        cudaStreamDestroy(stream);
        cudaFree(input_mem);
        for (auto mem : output_mems) cudaFree(mem);
        return false;
    }
    
    // ========================================================================
    // STEP 9: Copy Output Data Back to Host
    // ========================================================================
    
    // Typically you want the LAST output tensor for final results
    // Adjust this based on your model's output structure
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
    std::cout << "Output data copied to host" << std::endl;
    
    // ========================================================================
    // STEP 10: Process Results
    // ========================================================================
    
    std::cout << "\n=== Inference Results ===" << std::endl;
    std::cout << "Output tensor: " << outputNames[final_output_idx] << std::endl;
    std::cout << "Number of elements: " << output_num << std::endl;
    
    // Print first 10 values (or all if less than 10)
    size_t num_to_print = std::min(output_num, size_t(10));
    std::cout << "\nFirst " << num_to_print << " output values:" << std::endl;
    for (size_t i = 0; i < num_to_print; ++i) {
        std::cout << "  Output[" << i << "]: " << output_buffer[i] << std::endl;
    }
    
    // Find max value and its index (for classification tasks)
    if (output_num > 0) {
        float max_val = output_buffer[0];
        size_t max_idx = 0;
        for (size_t i = 1; i < output_num; ++i) {
            if (output_buffer[i] > max_val) {
                max_val = output_buffer[i];
                max_idx = i;
            }
        }
        std::cout << "\nPredicted class: " << max_idx << " (confidence: " << max_val << ")" << std::endl;
    }
    
    // ========================================================================
    // STEP 11: Cleanup
    // ========================================================================
    
    cudaStreamDestroy(stream);
    cudaFree(input_mem);
    for (auto mem : output_mems) {
        cudaFree(mem);
    }
    
    std::cout << "\n=== Inference completed successfully ===" << std::endl;
    return true;
}

// Example usage
int main(int argc, char** argv)
{
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " <engine_file> <image_file>" << std::endl;
        return 1;
    }
    
    std::string enginePath = argv[1];
    std::string imagePath = argv[2];
    
    MyTensorRT trt;
    
    // Load engine (implement loadEngine() based on your needs)
    // if (!trt.loadEngine(enginePath)) {
    //     std::cerr << "Failed to load engine" << std::endl;
    //     return 1;
    // }
    
    // Run inference
    if (!trt.infer(imagePath)) {
        std::cerr << "Inference failed" << std::endl;
        return 1;
    }
    
    return 0;
}
