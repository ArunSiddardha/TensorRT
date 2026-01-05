/*
 * Example demonstrating the fix for GitHub Issue #4638
 * 
 * This example shows how the CudaModule class now properly initializes
 * the CUDA context before loading modules, preventing the "illegal address"
 * error that occurred intermittently.
 */

#include "plugin/common/cudaDriverWrapper.h"
#include <cuda_runtime.h>
#include <iostream>

// Example plugin constructor pattern (BEFORE the fix)
// This could fail intermittently with CUDA_ERROR_ILLEGAL_ADDRESS
class PluginBefore
{
public:
    PluginBefore(const char* ptxData)
    {
        int deviceId = 0;
        cudaGetDevice(&deviceId);
        cudaDeviceSynchronize();
        
        // PROBLEM: No CUDA Driver API context initialization
        // This could fail with "illegal address" error
        nvinfer1::CUDADriverWrapper driver;
        CUmodule mod = nullptr;
        CUresult code = driver.cuModuleLoadData(&mod, ptxData);
        
        if (code != CUDA_SUCCESS)
        {
            const char* str = nullptr;
            driver.cuGetErrorString(code, &str);
            std::cerr << "Error Code: " << code
                      << "\n\tMessage: " << (str ? str : "unknown")
                      << std::endl;
        }
    }
};

// Example plugin constructor pattern (AFTER the fix)
// This now works reliably by using the CudaModule RAII wrapper
class PluginAfter
{
public:
    PluginAfter(const char* ptxData)
        : mDriver()
        , mModule(mDriver, ptxData)  // CudaModule handles context initialization
    {
        // SOLUTION: CudaModule constructor ensures CUDA context is initialized
        // before calling cuModuleLoadData
        
        if (!mModule.isValid())
        {
            std::cerr << "Failed to load CUDA module" << std::endl;
        }
        else
        {
            std::cout << "CUDA module loaded successfully" << std::endl;
        }
    }
    
    // Get a function from the loaded module
    CUfunction getFunction(const char* funcName)
    {
        CUfunction func = nullptr;
        if (mModule.isValid())
        {
            mModule.getFunction(&func, funcName);
        }
        return func;
    }

private:
    nvinfer1::CUDADriverWrapper mDriver;
    nvinfer1::CudaModule mModule;
};

// Example showing the context initialization logic
void demonstrateContextInitialization()
{
    std::cout << "=== CUDA Context Initialization Demo ===" << std::endl;
    
    nvinfer1::CUDADriverWrapper driver;
    
    // Step 1: Initialize CUDA Driver API
    CUresult initResult = driver.cuInit(0);
    if (initResult == CUDA_SUCCESS)
    {
        std::cout << "✓ CUDA Driver API initialized" << std::endl;
    }
    else if (initResult == CUDA_ERROR_ALREADY_INITIALIZED)
    {
        std::cout << "✓ CUDA Driver API already initialized" << std::endl;
    }
    else
    {
        std::cout << "✗ CUDA Driver API initialization failed" << std::endl;
        return;
    }
    
    // Step 2: Check if context exists
    CUcontext currentCtx = nullptr;
    CUresult ctxResult = driver.cuCtxGetCurrent(&currentCtx);
    
    if (ctxResult == CUDA_SUCCESS && currentCtx != nullptr)
    {
        std::cout << "✓ CUDA context already exists on this thread" << std::endl;
    }
    else
    {
        std::cout << "⚠ No CUDA context on this thread, creating one..." << std::endl;
        
        // Step 3: Get current device
        int deviceId = 0;
        cudaError_t cudaErr = cudaGetDevice(&deviceId);
        if (cudaErr != cudaSuccess)
        {
            std::cout << "✗ Failed to get current device" << std::endl;
            return;
        }
        std::cout << "✓ Current device: " << deviceId << std::endl;
        
        // Step 4: Retain primary context
        CUcontext primaryCtx = nullptr;
        CUresult retainResult = driver.cuDevicePrimaryCtxRetain(&primaryCtx, deviceId);
        if (retainResult == CUDA_SUCCESS && primaryCtx != nullptr)
        {
            std::cout << "✓ Primary context retained" << std::endl;
            
            // Step 5: Set as current context
            driver.cuCtxSetCurrent(primaryCtx);
            std::cout << "✓ Primary context set as current" << std::endl;
        }
        else
        {
            std::cout << "✗ Failed to retain primary context" << std::endl;
        }
    }
    
    std::cout << "=== Context initialization complete ===" << std::endl;
}

int main()
{
    std::cout << "GitHub Issue #4638 Fix Demonstration\n" << std::endl;
    
    // Demonstrate the context initialization process
    demonstrateContextInitialization();
    
    std::cout << "\nNow the CudaModule class automatically performs this initialization" << std::endl;
    std::cout << "before calling cuModuleLoadData, preventing the 'illegal address' error." << std::endl;
    
    return 0;
}
