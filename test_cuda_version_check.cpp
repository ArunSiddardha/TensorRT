/*
 * Test program to verify CUDA version compatibility checking
 * 
 * This program tests the enhanced CUDA version checking functionality
 * added to fix issue #4621.
 * 
 * Compile with:
 *   g++ -o test_cuda_version_check test_cuda_version_check.cpp -I./samples/common -lcudart
 * 
 * Run with:
 *   ./test_cuda_version_check
 */

#include <iostream>
#include <cuda_runtime.h>

void printCudaVersionInfo()
{
    std::cout << "=== CUDA Version Compatibility Test ===" << std::endl;
    std::cout << std::endl;
    
    int driverVersion = 0;
    int runtimeVersion = 0;
    
    cudaError_t driverStatus = cudaDriverGetVersion(&driverVersion);
    cudaError_t runtimeStatus = cudaRuntimeGetVersion(&runtimeVersion);
    
    if (driverStatus != cudaSuccess)
    {
        std::cerr << "ERROR: Failed to query CUDA driver version" << std::endl;
        std::cerr << "Error: " << cudaGetErrorString(driverStatus) << std::endl;
        std::cerr << std::endl;
        std::cerr << "This usually indicates:" << std::endl;
        std::cerr << "  1. NVIDIA driver is not properly installed" << std::endl;
        std::cerr << "  2. NVIDIA driver is too old" << std::endl;
        std::cerr << "  3. GPU device is not accessible" << std::endl;
        std::cerr << std::endl;
        std::cerr << "Run 'nvidia-smi' to check driver status" << std::endl;
        return;
    }
    
    if (runtimeStatus != cudaSuccess)
    {
        std::cerr << "ERROR: Failed to query CUDA runtime version" << std::endl;
        std::cerr << "Error: " << cudaGetErrorString(runtimeStatus) << std::endl;
        return;
    }
    
    std::cout << "CUDA Driver Version:  " << driverVersion / 1000 << "." 
              << (driverVersion % 100) / 10 << " (API: " << driverVersion << ")" << std::endl;
    std::cout << "CUDA Runtime Version: " << runtimeVersion / 1000 << "." 
              << (runtimeVersion % 100) / 10 << " (API: " << runtimeVersion << ")" << std::endl;
    std::cout << std::endl;
    
    // Check compatibility
    if (driverVersion < runtimeVersion)
    {
        std::cout << "Status: ❌ INCOMPATIBLE" << std::endl;
        std::cout << std::endl;
        std::cout << "ERROR: CUDA Driver version is insufficient for CUDA Runtime version" << std::endl;
        std::cout << "  Required: Driver >= " << runtimeVersion / 1000 << "." 
                  << (runtimeVersion % 100) / 10 << std::endl;
        std::cout << "  Current:  Driver = " << driverVersion / 1000 << "." 
                  << (driverVersion % 100) / 10 << std::endl;
        std::cout << std::endl;
        std::cout << "Solution: Update your NVIDIA driver to version " 
                  << runtimeVersion / 1000 << "." << (runtimeVersion % 100) / 10 
                  << " or higher" << std::endl;
        std::cout << "Download from: https://www.nvidia.com/Download/index.aspx" << std::endl;
    }
    else if (driverVersion > runtimeVersion)
    {
        std::cout << "Status: ✅ COMPATIBLE" << std::endl;
        std::cout << "Note: Driver is newer than Runtime (backward compatibility supported)" << std::endl;
        std::cout << std::endl;
        std::cout << "Your system configuration:" << std::endl;
        std::cout << "  - Driver supports CUDA " << driverVersion / 1000 << "." 
                  << (driverVersion % 100) / 10 << std::endl;
        std::cout << "  - Runtime requires CUDA " << runtimeVersion / 1000 << "." 
                  << (runtimeVersion % 100) / 10 << std::endl;
        std::cout << "  - This configuration is fully supported" << std::endl;
    }
    else
    {
        std::cout << "Status: ✅ COMPATIBLE" << std::endl;
        std::cout << "Note: Driver and Runtime versions match perfectly" << std::endl;
    }
    std::cout << std::endl;
    
    // Test device access
    int deviceCount = 0;
    cudaError_t deviceStatus = cudaGetDeviceCount(&deviceCount);
    
    if (deviceStatus != cudaSuccess)
    {
        std::cerr << "WARNING: Failed to query CUDA devices" << std::endl;
        std::cerr << "Error: " << cudaGetErrorString(deviceStatus) << std::endl;
        std::cerr << std::endl;
        
        if (deviceStatus == cudaErrorInsufficientDriver)
        {
            std::cerr << "CUDA Error 35 (cudaErrorInsufficientDriver) detected!" << std::endl;
            std::cerr << "Despite version compatibility, device access failed." << std::endl;
            std::cerr << std::endl;
            std::cerr << "Additional troubleshooting:" << std::endl;
            std::cerr << "  1. Verify driver is loaded: lsmod | grep nvidia" << std::endl;
            std::cerr << "  2. Check device permissions: ls -l /dev/nvidia*" << std::endl;
            std::cerr << "  3. Reinstall NVIDIA driver" << std::endl;
            std::cerr << "  4. Check for conflicting CUDA installations" << std::endl;
        }
        return;
    }
    
    std::cout << "Device Access: ✅ SUCCESS" << std::endl;
    std::cout << "Found " << deviceCount << " CUDA device(s)" << std::endl;
    std::cout << std::endl;
    
    // Print device information
    for (int i = 0; i < deviceCount; i++)
    {
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, i);
        
        std::cout << "Device " << i << ": " << prop.name << std::endl;
        std::cout << "  Compute Capability: " << prop.major << "." << prop.minor << std::endl;
        std::cout << "  Total Memory: " << prop.totalGlobalMem / (1024 * 1024) << " MB" << std::endl;
    }
    
    std::cout << std::endl;
    std::cout << "=== Test Completed Successfully ===" << std::endl;
}

int main()
{
    printCudaVersionInfo();
    return 0;
}
