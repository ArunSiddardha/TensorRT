# CUDA Context Initialization in TensorRT Plugins

## Issue Description

When using CUDA Driver API functions like `cuModuleLoadData` in TensorRT plugin constructors, you may occasionally encounter errors such as:

- `CUDA_ERROR_ILLEGAL_ADDRESS` (700)
- `CUDA_ERROR_NOT_INITIALIZED` (3)
- `CUDA_ERROR_INVALID_CONTEXT` (201)

These errors occur because the CUDA Driver API requires proper initialization before use.

## Root Cause

The CUDA Driver API has specific initialization requirements:

1. **`cuInit(0)` must be called** before any CUDA Driver API function
2. **A valid CUDA context must exist** on the calling thread when using context-dependent functions like `cuModuleLoadData`

The error is intermittent because:
- Sometimes CUDA is already initialized by other operations (e.g., CUDA Runtime API calls)
- Sometimes the plugin constructor is called before any CUDA initialization
- Race conditions can occur in multi-threaded environments
- Different execution paths may or may not initialize CUDA first

## Solution

### For Plugin Developers

The TensorRT OSS codebase now includes automatic CUDA initialization in the `CUDADriverWrapper` and `CudaModule` classes. When you use these classes, initialization is handled automatically:

```cpp
#include "common/cudaDriverWrapper.h"

// Example: Loading a CUDA module in a plugin
class MyPlugin {
public:
    MyPlugin() {
        nvinfer1::CUDADriverWrapper driver;
        
        // CudaModule constructor automatically ensures CUDA is initialized
        auto module = nvinfer1::makeCudaModule(driver, ptxData);
        
        if (module->isValid()) {
            // Module loaded successfully
            CUfunction kernel;
            module->getFunction(&kernel, "myKernelName");
        }
    }
};
```

### Manual Initialization (Advanced)

If you need to call CUDA Driver API functions directly, use the `ensureCudaInitialized` helper:

```cpp
#include "common/cudaDriverWrapper.h"

nvinfer1::CUDADriverWrapper driver;

// Ensure CUDA is initialized before any Driver API calls
if (!nvinfer1::ensureCudaInitialized(driver)) {
    // Handle initialization failure
    return;
}

// Now safe to use CUDA Driver API
CUmodule module;
CUresult result = driver.cuModuleLoadData(&module, ptxData);
```

## What the Fix Does

The `ensureCudaInitialized` function performs the following steps:

1. **Initialize CUDA Driver API**: Calls `cuInit(0)` if not already initialized
2. **Check for existing context**: Uses `cuCtxGetCurrent` to verify a context exists
3. **Create context if needed**: If no context exists, retains the primary context for the current device using `cuDevicePrimaryCtxRetain`

This ensures that all prerequisites for CUDA Driver API operations are met.

## Best Practices

### 1. Use RAII Wrappers

Always use the `CudaModule` RAII wrapper instead of calling `cuModuleLoadData` directly:

```cpp
// Good: Automatic initialization and cleanup
auto module = nvinfer1::makeCudaModule(driver, ptxData);

// Avoid: Manual module management
CUmodule rawModule;
driver.cuModuleLoadData(&rawModule, ptxData);  // May fail without initialization
```

### 2. Check for Errors

Always verify that module loading succeeded:

```cpp
auto module = nvinfer1::makeCudaModule(driver, ptxData);
if (!module->isValid()) {
    // Handle error - module failed to load
    std::cerr << "Failed to load CUDA module" << std::endl;
    return;
}
```

### 3. Thread Safety

Each thread that uses CUDA Driver API should have its own context or properly manage context switching. The primary context is thread-safe and can be shared across threads.

### 4. Mixing CUDA Runtime and Driver APIs

If your code uses both CUDA Runtime API (e.g., `cudaMalloc`, `cudaMemcpy`) and Driver API:

- CUDA Runtime API automatically initializes the Driver API
- However, explicit initialization is still recommended for robustness
- The `ensureCudaInitialized` function is safe to call even if CUDA is already initialized

## Migration Guide

### Before (Problematic Code)

```cpp
FaPlugin::FaPlugin(std::string asset_prefix) : asset_prefix_(asset_prefix) {
    setPluginNamespace(kTfTrtPluginNamespace);
    cudaGetDevice(&device_id_);
    cudaDeviceSynchronize();

    auto ptx = read_ptx(ptx_path);
    CUmodule mod = nullptr;
    
    // This can fail with CUDA_ERROR_ILLEGAL_ADDRESS
    CUresult code = cuModuleLoadData(&mod, ptx.c_str());
    
    if (code != CUDA_SUCCESS) {
        const char *str;
        cuGetErrorString(code, &str);
        std::cerr << "Error: " << str << std::endl;
    }
}
```

### After (Fixed Code)

```cpp
FaPlugin::FaPlugin(std::string asset_prefix) : asset_prefix_(asset_prefix) {
    setPluginNamespace(kTfTrtPluginNamespace);
    cudaGetDevice(&device_id_);
    cudaDeviceSynchronize();

    auto ptx = read_ptx(ptx_path);
    
    // Use CUDADriverWrapper and CudaModule for automatic initialization
    nvinfer1::CUDADriverWrapper driver;
    auto module = nvinfer1::makeCudaModule(driver, ptx.c_str());
    
    if (!module->isValid()) {
        std::cerr << "Failed to load CUDA module" << std::endl;
        return;
    }
    
    // Module loaded successfully, can now get functions
    CUfunction func;
    module->getFunction(&func, "myKernel");
}
```

## Technical Details

### CUDA Initialization Sequence

1. **Driver API Initialization**: `cuInit(0)` loads the CUDA driver and initializes the Driver API
2. **Context Creation**: A CUDA context is created and associated with a device
3. **Context Activation**: The context is made current on the calling thread
4. **Module Loading**: `cuModuleLoadData` loads PTX/CUBIN into the current context

### Primary Context vs. Explicit Context

- **Primary Context**: Automatically managed by CUDA, one per device, shared across threads
- **Explicit Context**: Manually created with `cuCtxCreate`, requires manual management

The fix uses the primary context because:
- It's automatically managed and cleaned up
- It's compatible with CUDA Runtime API
- It's thread-safe and can be shared
- It's the recommended approach for most applications

### Error Codes

Common error codes you might encounter:

- `CUDA_SUCCESS (0)`: Operation completed successfully
- `CUDA_ERROR_NOT_INITIALIZED (3)`: CUDA driver not initialized
- `CUDA_ERROR_INVALID_CONTEXT (201)`: Invalid or no context on current thread
- `CUDA_ERROR_ILLEGAL_ADDRESS (700)`: Invalid memory access, often due to uninitialized context
- `CUDA_ERROR_ALREADY_INITIALIZED (4)`: `cuInit` called when already initialized (not an error)

## Testing

To verify the fix works correctly:

```bash
# Build the project
mkdir -p build && cd build
cmake .. -DTRT_LIB_DIR=/path/to/tensorrt -DTRT_OUT_DIR=$(pwd)/out
make -j$(nproc)

# Run plugin tests
cd out
./test_plugins  # Or your specific test executable
```

## References

- [CUDA Driver API Documentation](https://docs.nvidia.com/cuda/cuda-driver-api/)
- [CUDA Context Management](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__CTX.html)
- [TensorRT Plugin Development Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#extending)

## Related Issues

- GitHub Issue #4638: cuModuleLoadData occasionally fails with illegal address error

## Contributors

This fix ensures robust CUDA initialization across all TensorRT plugins, preventing intermittent failures in production environments.
