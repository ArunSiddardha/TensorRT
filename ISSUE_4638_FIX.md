# Fix for GitHub Issue #4638: cuModuleLoadData Illegal Address Error

## Problem Description

In TensorRT plugin constructors, `cuModuleLoadData` occasionally fails with an "illegal address" error (CUDA_ERROR_ILLEGAL_ADDRESS). This is an intermittent issue that occurs when the CUDA Driver API context is not properly initialized before attempting to load a CUDA module.

## Root Cause

The issue occurs because:

1. **Missing CUDA Driver API Initialization**: The CUDA Driver API (`cuInit`) was not being called before using driver API functions like `cuModuleLoadData`.

2. **No CUDA Context on Thread**: `cuModuleLoadData` requires a valid CUDA context to be present on the calling thread. While the CUDA Runtime API (e.g., `cudaGetDevice`, `cudaDeviceSynchronize`) may create an implicit context, this is not guaranteed to be accessible to the CUDA Driver API functions.

3. **Race Condition**: In multi-threaded environments or when plugins are constructed in different orders, the context initialization state can vary, leading to intermittent failures.

## Solution

The fix adds proper CUDA context initialization to the `CudaModule` class in `cudaDriverWrapper.h`:

### Changes Made

1. **Added CUDA Driver API Functions** to `CUDADriverWrapper` class:
   - `cuInit()` - Initialize CUDA Driver API
   - `cuCtxGetCurrent()` - Check if a context exists on the current thread
   - `cuCtxSetCurrent()` - Set the current context
   - `cuDevicePrimaryCtxRetain()` - Get the primary context for a device

2. **Added Context Initialization Helper** (`ensureCudaContext`):
   - Initializes CUDA Driver API if not already done
   - Checks if a context exists on the current thread
   - If no context exists, obtains and sets the primary context for the current device

3. **Updated CudaModule Constructor**:
   - Calls `ensureCudaContext()` before `cuModuleLoadData()`
   - Ensures proper initialization order

### Implementation Details

```cpp
// In CudaModule constructor
CudaModule(CUDADriverWrapper const& driverWrapper, void const* image)
    : mModule(nullptr)
    , mDriverWrapper(&driverWrapper)
    , mLoadResult(CUDA_ERROR_NOT_INITIALIZED)
{
    // Ensure CUDA context is initialized before loading module
    ensureCudaContext(driverWrapper);
    mLoadResult = mDriverWrapper->cuModuleLoadData(&mModule, image);
}
```

The `ensureCudaContext()` helper function:
1. Calls `cuInit(0)` to initialize the CUDA Driver API
2. Checks if a context already exists using `cuCtxGetCurrent()`
3. If no context exists, obtains the primary context for the current device using `cuDevicePrimaryCtxRetain()`
4. Sets the primary context as current using `cuCtxSetCurrent()`

## Benefits

1. **Eliminates Intermittent Failures**: Ensures consistent CUDA context initialization
2. **Thread-Safe**: Each thread gets its own context or reuses an existing one
3. **Backward Compatible**: Does not affect existing functionality when context is already initialized
4. **Minimal Overhead**: Context initialization is only performed when necessary

## Testing Recommendations

1. Test plugin construction in multi-threaded environments
2. Test with multiple plugins being constructed simultaneously
3. Test with different CUDA device configurations
4. Verify no performance regression in normal operation

## Related CUDA Documentation

- [CUDA Driver API Context Management](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__CTX.html)
- [Primary Context Management](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__PRIMARY__CTX.html)
- [Module Management](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MODULE.html)

## Files Modified

1. `plugin/common/cudaDriverWrapper.h` - Added context initialization functions and helper
2. `plugin/common/cudaDriverWrapper.cpp` - Implemented new CUDA Driver API wrapper functions
