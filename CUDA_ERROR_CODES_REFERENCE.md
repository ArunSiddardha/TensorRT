# CUDA Error Codes Reference

This document provides reference information for CUDA error codes relevant to the Issue #4638 fix.

## Error Codes Used in the Fix

### CUDA_SUCCESS (0)
- **Description**: No errors
- **Usage**: Indicates successful completion of CUDA operation
- **In Fix**: Used to verify successful initialization and context operations

### CUDA_ERROR_NOT_INITIALIZED (3)
- **Description**: CUDA driver not initialized
- **Usage**: Returned when CUDA Driver API functions are called before `cuInit()`
- **In Fix**: Set as default error state; checked to ensure initialization

### CUDA_ERROR_ALREADY_INITIALIZED (4)
- **Description**: CUDA driver already initialized
- **Usage**: Returned by `cuInit()` if called when already initialized
- **In Fix**: Treated as success (not an error) since initialization is idempotent

### CUDA_ERROR_INVALID_CONTEXT (201)
- **Description**: Invalid or no context on current thread
- **Usage**: Returned when context-dependent operations are called without a valid context
- **In Fix**: Prevented by ensuring context exists before module loading

### CUDA_ERROR_ILLEGAL_ADDRESS (700)
- **Description**: Illegal memory access
- **Usage**: Can occur when CUDA operations are performed without proper initialization
- **In Fix**: This is the error we're preventing by ensuring proper initialization

## CUDA Initialization Error Handling

### Success Cases
```cpp
CUresult result = cuInit(0);
if (result == CUDA_SUCCESS || result == CUDA_ERROR_ALREADY_INITIALIZED) {
    // Initialization successful (or already done)
}
```

### Error Cases
Any other error code indicates a problem:
- Driver installation issues
- Permission problems
- Hardware incompatibility
- System configuration errors

## Context-Related Errors

### No Context Available
```cpp
CUcontext ctx = nullptr;
cuCtxGetCurrent(&ctx);
if (ctx == nullptr) {
    // No context on current thread - need to create/retain one
}
```

### Context Creation
```cpp
CUcontext primaryCtx = nullptr;
CUresult result = cuDevicePrimaryCtxRetain(&primaryCtx, deviceId);
if (result == CUDA_SUCCESS) {
    // Primary context retained successfully
}
```

## Error Reporting in the Fix

The `ensureCudaInitialized()` function handles errors as follows:

1. **Initialization Errors**: Reports via `fprintf(stderr, "CUDA Initialization Error: %s\n", msg)`
2. **Context Check Errors**: Reports via `fprintf(stderr, "CUDA Context Check Error: %s\n", msg)`
3. **Device Query Errors**: Reports via `fprintf(stderr, "CUDA Get Device Error: %s\n", cudaGetErrorString(cudaErr))`
4. **Context Retain Errors**: Reports via `fprintf(stderr, "CUDA Primary Context Retain Error: %s\n", msg)`

All errors return `false` to indicate failure, preventing subsequent operations that would crash.

## Best Practices

### Always Check Return Values
```cpp
CUresult result = cuModuleLoadData(&module, data);
if (result != CUDA_SUCCESS) {
    const char* errorName;
    cuGetErrorName(result, &errorName);
    // Handle error
}
```

### Use Error Name and String
```cpp
const char* errorName;
const char* errorString;
cuGetErrorName(result, &errorName);
cuGetErrorString(result, &errorString);
fprintf(stderr, "CUDA Error: %s - %s\n", errorName, errorString);
```

### Idempotent Initialization
```cpp
// Safe to call multiple times
CUresult result = cuInit(0);
if (result != CUDA_SUCCESS && result != CUDA_ERROR_ALREADY_INITIALIZED) {
    // Real error occurred
}
```

## References

- [CUDA Driver API Error Codes](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TYPES.html#group__CUDA__TYPES_1gc6c391505e117393cc2558fff6bfc2e9)
- [CUDA Error Handling Best Practices](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#error-handling)

## Notes

- Error codes are defined in `cuda.h` from the NVIDIA CUDA SDK
- Error codes are consistent across CUDA versions
- Always use symbolic names (e.g., `CUDA_SUCCESS`) rather than numeric values
- The fix handles all common initialization scenarios robustly
