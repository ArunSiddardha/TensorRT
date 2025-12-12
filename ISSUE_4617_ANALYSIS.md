# GitHub Issue #4617 Analysis: TensorRT 10.1x Crash with Dynamic Library Loading

## Problem Description

When TensorRT is used by a dynamic library that is loaded using `dlopen()`, there is a crash when the program finishes. This is caused by TensorRT doing `dlclose()` on `libnvinfer_builder_resource.so.10.x` from a static C++ object destructor.

## Root Cause

The issue stems from the order of destructor execution in glibc:

1. When a shared library is loaded via `dlopen()`, its constructors run
2. When the library is unloaded via `dlclose()`, destructors run in reverse order
3. Static C++ object destructors run **after** `__attribute__((destructor))` functions
4. If a static C++ destructor tries to call `dlclose()` on another library, it may crash because:
   - The dynamic linker state may be inconsistent
   - Other dependencies may have already been unloaded
   - The destructor ordering is not guaranteed across shared library boundaries

## Technical Details

### Current Implementation (Problematic)
```cpp
// Somewhere in TensorRT's builder implementation
class BuilderResourceManager {
    void* handle;
    ~BuilderResourceManager() {
        if (handle) {
            dlclose(handle);  // CRASH: Called from static destructor
        }
    }
};

static BuilderResourceManager gBuilderResource;  // Static object with destructor
```

### Why This Crashes with dlopen()

When TensorRT itself is loaded via `dlopen()`:
```
Program starts
  -> dlopen("libtensorrt_wrapper.so")
    -> TensorRT constructors run
      -> dlopen("libnvinfer_builder_resource.so.10.x")
        -> gBuilderResource.handle = <resource_handle>
  -> Program uses TensorRT
  -> Program exits or dlclose("libtensorrt_wrapper.so")
    -> TensorRT destructors run
      -> ~BuilderResourceManager() calls dlclose()  // CRASH HERE
```

The crash occurs because:
1. The dynamic linker is in the process of unloading TensorRT
2. Static destructors run in an undefined order
3. Calling `dlclose()` from a static destructor can cause re-entrancy issues
4. The builder resource library may have already been unloaded

## Solution

Replace static C++ object destructors with `__attribute__((destructor))` functions or move the cleanup to the IBuilder destructor.

### Option 1: Use __attribute__((destructor)) (Recommended)
```cpp
static void* gBuilderResourceHandle = nullptr;

__attribute__((destructor))
static void cleanupBuilderResource() {
    if (gBuilderResourceHandle) {
        dlclose(gBuilderResourceHandle);
        gBuilderResourceHandle = nullptr;
    }
}
```

### Option 2: Move to IBuilder Destructor
```cpp
class IBuilder {
    virtual ~IBuilder() noexcept {
        // Unload builder resource here instead of static destructor
        unloadBuilderResource();
    }
};
```

## Benefits of __attribute__((destructor))

1. **Guaranteed Order**: Destructor functions run **before** static C++ destructors
2. **No Re-entrancy**: The dynamic linker is in a more stable state
3. **Explicit Control**: Clear control over cleanup order
4. **Standard Practice**: Commonly used for shared library cleanup

## Implementation Strategy

1. Locate the code that loads `libnvinfer_builder_resource.so.10.x`
2. Replace static object destructors with `__attribute__((destructor))` functions
3. Ensure thread-safety if needed
4. Add proper error handling
5. Test with the reproducer from the issue

## Files to Modify

Based on the TensorRT OSS structure, the likely locations are:
- Builder implementation files (not in OSS, but headers provide interface)
- Runtime initialization code
- Plugin/resource loading mechanisms

## Testing

1. Create a test that loads TensorRT via `dlopen()`
2. Create and destroy IBuilder instances
3. Call `dlclose()` on the TensorRT library
4. Verify no crash occurs
5. Test with valgrind/sanitizers for memory issues

## References

- glibc destructor ordering: https://gcc.gnu.org/onlinedocs/gcc/Common-Function-Attributes.html
- dlopen/dlclose best practices: https://man7.org/linux/man-pages/man3/dlopen.3.html
- TensorRT Issue #4617: https://github.com/NVIDIA/TensorRT/issues/4617
