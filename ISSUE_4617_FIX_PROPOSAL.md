# Fix Proposal for GitHub Issue #4617

## Summary
Replace static C++ object destructors with `__attribute__((destructor))` functions for cleaning up dynamically loaded builder resource libraries.

## Problem
The current implementation likely uses a static C++ object whose destructor calls `dlclose()` on `libnvinfer_builder_resource.so.10.x`. When TensorRT itself is loaded via `dlopen()`, this causes a crash during unload because:
1. Static destructors run in undefined order
2. Calling `dlclose()` from a static destructor can cause re-entrancy issues in the dynamic linker
3. The builder resource may have already been unloaded

## Solution

### Current Implementation (Problematic)
```cpp
// In TensorRT's builder implementation (hypothetical)
namespace nvinfer1 {
namespace internal {

class BuilderResourceLoader {
private:
    void* mHandle{nullptr};
    
public:
    BuilderResourceLoader() {
        // Load builder resource library
        mHandle = dlopen("libnvinfer_builder_resource.so.10", RTLD_LAZY | RTLD_LOCAL);
        if (!mHandle) {
            // Handle error
        }
    }
    
    ~BuilderResourceLoader() {
        // PROBLEM: This runs as a static destructor
        if (mHandle) {
            dlclose(mHandle);  // CRASH when TensorRT loaded via dlopen()
            mHandle = nullptr;
        }
    }
    
    void* getHandle() const { return mHandle; }
};

// Static object - destructor runs at library unload
static BuilderResourceLoader gBuilderResource;

} // namespace internal
} // namespace nvinfer1
```

### Proposed Fix (Option 1: __attribute__((destructor)))
```cpp
// In TensorRT's builder implementation
namespace nvinfer1 {
namespace internal {

// Global handle (not in a class with destructor)
static void* gBuilderResourceHandle = nullptr;
static std::mutex gBuilderResourceMutex;

// Constructor function - runs when library loads
__attribute__((constructor))
static void initBuilderResource() {
    std::lock_guard<std::mutex> lock(gBuilderResourceMutex);
    if (!gBuilderResourceHandle) {
        gBuilderResourceHandle = dlopen(
            "libnvinfer_builder_resource.so.10",
            RTLD_LAZY | RTLD_LOCAL
        );
        if (!gBuilderResourceHandle) {
            // Log error but don't throw - will fail later if needed
            const char* error = dlerror();
            // Log: "Failed to load builder resource: " + error
        }
    }
}

// Destructor function - runs BEFORE static C++ destructors
__attribute__((destructor))
static void cleanupBuilderResource() {
    std::lock_guard<std::mutex> lock(gBuilderResourceMutex);
    if (gBuilderResourceHandle) {
        dlclose(gBuilderResourceHandle);
        gBuilderResourceHandle = nullptr;
    }
}

void* getBuilderResourceHandle() {
    std::lock_guard<std::mutex> lock(gBuilderResourceMutex);
    return gBuilderResourceHandle;
}

} // namespace internal
} // namespace nvinfer1
```

### Proposed Fix (Option 2: IBuilder Destructor)
```cpp
// In IBuilder implementation
namespace nvinfer1 {
namespace internal {

static void* gBuilderResourceHandle = nullptr;
static std::atomic<int> gBuilderRefCount{0};
static std::mutex gBuilderResourceMutex;

void loadBuilderResource() {
    std::lock_guard<std::mutex> lock(gBuilderResourceMutex);
    if (gBuilderRefCount.fetch_add(1) == 0) {
        // First builder instance - load resource
        gBuilderResourceHandle = dlopen(
            "libnvinfer_builder_resource.so.10",
            RTLD_LAZY | RTLD_LOCAL
        );
    }
}

void unloadBuilderResource() {
    std::lock_guard<std::mutex> lock(gBuilderResourceMutex);
    if (gBuilderRefCount.fetch_sub(1) == 1) {
        // Last builder instance - unload resource
        if (gBuilderResourceHandle) {
            dlclose(gBuilderResourceHandle);
            gBuilderResourceHandle = nullptr;
        }
    }
}

} // namespace internal

// In IBuilder implementation class
class BuilderImpl : public IBuilder {
public:
    BuilderImpl() {
        internal::loadBuilderResource();
    }
    
    ~BuilderImpl() noexcept override {
        // Unload resource in destructor instead of static destructor
        internal::unloadBuilderResource();
    }
};

} // namespace nvinfer1
```

### Proposed Fix (Option 3: Hybrid Approach - Recommended)
```cpp
// Combines both approaches for maximum safety
namespace nvinfer1 {
namespace internal {

static void* gBuilderResourceHandle = nullptr;
static std::atomic<int> gBuilderRefCount{0};
static std::mutex gBuilderResourceMutex;
static bool gCleanupCalled = false;

void loadBuilderResource() {
    std::lock_guard<std::mutex> lock(gBuilderResourceMutex);
    if (gBuilderRefCount.fetch_add(1) == 0 && !gCleanupCalled) {
        gBuilderResourceHandle = dlopen(
            "libnvinfer_builder_resource.so.10",
            RTLD_LAZY | RTLD_LOCAL
        );
    }
}

void unloadBuilderResource() {
    std::lock_guard<std::mutex> lock(gBuilderResourceMutex);
    if (gBuilderRefCount.fetch_sub(1) == 1 && !gCleanupCalled) {
        if (gBuilderResourceHandle) {
            dlclose(gBuilderResourceHandle);
            gBuilderResourceHandle = nullptr;
        }
    }
}

// Fallback cleanup using __attribute__((destructor))
// This ensures cleanup even if IBuilder destructors don't run
__attribute__((destructor))
static void cleanupBuilderResourceFallback() {
    std::lock_guard<std::mutex> lock(gBuilderResourceMutex);
    gCleanupCalled = true;
    if (gBuilderResourceHandle) {
        dlclose(gBuilderResourceHandle);
        gBuilderResourceHandle = nullptr;
    }
}

} // namespace internal
} // namespace nvinfer1
```

## Implementation Steps

1. **Locate the builder resource loading code** in TensorRT's closed-source implementation
   - Search for `dlopen.*builder_resource`
   - Look for static objects that manage the builder resource library

2. **Replace static object with __attribute__((destructor))**
   - Remove the static object with destructor
   - Add global handle variable
   - Add `__attribute__((constructor))` for initialization
   - Add `__attribute__((destructor))` for cleanup

3. **Add thread safety**
   - Use `std::mutex` to protect the global handle
   - Ensure atomic operations for reference counting if using Option 2/3

4. **Update IBuilder implementation**
   - If using Option 2 or 3, modify IBuilder constructor/destructor
   - Add reference counting logic

5. **Test thoroughly**
   - Run the reproducer test suite
   - Test with valgrind/sanitizers
   - Test on multiple platforms (Linux, Windows if applicable)

## Compatibility Considerations

### GCC/Clang Attributes
- `__attribute__((constructor))` and `__attribute__((destructor))` are supported by:
  - GCC 2.7+
  - Clang 3.0+
  - ICC (Intel C++ Compiler)

### Windows Compatibility
For Windows, use equivalent mechanisms:
```cpp
#ifdef _WIN32
    // Use DllMain for Windows
    BOOL WINAPI DllMain(HINSTANCE hinstDLL, DWORD fdwReason, LPVOID lpvReserved) {
        switch (fdwReason) {
            case DLL_PROCESS_ATTACH:
                initBuilderResource();
                break;
            case DLL_PROCESS_DETACH:
                cleanupBuilderResource();
                break;
        }
        return TRUE;
    }
#else
    __attribute__((constructor))
    static void initBuilderResource() { /* ... */ }
    
    __attribute__((destructor))
    static void cleanupBuilderResource() { /* ... */ }
#endif
```

## Testing Strategy

1. **Unit Tests**
   - Test single load/unload cycle
   - Test multiple load/unload cycles
   - Test concurrent access (if applicable)

2. **Integration Tests**
   - Test with actual TensorRT usage
   - Create IBuilder, build networks, destroy
   - Verify no memory leaks

3. **Reproducer Test**
   - Use the test case from issue #4617
   - Load TensorRT via dlopen()
   - Create/destroy builders
   - Call dlclose() and verify no crash

4. **Stress Tests**
   - Rapid load/unload cycles
   - Multiple threads loading/unloading
   - Long-running applications

## Expected Outcomes

After implementing this fix:
1. ✅ No crash when TensorRT is loaded via `dlopen()` and unloaded via `dlclose()`
2. ✅ Proper cleanup of builder resource library
3. ✅ Thread-safe resource management
4. ✅ No memory leaks
5. ✅ Backward compatible with existing code

## References

- GCC Function Attributes: https://gcc.gnu.org/onlinedocs/gcc/Common-Function-Attributes.html
- dlopen man page: https://man7.org/linux/man-pages/man3/dlopen.3.html
- Dynamic Linker Best Practices: https://www.akkadia.org/drepper/dsohowto.pdf
- Issue #4617: https://github.com/NVIDIA/TensorRT/issues/4617
