/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Test reproducer for GitHub Issue #4617
 * Tests that TensorRT can be safely loaded and unloaded via dlopen/dlclose
 */

#include <dlfcn.h>
#include <iostream>
#include <cstdlib>
#include <cstring>

// Function pointer types for TensorRT API
typedef void* (*CreateInferBuilderFunc)(void*, int32_t);
typedef void (*DestroyBuilderFunc)(void*);

/**
 * Test Case 1: Load TensorRT library dynamically and create/destroy builder
 * This reproduces the crash scenario from issue #4617
 */
bool testDynamicLoadUnload() {
    std::cout << "Test 1: Dynamic load/unload of TensorRT library..." << std::endl;
    
    // Load TensorRT library
    void* handle = dlopen("libnvinfer.so.10", RTLD_LAZY | RTLD_LOCAL);
    if (!handle) {
        std::cerr << "Failed to load libnvinfer.so.10: " << dlerror() << std::endl;
        return false;
    }
    
    // Get createInferBuilder_INTERNAL function
    CreateInferBuilderFunc createBuilder = 
        reinterpret_cast<CreateInferBuilderFunc>(dlsym(handle, "createInferBuilder_INTERNAL"));
    if (!createBuilder) {
        std::cerr << "Failed to find createInferBuilder_INTERNAL: " << dlerror() << std::endl;
        dlclose(handle);
        return false;
    }
    
    // Create a simple logger (just a pointer, we won't actually use it)
    void* logger = nullptr;
    
    // Create builder - this should load libnvinfer_builder_resource.so.10.x
    void* builder = createBuilder(logger, 100000); // Version doesn't matter for this test
    
    if (builder) {
        std::cout << "  Builder created successfully" << std::endl;
        // In real code, we would call delete on the builder
        // For this test, we just let it leak to focus on the dlclose issue
    }
    
    // Close TensorRT library - this is where the crash occurs in the bug
    std::cout << "  Closing TensorRT library..." << std::endl;
    int result = dlclose(handle);
    if (result != 0) {
        std::cerr << "  dlclose failed: " << dlerror() << std::endl;
        return false;
    }
    
    std::cout << "  Test 1 PASSED: Library unloaded without crash" << std::endl;
    return true;
}

/**
 * Test Case 2: Multiple load/unload cycles
 * Ensures the fix works across multiple cycles
 */
bool testMultipleLoadUnload() {
    std::cout << "\nTest 2: Multiple load/unload cycles..." << std::endl;
    
    for (int i = 0; i < 3; i++) {
        std::cout << "  Cycle " << (i + 1) << "..." << std::endl;
        
        void* handle = dlopen("libnvinfer.so.10", RTLD_LAZY | RTLD_LOCAL);
        if (!handle) {
            std::cerr << "  Failed to load library in cycle " << (i + 1) << std::endl;
            return false;
        }
        
        // Just load and unload without creating builder
        int result = dlclose(handle);
        if (result != 0) {
            std::cerr << "  dlclose failed in cycle " << (i + 1) << std::endl;
            return false;
        }
    }
    
    std::cout << "  Test 2 PASSED: Multiple cycles completed" << std::endl;
    return true;
}

/**
 * Test Case 3: Load with RTLD_GLOBAL flag
 * Tests different dlopen flags
 */
bool testGlobalLoad() {
    std::cout << "\nTest 3: Load with RTLD_GLOBAL flag..." << std::endl;
    
    void* handle = dlopen("libnvinfer.so.10", RTLD_LAZY | RTLD_GLOBAL);
    if (!handle) {
        std::cerr << "  Failed to load library: " << dlerror() << std::endl;
        return false;
    }
    
    int result = dlclose(handle);
    if (result != 0) {
        std::cerr << "  dlclose failed: " << dlerror() << std::endl;
        return false;
    }
    
    std::cout << "  Test 3 PASSED: RTLD_GLOBAL load/unload successful" << std::endl;
    return true;
}

/**
 * Test Case 4: Nested library loading
 * Simulates the actual use case where TensorRT is loaded by another dynamic library
 */
bool testNestedLoad() {
    std::cout << "\nTest 4: Nested library loading..." << std::endl;
    
    // First load a wrapper library that itself loads TensorRT
    // For this test, we'll simulate by loading TensorRT twice
    void* handle1 = dlopen("libnvinfer.so.10", RTLD_LAZY | RTLD_LOCAL);
    if (!handle1) {
        std::cerr << "  Failed to load first instance" << std::endl;
        return false;
    }
    
    void* handle2 = dlopen("libnvinfer.so.10", RTLD_LAZY | RTLD_LOCAL);
    if (!handle2) {
        std::cerr << "  Failed to load second instance" << std::endl;
        dlclose(handle1);
        return false;
    }
    
    // Close in reverse order
    if (dlclose(handle2) != 0) {
        std::cerr << "  Failed to close second instance" << std::endl;
        dlclose(handle1);
        return false;
    }
    
    if (dlclose(handle1) != 0) {
        std::cerr << "  Failed to close first instance" << std::endl;
        return false;
    }
    
    std::cout << "  Test 4 PASSED: Nested loading handled correctly" << std::endl;
    return true;
}

int main(int argc, char** argv) {
    std::cout << "=== TensorRT Issue #4617 Test Suite ===" << std::endl;
    std::cout << "Testing dynamic library loading/unloading with dlopen/dlclose\n" << std::endl;
    
    bool allPassed = true;
    
    // Run all tests
    allPassed &= testDynamicLoadUnload();
    allPassed &= testMultipleLoadUnload();
    allPassed &= testGlobalLoad();
    allPassed &= testNestedLoad();
    
    std::cout << "\n=== Test Results ===" << std::endl;
    if (allPassed) {
        std::cout << "ALL TESTS PASSED ✓" << std::endl;
        return 0;
    } else {
        std::cout << "SOME TESTS FAILED ✗" << std::endl;
        return 1;
    }
}
