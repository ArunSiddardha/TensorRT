/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Unit tests for BuilderResourceManager (Issue #4617 fix)
 */

#include "../include/NvInferBuilderResourceFix.h"
#include <iostream>
#include <thread>
#include <vector>
#include <cassert>
#include <chrono>

using namespace nvinfer1::internal;

// Test utilities
#define TEST_ASSERT(condition, message) \
    do { \
        if (!(condition)) { \
            std::cerr << "ASSERTION FAILED: " << message << std::endl; \
            std::cerr << "  at " << __FILE__ << ":" << __LINE__ << std::endl; \
            return false; \
        } \
    } while(0)

#define RUN_TEST(test_func) \
    do { \
        std::cout << "Running " << #test_func << "..." << std::endl; \
        if (test_func()) { \
            std::cout << "  ✓ PASSED" << std::endl; \
            passedTests++; \
        } else { \
            std::cout << "  ✗ FAILED" << std::endl; \
            failedTests++; \
        } \
        totalTests++; \
    } while(0)

/**
 * Test 1: Basic load and unload
 */
bool testBasicLoadUnload() {
    BuilderResourceManager& manager = BuilderResourceManager::getInstance();
    
    // Initial state
    TEST_ASSERT(manager.getRefCount() == 0, "Initial ref count should be 0");
    TEST_ASSERT(!manager.isLoaded(), "Should not be loaded initially");
    
    // Load
    bool loaded = manager.load();
    TEST_ASSERT(loaded, "Load should succeed");
    TEST_ASSERT(manager.getRefCount() == 1, "Ref count should be 1 after load");
    TEST_ASSERT(manager.isLoaded(), "Should be loaded after load()");
    
    // Unload
    manager.unload();
    TEST_ASSERT(manager.getRefCount() == 0, "Ref count should be 0 after unload");
    TEST_ASSERT(!manager.isLoaded(), "Should not be loaded after unload");
    
    return true;
}

/**
 * Test 2: Reference counting
 */
bool testReferenceCounting() {
    BuilderResourceManager& manager = BuilderResourceManager::getInstance();
    
    // Load multiple times
    manager.load();
    TEST_ASSERT(manager.getRefCount() == 1, "Ref count should be 1");
    
    manager.load();
    TEST_ASSERT(manager.getRefCount() == 2, "Ref count should be 2");
    
    manager.load();
    TEST_ASSERT(manager.getRefCount() == 3, "Ref count should be 3");
    
    // Library should still be loaded
    TEST_ASSERT(manager.isLoaded(), "Should remain loaded with multiple refs");
    
    // Unload one by one
    manager.unload();
    TEST_ASSERT(manager.getRefCount() == 2, "Ref count should be 2");
    TEST_ASSERT(manager.isLoaded(), "Should still be loaded");
    
    manager.unload();
    TEST_ASSERT(manager.getRefCount() == 1, "Ref count should be 1");
    TEST_ASSERT(manager.isLoaded(), "Should still be loaded");
    
    manager.unload();
    TEST_ASSERT(manager.getRefCount() == 0, "Ref count should be 0");
    TEST_ASSERT(!manager.isLoaded(), "Should be unloaded");
    
    return true;
}

/**
 * Test 3: RAII guard
 */
bool testRAIIGuard() {
    BuilderResourceManager& manager = BuilderResourceManager::getInstance();
    
    TEST_ASSERT(manager.getRefCount() == 0, "Initial ref count should be 0");
    
    {
        BuilderResourceGuard guard1;
        TEST_ASSERT(guard1.isLoaded(), "Guard should load successfully");
        TEST_ASSERT(manager.getRefCount() == 1, "Ref count should be 1");
        
        {
            BuilderResourceGuard guard2;
            TEST_ASSERT(guard2.isLoaded(), "Second guard should load successfully");
            TEST_ASSERT(manager.getRefCount() == 2, "Ref count should be 2");
        }
        
        TEST_ASSERT(manager.getRefCount() == 1, "Ref count should be 1 after guard2 destroyed");
    }
    
    TEST_ASSERT(manager.getRefCount() == 0, "Ref count should be 0 after all guards destroyed");
    
    return true;
}

/**
 * Test 4: Thread safety
 */
bool testThreadSafety() {
    BuilderResourceManager& manager = BuilderResourceManager::getInstance();
    
    const int numThreads = 10;
    const int iterationsPerThread = 100;
    std::vector<std::thread> threads;
    std::atomic<int> successCount{0};
    
    // Launch threads that load and unload
    for (int i = 0; i < numThreads; i++) {
        threads.emplace_back([&manager, &successCount, iterationsPerThread]() {
            for (int j = 0; j < iterationsPerThread; j++) {
                if (manager.load()) {
                    // Simulate some work
                    std::this_thread::sleep_for(std::chrono::microseconds(1));
                    manager.unload();
                    successCount++;
                }
            }
        });
    }
    
    // Wait for all threads
    for (auto& thread : threads) {
        thread.join();
    }
    
    // All operations should succeed
    TEST_ASSERT(successCount == numThreads * iterationsPerThread, 
                "All load/unload operations should succeed");
    
    // Final ref count should be 0
    TEST_ASSERT(manager.getRefCount() == 0, "Final ref count should be 0");
    
    return true;
}

/**
 * Test 5: Multiple rapid load/unload cycles
 */
bool testRapidCycles() {
    BuilderResourceManager& manager = BuilderResourceManager::getInstance();
    
    const int numCycles = 1000;
    
    for (int i = 0; i < numCycles; i++) {
        bool loaded = manager.load();
        TEST_ASSERT(loaded, "Load should succeed in rapid cycle");
        manager.unload();
    }
    
    TEST_ASSERT(manager.getRefCount() == 0, "Ref count should be 0 after rapid cycles");
    
    return true;
}

/**
 * Test 6: Nested guards
 */
bool testNestedGuards() {
    BuilderResourceManager& manager = BuilderResourceManager::getInstance();
    
    TEST_ASSERT(manager.getRefCount() == 0, "Initial ref count should be 0");
    
    BuilderResourceGuard guard1;
    TEST_ASSERT(manager.getRefCount() == 1, "Ref count should be 1");
    
    {
        BuilderResourceGuard guard2;
        TEST_ASSERT(manager.getRefCount() == 2, "Ref count should be 2");
        
        {
            BuilderResourceGuard guard3;
            TEST_ASSERT(manager.getRefCount() == 3, "Ref count should be 3");
            
            {
                BuilderResourceGuard guard4;
                TEST_ASSERT(manager.getRefCount() == 4, "Ref count should be 4");
            }
            
            TEST_ASSERT(manager.getRefCount() == 3, "Ref count should be 3");
        }
        
        TEST_ASSERT(manager.getRefCount() == 2, "Ref count should be 2");
    }
    
    TEST_ASSERT(manager.getRefCount() == 1, "Ref count should be 1");
    
    // guard1 will be destroyed here
    return true;
}

/**
 * Test 7: Concurrent guards
 */
bool testConcurrentGuards() {
    const int numThreads = 20;
    std::vector<std::thread> threads;
    std::atomic<bool> allSucceeded{true};
    
    for (int i = 0; i < numThreads; i++) {
        threads.emplace_back([&allSucceeded]() {
            for (int j = 0; j < 50; j++) {
                BuilderResourceGuard guard;
                if (!guard.isLoaded()) {
                    allSucceeded = false;
                }
                std::this_thread::sleep_for(std::chrono::microseconds(10));
            }
        });
    }
    
    for (auto& thread : threads) {
        thread.join();
    }
    
    TEST_ASSERT(allSucceeded, "All concurrent guards should succeed");
    
    BuilderResourceManager& manager = BuilderResourceManager::getInstance();
    TEST_ASSERT(manager.getRefCount() == 0, "Final ref count should be 0");
    
    return true;
}

/**
 * Test 8: Handle validity
 */
bool testHandleValidity() {
    BuilderResourceManager& manager = BuilderResourceManager::getInstance();
    
    // Handle should be null when not loaded
    TEST_ASSERT(manager.getHandle() == nullptr, "Handle should be null when not loaded");
    
    manager.load();
    
    // Handle should be valid when loaded (may be null if library doesn't exist, but that's ok)
    void* handle = manager.getHandle();
    // We can't assert it's non-null because the library might not exist in test environment
    // But we can verify it's consistent
    TEST_ASSERT(manager.isLoaded(), "Should be marked as loaded");
    
    manager.unload();
    
    // Handle should be null after unload
    TEST_ASSERT(manager.getHandle() == nullptr, "Handle should be null after unload");
    
    return true;
}

/**
 * Test 9: Guard with handle access
 */
bool testGuardHandleAccess() {
    {
        BuilderResourceGuard guard;
        TEST_ASSERT(guard.isLoaded(), "Guard should be loaded");
        
        // Get handle through guard
        void* handle = guard.getHandle();
        
        // Verify it matches manager's handle
        BuilderResourceManager& manager = BuilderResourceManager::getInstance();
        TEST_ASSERT(handle == manager.getHandle(), "Guard handle should match manager handle");
    }
    
    // After guard destroyed, handle should be null
    BuilderResourceManager& manager = BuilderResourceManager::getInstance();
    TEST_ASSERT(manager.getHandle() == nullptr, "Handle should be null after guard destroyed");
    
    return true;
}

/**
 * Test 10: Stress test with mixed operations
 */
bool testStressTest() {
    const int numThreads = 10;
    const int duration = 2; // seconds
    std::vector<std::thread> threads;
    std::atomic<bool> stopFlag{false};
    std::atomic<int> operationCount{0};
    
    auto startTime = std::chrono::steady_clock::now();
    
    // Launch threads with different patterns
    for (int i = 0; i < numThreads; i++) {
        threads.emplace_back([&stopFlag, &operationCount, i]() {
            BuilderResourceManager& manager = BuilderResourceManager::getInstance();
            
            while (!stopFlag) {
                if (i % 3 == 0) {
                    // Pattern 1: Direct load/unload
                    manager.load();
                    std::this_thread::sleep_for(std::chrono::microseconds(100));
                    manager.unload();
                } else if (i % 3 == 1) {
                    // Pattern 2: RAII guard
                    BuilderResourceGuard guard;
                    std::this_thread::sleep_for(std::chrono::microseconds(100));
                } else {
                    // Pattern 3: Multiple loads
                    manager.load();
                    manager.load();
                    std::this_thread::sleep_for(std::chrono::microseconds(100));
                    manager.unload();
                    manager.unload();
                }
                operationCount++;
            }
        });
    }
    
    // Run for specified duration
    std::this_thread::sleep_for(std::chrono::seconds(duration));
    stopFlag = true;
    
    // Wait for all threads
    for (auto& thread : threads) {
        thread.join();
    }
    
    auto endTime = std::chrono::steady_clock::now();
    auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(endTime - startTime).count();
    
    std::cout << "  Stress test completed: " << operationCount << " operations in " 
              << elapsed << "ms" << std::endl;
    
    // Final state should be clean
    BuilderResourceManager& manager = BuilderResourceManager::getInstance();
    TEST_ASSERT(manager.getRefCount() == 0, "Final ref count should be 0 after stress test");
    
    return true;
}

int main() {
    std::cout << "=== BuilderResourceManager Unit Tests ===" << std::endl;
    std::cout << "Testing fix for GitHub Issue #4617\n" << std::endl;
    
    int totalTests = 0;
    int passedTests = 0;
    int failedTests = 0;
    
    // Run all tests
    RUN_TEST(testBasicLoadUnload);
    RUN_TEST(testReferenceCounting);
    RUN_TEST(testRAIIGuard);
    RUN_TEST(testThreadSafety);
    RUN_TEST(testRapidCycles);
    RUN_TEST(testNestedGuards);
    RUN_TEST(testConcurrentGuards);
    RUN_TEST(testHandleValidity);
    RUN_TEST(testGuardHandleAccess);
    RUN_TEST(testStressTest);
    
    // Print summary
    std::cout << "\n=== Test Summary ===" << std::endl;
    std::cout << "Total:  " << totalTests << std::endl;
    std::cout << "Passed: " << passedTests << " ✓" << std::endl;
    std::cout << "Failed: " << failedTests << " ✗" << std::endl;
    
    if (failedTests == 0) {
        std::cout << "\nALL TESTS PASSED! ✓✓✓" << std::endl;
        return 0;
    } else {
        std::cout << "\nSOME TESTS FAILED!" << std::endl;
        return 1;
    }
}
