/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Reference implementation for fixing GitHub Issue #4617
 * 
 * This header provides a reference implementation for safely managing
 * dynamically loaded builder resource libraries to prevent crashes when
 * TensorRT is loaded via dlopen().
 */

#ifndef NV_INFER_BUILDER_RESOURCE_FIX_H
#define NV_INFER_BUILDER_RESOURCE_FIX_H

#include <atomic>
#include <mutex>

#ifdef __linux__
#include <dlfcn.h>
#elif defined(_WIN32)
#include <windows.h>
#endif

namespace nvinfer1 {
namespace internal {

/**
 * @brief Safe builder resource manager using __attribute__((destructor))
 * 
 * This class provides a safe way to manage the builder resource library
 * lifecycle without using static C++ object destructors, which can cause
 * crashes when TensorRT is loaded via dlopen().
 * 
 * Key features:
 * - Uses __attribute__((destructor)) for cleanup (runs before static destructors)
 * - Thread-safe reference counting
 * - Proper error handling
 * - Cross-platform support (Linux/Windows)
 */
class BuilderResourceManager {
public:
    /**
     * @brief Get the singleton instance
     */
    static BuilderResourceManager& getInstance() {
        static BuilderResourceManager instance;
        return instance;
    }

    /**
     * @brief Load the builder resource library
     * @return true if loaded successfully or already loaded
     */
    bool load() {
        std::lock_guard<std::mutex> lock(mMutex);
        
        if (mRefCount.fetch_add(1, std::memory_order_acq_rel) == 0) {
            // First reference - load the library
            if (!mHandle && !mCleanupCalled) {
#ifdef __linux__
                mHandle = dlopen(getBuilderResourceLibName(), RTLD_LAZY | RTLD_LOCAL);
                if (!mHandle) {
                    mLastError = dlerror();
                    mRefCount.fetch_sub(1, std::memory_order_acq_rel);
                    return false;
                }
#elif defined(_WIN32)
                mHandle = LoadLibraryA(getBuilderResourceLibName());
                if (!mHandle) {
                    mLastError = "Failed to load builder resource library";
                    mRefCount.fetch_sub(1, std::memory_order_acq_rel);
                    return false;
                }
#endif
            }
        }
        
        return true;
    }

    /**
     * @brief Unload the builder resource library
     * Only unloads when reference count reaches zero
     */
    void unload() {
        std::lock_guard<std::mutex> lock(mMutex);
        
        if (mRefCount.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            // Last reference - unload the library
            if (mHandle && !mCleanupCalled) {
#ifdef __linux__
                dlclose(mHandle);
#elif defined(_WIN32)
                FreeLibrary(static_cast<HMODULE>(mHandle));
#endif
                mHandle = nullptr;
            }
        }
    }

    /**
     * @brief Get the library handle
     * @return Handle to the loaded library, or nullptr if not loaded
     */
    void* getHandle() const {
        std::lock_guard<std::mutex> lock(mMutex);
        return mHandle;
    }

    /**
     * @brief Get the last error message
     */
    const char* getLastError() const {
        return mLastError.c_str();
    }

    /**
     * @brief Check if the library is loaded
     */
    bool isLoaded() const {
        std::lock_guard<std::mutex> lock(mMutex);
        return mHandle != nullptr;
    }

    /**
     * @brief Get current reference count (for debugging)
     */
    int getRefCount() const {
        return mRefCount.load(std::memory_order_acquire);
    }

private:
    BuilderResourceManager() = default;
    ~BuilderResourceManager() = default;
    
    // Prevent copying
    BuilderResourceManager(const BuilderResourceManager&) = delete;
    BuilderResourceManager& operator=(const BuilderResourceManager&) = delete;

    /**
     * @brief Get the platform-specific library name
     */
    static const char* getBuilderResourceLibName() {
#ifdef __linux__
        return "libnvinfer_builder_resource.so.10";
#elif defined(_WIN32)
        return "nvinfer_builder_resource_10.dll";
#else
        return nullptr;
#endif
    }

    /**
     * @brief Cleanup function called via __attribute__((destructor))
     * This is a friend function that will be defined outside the class
     */
    friend void cleanupBuilderResourceAtExit();

    void forceCleanup() {
        std::lock_guard<std::mutex> lock(mMutex);
        mCleanupCalled = true;
        if (mHandle) {
#ifdef __linux__
            dlclose(mHandle);
#elif defined(_WIN32)
            FreeLibrary(static_cast<HMODULE>(mHandle));
#endif
            mHandle = nullptr;
        }
        mRefCount.store(0, std::memory_order_release);
    }

    mutable std::mutex mMutex;
    std::atomic<int> mRefCount{0};
    void* mHandle{nullptr};
    std::string mLastError;
    bool mCleanupCalled{false};
};

// Cleanup function with __attribute__((destructor))
// This runs BEFORE static C++ destructors, preventing the crash
#ifdef __linux__
__attribute__((destructor))
#endif
inline void cleanupBuilderResourceAtExit() {
    BuilderResourceManager::getInstance().forceCleanup();
}

#ifdef _WIN32
// Windows equivalent using DllMain
BOOL WINAPI DllMain(HINSTANCE hinstDLL, DWORD fdwReason, LPVOID lpvReserved) {
    switch (fdwReason) {
        case DLL_PROCESS_DETACH:
            if (lpvReserved == nullptr) {
                // Dynamic unload (not process termination)
                cleanupBuilderResourceAtExit();
            }
            break;
    }
    return TRUE;
}
#endif

/**
 * @brief RAII wrapper for builder resource
 * 
 * Use this class to automatically manage builder resource lifetime
 * in a scope-based manner.
 */
class BuilderResourceGuard {
public:
    BuilderResourceGuard() {
        mLoaded = BuilderResourceManager::getInstance().load();
    }

    ~BuilderResourceGuard() {
        if (mLoaded) {
            BuilderResourceManager::getInstance().unload();
        }
    }

    bool isLoaded() const { return mLoaded; }

    void* getHandle() const {
        return mLoaded ? BuilderResourceManager::getInstance().getHandle() : nullptr;
    }

private:
    bool mLoaded{false};
};

} // namespace internal
} // namespace nvinfer1

#endif // NV_INFER_BUILDER_RESOURCE_FIX_H
