# Quick Start Guide - Testing Issue #4617 Fix

This guide helps you quickly test the fix for GitHub Issue #4617.

## Prerequisites

### Required
- Linux system (Ubuntu, CentOS, etc.)
- GCC or Clang compiler with C++14 support
- pthread library
- make utility

### Optional (for reproducer tests)
- TensorRT 10.x installation
- CUDA 12.9 or 13.0

## Quick Test (No TensorRT Required)

Test the fix implementation without needing TensorRT installed:

```bash
# Navigate to tests directory
cd /vercel/sandbox/tests

# Build unit tests
g++ -std=c++14 -Wall -Wextra -O2 -pthread -I../include \
    -o test_builder_resource_manager \
    test_builder_resource_manager.cpp \
    -ldl -pthread

# Run unit tests
./test_builder_resource_manager
```

**Expected Output**:
```
=== BuilderResourceManager Unit Tests ===
Testing fix for GitHub Issue #4617

Running testBasicLoadUnload...
  ✓ PASSED
Running testReferenceCounting...
  ✓ PASSED
...
=== Test Summary ===
Total:  10
Passed: 10 ✓
Failed: 0 ✗

ALL TESTS PASSED! ✓✓✓
```

## Full Test (With TensorRT)

Test with actual TensorRT library:

```bash
# Set TensorRT library path
export LD_LIBRARY_PATH=/path/to/tensorrt/lib:$LD_LIBRARY_PATH

# Build reproducer test
g++ -std=c++14 -Wall -Wextra -O2 \
    -o test_issue_4617 \
    test_issue_4617_reproducer.cpp \
    -ldl -pthread

# Run reproducer test
./test_issue_4617
```

**Expected Output**:
```
=== TensorRT Issue #4617 Test Suite ===
Testing dynamic library loading/unloading with dlopen/dlclose

Test 1: Dynamic load/unload of TensorRT library...
  Builder created successfully
  Closing TensorRT library...
  Test 1 PASSED: Library unloaded without crash

Test 2: Multiple load/unload cycles...
  Cycle 1...
  Cycle 2...
  Cycle 3...
  Test 2 PASSED: Multiple cycles completed

Test 3: Load with RTLD_GLOBAL flag...
  Test 3 PASSED: RTLD_GLOBAL load/unload successful

Test 4: Nested library loading...
  Test 4 PASSED: Nested loading handled correctly

=== Test Results ===
ALL TESTS PASSED ✓
```

## Using Make (Recommended)

If you have `make` installed:

```bash
cd /vercel/sandbox/tests

# Build all tests
make all

# Run unit tests only
make test-unit

# Run reproducer tests (requires TensorRT)
make test-reproducer

# Run all tests
make test

# Clean up
make clean
```

## Troubleshooting

### Issue: "command not found: g++"

**Solution**: Install GCC
```bash
# Ubuntu/Debian
sudo apt-get update
sudo apt-get install build-essential

# CentOS/RHEL
sudo yum groupinstall "Development Tools"

# Amazon Linux 2023
sudo dnf install gcc-c++
```

### Issue: "command not found: make"

**Solution**: Install make
```bash
# Ubuntu/Debian
sudo apt-get install make

# CentOS/RHEL/Amazon Linux
sudo yum install make
```

### Issue: "cannot find -lpthread"

**Solution**: Install pthread development package
```bash
# Ubuntu/Debian
sudo apt-get install libpthread-stubs0-dev

# Usually included in build-essential
```

### Issue: "Failed to load libnvinfer.so.10"

**Solution**: Either:
1. Install TensorRT 10.x
2. Set LD_LIBRARY_PATH correctly
3. Or skip reproducer tests and run unit tests only

```bash
# Run unit tests only (no TensorRT needed)
make test-unit
```

### Issue: Test crashes or fails

**Possible causes**:
1. TensorRT version mismatch
2. Missing dependencies
3. Incorrect LD_LIBRARY_PATH

**Debug steps**:
```bash
# Check TensorRT installation
ls -la /path/to/tensorrt/lib/libnvinfer.so*

# Verify library can be loaded
ldd ./test_issue_4617

# Run with verbose output
LD_DEBUG=libs ./test_issue_4617
```

## Verifying the Fix

### Before Fix (Expected Crash)
If you test with an unfixed TensorRT version:
```bash
$ ./test_issue_4617
Segmentation fault (core dumped)
```

### After Fix (Expected Success)
With the fixed version:
```bash
$ ./test_issue_4617
...
ALL TESTS PASSED ✓
```

## Memory Leak Check

Verify no memory leaks with valgrind:

```bash
# Install valgrind
sudo apt-get install valgrind  # Ubuntu/Debian
sudo yum install valgrind      # CentOS/RHEL

# Run unit tests with valgrind
valgrind --leak-check=full --show-leak-kinds=all \
    ./test_builder_resource_manager

# Run reproducer with valgrind (if TensorRT installed)
valgrind --leak-check=full --show-leak-kinds=all \
    ./test_issue_4617
```

**Expected**: No memory leaks reported

## Thread Safety Check

Verify thread safety with ThreadSanitizer:

```bash
# Rebuild with ThreadSanitizer
g++ -std=c++14 -Wall -Wextra -O2 -pthread -I../include \
    -fsanitize=thread -g \
    -o test_builder_resource_manager_tsan \
    test_builder_resource_manager.cpp \
    -ldl -pthread

# Run with ThreadSanitizer
./test_builder_resource_manager_tsan
```

**Expected**: No data races reported

## Performance Test

Measure performance impact:

```bash
# Build with optimization
g++ -std=c++14 -O3 -pthread -I../include \
    -o test_builder_resource_manager_perf \
    test_builder_resource_manager.cpp \
    -ldl -pthread

# Run and time
time ./test_builder_resource_manager_perf
```

**Expected**: Completes in < 5 seconds

## Integration Test

Test in your own application:

```cpp
#include "NvInferBuilderResourceFix.h"

int main() {
    // Use RAII guard
    nvinfer1::internal::BuilderResourceGuard guard;
    
    if (guard.isLoaded()) {
        // Create TensorRT builder
        // ... your code ...
    }
    
    // Automatic cleanup when guard goes out of scope
    return 0;
}
```

Compile and run:
```bash
g++ -std=c++14 -I/vercel/sandbox/include \
    your_app.cpp -o your_app \
    -L/path/to/tensorrt/lib -lnvinfer -ldl -pthread

LD_LIBRARY_PATH=/path/to/tensorrt/lib:$LD_LIBRARY_PATH ./your_app
```

## CI/CD Integration

Add to your CI pipeline:

```yaml
# .github/workflows/test.yml
name: Test Issue 4617 Fix

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2
      
      - name: Install dependencies
        run: |
          sudo apt-get update
          sudo apt-get install -y build-essential
      
      - name: Build tests
        run: |
          cd tests
          make all
      
      - name: Run unit tests
        run: |
          cd tests
          make test-unit
      
      - name: Run reproducer tests
        if: env.TENSORRT_PATH != ''
        run: |
          cd tests
          export LD_LIBRARY_PATH=$TENSORRT_PATH/lib:$LD_LIBRARY_PATH
          make test-reproducer
```

## Getting Help

If you encounter issues:

1. **Check the logs**: Look for error messages in test output
2. **Verify prerequisites**: Ensure all dependencies are installed
3. **Read the docs**: See `ISSUE_4617_SOLUTION.md` for details
4. **Report issues**: Open an issue on GitHub with:
   - Test output
   - System information (`uname -a`)
   - Compiler version (`g++ --version`)
   - TensorRT version (if applicable)

## Next Steps

After successful testing:

1. ✅ Review the implementation in `include/NvInferBuilderResourceFix.h`
2. ✅ Read the full solution in `ISSUE_4617_SOLUTION.md`
3. ✅ Integrate into your application
4. ✅ Report results on GitHub issue #4617

## Summary

- **Unit tests**: Test the fix without TensorRT (recommended first step)
- **Reproducer tests**: Test with actual TensorRT (requires installation)
- **Memory checks**: Use valgrind to verify no leaks
- **Thread safety**: Use ThreadSanitizer to verify thread safety
- **Integration**: Use the provided header in your application

**Estimated time**: 5-10 minutes for unit tests, 15-20 minutes for full testing

---

**Quick Command Reference**:
```bash
# Unit tests (no TensorRT)
cd /vercel/sandbox/tests
make test-unit

# Full tests (with TensorRT)
export LD_LIBRARY_PATH=/path/to/tensorrt/lib:$LD_LIBRARY_PATH
make test

# Memory check
valgrind --leak-check=full ./test_builder_resource_manager

# Clean up
make clean
```
