# Testing Guide for Issue #4621 Fix

## Overview

This guide provides instructions for testing the fix for issue #4621: "trtexec failed with CUDA driver 570".

## Prerequisites

- NVIDIA GPU with CUDA support
- NVIDIA driver installed (any version)
- CUDA toolkit installed (any version)
- CMake >= 3.31
- GCC or compatible C++ compiler
- TensorRT GA build (10.14.1.48 or later)

## Test Scenarios

### Scenario 1: Compatible Versions (Driver >= Runtime)

**Setup**:
- CUDA Driver: 12.8 (Driver 570)
- CUDA Runtime: 12.4

**Expected Behavior**:
```
=== Device Information ===
CUDA Driver Version: 12.8
CUDA Runtime Version: 12.4
Note: CUDA Driver version is newer than Runtime version. This is supported through backward compatibility.

Available Devices:
  Device 0: "NVIDIA GeForce RTX 3090" UUID: GPU-...
  ...
```

**Test Steps**:
1. Build TensorRT with CUDA 12.4
2. Run on system with driver 570 (CUDA 12.8)
3. Verify version information is displayed
4. Verify trtexec runs successfully

### Scenario 2: Incompatible Versions (Driver < Runtime)

**Setup**:
- CUDA Driver: 11.8 (Driver 520)
- CUDA Runtime: 12.4

**Expected Behavior**:
```
=== Device Information ===
CUDA Driver Version: 11.8
CUDA Runtime Version: 12.4

ERROR: CUDA Driver version (11.8) is insufficient for CUDA Runtime version (12.4)
Please update your NVIDIA driver to version 12.4 or higher.
Visit https://www.nvidia.com/Download/index.aspx to download the latest driver.
```

**Test Steps**:
1. Build TensorRT with CUDA 12.4
2. Run on system with driver 520 (CUDA 11.8)
3. Verify clear error message is displayed
4. Verify troubleshooting guidance is provided

### Scenario 3: CUDA Error 35 Handling

**Setup**:
- Simulate CUDA initialization failure

**Expected Behavior**:
```
Cuda failure at samples/common/common.h:XXX: CUDA driver version is insufficient for CUDA runtime version

CUDA Error 35 (cudaErrorInsufficientDriver) detected.
This error indicates a version mismatch between CUDA driver and runtime.

Troubleshooting steps:
  1. Check your NVIDIA driver version: nvidia-smi
  2. Check your CUDA runtime version: nvcc --version
  3. Ensure driver version >= runtime version
  4. Update driver from: https://www.nvidia.com/Download/index.aspx
  5. See CUDA compatibility: http://docs.nvidia.com/cuda/cuda-installation-guide-linux/
```

**Test Steps**:
1. Trigger CUDA error 35 (if possible)
2. Verify enhanced error message is displayed
3. Verify troubleshooting steps are shown

## Building TensorRT with the Fix

### Step 1: Clone and Update Repository

```bash
cd /path/to/TensorRT
git pull origin main
git submodule update --init --recursive
```

### Step 2: Build TensorRT

```bash
# Set TensorRT library path
export TRT_LIBPATH=/path/to/TensorRT-10.14.1.48

# Create build directory
mkdir -p build && cd build

# Configure with CMake
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=`pwd`/out

# Build
make -j$(nproc)
```

### Step 3: Verify Build

```bash
# Check if trtexec was built
ls -lh out/trtexec

# Run version check
./out/trtexec --version
```

## Running Tests

### Test 1: Version Information Display

```bash
./out/trtexec --version
```

**Expected Output**:
- CUDA driver version displayed
- CUDA runtime version displayed
- Compatibility status shown

### Test 2: ONNX Model Conversion

```bash
./out/trtexec --onnx=model.onnx --saveEngine=engine.trt
```

**Expected Output**:
- Version information at startup
- Device information displayed
- Model conversion proceeds (if versions compatible)

### Test 3: Standalone Version Check

```bash
# Compile test program
g++ -o test_cuda_version_check test_cuda_version_check.cpp -lcudart

# Run test
./test_cuda_version_check
```

**Expected Output**:
- CUDA version information
- Compatibility status
- Device access verification
- Device details

## Verification Checklist

### Code Changes

- [ ] `samples/common/sampleDevice.cpp` modified
- [ ] `samples/common/sampleDevice.h` modified
- [ ] `samples/common/common.h` modified
- [ ] New function `checkCudaVersionCompatibility()` added
- [ ] Enhanced CHECK macro with error 35 handling

### Functionality

- [ ] CUDA driver version displayed correctly
- [ ] CUDA runtime version displayed correctly
- [ ] Compatibility status shown (compatible/incompatible)
- [ ] Backward compatibility message shown when driver > runtime
- [ ] Error message shown when driver < runtime
- [ ] Enhanced error 35 message displayed on CUDA errors
- [ ] Troubleshooting steps provided

### Documentation

- [ ] `CUDA_VERSION_COMPATIBILITY.md` created
- [ ] `FIX_SUMMARY_ISSUE_4621.md` created
- [ ] `TESTING_GUIDE_ISSUE_4621.md` created
- [ ] Test program `test_cuda_version_check.cpp` created

### User Experience

- [ ] Error messages are clear and actionable
- [ ] Version information helps with debugging
- [ ] Troubleshooting steps are easy to follow
- [ ] Links to documentation are provided
- [ ] No breaking changes to existing functionality

## Common Issues and Solutions

### Issue: "Unable to query CUDA version information"

**Cause**: CUDA driver not properly installed or not accessible

**Solution**:
1. Check driver status: `nvidia-smi`
2. Verify CUDA installation: `ls -la /usr/local/cuda*`
3. Check library path: `echo $LD_LIBRARY_PATH`
4. Reinstall NVIDIA driver if necessary

### Issue: "Failed to query CUDA devices"

**Cause**: GPU not accessible or driver issue

**Solution**:
1. Check GPU visibility: `nvidia-smi -L`
2. Verify device permissions: `ls -l /dev/nvidia*`
3. Check for conflicting drivers: `lsmod | grep nvidia`
4. Restart system if necessary

### Issue: Build fails with "undefined reference to cudaDriverGetVersion"

**Cause**: CUDA runtime library not linked

**Solution**:
1. Ensure CUDA toolkit is installed
2. Add `-lcudart` to linker flags
3. Set `LD_LIBRARY_PATH` to include CUDA lib directory

## Performance Impact

The fix adds minimal overhead:
- Version check: ~1ms (one-time at startup)
- Enhanced error handling: No overhead in success path
- Memory: Negligible (a few integers for version storage)

## Regression Testing

### Test Matrix

| Driver Version | Runtime Version | Expected Result |
|----------------|-----------------|-----------------|
| 12.8 (570)     | 12.4            | ✅ Compatible   |
| 12.8 (570)     | 12.8            | ✅ Compatible   |
| 12.4 (550)     | 12.4            | ✅ Compatible   |
| 11.8 (520)     | 12.4            | ❌ Incompatible |
| 12.0 (525)     | 12.4            | ❌ Incompatible |

### Automated Testing

Create a test script:

```bash
#!/bin/bash

echo "=== TensorRT CUDA Version Compatibility Test ==="
echo ""

# Test 1: Version check
echo "Test 1: Running version check..."
./out/trtexec --version
if [ $? -eq 0 ]; then
    echo "✅ Test 1 PASSED"
else
    echo "❌ Test 1 FAILED"
fi
echo ""

# Test 2: Standalone version check
echo "Test 2: Running standalone version check..."
./test_cuda_version_check
if [ $? -eq 0 ]; then
    echo "✅ Test 2 PASSED"
else
    echo "❌ Test 2 FAILED"
fi
echo ""

# Test 3: ONNX conversion (if model available)
if [ -f "test_model.onnx" ]; then
    echo "Test 3: Running ONNX conversion..."
    ./out/trtexec --onnx=test_model.onnx --saveEngine=test_engine.trt
    if [ $? -eq 0 ]; then
        echo "✅ Test 3 PASSED"
        rm -f test_engine.trt
    else
        echo "❌ Test 3 FAILED"
    fi
else
    echo "⚠️  Test 3 SKIPPED (no test model)"
fi
echo ""

echo "=== Test Suite Complete ==="
```

## Reporting Issues

If you encounter issues with the fix:

1. **Collect Information**:
   ```bash
   nvidia-smi > system_info.txt
   nvcc --version >> system_info.txt
   ./out/trtexec --version >> system_info.txt 2>&1
   ```

2. **Create Issue Report**:
   - Include system_info.txt
   - Describe expected vs actual behavior
   - Include full error messages
   - Mention GPU model and OS version

3. **Submit to GitHub**:
   - Reference issue #4621
   - Tag as "bug" or "enhancement"
   - Provide reproduction steps

## Success Criteria

The fix is considered successful if:

1. ✅ Version information is displayed before device initialization
2. ✅ Clear compatibility status is shown
3. ✅ Enhanced error messages appear for error 35
4. ✅ Troubleshooting guidance is provided
5. ✅ No regression in existing functionality
6. ✅ Works with all supported CUDA versions
7. ✅ Documentation is comprehensive and helpful

## Conclusion

This testing guide ensures thorough validation of the fix for issue #4621. By following these test scenarios and verification steps, you can confirm that the enhanced CUDA version compatibility checking works correctly and provides a better user experience.

For questions or issues, please refer to:
- `CUDA_VERSION_COMPATIBILITY.md` for compatibility information
- `FIX_SUMMARY_ISSUE_4621.md` for technical details
- GitHub issue #4621 for discussion
