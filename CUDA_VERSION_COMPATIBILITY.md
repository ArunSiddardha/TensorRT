# CUDA Version Compatibility Guide

## Issue #4621: trtexec failed with CUDA driver 570

### Problem Description

Users may encounter the following error when running trtexec:

```
Cuda failure at /_src/samples/common/common.h:1038: CUDA driver version is insufficient for CUDA runtime version
```

This error (CUDA Error 35: `cudaErrorInsufficientDriver`) indicates a version mismatch between the CUDA driver and CUDA runtime.

### Understanding CUDA Versioning

CUDA has two main version components:

1. **CUDA Driver Version**: Installed with your NVIDIA GPU driver
   - Check with: `nvidia-smi`
   - Example: Driver 570.133.07 supports CUDA 12.8

2. **CUDA Runtime Version**: The CUDA toolkit version used to build TensorRT
   - Check with: `nvcc --version` (if CUDA toolkit is installed)
   - Embedded in the compiled binaries

### Compatibility Rules

- **Backward Compatibility**: A newer CUDA driver can run applications built with older CUDA runtimes
  - ✅ Driver 570 (CUDA 12.8) can run apps built with CUDA 12.4, 12.0, 11.x, etc.
  
- **Forward Compatibility**: An older CUDA driver CANNOT run applications built with newer CUDA runtimes
  - ❌ Driver 525 (CUDA 12.0) cannot run apps built with CUDA 12.4

### Common Scenarios

#### Scenario 1: Driver Too Old (Most Common)
```
Driver Version: 11.8
Runtime Version: 12.4
Status: ❌ INCOMPATIBLE
Solution: Update NVIDIA driver to version 12.4 or higher
```

#### Scenario 2: Driver Newer Than Runtime (Should Work)
```
Driver Version: 12.8 (Driver 570)
Runtime Version: 12.4
Status: ✅ COMPATIBLE (backward compatibility)
```

If you still get an error in this scenario, it may indicate:
- Corrupted CUDA installation
- Missing CUDA libraries
- GPU device access issues
- Conflicting CUDA versions on the system

#### Scenario 3: Versions Match
```
Driver Version: 12.4
Runtime Version: 12.4
Status: ✅ COMPATIBLE
```

### Solutions

#### Solution 1: Update NVIDIA Driver (Recommended)

1. Check your current driver version:
   ```bash
   nvidia-smi
   ```

2. Download and install the latest driver:
   - Visit: https://www.nvidia.com/Download/index.aspx
   - Select your GPU model and operating system
   - Install the driver package

3. Verify the installation:
   ```bash
   nvidia-smi
   ```

#### Solution 2: Rebuild TensorRT with Matching CUDA Version

If you have a newer driver but an older CUDA toolkit:

1. Check your driver's CUDA version:
   ```bash
   nvidia-smi  # Look for "CUDA Version: X.Y"
   ```

2. Install matching CUDA toolkit:
   ```bash
   # Example for CUDA 12.8
   wget https://developer.download.nvidia.com/compute/cuda/12.8.0/local_installers/cuda_12.8.0_570.133.07_linux.run
   sudo sh cuda_12.8.0_570.133.07_linux.run
   ```

3. Rebuild TensorRT:
   ```bash
   cd $TRT_OSSPATH
   rm -rf build
   mkdir build && cd build
   cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DCUDA_VERSION=12.8
   make -j$(nproc)
   ```

#### Solution 3: Use Docker with Matching Versions

Use official TensorRT containers with pre-configured CUDA versions:

```bash
# For CUDA 12.8
docker pull nvcr.io/nvidia/tensorrt:24.12-py3

# Run with GPU support
docker run --gpus all -it nvcr.io/nvidia/tensorrt:24.12-py3
```

### Troubleshooting Steps

1. **Check CUDA Driver Version**:
   ```bash
   nvidia-smi
   ```

2. **Check CUDA Runtime Version** (if toolkit installed):
   ```bash
   nvcc --version
   ```

3. **Check TensorRT Build Information**:
   ```bash
   ./trtexec --version
   ```

4. **Verify GPU Access**:
   ```bash
   nvidia-smi -L  # List all GPUs
   ```

5. **Check for Multiple CUDA Installations**:
   ```bash
   ls -la /usr/local/cuda*
   echo $LD_LIBRARY_PATH
   ```

6. **Clean CUDA Errors**:
   ```bash
   # Sometimes CUDA errors persist in the driver state
   sudo nvidia-smi -r  # Reset GPU (requires root)
   ```

### Enhanced Error Messages

With the fix for issue #4621, trtexec now provides:

1. **Early Version Check**: Displays driver and runtime versions before initialization
2. **Detailed Error Messages**: Explains the specific compatibility issue
3. **Actionable Solutions**: Provides step-by-step troubleshooting guidance
4. **Compatibility Status**: Clearly indicates if versions are compatible

Example output:
```
=== Device Information ===
CUDA Driver Version: 12.8
CUDA Runtime Version: 12.4
Note: CUDA Driver version is newer than Runtime version. This is supported through backward compatibility.

Available Devices:
  Device 0: "NVIDIA GeForce RTX 3090" UUID: GPU-9196782c-2fae-91c7-c24f-e9a05e4369a7
...
```

### Version Compatibility Matrix

| CUDA Runtime | Minimum Driver Version | Recommended Driver |
|--------------|------------------------|-------------------|
| 13.0         | 570.x                  | 570.x or later    |
| 12.9         | 560.x                  | 560.x or later    |
| 12.8         | 570.x                  | 570.x or later    |
| 12.4         | 550.x                  | 550.x or later    |
| 12.0         | 525.x                  | 525.x or later    |
| 11.8         | 520.x                  | 520.x or later    |

### References

- [CUDA Compatibility Guide](https://docs.nvidia.com/deploy/cuda-compatibility/)
- [CUDA Installation Guide](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/)
- [TensorRT Installation Guide](https://docs.nvidia.com/deeplearning/tensorrt/install-guide/)
- [NVIDIA Driver Downloads](https://www.nvidia.com/Download/index.aspx)

### Related Issues

- Issue #4621: trtexec failed with CUDA driver 570
- CUDA Error 35: cudaErrorInsufficientDriver

### Contributing

If you encounter CUDA version compatibility issues not covered in this guide, please:
1. Report the issue on GitHub
2. Include your driver version (`nvidia-smi`)
3. Include your CUDA runtime version
4. Include your GPU model
5. Include the full error message
