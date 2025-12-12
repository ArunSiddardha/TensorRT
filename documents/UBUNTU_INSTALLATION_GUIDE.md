# TensorRT Installation Guide for Ubuntu 24.04

This guide provides instructions for installing TensorRT on Ubuntu 24.04 using Debian packages from NVIDIA's repository.

## Table of Contents
- [Prerequisites](#prerequisites)
- [Installation Methods](#installation-methods)
  - [Method 1: Install Specific Core Packages (Recommended)](#method-1-install-specific-core-packages-recommended)
  - [Method 2: Install Meta-Package](#method-2-install-meta-package)
- [Common Issues](#common-issues)
- [Verification](#verification)

## Prerequisites

1. **CUDA Toolkit**: Install CUDA 12.9 or 13.0
   ```bash
   # Add NVIDIA package repositories
   wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
   sudo dpkg -i cuda-keyring_1.1-1_all.deb
   sudo apt-get update
   
   # Install CUDA (example for CUDA 12.9)
   sudo apt-get install -y cuda-toolkit-12-9
   ```

2. **cuDNN** (optional but recommended):
   ```bash
   sudo apt-get install -y cudnn9-cuda-12
   ```

3. **Add TensorRT Repository**:
   ```bash
   # The TensorRT packages are available in NVIDIA's CUDA repository
   # which should already be configured if you installed CUDA above
   sudo apt-get update
   ```

## Installation Methods

### Method 1: Install Specific Core Packages (Recommended)

This method installs only the core TensorRT packages without cross-compilation tools, which is suitable for most users.

#### For TensorRT 10.13.3.9+ with CUDA 12.9:

```bash
# Install core TensorRT runtime and development packages
sudo apt-get install -y \
    libnvinfer10=10.13.3.9-1+cuda12.9 \
    libnvinfer-headers-dev=10.13.3.9-1+cuda12.9 \
    libnvinfer-dev=10.13.3.9-1+cuda12.9 \
    libnvinfer-lean10=10.13.3.9-1+cuda12.9 \
    libnvinfer-lean-dev=10.13.3.9-1+cuda12.9 \
    libnvinfer-dispatch10=10.13.3.9-1+cuda12.9 \
    libnvinfer-dispatch-dev=10.13.3.9-1+cuda12.9 \
    libnvinfer-plugin10=10.13.3.9-1+cuda12.9 \
    libnvinfer-plugin-dev=10.13.3.9-1+cuda12.9 \
    libnvinfer-vc-plugin10=10.13.3.9-1+cuda12.9 \
    libnvinfer-vc-plugin-dev=10.13.3.9-1+cuda12.9 \
    libnvonnxparsers10=10.13.3.9-1+cuda12.9 \
    libnvonnxparsers-dev=10.13.3.9-1+cuda12.9
```

#### For Python Support:

```bash
# Install Python bindings
sudo apt-get install -y \
    python3-libnvinfer=10.13.3.9-1+cuda12.9 \
    python3-libnvinfer-lean=10.13.3.9-1+cuda12.9 \
    python3-libnvinfer-dispatch=10.13.3.9-1+cuda12.9
```

#### For TensorRT Utilities:

```bash
# Install additional utilities (optional)
sudo apt-get install -y \
    libnvinfer-samples=10.13.3.9-1+cuda12.9 \
    libnvinfer-bin=10.13.3.9-1+cuda12.9
```

### Method 2: Install Meta-Package

The `tensorrt` meta-package installs a curated set of TensorRT packages:

```bash
sudo apt-get install -y tensorrt=10.13.3.9-1+cuda12.9
```

**Note**: This will install the default set of packages defined by the meta-package, which may not include all development headers or may include packages you don't need.

## Common Issues

### Issue #4593: Wildcard Package Installation Fails

**Problem**: Using wildcard patterns like `'libnvinfer*=10.13.3.9-1+cuda12.9'` attempts to install cross-compilation packages that don't exist in the repository:
- `libnvinfer-doc` (removed in recent versions)
- `libnvinfer-*-cross-amd64` packages (only available for cross-compilation builds)

**Error Example**:
```
E: Version '10.13.3.9-1+cuda12.9' for 'libnvinfer-doc' was not found
E: Version '10.13.3.9-1+cuda12.9' for 'libnvinfer-dev-cross-amd64' was not found
```

**Solution**: Use the explicit package list from [Method 1](#method-1-install-specific-core-packages-recommended) instead of wildcards.

### Checking Available Packages

To see which TensorRT packages are available in your repository:

```bash
apt-cache search libnvinfer | grep "^libnvinfer"
apt-cache policy libnvinfer10
```

To list all available versions:

```bash
apt-cache madison libnvinfer10
```

### Version Pinning

To prevent automatic updates, you can hold packages at specific versions:

```bash
sudo apt-mark hold libnvinfer10 libnvinfer-dev python3-libnvinfer
```

To unhold:

```bash
sudo apt-mark unhold libnvinfer10 libnvinfer-dev python3-libnvinfer
```

## Verification

After installation, verify TensorRT is correctly installed:

### Check Installed Packages:

```bash
dpkg -l | grep nvinfer
```

### Check Library Files:

```bash
ls -la /usr/lib/x86_64-linux-gnu/libnvinfer*
```

### Test Python Bindings:

```python
import tensorrt as trt
print(f"TensorRT version: {trt.__version__}")
```

### Check TensorRT Version:

```bash
dpkg -l | grep libnvinfer10 | head -1
```

## Additional Resources

- [TensorRT Documentation](https://docs.nvidia.com/deeplearning/tensorrt/)
- [TensorRT Installation Guide](https://docs.nvidia.com/deeplearning/tensorrt/install-guide/)
- [TensorRT Release Notes](https://docs.nvidia.com/deeplearning/tensorrt/release-notes/)
- [TensorRT OSS GitHub](https://github.com/NVIDIA/TensorRT)

## Troubleshooting

### Missing Dependencies

If you encounter missing dependency errors, ensure CUDA and cuDNN are properly installed:

```bash
# Check CUDA installation
nvcc --version

# Check cuDNN installation
dpkg -l | grep cudnn
```

### Repository Issues

If packages are not found, verify the NVIDIA repository is configured:

```bash
# Check repository configuration
grep -r "developer.download.nvidia.com" /etc/apt/sources.list.d/

# Update package lists
sudo apt-get update
```

### Conflicting Versions

If you have multiple TensorRT versions installed, remove old versions first:

```bash
# List installed TensorRT packages
dpkg -l | grep nvinfer

# Remove old versions (example)
sudo apt-get remove --purge 'libnvinfer*' 'python3-libnvinfer*'

# Then install the desired version
```

## Notes for Different TensorRT Versions

The package names and structure may vary between TensorRT versions:

- **TensorRT 10.x**: Uses `libnvinfer10`, `libnvinfer-lean10`, etc.
- **TensorRT 8.x**: Uses `libnvinfer8`, `libnvinfer-plugin8`, etc.

Always check the available packages for your specific version using `apt-cache search`.

## Cross-Compilation Packages

If you need cross-compilation support (e.g., for Jetson platforms), you'll need to:

1. Use the appropriate cross-compilation Docker container from the TensorRT OSS repository
2. Or manually install the cross-compilation toolchain and corresponding `-cross-*` packages if available

For most users developing on x86_64 Ubuntu systems, cross-compilation packages are not needed.
