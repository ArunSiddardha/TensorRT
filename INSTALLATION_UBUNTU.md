# TensorRT Installation Guide for Ubuntu 24.04

This guide provides detailed instructions for installing TensorRT on Ubuntu 24.04, including workarounds for known package repository issues.

## Table of Contents
- [Known Issues](#known-issues)
- [Installation Methods](#installation-methods)
  - [Method 1: Using Tar Archive (Recommended)](#method-1-using-tar-archive-recommended)
  - [Method 2: Using Python Wheel](#method-2-using-python-wheel)
  - [Method 3: Using Debian Packages (with workarounds)](#method-3-using-debian-packages-with-workarounds)
- [Verification](#verification)

## Known Issues

### TensorRT 10.13.3.9-1+cuda12.9 Debian Package Repository Issue

**Issue**: The Debian package repository for TensorRT 10.13.3.9-1+cuda12.9 on Ubuntu 24.04 is missing several cross-compilation packages, causing installation failures when using wildcard patterns.

**Affected Packages**:
- `libnvinfer-doc`
- `libnvinfer-lean-dev-cross-amd64`
- `libnvinfer-dev-cross-amd64`
- `libnvinfer-dispatch-dev-cross-amd64`
- `libnvinfer-plugin-dev-cross-amd64`
- `libnvinfer-vc-plugin-dev-cross-amd64`
- `libnvonnxparsers-dev-cross-amd64`

**Error Message**:
```
E: Version '10.13.3.9-1+cuda12.9' for 'libnvonnxparsers-dev-cross-amd64' was not found
E: Version '10.13.3.9-1+cuda12.9' for 'libnvinfer-doc' was not found
...
```

**Status**: This is a known packaging issue tracked in [GitHub Issue #4593](https://github.com/NVIDIA/TensorRT/issues/4593).

**Workarounds**: See [Method 1](#method-1-using-tar-archive-recommended) or [Method 2](#method-2-using-python-wheel) below for alternative installation methods.

## Installation Methods

### Method 1: Using Tar Archive (Recommended)

This is the most reliable method for Ubuntu 24.04 and provides full control over the installation.

#### Prerequisites
```bash
# Install CUDA Toolkit (if not already installed)
# For CUDA 12.9:
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update
sudo apt-get -y install cuda-toolkit-12-9

# For CUDA 13.0:
sudo apt-get -y install cuda-toolkit-13-0
```

#### Installation Steps

1. **Download TensorRT tar archive**:

   For CUDA 12.9:
   ```bash
   cd ~/Downloads
   wget https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/10.14.1/tars/TensorRT-10.14.1.48.Linux.x86_64-gnu.cuda-12.9.tar.gz
   tar -xvzf TensorRT-10.14.1.48.Linux.x86_64-gnu.cuda-12.9.tar.gz
   ```

   For CUDA 13.0:
   ```bash
   cd ~/Downloads
   wget https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/10.14.1/tars/TensorRT-10.14.1.48.Linux.x86_64-gnu.cuda-13.0.tar.gz
   tar -xvzf TensorRT-10.14.1.48.Linux.x86_64-gnu.cuda-13.0.tar.gz
   ```

2. **Install TensorRT libraries**:
   ```bash
   cd TensorRT-10.14.1.48
   
   # Copy libraries to system path
   sudo cp -a lib/*.so* /usr/lib/x86_64-linux-gnu/
   
   # Update library cache
   sudo ldconfig
   ```

3. **Install Python bindings** (optional):
   ```bash
   # For Python 3.12
   pip install python/tensorrt-10.14.1.48-cp312-none-linux_x86_64.whl
   
   # For Python 3.11
   pip install python/tensorrt-10.14.1.48-cp311-none-linux_x86_64.whl
   
   # For Python 3.10
   pip install python/tensorrt-10.14.1.48-cp310-none-linux_x86_64.whl
   ```

4. **Set environment variables**:
   ```bash
   export TRT_LIBPATH=/usr/lib/x86_64-linux-gnu/
   export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$TRT_LIBPATH
   
   # Add to ~/.bashrc for persistence
   echo 'export TRT_LIBPATH=/usr/lib/x86_64-linux-gnu/' >> ~/.bashrc
   echo 'export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$TRT_LIBPATH' >> ~/.bashrc
   ```

### Method 2: Using Python Wheel

This method is ideal if you only need Python bindings and don't require the C++ libraries or development headers.

```bash
# Install TensorRT Python package from PyPI
pip install tensorrt

# Verify installation
python -c "import tensorrt; print(tensorrt.__version__)"
```

**Note**: The PyPI package includes the necessary runtime libraries but may not include all development headers and tools.

### Method 3: Using Debian Packages (with workarounds)

**Warning**: This method may fail with TensorRT 10.13.3.9-1+cuda12.9 due to repository issues. Use Method 1 or Method 2 instead.

If you still want to attempt Debian package installation:

#### For TensorRT 10.14.1 or newer (when repository is fixed):

1. **Add NVIDIA package repositories**:
   ```bash
   # Add CUDA repository
   wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
   sudo dpkg -i cuda-keyring_1.1-1_all.deb
   sudo apt-get update
   ```

2. **Install TensorRT core packages** (without wildcards):
   ```bash
   sudo apt-get install -y \
     libnvinfer10 \
     libnvinfer-plugin10 \
     libnvinfer-dispatch10 \
     libnvinfer-lean10 \
     libnvinfer-vc-plugin10 \
     libnvonnxparsers10 \
     libnvinfer-headers-dev \
     libnvinfer-headers-plugin-dev \
     python3-libnvinfer
   ```

3. **Install development packages** (if needed):
   ```bash
   sudo apt-get install -y \
     libnvinfer-dev \
     libnvinfer-plugin-dev \
     libnvonnxparsers-dev
   ```

#### Workaround for version-specific installation:

If you need a specific version and encounter missing cross-compilation packages, install only the core packages without wildcards:

```bash
# Install specific version without cross-compilation packages
sudo DEBIAN_FRONTEND=noninteractive apt-get install --allow-downgrades -y \
  libnvinfer10=10.13.3.9-1+cuda12.9 \
  libnvinfer-plugin10=10.13.3.9-1+cuda12.9 \
  libnvinfer-dispatch10=10.13.3.9-1+cuda12.9 \
  libnvinfer-lean10=10.13.3.9-1+cuda12.9 \
  libnvinfer-vc-plugin10=10.13.3.9-1+cuda12.9 \
  libnvonnxparsers10=10.13.3.9-1+cuda12.9 \
  python3-libnvinfer=10.13.3.9-1+cuda12.9
```

**Note**: This installs only runtime libraries. Development headers may need to be installed separately or obtained from the tar archive.

## Verification

After installation, verify TensorRT is correctly installed:

### Verify C++ Libraries
```bash
# Check if libraries are available
ldconfig -p | grep nvinfer

# Expected output should include:
# libnvinfer.so.10 (libc6,x86-64) => /usr/lib/x86_64-linux-gnu/libnvinfer.so.10
# libnvinfer_plugin.so.10 (libc6,x86-64) => /usr/lib/x86_64-linux-gnu/libnvinfer_plugin.so.10
```

### Verify Python Bindings
```bash
python3 -c "import tensorrt; print('TensorRT version:', tensorrt.__version__)"
```

### Test with Sample Application
```bash
# Clone TensorRT OSS repository
git clone -b main https://github.com/nvidia/TensorRT TensorRT
cd TensorRT
git submodule update --init --recursive

# Build and run a sample (requires CUDA and development tools)
cd samples/python/refactored/1_run_onnx_with_tensorrt
python3 sample.py
```

## Additional Resources

- [TensorRT Official Documentation](https://docs.nvidia.com/deeplearning/tensorrt/)
- [TensorRT Installation Guide](https://docs.nvidia.com/deeplearning/tensorrt/install-guide/index.html)
- [TensorRT GitHub Repository](https://github.com/NVIDIA/TensorRT)
- [TensorRT Release Notes](https://docs.nvidia.com/deeplearning/tensorrt/release-notes/index.html)

## Troubleshooting

### Issue: Library not found errors
```bash
# Ensure LD_LIBRARY_PATH is set correctly
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/lib/x86_64-linux-gnu/
sudo ldconfig
```

### Issue: Python import errors
```bash
# Reinstall Python wheel
pip uninstall tensorrt
pip install --no-cache-dir tensorrt
```

### Issue: CUDA version mismatch
Ensure your CUDA installation matches the TensorRT version you're installing. TensorRT 10.14.1 supports CUDA 12.9 and 13.0.

```bash
# Check CUDA version
nvcc --version
```

## Support

For issues and questions:
- Report bugs: [TensorRT GitHub Issues](https://github.com/NVIDIA/TensorRT/issues)
- Community forum: [NVIDIA Developer Forums](https://forums.developer.nvidia.com/c/accelerated-computing/deep-learning/tensorrt/)
- Enterprise support: [NVIDIA AI Enterprise](https://www.nvidia.com/en-us/data-center/products/ai-enterprise/)
