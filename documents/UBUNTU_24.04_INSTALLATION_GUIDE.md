# TensorRT Installation Guide for Ubuntu 24.04

## Issue #4593: Broken deb repo for Ubuntu 24.04 (TensorRT 10.13.3.9-1+cuda12.9)

### Problem Description

When attempting to install TensorRT 10.13.3.9-1+cuda12.9 on Ubuntu 24.04 using the wildcard installation method recommended in issue #4545, the following packages are reported as missing from the NVIDIA repository:

- `libnvinfer-doc`
- `libnvinfer-lean-dev-cross-amd64`
- `libnvinfer-dev-cross-amd64`
- `libnvonnxparsers-dev-cross-amd64`
- `libnvinfer-dispatch-dev-cross-amd64`
- `libnvinfer-plugin-dev-cross-amd64`
- `libnvinfer-vc-plugin-dev-cross-amd64`

### Root Cause

The NVIDIA repository for TensorRT 10.13.3.9-1+cuda12.9 is missing several packages:
1. **Documentation package** (`libnvinfer-doc`) - This package does not exist for version 10.13.3.9
2. **Cross-compilation packages** (`*-cross-amd64`) - These packages are not available in the repository for this version

The wildcard pattern `'*=10.13.3.9-1+cuda12.9'` attempts to install ALL packages matching the pattern, including these missing packages, causing the installation to fail.

### Solution

#### Option 1: Install Core Packages Only (Recommended)

Install only the essential TensorRT packages without documentation and cross-compilation tools:

```bash
sudo apt-get update

# Install TensorRT runtime and development packages
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y \
    tensorrt=10.13.3.9-1+cuda12.9 \
    libnvinfer10=10.13.3.9-1+cuda12.9 \
    libnvinfer-dev=10.13.3.9-1+cuda12.9 \
    libnvinfer-plugin10=10.13.3.9-1+cuda12.9 \
    libnvinfer-plugin-dev=10.13.3.9-1+cuda12.9 \
    libnvinfer-lean10=10.13.3.9-1+cuda12.9 \
    libnvinfer-lean-dev=10.13.3.9-1+cuda12.9 \
    libnvinfer-dispatch10=10.13.3.9-1+cuda12.9 \
    libnvinfer-dispatch-dev=10.13.3.9-1+cuda12.9 \
    libnvinfer-vc-plugin10=10.13.3.9-1+cuda12.9 \
    libnvinfer-vc-plugin-dev=10.13.3.9-1+cuda12.9 \
    libnvonnxparsers10=10.13.3.9-1+cuda12.9 \
    libnvonnxparsers-dev=10.13.3.9-1+cuda12.9 \
    python3-libnvinfer=10.13.3.9-1+cuda12.9 \
    python3-libnvinfer-dev=10.13.3.9-1+cuda12.9 \
    python3-libnvinfer-lean=10.13.3.9-1+cuda12.9 \
    python3-libnvinfer-dispatch=10.13.3.9-1+cuda12.9
```

#### Option 2: Use Selective Wildcard Installation

If you prefer using wildcards but want to exclude problematic packages:

```bash
# Install main packages with wildcards, excluding cross-compilation packages
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y \
    tensorrt=10.13.3.9-1+cuda12.9 \
    'libnvinfer10*=10.13.3.9-1+cuda12.9' \
    'libnvonnxparsers10*=10.13.3.9-1+cuda12.9' \
    'python3-libnvinfer*=10.13.3.9-1+cuda12.9'

# Note: This will still fail if libnvinfer-doc is matched by the wildcard
```

#### Option 3: Use TensorRT from Tarball

Download and install TensorRT from the official tarball instead of using apt:

```bash
# Download TensorRT 10.14.1.48 (latest stable version)
cd ~/Downloads
wget https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/10.14.1/tars/TensorRT-10.14.1.48.Linux.x86_64-gnu.cuda-12.9.tar.gz

# Extract and install
tar -xzf TensorRT-10.14.1.48.Linux.x86_64-gnu.cuda-12.9.tar.gz
export TRT_LIBPATH=$(pwd)/TensorRT-10.14.1.48

# Copy libraries to system path
sudo cp -a TensorRT-10.14.1.48/lib/*.so* /usr/lib/x86_64-linux-gnu/

# Install Python wheel
pip install TensorRT-10.14.1.48/python/tensorrt-*-cp*-none-linux_x86_64.whl
```

#### Option 4: Use Python Wheel Installation

Install TensorRT via pip (recommended for Python-only usage):

```bash
pip install tensorrt
```

This method installs the latest stable TensorRT version and avoids repository issues entirely.

### Verification

After installation, verify TensorRT is correctly installed:

```bash
# Check installed packages
dpkg -l | grep -i tensorrt
dpkg -l | grep -i libnvinfer

# Verify Python bindings
python3 -c "import tensorrt; print(tensorrt.__version__)"

# Check library paths
ldconfig -p | grep nvinfer
```

### Available Packages for TensorRT 10.x on Ubuntu 24.04

The following packages are typically available in the NVIDIA repository:

**Runtime Libraries:**
- `libnvinfer10` - Core TensorRT runtime
- `libnvinfer-plugin10` - Plugin libraries
- `libnvinfer-vc-plugin10` - VC plugin runtime
- `libnvinfer-lean10` - Lean runtime variant
- `libnvinfer-dispatch10` - Dispatch runtime
- `libnvonnxparsers10` - ONNX parser library

**Development Packages:**
- `libnvinfer-dev` - Development headers and libraries
- `libnvinfer-plugin-dev` - Plugin development files
- `libnvinfer-vc-plugin-dev` - VC plugin development files
- `libnvinfer-lean-dev` - Lean runtime development files
- `libnvinfer-dispatch-dev` - Dispatch development files
- `libnvonnxparsers-dev` - ONNX parser development files

**Python Bindings:**
- `python3-libnvinfer` - Python 3 bindings
- `python3-libnvinfer-dev` - Python 3 development package
- `python3-libnvinfer-lean` - Python 3 lean runtime bindings
- `python3-libnvinfer-dispatch` - Python 3 dispatch runtime bindings

**Meta Packages:**
- `tensorrt` - Meta package (installs all components)
- `tensorrt-dev` - Development meta package
- `tensorrt-libs` - Libraries meta package

**Utilities:**
- `libnvinfer-bin` - TensorRT binary utilities (trtexec, etc.)

### Packages NOT Available in Version 10.13.3.9-1+cuda12.9

The following packages are **missing** from the repository and should NOT be included in installation commands:

- `libnvinfer-doc` - Documentation package (does not exist)
- `libnvinfer-*-cross-amd64` - All cross-compilation packages
- `libnvonnxparsers-*-cross-amd64` - ONNX parser cross-compilation packages

### Best Practices

1. **Avoid using broad wildcards** (`*=version`) that may match non-existent packages
2. **Explicitly list required packages** to avoid installation failures
3. **Use the latest stable version** (10.14.1.48) when possible
4. **Consider pip installation** for Python-only workflows
5. **Use Docker containers** from NGC for consistent environments

### Related Issues

- Issue #4545: tensorrt=10.13.2.6-1+cuda12.9 installation issues after CUDA 13 release
- Issue #4593: Broken deb repo for Ubuntu 24.04 (trt 10.13.3.9-1+cuda12.9)

### Additional Resources

- [TensorRT Installation Guide](https://docs.nvidia.com/deeplearning/tensorrt/install-guide/index.html)
- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html)
- [NVIDIA NGC Catalog](https://catalog.ngc.nvidia.com/)
- [TensorRT GitHub Repository](https://github.com/NVIDIA/TensorRT)

### Support

For issues with NVIDIA package repositories, please report them on the [TensorRT GitHub Issues](https://github.com/NVIDIA/TensorRT/issues) page.
