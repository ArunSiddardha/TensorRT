# Quick Start: TensorRT on Ubuntu 24.04

> **TL;DR**: Having issues installing TensorRT 10.13.3.9 on Ubuntu 24.04? Use one of these quick solutions.

## The Problem

The command from issue #4545 doesn't work for version 10.13.3.9-1+cuda12.9:
```bash
# ❌ This FAILS
apt-get install 'libnvinfer*=10.13.3.9-1+cuda12.9'
```

**Error**: Missing packages (libnvinfer-doc, cross-compilation packages)

## Quick Solutions

### 🚀 Solution 1: Use Our Script (Easiest)

```bash
# Download and run the installation script
cd /path/to/TensorRT
chmod +x docker/install_tensorrt_ubuntu2404.sh
./docker/install_tensorrt_ubuntu2404.sh 10.13.3.9-1 12.9
```

**Time**: ~5 minutes  
**Pros**: Automatic, handles missing packages  
**Cons**: Requires repository access

---

### 🐍 Solution 2: Use pip (Python Only)

```bash
pip install tensorrt
```

**Time**: ~2 minutes  
**Pros**: Fastest, no repository issues  
**Cons**: Python only, no C++ headers

---

### 📦 Solution 3: Use Tarball (Most Reliable)

```bash
# Download TensorRT
wget https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/10.14.1/tars/TensorRT-10.14.1.48.Linux.x86_64-gnu.cuda-12.9.tar.gz

# Extract
tar -xzf TensorRT-10.14.1.48.Linux.x86_64-gnu.cuda-12.9.tar.gz

# Install libraries
sudo cp -a TensorRT-10.14.1.48/lib/*.so* /usr/lib/x86_64-linux-gnu/

# Install Python bindings
pip install TensorRT-10.14.1.48/python/tensorrt-10.14.1.48-cp*-none-linux_x86_64.whl
```

**Time**: ~10 minutes  
**Pros**: No repository needed, includes everything  
**Cons**: Manual setup

---

### 🐳 Solution 4: Use Docker (For Development)

```bash
docker pull nvcr.io/nvidia/tensorrt:24.12-py3
docker run --gpus all -it nvcr.io/nvidia/tensorrt:24.12-py3
```

**Time**: ~15 minutes (first time)  
**Pros**: Pre-configured, consistent environment  
**Cons**: Requires Docker

---

### 🔧 Solution 5: Manual apt Install (Advanced)

```bash
sudo apt-get update

sudo apt-get install -y \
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

**Time**: ~5 minutes  
**Pros**: Full control, system-wide installation  
**Cons**: Manual package list, verbose

---

## Verify Installation

After installation, verify it works:

```bash
# Check version
python3 -c "import tensorrt; print(f'TensorRT {tensorrt.__version__}')"

# Check packages (if using apt)
dpkg -l | grep tensorrt

# Test trtexec (if available)
trtexec --help
```

Expected output:
```
TensorRT 10.13.3.9
```

---

## Which Solution Should I Use?

| Your Situation | Recommended Solution |
|----------------|---------------------|
| Python-only project | **Solution 2** (pip) |
| Need C++ headers | **Solution 1** (script) or **Solution 3** (tarball) |
| Development/testing | **Solution 4** (Docker) |
| Production deployment | **Solution 3** (tarball) or **Solution 1** (script) |
| CI/CD pipeline | **Solution 4** (Docker) or **Solution 2** (pip) |
| Quick test | **Solution 2** (pip) |

---

## Still Having Issues?

1. **Check prerequisites**:
   - Ubuntu 24.04 installed
   - CUDA 12.9 or 13.0 installed
   - Python 3.10+ installed

2. **Read the full guide**:
   ```bash
   cat documents/UBUNTU_24.04_INSTALLATION_GUIDE.md
   ```

3. **Check the FAQ**:
   ```bash
   cat documents/INSTALLATION_FAQ.md
   ```

4. **Report an issue**:
   - [GitHub Issues](https://github.com/NVIDIA/TensorRT/issues)
   - [NVIDIA Forums](https://forums.developer.nvidia.com/c/accelerated-computing/deep-learning/tensorrt/)

---

## What's Missing?

These packages are **not available** for version 10.13.3.9-1+cuda12.9:
- `libnvinfer-doc` (documentation)
- `*-cross-amd64` packages (cross-compilation tools)

**Do you need them?**
- ❌ No, if you're building on x86_64 for x86_64
- ❌ No, if you're doing inference only
- ✅ Yes, if you're cross-compiling for ARM/aarch64

**Workaround**: Use Docker for cross-compilation instead

---

## Why Did This Happen?

The NVIDIA repository for TensorRT 10.13.3.9-1+cuda12.9 is incomplete. The wildcard installation method from issue #4545 tries to install ALL packages, including missing ones, causing the installation to fail.

**Related Issues**:
- [Issue #4545](https://github.com/NVIDIA/TensorRT/issues/4545): Original wildcard method
- [Issue #4593](https://github.com/NVIDIA/TensorRT/issues/4593): Current repository issue

---

## Upgrade Recommendation

Consider upgrading to the latest stable version:

```bash
# Latest version (10.14.1.48) has better package availability
./docker/install_tensorrt_ubuntu2404.sh 10.14.1.48-1 12.9
```

---

**Last Updated**: January 5, 2026  
**Issue**: #4593  
**Status**: Workarounds available

For detailed information, see [UBUNTU_24.04_INSTALLATION_GUIDE.md](UBUNTU_24.04_INSTALLATION_GUIDE.md)
