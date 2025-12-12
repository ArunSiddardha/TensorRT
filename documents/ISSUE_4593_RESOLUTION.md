# Resolution for GitHub Issue #4593: Broken deb repo for Ubuntu 24.04

## Issue Summary

**Issue**: [#4593](https://github.com/NVIDIA/TensorRT/issues/4593) - Broken deb repo for Ubuntu 24.04 (trt 10.13.3.9-1+cuda12.9)

**Problem**: Users attempting to install TensorRT 10.13.3.9-1+cuda12.9 on Ubuntu 24.04 using wildcard package patterns encounter errors because the patterns match non-existent cross-compilation packages.

**Previous Working Command** (from issue #4545):
```bash
sudo apt-get install tensorrt=10.13.2.6-1+cuda12.9 \
    'python3-libnvinfer*=10.13.2.6-1+cuda12.9' \
    'libnvonnxparsers*=10.13.2.6-1+cuda12.9' \
    'libnvinfer*=10.13.2.6-1+cuda12.9'
```

**Error with TensorRT 10.13.3.9**:
```
E: Version '10.13.3.9-1+cuda12.9' for 'libnvinfer-doc' was not found
E: Version '10.13.3.9-1+cuda12.9' for 'libnvinfer-lean-dev-cross-amd64' was not found
E: Version '10.13.3.9-1+cuda12.9' for 'libnvinfer-dev-cross-amd64' was not found
E: Version '10.13.3.9-1+cuda12.9' for 'libnvinfer-dispatch-dev-cross-amd64' was not found
E: Version '10.13.3.9-1+cuda12.9' for 'libnvinfer-plugin-dev-cross-amd64' was not found
E: Version '10.13.3.9-1+cuda12.9' for 'libnvinfer-vc-plugin-dev-cross-amd64' was not found
E: Version '10.13.3.9-1+cuda12.9' for 'libnvonnxparsers-dev-cross-amd64' was not found
```

## Root Cause

The wildcard patterns (`'libnvinfer*=...'`) in the apt-get command match package names that don't exist in the repository for version 10.13.3.9:

1. **Cross-compilation packages** (`*-cross-amd64`): These packages are only available in specialized cross-compilation repositories, not in the standard CUDA repository
2. **Documentation package** (`libnvinfer-doc`): This package was removed or renamed in recent TensorRT versions
3. **Package structure changes**: The package naming and structure evolved between TensorRT versions

## Solution

### Option 1: Use Explicit Package Names (Recommended)

Install TensorRT by explicitly listing the required packages instead of using wildcards:

```bash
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
    libnvonnxparsers-dev=10.13.3.9-1+cuda12.9 \
    python3-libnvinfer=10.13.3.9-1+cuda12.9 \
    python3-libnvinfer-lean=10.13.3.9-1+cuda12.9 \
    python3-libnvinfer-dispatch=10.13.3.9-1+cuda12.9
```

### Option 2: Use the Installation Helper Script

We've provided a helper script to simplify the installation process:

```bash
# From the TensorRT repository root
./docker/install_tensorrt_deb.sh --version 10.13.3.9-1 --cuda 12.9

# Dry run to see what would be installed
./docker/install_tensorrt_deb.sh --version 10.13.3.9-1 --cuda 12.9 --dry-run

# Install without Python bindings
./docker/install_tensorrt_deb.sh --version 10.13.3.9-1 --cuda 12.9 --python no
```

### Option 3: Use the Meta-Package

Install the `tensorrt` meta-package which includes a curated set of packages:

```bash
sudo apt-get install -y tensorrt=10.13.3.9-1+cuda12.9
```

**Note**: The meta-package may not include all development headers or may include packages you don't need.

## Why Wildcards Don't Work

The wildcard pattern `'libnvinfer*=10.13.3.9-1+cuda12.9'` expands to match ALL packages starting with `libnvinfer`, including:

- Standard packages: `libnvinfer10`, `libnvinfer-dev`, etc. ✓ (exist)
- Cross-compilation packages: `libnvinfer-dev-cross-amd64`, etc. ✗ (don't exist in standard repo)
- Documentation packages: `libnvinfer-doc` ✗ (removed/renamed)

When apt-get tries to install a non-existent package with a specific version, it fails with the error shown above.

## Package Availability by Version

### TensorRT 10.13.3.9+ (Current)

**Available packages**:
- `libnvinfer10` (runtime library)
- `libnvinfer-dev` (development headers)
- `libnvinfer-lean10` (lean runtime)
- `libnvinfer-dispatch10` (dispatch runtime)
- `libnvinfer-plugin10` (plugin library)
- `python3-libnvinfer` (Python bindings)

**NOT available in standard repository**:
- `libnvinfer-doc` (removed)
- `*-cross-amd64` packages (only in cross-compilation repos)

### TensorRT 10.13.2.6 (Previous)

The wildcard approach worked in this version because the package structure was different and fewer packages matched the wildcard pattern.

## Verification

After installation, verify TensorRT is correctly installed:

```bash
# Check installed packages
dpkg -l | grep nvinfer

# Check library files
ls -la /usr/lib/x86_64-linux-gnu/libnvinfer*

# Test Python bindings
python3 -c 'import tensorrt as trt; print(f"TensorRT version: {trt.__version__}")'
```

## Additional Resources

- **Comprehensive Installation Guide**: [documents/UBUNTU_INSTALLATION_GUIDE.md](UBUNTU_INSTALLATION_GUIDE.md)
- **Installation Helper Script**: [docker/install_tensorrt_deb.sh](../docker/install_tensorrt_deb.sh)
- **TensorRT Documentation**: https://docs.nvidia.com/deeplearning/tensorrt/
- **TensorRT Installation Guide**: https://docs.nvidia.com/deeplearning/tensorrt/install-guide/

## For Future Versions

To avoid similar issues in the future:

1. **Always use explicit package names** instead of wildcards when pinning versions
2. **Check available packages** before installation:
   ```bash
   apt-cache search libnvinfer | grep "^libnvinfer"
   apt-cache madison libnvinfer10
   ```
3. **Refer to the installation guide** for the specific TensorRT version you're installing
4. **Use the helper script** provided in this repository for automated installation

## Summary

The issue is not with the repository itself, but with the installation command using wildcard patterns that match non-existent packages. The solution is to use explicit package names or the provided installation script.

**Status**: ✅ Resolved with documentation and tooling improvements
