# Known Issues

This document tracks known issues with TensorRT OSS and provides workarounds where available.

## Installation Issues

### Ubuntu 24.04: Broken Debian Package Repository for TensorRT 10.13.3.9-1+cuda12.9

**Issue ID**: [#4593](https://github.com/NVIDIA/TensorRT/issues/4593)

**Affected Versions**: TensorRT 10.13.3.9-1+cuda12.9

**Platforms**: Ubuntu 24.04

**Description**: 
The Debian package repository for TensorRT 10.13.3.9-1+cuda12.9 on Ubuntu 24.04 is missing several cross-compilation development packages. When attempting to install TensorRT using wildcard patterns (as recommended in issue #4545), the installation fails with errors indicating that the following packages cannot be found:

- `libnvinfer-doc`
- `libnvinfer-lean-dev-cross-amd64`
- `libnvinfer-dev-cross-amd64`
- `libnvinfer-dispatch-dev-cross-amd64`
- `libnvinfer-plugin-dev-cross-amd64`
- `libnvinfer-vc-plugin-dev-cross-amd64`
- `libnvonnxparsers-dev-cross-amd64`

**Error Example**:
```bash
$ sudo apt-get install tensorrt=10.13.3.9-1+cuda12.9 \
    'python3-libnvinfer*=10.13.3.9-1+cuda12.9' \
    'libnvonnxparsers*=10.13.3.9-1+cuda12.9' \
    'libnvinfer*=10.13.3.9-1+cuda12.9'

E: Version '10.13.3.9-1+cuda12.9' for 'libnvonnxparsers-dev-cross-amd64' was not found
E: Version '10.13.3.9-1+cuda12.9' for 'libnvinfer-doc' was not found
E: Version '10.13.3.9-1+cuda12.9' for 'libnvinfer-lean-dev-cross-amd64' was not found
...
```

**Root Cause**: 
This appears to be a packaging/repository synchronization issue where the metadata references packages that are not actually available in the repository for this specific version and platform combination.

**Workarounds**:

1. **Use Tar Archive Installation (Recommended)**:
   Download and install TensorRT from the tar.gz archive instead of using Debian packages. See the [Ubuntu Installation Guide](INSTALLATION_UBUNTU.md#method-1-using-tar-archive-recommended) for detailed instructions.

2. **Use Python Wheel Installation**:
   If you only need Python bindings, install via pip:
   ```bash
   pip install tensorrt
   ```

3. **Install Core Packages Only**:
   Install only the runtime packages without wildcards:
   ```bash
   sudo apt-get install -y \
     libnvinfer10=10.13.3.9-1+cuda12.9 \
     libnvinfer-plugin10=10.13.3.9-1+cuda12.9 \
     libnvinfer-dispatch10=10.13.3.9-1+cuda12.9 \
     libnvinfer-lean10=10.13.3.9-1+cuda12.9 \
     libnvinfer-vc-plugin10=10.13.3.9-1+cuda12.9 \
     libnvonnxparsers10=10.13.3.9-1+cuda12.9 \
     python3-libnvinfer=10.13.3.9-1+cuda12.9
   ```
   Note: This installs only runtime libraries. Development headers may need to be obtained from the tar archive.

4. **Upgrade to TensorRT 10.14.1**:
   If possible, upgrade to TensorRT 10.14.1.48 which may have resolved repository issues.

**Status**: Open - Awaiting fix from NVIDIA package maintainers

**References**:
- GitHub Issue: https://github.com/NVIDIA/TensorRT/issues/4593
- Related Issue: https://github.com/NVIDIA/TensorRT/issues/4545
- Ubuntu Installation Guide: [INSTALLATION_UBUNTU.md](INSTALLATION_UBUNTU.md)

---

### CUDA 13.0 Release: Package Dependency Conflicts with CUDA 12.9

**Issue ID**: [#4545](https://github.com/NVIDIA/TensorRT/issues/4545)

**Affected Versions**: TensorRT 10.13.2.6-1+cuda12.9 and earlier

**Description**: 
After the release of CUDA 13.0, the package solver may incorrectly select CUDA 13.0 variants of TensorRT packages when attempting to install CUDA 12.9 versions, leading to dependency conflicts.

**Workaround**:
Explicitly specify the CUDA version suffix when installing:
```bash
sudo apt-get install --allow-downgrades -y \
  tensorrt=10.13.2.6-1+cuda12.9 \
  'python3-libnvinfer*=10.13.2.6-1+cuda12.9' \
  'libnvonnxparsers*=10.13.2.6-1+cuda12.9' \
  'libnvinfer*=10.13.2.6-1+cuda12.9'
```

**Status**: Resolved in newer versions with improved package metadata

---

## Build Issues

### Cross-Compilation Package Dependencies

**Description**: 
Cross-compilation development packages (e.g., `*-cross-amd64`) may not be available for all TensorRT versions in Debian repositories.

**Workaround**: 
If you don't need cross-compilation support, install only the native architecture packages. For cross-compilation, use the tar archive installation method and manually set up the cross-compilation toolchain.

---

## Runtime Issues

For runtime issues, please refer to the [TensorRT Release Notes](https://docs.nvidia.com/deeplearning/tensorrt/release-notes/index.html).

---

## Reporting New Issues

If you encounter a new issue:

1. Check the [TensorRT GitHub Issues](https://github.com/NVIDIA/TensorRT/issues) to see if it's already reported
2. Review the [TensorRT Release Notes](https://docs.nvidia.com/deeplearning/tensorrt/release-notes/index.html)
3. If it's a new issue, please [create a new issue](https://github.com/NVIDIA/TensorRT/issues/new/choose) with:
   - Detailed description of the problem
   - TensorRT version
   - CUDA version
   - Operating system and version
   - Steps to reproduce
   - Error messages and logs

---

## Additional Resources

- [TensorRT Documentation](https://docs.nvidia.com/deeplearning/tensorrt/)
- [TensorRT Installation Guide](https://docs.nvidia.com/deeplearning/tensorrt/install-guide/index.html)
- [Ubuntu 24.04 Installation Guide](INSTALLATION_UBUNTU.md)
- [TensorRT Release Notes](https://docs.nvidia.com/deeplearning/tensorrt/release-notes/index.html)
- [NVIDIA Developer Forums](https://forums.developer.nvidia.com/c/accelerated-computing/deep-learning/tensorrt/)
