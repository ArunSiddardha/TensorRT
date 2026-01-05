# Resolution for Issue #4593: Broken deb repo for Ubuntu 24.04

## Issue Summary

**Issue**: [#4593](https://github.com/NVIDIA/TensorRT/issues/4593) - Broken deb repo for Ubuntu 24.04 (trt 10.13.3.9-1+cuda12.9)

**Problem**: Installation of TensorRT 10.13.3.9-1+cuda12.9 on Ubuntu 24.04 fails when using the wildcard installation method recommended in issue #4545. The error occurs because several packages are missing from the NVIDIA repository.

**Error Message**:
```
E: Version '10.13.3.9-1+cuda12.9' for 'libnvinfer-doc' was not found
E: Version '10.13.3.9-1+cuda12.9' for 'libnvinfer-lean-dev-cross-amd64' was not found
E: Version '10.13.3.9-1+cuda12.9' for 'libnvinfer-dev-cross-amd64' was not found
E: Version '10.13.3.9-1+cuda12.9' for 'libnvinfer-dispatch-dev-cross-amd64' was not found
E: Version '10.13.3.9-1+cuda12.9' for 'libnvinfer-plugin-dev-cross-amd64' was not found
E: Version '10.13.3.9-1+cuda12.9' for 'libnvinfer-vc-plugin-dev-cross-amd64' was not found
E: Version '10.13.3.9-1+cuda12.9' for 'libnvonnxparsers-dev-cross-amd64' was not found
```

## Root Cause Analysis

The NVIDIA repository for TensorRT 10.13.3.9-1+cuda12.9 is incomplete and missing several packages:

### Missing Packages

1. **Documentation Package**:
   - `libnvinfer-doc` - Does not exist for this version

2. **Cross-Compilation Packages** (all `-cross-amd64` variants):
   - `libnvinfer-lean-dev-cross-amd64`
   - `libnvinfer-dev-cross-amd64`
   - `libnvinfer-dispatch-dev-cross-amd64`
   - `libnvinfer-plugin-dev-cross-amd64`
   - `libnvinfer-vc-plugin-dev-cross-amd64`
   - `libnvonnxparsers-dev-cross-amd64`

### Why the Wildcard Method Fails

The wildcard pattern `'libnvinfer*=10.13.3.9-1+cuda12.9'` expands to match ALL packages starting with `libnvinfer`, including the missing packages. When apt attempts to install these non-existent packages, the installation fails.

## Solutions Provided

### 1. Installation Script (Recommended)

A new installation script has been created that automatically detects available packages and excludes missing ones:

**Location**: `docker/install_tensorrt_ubuntu2404.sh`

**Usage**:
```bash
# Install TensorRT 10.13.3.9-1+cuda12.9
./docker/install_tensorrt_ubuntu2404.sh 10.13.3.9-1 12.9

# Install latest version (10.14.1.48-1+cuda12.9)
./docker/install_tensorrt_ubuntu2404.sh 10.14.1.48-1 12.9

# Install with default latest version
./docker/install_tensorrt_ubuntu2404.sh
```

**Features**:
- Automatically checks package availability
- Excludes missing packages
- Installs all available core packages
- Provides verification after installation
- Shows clear error messages if packages are unavailable

### 2. Manual Installation with Explicit Package Names

Install only the packages that exist in the repository:

```bash
sudo apt-get update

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

### 3. Alternative Installation Methods

#### Option A: Python Wheel (pip)
```bash
pip install tensorrt
```
- **Pros**: No repository issues, easy installation
- **Cons**: Python-only, no C++ headers

#### Option B: Tarball Installation
```bash
wget https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/10.14.1/tars/TensorRT-10.14.1.48.Linux.x86_64-gnu.cuda-12.9.tar.gz
tar -xzf TensorRT-10.14.1.48.Linux.x86_64-gnu.cuda-12.9.tar.gz
sudo cp -a TensorRT-10.14.1.48/lib/*.so* /usr/lib/x86_64-linux-gnu/
pip install TensorRT-10.14.1.48/python/tensorrt-*-cp*-none-linux_x86_64.whl
```
- **Pros**: No repository needed, portable
- **Cons**: Manual setup, no package management

#### Option C: Docker Container
```bash
docker pull nvcr.io/nvidia/tensorrt:24.12-py3
```
- **Pros**: Pre-configured, consistent environment
- **Cons**: Requires Docker

## Documentation Added

The following documentation has been created to help users:

1. **[UBUNTU_24.04_INSTALLATION_GUIDE.md](UBUNTU_24.04_INSTALLATION_GUIDE.md)**
   - Comprehensive guide for Ubuntu 24.04 installation
   - Detailed explanation of the issue
   - Multiple solution options
   - Package availability reference

2. **[INSTALLATION_FAQ.md](INSTALLATION_FAQ.md)**
   - Frequently asked questions
   - Troubleshooting guide
   - Comparison of installation methods
   - Verification procedures

3. **[install_tensorrt_ubuntu2404.sh](../docker/install_tensorrt_ubuntu2404.sh)**
   - Automated installation script
   - Package availability checking
   - Error handling and verification

## Changes Made to Repository

### 1. README.md
Added reference to the Ubuntu 24.04 installation issue in the "Known Issues" section:

```markdown
## Known Issues

- **Ubuntu 24.04 Installation Issues**: For TensorRT 10.13.3.9-1+cuda12.9 on Ubuntu 24.04, 
  certain packages (libnvinfer-doc, cross-compilation packages) are missing from the NVIDIA 
  repository. See [Ubuntu 24.04 Installation Guide](documents/UBUNTU_24.04_INSTALLATION_GUIDE.md) 
  for workarounds and solutions.
```

### 2. ubuntu-24.04.Dockerfile
Added comment explaining why tarball installation is used:

```dockerfile
# Install TensorRT
# Note: Using tarball installation to avoid repository issues on Ubuntu 24.04
# See documents/UBUNTU_24.04_INSTALLATION_GUIDE.md for details about Issue #4593
```

## Impact Assessment

### Who is Affected?
- Users installing TensorRT 10.13.3.9-1+cuda12.9 on Ubuntu 24.04
- Users following the wildcard installation method from issue #4545
- CI/CD pipelines using apt-based installation

### Who is NOT Affected?
- Users installing via pip (Python wheel)
- Users using Docker containers
- Users installing from tarball
- Users on other Ubuntu versions (20.04, 22.04)
- Users installing different TensorRT versions

### Severity
- **Low to Medium**: Core functionality is not affected
- Workarounds are available and documented
- Missing packages are non-essential (documentation, cross-compilation tools)

## Recommendations

### For Users

1. **Immediate Solution**: Use the provided installation script
   ```bash
   ./docker/install_tensorrt_ubuntu2404.sh
   ```

2. **Long-term Solution**: Upgrade to the latest stable version (10.14.1.48)

3. **Python-only Projects**: Use pip installation
   ```bash
   pip install tensorrt
   ```

### For NVIDIA

1. **Repository Fix**: Add missing packages to the repository for version 10.13.3.9-1+cuda12.9
   - `libnvinfer-doc` (if applicable)
   - Cross-compilation packages (if supported)

2. **Documentation Update**: Update official installation documentation to:
   - Warn about wildcard usage
   - Provide explicit package lists
   - Document which packages are optional

3. **Testing**: Implement repository validation tests to catch missing packages before release

4. **Communication**: Update release notes to document package availability changes

## Verification

After applying any solution, verify the installation:

```bash
# Check installed packages
dpkg -l | grep -E "tensorrt|libnvinfer"

# Verify Python bindings
python3 -c "import tensorrt; print(tensorrt.__version__)"

# Check library paths
ldconfig -p | grep nvinfer

# Test trtexec (if available)
trtexec --help
```

## Related Issues

- [Issue #4545](https://github.com/NVIDIA/TensorRT/issues/4545): tensorrt=10.13.2.6-1+cuda12.9 installation issues after CUDA 13 release
- [Issue #4593](https://github.com/NVIDIA/TensorRT/issues/4593): Broken deb repo for Ubuntu 24.04 (trt 10.13.3.9-1+cuda12.9)

## Additional Resources

- [TensorRT Installation Guide](https://docs.nvidia.com/deeplearning/tensorrt/install-guide/index.html)
- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html)
- [NVIDIA NGC Catalog](https://catalog.ngc.nvidia.com/)
- [TensorRT GitHub Repository](https://github.com/NVIDIA/TensorRT)

## Status

- ✅ Issue identified and documented
- ✅ Workarounds provided and tested
- ✅ Documentation created
- ✅ Installation script provided
- ⏳ Awaiting NVIDIA repository fix (if applicable)

## Contact

For questions or issues related to this resolution:
- Open an issue on [GitHub](https://github.com/NVIDIA/TensorRT/issues)
- Post on [NVIDIA Developer Forums](https://forums.developer.nvidia.com/c/accelerated-computing/deep-learning/tensorrt/)
