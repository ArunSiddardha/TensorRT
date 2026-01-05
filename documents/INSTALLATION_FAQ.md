# TensorRT Installation FAQ

## Common Installation Issues and Solutions

### Q1: Why does the wildcard installation command fail on Ubuntu 24.04?

**Issue**: The command `apt-get install 'libnvinfer*=10.13.3.9-1+cuda12.9'` fails with errors about missing packages.

**Answer**: The wildcard pattern `*` matches ALL packages that start with the prefix, including packages that don't exist in the repository. For TensorRT 10.13.3.9-1+cuda12.9, several packages are missing:
- `libnvinfer-doc` - Documentation package
- `libnvinfer-*-cross-amd64` - Cross-compilation packages

**Solution**: Use explicit package names instead of wildcards, or use the provided installation script:
```bash
./docker/install_tensorrt_ubuntu2404.sh 10.13.3.9-1 12.9
```

### Q2: What packages are missing from TensorRT 10.13.3.9-1+cuda12.9?

**Answer**: The following packages are not available in the NVIDIA repository for this version:
- `libnvinfer-doc`
- `libnvinfer-lean-dev-cross-amd64`
- `libnvinfer-dev-cross-amd64`
- `libnvonnxparsers-dev-cross-amd64`
- `libnvinfer-dispatch-dev-cross-amd64`
- `libnvinfer-plugin-dev-cross-amd64`
- `libnvinfer-vc-plugin-dev-cross-amd64`

These packages are either:
1. Documentation packages that may not be essential for runtime
2. Cross-compilation tools for building on x86_64 for other architectures

### Q3: Do I need the missing packages?

**Answer**: Most users do NOT need these packages:

**You DON'T need them if:**
- You're building and running TensorRT applications on the same architecture (x86_64)
- You're using TensorRT for inference only
- You can access documentation online

**You DO need them if:**
- You're cross-compiling TensorRT applications for ARM/aarch64 from x86_64
- You specifically need offline documentation

**Workaround**: For cross-compilation, use the appropriate Docker container or build environment instead of cross-compilation packages.

### Q4: How do I check which packages are available for my version?

**Answer**: Use these commands:
```bash
# List all TensorRT packages
apt-cache search tensorrt

# List all libnvinfer packages
apt-cache search libnvinfer

# Check specific version availability
apt-cache madison tensorrt
apt-cache madison libnvinfer10

# Check if a specific package version exists
apt-cache policy libnvinfer10 | grep 10.13.3.9
```

### Q5: What's the difference between the installation methods?

**Answer**: There are several ways to install TensorRT:

| Method | Pros | Cons | Best For |
|--------|------|------|----------|
| **apt (deb packages)** | System-wide installation, includes all tools | Requires repository setup, version-specific issues | Production deployments |
| **pip (Python wheel)** | Easy installation, no repository needed | Python-only, no C++ headers | Python-only projects |
| **Tarball** | No repository needed, portable | Manual setup, no package management | Custom installations |
| **Docker** | Consistent environment, pre-configured | Requires Docker, larger size | Development, CI/CD |

### Q6: How do I install TensorRT using pip?

**Answer**: 
```bash
# Install latest version
pip install tensorrt

# Install specific version
pip install tensorrt==10.14.1.48

# Verify installation
python3 -c "import tensorrt; print(tensorrt.__version__)"
```

**Note**: pip installation only provides Python bindings. For C++ development, use deb packages or tarball.

### Q7: What if I need an older version of TensorRT?

**Answer**: Older versions may have different package availability. Check the specific version:

```bash
# List available versions
apt-cache madison tensorrt

# Install specific older version (example)
sudo apt-get install tensorrt=10.13.2.6-1+cuda12.9
```

For versions with known issues, consider:
1. Using the tarball installation method
2. Using Docker containers from NGC
3. Upgrading to the latest stable version (10.14.1.48)

### Q8: How do I fix "Package X is not available" errors?

**Answer**: Follow these steps:

1. **Update package lists**:
   ```bash
   sudo apt-get update
   ```

2. **Check if the package exists**:
   ```bash
   apt-cache search <package-name>
   apt-cache madison <package-name>
   ```

3. **Verify repository configuration**:
   ```bash
   cat /etc/apt/sources.list.d/cuda*.list
   ```

4. **Use the installation script**:
   ```bash
   ./docker/install_tensorrt_ubuntu2404.sh
   ```

5. **If still failing, use alternative installation method** (pip or tarball)

### Q9: Can I mix installation methods?

**Answer**: **Not recommended**. Mixing installation methods can cause conflicts:

- ❌ Don't install via both apt and pip
- ❌ Don't mix tarball libraries with apt packages
- ✅ Choose one method and stick with it
- ✅ Use Docker for isolated environments

If you need to switch methods:
```bash
# Remove apt packages
sudo apt-get remove --purge 'libnvinfer*' 'tensorrt*'

# Then install via pip
pip install tensorrt
```

### Q10: How do I verify my TensorRT installation?

**Answer**: Run these verification commands:

```bash
# Check installed packages
dpkg -l | grep -E "tensorrt|libnvinfer"

# Check library paths
ldconfig -p | grep nvinfer

# Verify Python bindings
python3 -c "import tensorrt; print(f'TensorRT version: {tensorrt.__version__}')"

# Check trtexec utility (if installed)
which trtexec
trtexec --help

# Verify CUDA integration
python3 -c "import tensorrt; print(f'CUDA version: {tensorrt.get_cuda_version()}')"
```

### Q11: What should I do if the installation script fails?

**Answer**: 

1. **Check prerequisites**:
   - Ubuntu 24.04 is installed
   - CUDA is properly installed
   - NVIDIA repository is configured

2. **Check error messages**:
   - "Package not found" → Version may not exist, try different version
   - "Dependency issues" → Update system packages first
   - "Permission denied" → Use sudo

3. **Try alternative methods**:
   ```bash
   # Method 1: Use pip
   pip install tensorrt
   
   # Method 2: Use tarball
   wget <tensorrt-tarball-url>
   tar -xzf TensorRT-*.tar.gz
   
   # Method 3: Use Docker
   docker pull nvcr.io/nvidia/tensorrt:24.12-py3
   ```

4. **Report the issue**: If none of the methods work, report on [GitHub Issues](https://github.com/NVIDIA/TensorRT/issues)

### Q12: Where can I find more help?

**Answer**: 

- **Documentation**: [TensorRT Installation Guide](https://docs.nvidia.com/deeplearning/tensorrt/install-guide/index.html)
- **GitHub Issues**: [NVIDIA/TensorRT Issues](https://github.com/NVIDIA/TensorRT/issues)
- **Forums**: [NVIDIA Developer Forums](https://forums.developer.nvidia.com/c/accelerated-computing/deep-learning/tensorrt/)
- **Ubuntu 24.04 Guide**: [documents/UBUNTU_24.04_INSTALLATION_GUIDE.md](UBUNTU_24.04_INSTALLATION_GUIDE.md)

### Q13: Is this a bug in TensorRT?

**Answer**: The missing packages in version 10.13.3.9-1+cuda12.9 appear to be a **packaging/repository issue** rather than a TensorRT bug. The core TensorRT libraries and functionality are not affected.

**Status**: 
- Issue #4593 tracks this problem
- Workarounds are available (see installation guide)
- Future releases should address the packaging issues

**Recommendation**: Use the latest stable version (10.14.1.48) which has better package availability.

### Q14: Can I use TensorRT without installing system packages?

**Answer**: Yes, there are several options:

1. **Python-only via pip**:
   ```bash
   pip install tensorrt
   ```

2. **Portable tarball installation**:
   ```bash
   export LD_LIBRARY_PATH=/path/to/TensorRT/lib:$LD_LIBRARY_PATH
   export PATH=/path/to/TensorRT/bin:$PATH
   ```

3. **Docker container**:
   ```bash
   docker run --gpus all -it nvcr.io/nvidia/tensorrt:24.12-py3
   ```

4. **Python virtual environment**:
   ```bash
   python3 -m venv tensorrt_env
   source tensorrt_env/bin/activate
   pip install tensorrt
   ```

### Q15: What's the recommended installation method for Ubuntu 24.04?

**Answer**: 

**For most users**:
```bash
# Use the provided installation script
./docker/install_tensorrt_ubuntu2404.sh
```

**For Python-only projects**:
```bash
pip install tensorrt
```

**For development with Docker**:
```bash
docker pull nvcr.io/nvidia/tensorrt:24.12-py3
```

**For production deployments**:
- Use the latest stable version (10.14.1.48)
- Install via apt with explicit package names
- Test thoroughly in staging environment first

## Related Documentation

- [Ubuntu 24.04 Installation Guide](UBUNTU_24.04_INSTALLATION_GUIDE.md)
- [TensorRT README](../README.md)
- [TensorRT Changelog](../CHANGELOG.md)
- [Contributing Guide](../CONTRIBUTING.md)

## Issue References

- [Issue #4593: Broken deb repo for Ubuntu 24.04](https://github.com/NVIDIA/TensorRT/issues/4593)
- [Issue #4545: tensorrt installation issues after CUDA 13 release](https://github.com/NVIDIA/TensorRT/issues/4545)
