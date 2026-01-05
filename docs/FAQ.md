# TensorRT Frequently Asked Questions (FAQ)

This document addresses common questions and clarifications about TensorRT.

## Table of Contents
- [Version Numbering](#version-numbering)
- [NGC Containers](#ngc-containers)

---

## Version Numbering

### Q: Why does the installed TensorRT version differ from the NGC container release notes?

**Example:** The NGC 23.04 container release notes state TensorRT 8.6.1, but `dpkg -l | grep tensorrt` shows version 8.6.1.2.

**A:** This is expected behavior. TensorRT uses a four-part version numbering scheme:

```
MAJOR.MINOR.PATCH.BUILD
```

- **MAJOR.MINOR.PATCH** (e.g., 8.6.1) - The primary release version
- **BUILD** (e.g., .2) - The build/revision number for that release

#### Understanding the Version Format

When NVIDIA documentation refers to "TensorRT 8.6.1", this is the **release version**. The actual installed package may show additional build numbers like "8.6.1.2" or "8.6.1.6", which represent:

- **Patch releases** - Minor bug fixes and improvements
- **Build revisions** - Specific builds for different platforms or configurations
- **Container-specific builds** - Optimized builds for NGC containers

#### Why the Additional Numbers?

The build number (the fourth component) allows NVIDIA to:

1. **Deliver hotfixes** - Critical bug fixes without changing the major release version
2. **Platform-specific builds** - Different builds for x86_64, aarch64, Windows, Linux, etc.
3. **Container optimizations** - Builds optimized for specific NGC container environments
4. **Maintain compatibility** - Ensure API/ABI compatibility within the same MAJOR.MINOR.PATCH version

#### Verification

To verify your TensorRT version, you can use multiple methods:

**Method 1: Using dpkg (Debian/Ubuntu)**
```bash
dpkg -l | grep tensorrt
```

**Method 2: Using Python**
```python
import tensorrt as trt
print(trt.__version__)
```

**Method 3: Using C++ API**
```cpp
#include <NvInfer.h>
std::cout << "TensorRT version: " 
          << NV_TENSORRT_MAJOR << "."
          << NV_TENSORRT_MINOR << "."
          << NV_TENSORRT_PATCH << "."
          << NV_TENSORRT_BUILD << std::endl;
```

#### Compatibility

All builds within the same MAJOR.MINOR.PATCH version (e.g., 8.6.1.2, 8.6.1.6) are:
- **API compatible** - Your code will work without changes
- **ABI compatible** - Pre-built engines may work (though rebuilding is recommended for optimal performance)
- **Feature equivalent** - Same features and capabilities

---

## NGC Containers

### Q: What TensorRT version is in my NGC container?

**A:** NGC container release notes typically list the primary release version (MAJOR.MINOR.PATCH). The actual installed version may include an additional build number.

To find the exact version in your container:

```bash
# Check installed packages
dpkg -l | grep tensorrt

# Or check the TensorRT library version
python3 -c "import tensorrt as trt; print(trt.__version__)"
```

### Q: Should I be concerned about version mismatches?

**A:** No. If the documentation states "TensorRT 8.6.1" and you see "8.6.1.2" or "8.6.1.6", this is normal and expected. The additional build number indicates:

- You have the correct major release (8.6.1)
- You have a specific build/patch of that release
- All features and APIs of TensorRT 8.6.1 are available

### Q: How do I know if I need to update?

**A:** Check the [TensorRT Release Notes](https://docs.nvidia.com/deeplearning/tensorrt/release-notes/index.html) for:

- Security updates
- Critical bug fixes
- New features you need
- Performance improvements

If your current version meets your needs and has no known critical issues, updating is optional.

### Q: Where can I find the latest NGC container versions?

**A:** Visit the [NVIDIA NGC Catalog](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/tensorrt) for:

- Latest container releases
- Detailed release notes
- Version compatibility matrices
- Download instructions

---

## Additional Resources

- [TensorRT Documentation](https://docs.nvidia.com/deeplearning/tensorrt/)
- [TensorRT Release Notes](https://docs.nvidia.com/deeplearning/tensorrt/release-notes/)
- [NGC Container Release Notes](https://docs.nvidia.com/deeplearning/frameworks/container-release-notes/)
- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
- [TensorRT GitHub Repository](https://github.com/NVIDIA/TensorRT)

---

## Contributing

Found an issue or have a question not covered here? Please:

1. Check the [TensorRT Release Notes](https://docs.nvidia.com/deeplearning/tensorrt/release-notes/)
2. Search [existing GitHub issues](https://github.com/NVIDIA/TensorRT/issues)
3. Open a new issue with the `Module:Documentation` label

For bug reports, please use the [bug report template](.github/ISSUE_TEMPLATE/bug_report.md).
