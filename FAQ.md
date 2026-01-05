# TensorRT Frequently Asked Questions (FAQ)

## Version Numbering and Compatibility

### Q: Why does the TensorRT version shown in my container differ from the documentation?

**Example:** The NGC container release notes state TensorRT 8.6.1, but `dpkg -l | grep tensorrt` shows 8.6.1.2 (or similar).

**Answer:** This is expected behavior. TensorRT uses two different version numbering formats depending on the context:

#### 1. **Three-Part Version (e.g., 8.6.1)** - Public Release Version
- Format: `MAJOR.MINOR.PATCH`
- Used in: Documentation, release notes, and general references
- Follows [Semantic Versioning 2.0.0](https://semver.org/)
  - **MAJOR**: Incompatible API/ABI changes
  - **MINOR**: New functionality (backward-compatible)
  - **PATCH**: Backward-compatible bug fixes

#### 2. **Four-Part Version (e.g., 8.6.1.2)** - Full Build Version
- Format: `MAJOR.MINOR.PATCH.BUILD`
- Used in: Binary packages, container images, and installed libraries
- The fourth digit represents the **build number** or **build revision**
- Indicates specific internal builds or revisions within the same patch version

#### Why Both Formats Exist

- **Documentation simplicity**: The three-part version (8.6.1) is cleaner for documentation and easier to reference
- **Build tracking**: The four-part version (8.6.1.2) provides precise tracking of specific builds for:
  - Bug fixes within the same patch version
  - Platform-specific builds
  - Container-specific optimizations
  - Internal release management

#### Compatibility Considerations

When working with serialized TensorRT objects (plan files, timing caches), the **full four-part version must match exactly** for guaranteed compatibility:

```bash
# Check your installed TensorRT version
dpkg -l | grep tensorrt

# Or in Python
python3 -c "import tensorrt as trt; print(trt.__version__)"
```

**Important:** If you see version 8.6.1.2 installed when documentation mentions 8.6.1, this is the correct and expected behavior. The .2 build revision is part of the 8.6.1 release family.

### Q: How do I know which TensorRT version is in my NGC container?

You can check the TensorRT version in your NGC container using several methods:

#### Method 1: Using dpkg (Debian/Ubuntu-based containers)
```bash
dpkg -l | grep tensorrt
```

#### Method 2: Using Python
```bash
python3 -c "import tensorrt as trt; print(trt.__version__)"
```

#### Method 3: Check NGC Container Release Notes
Visit the [NVIDIA Deep Learning Frameworks Container Release Notes](https://docs.nvidia.com/deeplearning/frameworks/container-release-notes/index.html) and find your container version (e.g., 23.04).

### Q: Are TensorRT 8.6.1 and 8.6.1.2 compatible?

Yes, they are the same release. The version 8.6.1.2 is simply a more specific build identifier for the 8.6.1 release. You can use them interchangeably in most contexts.

However, for **serialized objects** (plan files, timing caches), you should use the exact same four-part version to ensure full compatibility.

### Q: Which version should I specify in my code or documentation?

- **For documentation and general references**: Use the three-part version (e.g., 8.6.1)
- **For dependency specifications**: Use the three-part version (e.g., `tensorrt>=8.6.1`)
- **For exact build tracking**: Use the four-part version when you need to reference a specific build

## Container-Specific Questions

### Q: Why do different NGC containers have different build numbers for the same TensorRT version?

Different NGC containers (e.g., PyTorch, TensorFlow, TensorRT) may include different build revisions of the same TensorRT version due to:

1. **Container-specific optimizations**: Each framework container may be optimized differently
2. **Release timing**: Containers are released at different times and may include the latest available build
3. **Framework dependencies**: Different frameworks may require specific TensorRT builds
4. **Platform variations**: x86_64, aarch64, and other platforms may have different build numbers

This is normal and expected. All builds within the same MAJOR.MINOR.PATCH version are compatible and share the same API.

## Additional Resources

- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html)
- [TensorRT Release Notes](https://docs.nvidia.com/deeplearning/tensorrt/release-notes/index.html)
- [NGC Container Release Notes](https://docs.nvidia.com/deeplearning/frameworks/container-release-notes/index.html)
- [TensorRT GitHub Repository](https://github.com/NVIDIA/TensorRT)

## Reporting Issues

If you encounter version-related issues that are not explained by the information above, please:

1. Check the [TensorRT Release Notes](https://docs.nvidia.com/deeplearning/tensorrt/release-notes/index.html) for known issues
2. Search existing [GitHub Issues](https://github.com/NVIDIA/TensorRT/issues)
3. If the issue persists, create a new issue using our [bug report template](.github/ISSUE_TEMPLATE/bug_report.md)

When reporting version-related issues, please include:
- The full four-part version from `dpkg -l | grep tensorrt` or `python3 -c "import tensorrt as trt; print(trt.__version__)"`
- Your NGC container version (if applicable)
- The version mentioned in documentation that you're comparing against
