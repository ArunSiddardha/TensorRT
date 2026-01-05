# TensorRT Frequently Asked Questions (FAQ)

## Version Numbering and NGC Containers

### Q: Why does `dpkg -l | grep tensorrt` show a different version than the NGC container release notes?

**A:** This is expected behavior due to TensorRT's version numbering scheme. TensorRT uses a hierarchical version format:

```
MAJOR.MINOR.PATCH.BUILD
```

For example: `8.6.1.2` breaks down as:
- **8** = Major version
- **6** = Minor version  
- **1** = Patch version
- **2** = Build revision

#### Understanding Version Reporting

When NVIDIA documents a TensorRT version in NGC container release notes, they typically reference the **marketing version** (e.g., `8.6.1`), which corresponds to the MAJOR.MINOR.PATCH level. However, the actual installed packages may include an additional **build revision number** (e.g., `8.6.1.2`).

**Key Points:**

1. **Marketing Version vs. Package Version:**
   - **Marketing/Documentation:** `8.6.1` (MAJOR.MINOR.PATCH)
   - **Package/dpkg:** `8.6.1.2` (MAJOR.MINOR.PATCH.BUILD)

2. **The build revision (`.2` in `8.6.1.2`) represents:**
   - Internal build numbers
   - Hotfixes or minor patches
   - Package-specific updates that don't warrant a new patch version

3. **Both versions refer to the same TensorRT release:**
   - If documentation says `8.6.1`, and you see `8.6.1.2` via `dpkg`, you have the correct version
   - The `.2` is simply a more granular build identifier

#### NGC Container Version Mapping

Here's a reference for common NGC container versions and their TensorRT versions:

| NGC Container | TensorRT Marketing Version | Typical Package Version |
|---------------|---------------------------|------------------------|
| 23.03         | 8.5.3                     | 8.5.3.x                |
| 23.04         | 8.6.1                     | 8.6.1.x                |
| 23.05         | 8.6.1                     | 8.6.1.x                |
| 23.06         | 8.6.1                     | 8.6.1.x                |

*Note: The 'x' in package versions represents the build revision number, which may vary.*

#### How to Verify Your TensorRT Version

You can check your TensorRT version using multiple methods:

**1. Using dpkg (shows full package version with build number):**
```bash
dpkg -l | grep tensorrt
```

**2. Using Python (shows marketing version):**
```python
import tensorrt as trt
print(trt.__version__)
```

**3. Using trtexec:**
```bash
trtexec --version
```

**4. Checking library files:**
```bash
ls -l /usr/lib/x86_64-linux-gnu/libnvinfer.so*
```

#### When to Be Concerned

You should only be concerned about version mismatches if:

- The **MAJOR.MINOR.PATCH** numbers differ significantly (e.g., documentation says `8.6.1` but you have `8.5.3`)
- You're experiencing compatibility issues with your models
- API features documented for your version are not available

#### Additional Resources

- [TensorRT Release Notes](https://docs.nvidia.com/deeplearning/tensorrt/release-notes/index.html)
- [NGC Container Release Notes](https://docs.nvidia.com/deeplearning/frameworks/container-release-notes/index.html)
- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html)

---

### Q: How do I know which TensorRT version is compatible with my CUDA version?

**A:** TensorRT releases are built against specific CUDA versions. Refer to the [TensorRT Support Matrix](https://docs.nvidia.com/deeplearning/tensorrt/support-matrix/index.html) for detailed compatibility information.

Key compatibility considerations:
- TensorRT 8.6.x supports CUDA 11.8 and CUDA 12.x
- TensorRT 10.x supports CUDA 12.x and CUDA 13.x
- Always use the TensorRT build that matches your CUDA installation

---

### Q: Can I use TensorRT built for CUDA 12.x with CUDA 11.x?

**A:** No, TensorRT binaries are built against specific CUDA versions and are not forward or backward compatible across major CUDA versions. You must use the TensorRT build that matches your CUDA installation.

If you need to switch CUDA versions:
1. Download the appropriate TensorRT build for your CUDA version
2. Update your environment variables (`LD_LIBRARY_PATH`, `PATH`)
3. Rebuild any TensorRT OSS components if necessary

---

### Q: What's the difference between TensorRT GA releases and NGC container versions?

**A:** 

- **TensorRT GA (General Availability) releases** are standalone TensorRT releases with version numbers like `8.6.1`, `10.14.1`, etc.
- **NGC container versions** use a date-based naming scheme (e.g., `23.04` = April 2023) and bundle TensorRT with other NVIDIA software (CUDA, cuDNN, framework libraries)

NGC containers may include:
- Slightly different build revisions of TensorRT
- Additional patches or optimizations
- Pre-configured environments with compatible versions of all dependencies

For production deployments, it's recommended to use NGC containers for consistency and tested compatibility.

---

### Q: How do I report a version-related issue?

**A:** When reporting issues related to TensorRT versions, please include:

1. **Full version information:**
   ```bash
   dpkg -l | grep tensorrt
   python3 -c "import tensorrt as trt; print(trt.__version__)"
   ```

2. **Container information (if applicable):**
   - NGC container version (e.g., `23.04`)
   - Base image used

3. **Environment details:**
   - CUDA version: `nvcc --version`
   - cuDNN version: `cat /usr/include/cudnn_version.h | grep CUDNN_MAJOR -A 2`
   - GPU model: `nvidia-smi`
   - Driver version: `nvidia-smi`

4. **Expected vs. actual behavior**

Use the [GitHub issue template](https://github.com/NVIDIA/TensorRT/issues/new/choose) to ensure all necessary information is included.

---

## Building and Installation

### Q: Do I need to build TensorRT from source?

**A:** No, in most cases you don't need to build TensorRT from source. You can:

1. **Use pip:** `pip install tensorrt` (easiest for Python users)
2. **Use NGC containers:** Pre-built containers with TensorRT and all dependencies
3. **Download binaries:** From [NVIDIA Developer Zone](https://developer.nvidia.com/tensorrt)

You only need to build from source if you want to:
- Modify TensorRT plugins
- Contribute to TensorRT OSS components
- Use custom ONNX parser features
- Debug TensorRT internals

---

### Q: What's the difference between TensorRT and TensorRT-OSS?

**A:**

- **TensorRT (closed-source):** The core inference engine, distributed as pre-built binaries
- **TensorRT-OSS (open-source):** Contains:
  - TensorRT plugins (custom layer implementations)
  - ONNX parser
  - Sample applications
  - Demos and tools

Most users only need the closed-source TensorRT binaries. Build TensorRT-OSS if you need custom plugins or want to modify the ONNX parser.

---

## Performance and Optimization

### Q: Why is my first inference slower than subsequent inferences?

**A:** This is expected behavior. The first inference includes:
- CUDA context initialization
- Kernel loading and JIT compilation
- Memory allocation and initialization
- Cache warming

For accurate performance measurements:
1. Run several "warm-up" inferences (typically 10-100)
2. Measure performance over many iterations (100-1000+)
3. Report average, median, and percentile latencies

---

### Q: How do I choose the right precision (FP32, FP16, INT8)?

**A:**

| Precision | Use Case | Accuracy | Speed | Memory |
|-----------|----------|----------|-------|--------|
| FP32      | Baseline, high accuracy requirements | Highest | Slowest | Most |
| FP16      | Balanced performance/accuracy | ~Same as FP32 | 2-3x faster | 50% less |
| INT8      | Maximum performance, can tolerate slight accuracy loss | Slightly lower | 3-4x faster | 75% less |

**Recommendations:**
- Start with FP16 for most applications (good balance)
- Use INT8 if you need maximum throughput and can calibrate properly
- Use FP32 only if you have specific accuracy requirements

Always validate accuracy on your specific model and dataset.

---

## Troubleshooting

### Q: I'm getting "CUDA out of memory" errors. What should I do?

**A:** Try these solutions in order:

1. **Reduce batch size:** Smaller batches use less memory
2. **Use smaller precision:** FP16 uses 50% less memory than FP32
3. **Enable memory pooling:** Use `IBuilderConfig::setMemoryPoolLimit()`
4. **Optimize workspace size:** Reduce `max_workspace_size` during engine building
5. **Use dynamic shapes carefully:** Large dynamic ranges increase memory usage
6. **Check for memory leaks:** Ensure proper cleanup of TensorRT objects

---

### Q: My engine built on one GPU doesn't work on another GPU. Why?

**A:** TensorRT engines are optimized for specific GPU architectures. An engine built for one GPU may not work on a different GPU architecture.

**Solutions:**
1. **Build engines on the target GPU** (recommended)
2. **Use version-compatible engines** (TensorRT 10.0+)
3. **Enable hardware compatibility mode** during engine building
4. **Rebuild engines for each GPU architecture** in your deployment

---

### Q: Where can I get more help?

**A:**

- **Documentation:** [TensorRT Documentation](https://docs.nvidia.com/deeplearning/tensorrt/)
- **Forums:** [NVIDIA Developer Forums - TensorRT](https://forums.developer.nvidia.com/c/accelerated-computing/deep-learning/tensorrt/)
- **GitHub Issues:** [TensorRT GitHub Issues](https://github.com/NVIDIA/TensorRT/issues)
- **Enterprise Support:** [NVIDIA AI Enterprise](https://www.nvidia.com/en-us/data-center/products/ai-enterprise/)

---

*Last Updated: January 2026*
