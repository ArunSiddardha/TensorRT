# Resolution for GitHub Issue #4676: TensorRT Version Mismatch in NGC 23.04 Container

## Issue Summary

**Issue:** User reported that NGC container release notes state that the 23.04 container uses TensorRT 8.6.1, but running `dpkg -l | grep tensorrt` inside the container shows version 8.6.1.2.

**Question:** Is this expected? Is 8.6.1.2 a patch/build revision of TensorRT 8.6.1, or is there a documentation mismatch?

## Root Cause Analysis

This is **expected behavior** and not a documentation error. The confusion arises from TensorRT's hierarchical version numbering scheme:

### TensorRT Version Format

TensorRT uses the following version format:
```
MAJOR.MINOR.PATCH.BUILD
```

Example: `8.6.1.2`
- **8** = Major version
- **6** = Minor version
- **1** = Patch version
- **2** = Build revision

### Marketing vs. Package Versions

1. **Marketing/Documentation Version:** `8.6.1` (MAJOR.MINOR.PATCH)
   - Used in release notes, documentation, and marketing materials
   - Represents the feature release level

2. **Package Version:** `8.6.1.2` (MAJOR.MINOR.PATCH.BUILD)
   - Shown by package managers (dpkg, rpm, etc.)
   - Includes internal build revision number
   - Represents the exact build installed

### Why Both Versions Are Correct

- The NGC 23.04 container documentation correctly states it contains **TensorRT 8.6.1**
- The `dpkg` output showing **8.6.1.2** is also correct
- The `.2` is simply a **build revision number** that doesn't change the feature set
- Both refer to the **same TensorRT release**

## Solution Implemented

To prevent future confusion, the following documentation has been added to the TensorRT OSS repository:

### 1. Created Comprehensive FAQ (FAQ.md)

A new FAQ document has been created that includes:

- **Detailed explanation of TensorRT version numbering**
  - Marketing version vs. package version
  - What build revision numbers mean
  - When to be concerned about version mismatches

- **NGC Container Version Mapping Table**
  - Reference table showing NGC container versions and their corresponding TensorRT versions

- **Multiple Methods to Verify TensorRT Version**
  - Using dpkg (shows full package version)
  - Using Python (shows marketing version)
  - Using trtexec
  - Checking library files

- **Additional FAQ Topics**
  - CUDA compatibility
  - TensorRT vs. TensorRT-OSS differences
  - Performance optimization
  - Troubleshooting common issues

### 2. Updated README.md

The main README has been updated to include a link to the new FAQ document, making it easily discoverable for users.

## Verification

Users can verify their TensorRT version using multiple methods:

### Method 1: dpkg (shows full version with build number)
```bash
dpkg -l | grep tensorrt
# Output: 8.6.1.2 (includes build revision)
```

### Method 2: Python (shows marketing version)
```python
import tensorrt as trt
print(trt.__version__)
# Output: 8.6.1 (marketing version)
```

### Method 3: trtexec
```bash
trtexec --version
```

## Key Takeaways

1. **No action required by users** - If documentation says 8.6.1 and dpkg shows 8.6.1.2, you have the correct version

2. **Build revision numbers (.2, .3, etc.) represent:**
   - Internal build identifiers
   - Hotfixes or minor patches
   - Package-specific updates

3. **Only be concerned if:**
   - MAJOR.MINOR.PATCH numbers differ significantly
   - You experience compatibility issues
   - Documented API features are not available

## References

- [TensorRT Release Notes](https://docs.nvidia.com/deeplearning/tensorrt/release-notes/index.html)
- [NGC Container Release Notes](https://docs.nvidia.com/deeplearning/frameworks/container-release-notes/index.html)
- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html)

## Files Modified

1. **FAQ.md** (new file)
   - Comprehensive FAQ covering version numbering and common questions
   
2. **README.md** (modified)
   - Added link to FAQ in the introduction section

## Issue Status

**Status:** Resolved - Documentation Added  
**Type:** Documentation Enhancement  
**Labels:** Module:Documentation

This issue has been resolved by adding comprehensive documentation to clarify TensorRT's version numbering scheme and prevent future confusion.

---

*Resolution Date: January 5, 2026*
