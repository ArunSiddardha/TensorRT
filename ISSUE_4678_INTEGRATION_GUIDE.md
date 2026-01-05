# Integration Guide for Issue #4678 Fix

## Overview

This guide explains how to integrate the Issue #4678 detection and workaround code into the TensorRT OSS build.

## Files to Add

### 1. C++ Source Files

Add these files to `parsers/onnx/`:

```
parsers/onnx/conv_stride_kernel_fix.hpp
parsers/onnx/conv_stride_kernel_fix.cpp
```

### 2. Python Tools

Add these files to `tools/`:

```
tools/diagnose_conv_issue_4678.py
tools/fix_conv_stride_kernel.py
```

### 3. Test Scripts

Add these files to the root directory:

```
test_conv_issue.py
test_conv_stride_equal_kernel.py
```

### 4. Documentation

Add these files to the root directory:

```
ISSUE_4678_README.md
ISSUE_4678_ANALYSIS.md
ISSUE_4678_FIX.md
ISSUE_4678_SUMMARY.md
ISSUE_4678_INTEGRATION_GUIDE.md
```

## Build System Integration

### Step 1: Update CMakeLists.txt

Edit `parsers/onnx/CMakeLists.txt`:

```cmake
set(ONNX_PARSER_SOURCES
    AttentionHelpers.cpp
    bfloat16.cpp
    ConditionalHelpers.cpp
    conv_stride_kernel_fix.cpp  # ADD THIS LINE
    errorHelpers.cpp
    ImporterContext.cpp
    # ... rest of files
)
```

### Step 2: Apply Patch to onnxOpImporters.cpp

Apply the patch file:

```bash
cd parsers/onnx
patch -p1 < ../../issue_4678.patch
```

Or manually add the following to `onnxOpImporters.cpp`:

**At the top (with other includes):**
```cpp
#include "conv_stride_kernel_fix.hpp"
```

**In DEFINE_BUILTIN_OP_IMPORTER(Conv), after line 940:**
```cpp
layer->setStrideNd(strides);
layer->setPaddingMode(paddingMode);
layer->setPrePadding(begPadding);
layer->setPostPadding(endPadding);
layer->setDilationNd(dilations);

// Check for stride == kernel_size case (Issue #4678)
if (isStrideEqualToKernel(kernelSize, strides))
{
    LOG_WARNING("Detected Conv layer with stride == kernel_size. "
                "This may produce incorrect results (TensorRT Issue #4678). "
                "kernel_size=" << kernelSize << ", stride=" << strides);
}

OnnxAttrs attrs(node, ctx);
```

## Building

### Standard Build

```bash
cd $TRT_OSSPATH
mkdir -p build && cd build
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=`pwd`/out
make -j$(nproc)
```

### Verify Build

Check that the new files are compiled:

```bash
# Should show conv_stride_kernel_fix.o
find build -name "conv_stride_kernel_fix.o"
```

## Testing

### Run Test Suite

```bash
# Test the specific issue
python test_conv_issue.py

# Comprehensive test
python test_conv_stride_equal_kernel.py

# Test diagnostic tool
python tools/diagnose_conv_issue_4678.py test_model.onnx
```

### Expected Behavior

When building an engine with a Conv layer where `stride == kernel_size`, you should see:

```
[W] Detected Conv layer with stride == kernel_size. 
    This may produce incorrect results (TensorRT Issue #4678). 
    kernel_size=[14, 14], stride=[14, 14]
```

## Validation

### 1. Check Warning is Displayed

Create a test ONNX model with `stride == kernel_size`:

```python
import torch
model = torch.nn.Conv2d(3, 64, kernel_size=14, stride=14)
torch.onnx.export(model, torch.randn(1, 3, 224, 224), "test.onnx")
```

Build TensorRT engine:

```bash
trtexec --onnx=test.onnx --saveEngine=test.engine
```

**Expected:** Warning message in output

### 2. Check Normal Conv Still Works

Create a test ONNX model with `stride != kernel_size`:

```python
import torch
model = torch.nn.Conv2d(3, 64, kernel_size=3, stride=1)
torch.onnx.export(model, torch.randn(1, 3, 224, 224), "test_normal.onnx")
```

Build TensorRT engine:

```bash
trtexec --onnx=test_normal.onnx --saveEngine=test_normal.engine
```

**Expected:** No warning message

### 3. Run Diagnostic Tool

```bash
python tools/diagnose_conv_issue_4678.py test.onnx
```

**Expected:** Report showing the problematic Conv layer

## Documentation Updates

### Update CHANGELOG.md

Add to the latest version section:

```markdown
## [Version] - [Date]

### Added
- Detection and warning for Conv layers with stride == kernel_size (Issue #4678)
- Diagnostic tool to scan ONNX models for affected Conv layers
- Comprehensive test suite for stride == kernel_size case

### Fixed
- Added validation for Conv output dimensions when stride == kernel_size

### Documentation
- Added detailed analysis and workarounds for Issue #4678
```

### Update README.md

Add to Known Issues section:

```markdown
## Known Issues

### Conv2D Accuracy with stride == kernel_size (Issue #4678)

TensorRT may produce incorrect results when Conv2D has `kernel_size == stride`.

**Workarounds:**
1. Use ONNX Runtime for affected models
2. Modify model architecture to avoid this case
3. See `ISSUE_4678_README.md` for detailed solutions

**Detection:**
```bash
python tools/diagnose_conv_issue_4678.py your_model.onnx
```

**Status:** Under investigation, workarounds available
```

## Continuous Integration

### Add to CI Pipeline

Add test to `.github/workflows/`:

```yaml
- name: Test Issue 4678 Detection
  run: |
    python test_conv_stride_equal_kernel.py
    python tools/diagnose_conv_issue_4678.py test_models/*.onnx
```

## Rollback Plan

If issues arise, rollback is simple:

### 1. Remove from CMakeLists.txt

Remove the line:
```cmake
conv_stride_kernel_fix.cpp
```

### 2. Revert onnxOpImporters.cpp

Remove the added code:
```cpp
#include "conv_stride_kernel_fix.hpp"
// ... and the detection code
```

### 3. Rebuild

```bash
cd build
make clean
make -j$(nproc)
```

## Future Enhancements

### Phase 1: Detection (Current)
- ✓ Detect stride == kernel_size
- ✓ Log warning
- ✓ Validate output dimensions

### Phase 2: Workaround (Future)
- ⏳ Implement decomposition (unfold + matmul)
- ⏳ Automatic fallback to alternative implementation
- ⏳ Performance optimization

### Phase 3: Core Fix (Requires NVIDIA)
- ⏳ Fix CUDA kernel in TensorRT core
- ⏳ Add regression tests
- ⏳ Remove workaround code

## Support

### For Build Issues

1. Check CMakeLists.txt syntax
2. Verify all files are present
3. Check compiler errors
4. Review build logs

### For Runtime Issues

1. Check warning messages in logs
2. Run diagnostic tool on ONNX model
3. Compare with ONNX Runtime output
4. Report to GitHub issue

### For Questions

- GitHub Issue: https://github.com/NVIDIA/TensorRT/issues/4678
- TensorRT Forums: https://forums.developer.nvidia.com/c/ai/tensorrt/

## Checklist

Before merging:

- [ ] All files added to repository
- [ ] CMakeLists.txt updated
- [ ] onnxOpImporters.cpp patched
- [ ] Build succeeds without errors
- [ ] Tests pass
- [ ] Warning displays correctly
- [ ] Documentation updated
- [ ] CHANGELOG.md updated
- [ ] CI pipeline updated
- [ ] Code review completed

## Conclusion

This integration adds:
1. ✓ Detection of problematic Conv layers
2. ✓ Warning messages for users
3. ✓ Diagnostic tools
4. ✓ Comprehensive documentation
5. ✓ Test suite

The integration is non-breaking and provides immediate value by alerting users to potential accuracy issues.
