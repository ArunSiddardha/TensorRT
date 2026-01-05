# Issue #4678 Quick Reference Card

## 🔍 What is it?
TensorRT bug: Conv2D produces incorrect results when `stride == kernel_size`

## ⚠️ Symptoms
- Max difference > 0.1 between TensorRT and ONNX Runtime
- Affects non-overlapping convolutions (e.g., kernel=14x14, stride=14x14)

## 🔧 Quick Diagnosis

```bash
# Check if your model is affected
python tools/diagnose_conv_issue_4678.py your_model.onnx
```

## ✅ Quick Fix Options

### Option 1: Use ONNX Runtime (Fastest)
```python
import onnxruntime as ort
session = ort.InferenceSession('model.onnx', 
    providers=['CUDAExecutionProvider'])
output = session.run(['output'], {'input': input_data})
```

### Option 2: Modify Model (Best)
```python
# Change stride to be different from kernel_size
# Before: Conv2d(3, 64, kernel_size=14, stride=14)
# After:  Conv2d(3, 64, kernel_size=14, stride=13)
```

### Option 3: Wait for Fix
Monitor: https://github.com/NVIDIA/TensorRT/issues/4678

## 📁 Files

| File | Purpose |
|------|---------|
| `tools/diagnose_conv_issue_4678.py` | Scan models |
| `tools/fix_conv_stride_kernel.py` | Apply workarounds |
| `test_conv_issue.py` | Reproduce issue |
| `ISSUE_4678_README.md` | Full documentation |

## 🧪 Test

```bash
# Reproduce the issue
python test_conv_issue.py

# Run full test suite
python test_conv_stride_equal_kernel.py
```

## 📊 Affected vs Not Affected

| Affected ❌ | Not Affected ✅ |
|------------|----------------|
| stride == kernel_size | stride != kernel_size |
| Conv2d(3, 64, 14, 14) | Conv2d(3, 64, 3, 1) |
| Non-overlapping | Overlapping |

## 🔨 For Developers

### Add Detection
```cpp
#include "conv_stride_kernel_fix.hpp"

if (isStrideEqualToKernel(kernelSize, strides)) {
    LOG_WARNING("Issue #4678 detected");
}
```

### Build
```bash
# Add to CMakeLists.txt
conv_stride_kernel_fix.cpp

# Build
make -j$(nproc)
```

## 📞 Support
- Issue: https://github.com/NVIDIA/TensorRT/issues/4678
- Docs: `ISSUE_4678_README.md`

## ⏱️ Status
- **Detection:** ✅ Ready
- **Workarounds:** ✅ Available
- **Core Fix:** ⏳ Pending (NVIDIA)
