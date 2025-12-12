# GitHub Issue #4611 - Fix Summary

## Issue Title
ModuleNotFoundError: No module named 'onnx.mapping'

## Status
✅ **RESOLVED** - Fixed in onnx-graphsurgeon v0.4.0 (2023-08-16)

## Problem Description

Users encountered the following error when using onnx-graphsurgeon with ONNX >= 1.14.0:

```python
AttributeError: module 'onnx' has no attribute 'mapping'. Did you mean: '_mapping'?
```

**Error Location:**
```
File: onnx_graphsurgeon/importers/onnx_importer.py
Function: get_numpy_type()
Line: ~86 (in older versions)
```

**Root Cause:**
The `onnx.mapping` module was deprecated and removed in ONNX 1.14.0+. The old code attempted to access `onnx.mapping.TENSOR_TYPE_TO_NP_TYPE`, which no longer exists.

## Solution Implemented

### Code Changes

**File:** `tools/onnx-graphsurgeon/onnx_graphsurgeon/importers/onnx_importer.py`

**Function:** `get_numpy_type(onnx_type)`

Replaced deprecated `onnx.mapping` API with modern `onnx.helper` functions:

```python
# OLD CODE (Deprecated - causes error)
def get_numpy_type(onnx_type):
    if onnx_type != onnx.TensorProto.BFLOAT16 and onnx_type in onnx.mapping.TENSOR_TYPE_TO_NP_TYPE:
        return onnx.mapping.TENSOR_TYPE_TO_NP_TYPE[onnx_type]
    return None

# NEW CODE (Current implementation)
def get_numpy_type(onnx_type):
    if not isinstance(onnx_type, int):
        return onnx_type

    numpy_unsupported_types = [
        onnx.TensorProto.BFLOAT16,
        onnx.TensorProto.FLOAT8E4M3FN,
        onnx.TensorProto.FLOAT8E4M3FNUZ,
        onnx.TensorProto.FLOAT8E5M2,
        onnx.TensorProto.FLOAT8E5M2FNUZ,
    ]

    if (
        onnx_type not in numpy_unsupported_types
        and onnx_type in onnx.helper.get_all_tensor_dtypes()
    ):
        return onnx.helper.tensor_dtype_to_np_dtype(onnx_type)
    return None
```

### Additional Changes

**File:** `tools/onnx-graphsurgeon/setup.py`

Updated ONNX version constraint to remove upper bound:

```python
# Before
REQUIRED_PACKAGES = [
    "numpy",
    "onnx>=1.14.0,<=1.16.1",
]

# After
REQUIRED_PACKAGES = [
    "numpy",
    "onnx>=1.14.0",
]
```

## Benefits of the Fix

1. ✅ **Forward Compatibility**: Works with ONNX 1.14.0 and all future versions
2. ✅ **Better Type Handling**: Explicitly handles NumPy-unsupported types (BFLOAT16, FLOAT8 variants)
3. ✅ **Modern API**: Uses officially supported ONNX helper functions
4. ✅ **No Breaking Changes**: Maintains backward compatibility with existing code

## User Action Required

### For Users Experiencing This Error

**Solution:** Upgrade to onnx-graphsurgeon v0.4.0 or later

```bash
# Upgrade onnx-graphsurgeon
pip install --upgrade onnx-graphsurgeon

# Or install specific version
pip install "onnx-graphsurgeon>=0.5.9"
```

### Verification

After upgrading, verify the installation:

```python
import onnx_graphsurgeon as gs
import onnx

print(f"onnx-graphsurgeon version: {gs.__version__}")  # Should be >= 0.4.0
print(f"ONNX version: {onnx.__version__}")              # Should be >= 1.14.0

# Test that the fix works
from onnx_graphsurgeon.importers.onnx_importer import get_numpy_type
import numpy as np

result = get_numpy_type(onnx.TensorProto.FLOAT)
print(f"Type conversion test: {result}")  # Should print: <class 'numpy.float32'>
```

## Testing

### Test Script

A comprehensive test script has been created: `tools/onnx-graphsurgeon/test_onnx_mapping_fix.py`

Run the test:
```bash
cd tools/onnx-graphsurgeon
python test_onnx_mapping_fix.py
```

### Test Coverage

The test script verifies:
- ✅ ONNX helper functions are available
- ✅ Type conversion works correctly for all standard types
- ✅ NumPy-unsupported types return None as expected
- ✅ No usage of deprecated `onnx.mapping` module

## Documentation

Three documentation files have been created:

1. **ISSUE_4611_RESOLUTION.md** - User-facing resolution guide
2. **ONNX_MAPPING_FIX.md** - Detailed technical documentation
3. **GITHUB_ISSUE_4611_SUMMARY.md** - This summary document

## Version Timeline

| Version | Date | Status |
|---------|------|--------|
| v0.3.x | Before 2023-08 | ❌ Has bug - uses onnx.mapping |
| v0.4.0 | 2023-08-16 | ✅ **Fix applied** - uses onnx.helper |
| v0.5.7 | 2025-03-24 | ✅ Pinned ONNX <=1.16.1 for Windows |
| v0.5.8 | 2025-04-08 | ✅ Unpinned ONNX version |
| v0.5.9 | 2025-10-28 | ✅ **Current version** |

## Compatibility Matrix

| onnx-graphsurgeon | ONNX | Status |
|-------------------|------|--------|
| < 0.4.0 | < 1.14.0 | ✅ Works |
| < 0.4.0 | >= 1.14.0 | ❌ **Fails with this error** |
| >= 0.4.0 | >= 1.14.0 | ✅ **Works** (recommended) |

## Related Issues

- ONNX deprecation of `onnx.mapping` module
- Windows DLL initialization issue (addressed in v0.5.7)
- super-gradients ONNX export compatibility

## References

- [ONNX Helper API Documentation](https://onnx.ai/onnx/api/helper.html)
- [TensorRT ONNX GraphSurgeon](https://github.com/NVIDIA/TensorRT/tree/main/tools/onnx-graphsurgeon)
- [CHANGELOG](tools/onnx-graphsurgeon/CHANGELOG.md)

## Conclusion

This issue has been **fully resolved** in onnx-graphsurgeon v0.4.0 and later. Users experiencing this error should upgrade their onnx-graphsurgeon installation. The fix ensures compatibility with modern ONNX versions while maintaining support for all standard tensor types.

---

**Last Updated:** December 12, 2025  
**Fix Version:** v0.4.0+  
**Current Version:** v0.5.9  
**Status:** ✅ RESOLVED
