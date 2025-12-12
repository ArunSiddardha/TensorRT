# ONNX Mapping Compatibility Fix

## Overview

This document describes the fix for the `ModuleNotFoundError: No module named 'onnx.mapping'` issue that occurs when using onnx-graphsurgeon with newer versions of ONNX.

## Background

### The Problem

In older versions of ONNX (< 1.14), the `onnx.mapping` module provided utilities for mapping between ONNX tensor types and NumPy data types. Specifically, it exposed:

- `TENSOR_TYPE_TO_NP_TYPE`: A dictionary mapping ONNX tensor types to NumPy types
- `NP_TYPE_TO_TENSOR_TYPE`: A dictionary for the reverse mapping

Starting with ONNX 1.14+, the `onnx.mapping` module was deprecated and eventually removed. The functionality was moved to:

- `onnx.helper.get_all_tensor_dtypes()`: Returns all supported ONNX tensor data types
- `onnx.helper.tensor_dtype_to_np_dtype()`: Converts ONNX types to NumPy types
- `onnx.helper.np_dtype_to_tensor_dtype()`: Converts NumPy types to ONNX types

### Impact

Code that relied on `onnx.mapping` would fail with:
```
AttributeError: module 'onnx' has no attribute 'mapping'. Did you mean: '_mapping'?
```

This affected users of onnx-graphsurgeon when:
1. Using ONNX >= 1.14.0
2. Running code that imported or used the deprecated `onnx.mapping` module

## The Fix

### Changes Made

The fix was implemented in onnx-graphsurgeon v0.4.0 (2023-08-16) and involves replacing all uses of `onnx.mapping` with the newer ONNX helper functions.

#### File: `onnx_graphsurgeon/importers/onnx_importer.py`

**Function: `get_numpy_type(onnx_type)`**

This function converts an ONNX tensor type to its corresponding NumPy data type.

**Old Implementation (Deprecated):**
```python
def get_numpy_type(onnx_type):
    if not isinstance(onnx_type, int):
        return onnx_type
    
    if onnx_type != onnx.TensorProto.BFLOAT16 and onnx_type in onnx.mapping.TENSOR_TYPE_TO_NP_TYPE:
        return onnx.mapping.TENSOR_TYPE_TO_NP_TYPE[onnx_type]
    return None
```

**New Implementation (Current):**
```python
def get_numpy_type(onnx_type):
    if not isinstance(onnx_type, int):
        # Already a NumPy type
        return onnx_type

    numpy_unsupported_types = [
        onnx.TensorProto.BFLOAT16,
        onnx.TensorProto.FLOAT8E4M3FN,
        onnx.TensorProto.FLOAT8E4M3FNUZ,
        onnx.TensorProto.FLOAT8E5M2,
        onnx.TensorProto.FLOAT8E5M2FNUZ,
    ]

    # TENSOR_TYPE_TO_NP_TYPE maps types unsupported by NumPy to random other types.
    # This obviously breaks things, so we need to treat this as a special case.
    if (
        onnx_type not in numpy_unsupported_types
        and onnx_type in onnx.helper.get_all_tensor_dtypes()
    ):
        return onnx.helper.tensor_dtype_to_np_dtype(onnx_type)
    return None
```

### Key Improvements

1. **Better Type Handling**: Explicitly lists types that NumPy doesn't support (BFLOAT16, FLOAT8 variants)
2. **Modern API Usage**: Uses `onnx.helper.get_all_tensor_dtypes()` and `onnx.helper.tensor_dtype_to_np_dtype()`
3. **Forward Compatibility**: Works with current and future versions of ONNX
4. **Backward Compatibility**: Still handles older ONNX types correctly

### Additional Changes

**File: `setup.py`**

Updated ONNX version requirements to remove upper bound constraint:

```python
REQUIRED_PACKAGES = [
    "numpy",
    "onnx>=1.14.0",  # Removed upper bound (was <=1.16.1)
]
```

This change was made based on CHANGELOG v0.5.8 which unpinned the ONNX version.

## Testing

### Running the Test Suite

A test script is provided to verify the fix:

```bash
cd tools/onnx-graphsurgeon
python test_onnx_mapping_fix.py
```

The test script verifies:
1. ONNX helper functions are available and working
2. `get_numpy_type()` correctly converts ONNX types to NumPy types
3. NumPy-unsupported types (like BFLOAT16) return None as expected
4. No usage of deprecated `onnx.mapping` module

### Expected Output

```
============================================================
ONNX Mapping Fix Verification Test
============================================================
✓ Successfully imported ONNX version: 1.16.0
✓ Successfully imported onnx_graphsurgeon functions

============================================================
Testing ONNX helper functions availability
============================================================
✓ onnx.helper.get_all_tensor_dtypes() returned 21 types
✓ onnx.helper.tensor_dtype_to_np_dtype(FLOAT) -> <class 'numpy.float32'>

============================================================
Testing get_numpy_type function
============================================================
✓ FLOAT        -> <class 'numpy.float32'>
✓ INT32        -> <class 'numpy.int32'>
✓ INT64        -> <class 'numpy.int64'>
...

Testing numpy-unsupported types (should return None):
✓ BFLOAT16     -> None (as expected)

============================================================
Verifying onnx.mapping is not used
============================================================
✓ onnx.mapping does not exist in ONNX 1.16.0 (as expected)
✓ onnx._mapping exists (internal module)

============================================================
Test Summary
============================================================
ONNX Helper Functions           ✓ PASSED
get_numpy_type Function          ✓ PASSED
No onnx.mapping Usage            ✓ PASSED
============================================================

✓ All tests passed! The onnx.mapping fix is working correctly.
```

## Migration Guide

### For Users

If you encounter the `onnx.mapping` error:

1. **Upgrade onnx-graphsurgeon:**
   ```bash
   pip install --upgrade onnx-graphsurgeon
   ```

2. **Verify versions:**
   ```python
   import onnx_graphsurgeon as gs
   import onnx
   print(f"onnx-graphsurgeon: {gs.__version__}")  # Should be >= 0.4.0
   print(f"ONNX: {onnx.__version__}")              # Should be >= 1.14.0
   ```

### For Developers

If you're maintaining code that uses ONNX type conversions:

**Replace this:**
```python
import onnx
if onnx_type in onnx.mapping.TENSOR_TYPE_TO_NP_TYPE:
    np_type = onnx.mapping.TENSOR_TYPE_TO_NP_TYPE[onnx_type]
```

**With this:**
```python
import onnx
import onnx.helper

if onnx_type in onnx.helper.get_all_tensor_dtypes():
    np_type = onnx.helper.tensor_dtype_to_np_dtype(onnx_type)
```

**For reverse conversion, replace this:**
```python
onnx_type = onnx.mapping.NP_TYPE_TO_TENSOR_TYPE[np_type]
```

**With this:**
```python
onnx_type = onnx.helper.np_dtype_to_tensor_dtype(np_type)
```

## Compatibility Matrix

| onnx-graphsurgeon | ONNX Version | Status |
|-------------------|--------------|--------|
| < 0.4.0          | < 1.14.0     | ✓ Works (uses onnx.mapping) |
| < 0.4.0          | >= 1.14.0    | ✗ Fails (onnx.mapping removed) |
| >= 0.4.0         | >= 1.14.0    | ✓ Works (uses onnx.helper) |
| >= 0.4.0         | < 1.14.0     | ⚠ Not recommended (upgrade ONNX) |

## References

- [ONNX Helper Functions Documentation](https://onnx.ai/onnx/api/helper.html)
- [ONNX GraphSurgeon CHANGELOG](CHANGELOG.md)
- [ONNX GitHub Issue #4611](https://github.com/NVIDIA/TensorRT/issues/4611)
- [ONNX Deprecation Notice](https://github.com/onnx/onnx/blob/main/docs/Versioning.md)

## Version History

- **v0.4.0 (2023-08-16)**: Initial fix for onnx.mapping deprecation
- **v0.5.7 (2025-03-24)**: Pinned ONNX version for Windows compatibility
- **v0.5.8 (2025-04-08)**: Unpinned ONNX version constraint
- **v0.5.9 (2025-10-28)**: Current stable version

## Support

For issues or questions:
1. Check the [TensorRT GitHub Issues](https://github.com/NVIDIA/TensorRT/issues)
2. Review the [CHANGELOG](CHANGELOG.md) for recent updates
3. Ensure you're using compatible versions (see Compatibility Matrix above)
