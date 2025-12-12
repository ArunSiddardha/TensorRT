# Resolution for Issue #4611: ModuleNotFoundError: No module named 'onnx.mapping'

## Problem Description

Users encounter the following error when using onnx-graphsurgeon with newer versions of ONNX:

```
AttributeError: module 'onnx' has no attribute 'mapping'. Did you mean: '_mapping'?
```

This error occurs in `onnx_graphsurgeon/importers/onnx_importer.py` when the code tries to access `onnx.mapping.TENSOR_TYPE_TO_NP_TYPE`, which was deprecated and removed in newer versions of ONNX.

## Root Cause

The `onnx.mapping` module was deprecated in ONNX and eventually removed. The old code used:
- `onnx.mapping.TENSOR_TYPE_TO_NP_TYPE` to check if a type was supported
- Direct dictionary access for type conversion

## Solution

### For Users

**This issue has been fixed in onnx-graphsurgeon v0.4.0 and later.**

To resolve this issue, upgrade your onnx-graphsurgeon package:

```bash
pip install --upgrade onnx-graphsurgeon
```

Or install a specific version (v0.5.9 or later recommended):

```bash
pip install onnx-graphsurgeon>=0.5.9
```

### For Developers

The fix has already been implemented in the codebase. The updated code in `onnx_graphsurgeon/importers/onnx_importer.py` now uses:

1. **`onnx.helper.get_all_tensor_dtypes()`** - To get all supported tensor data types
2. **`onnx.helper.tensor_dtype_to_np_dtype()`** - To convert ONNX types to NumPy types

#### Code Changes (Already Applied)

**Before (Deprecated):**
```python
def get_numpy_type(onnx_type):
    if onnx_type != onnx.TensorProto.BFLOAT16 and onnx_type in onnx.mapping.TENSOR_TYPE_TO_NP_TYPE:
        return onnx.mapping.TENSOR_TYPE_TO_NP_TYPE[onnx_type]
    return None
```

**After (Current Implementation):**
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

## Version History

- **v0.4.0 (2023-08-16)**: Fixed warnings caused by using deprecated APIs in `onnx.mapping`
- **v0.5.7 (2025-03-24)**: Pinned ONNX version to max 1.16.1 for Windows compatibility
- **v0.5.8 (2025-04-08)**: Unpinned ONNX version constraint
- **v0.5.9 (2025-10-28)**: Current version with all fixes applied

## Additional Notes

### ONNX Version Compatibility

The current codebase is compatible with ONNX >= 1.14.0. The setup.py file may have version constraints that should be reviewed based on your specific requirements.

### For super-gradients Users

If you're using super-gradients (as shown in the original error), ensure you have the latest version of onnx-graphsurgeon installed:

```bash
pip install --upgrade onnx-graphsurgeon onnx
```

### Verification

After upgrading, verify the installation:

```python
import onnx_graphsurgeon as gs
print(f"onnx-graphsurgeon version: {gs.__version__}")

import onnx
print(f"ONNX version: {onnx.__version__}")
```

Expected output:
- onnx-graphsurgeon version: 0.5.9 or higher
- ONNX version: 1.14.0 or higher

## References

- [ONNX GraphSurgeon CHANGELOG](tools/onnx-graphsurgeon/CHANGELOG.md)
- [ONNX Helper Functions Documentation](https://onnx.ai/onnx/api/helper.html)
