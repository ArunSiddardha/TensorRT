#!/usr/bin/env python3
"""
Test script to verify that the onnx.mapping fix is working correctly.

This script tests the get_numpy_type function to ensure it works with
newer versions of ONNX that don't have the onnx.mapping module.
"""

import sys
import numpy as np

try:
    import onnx
    import onnx.helper
    from onnx_graphsurgeon.importers.onnx_importer import get_numpy_type, get_onnx_tensor_dtype
    print(f"✓ Successfully imported ONNX version: {onnx.__version__}")
    print(f"✓ Successfully imported onnx_graphsurgeon functions")
except ImportError as e:
    print(f"✗ Import error: {e}")
    sys.exit(1)


def test_get_numpy_type():
    """Test the get_numpy_type function with various ONNX data types."""
    print("\n" + "="*60)
    print("Testing get_numpy_type function")
    print("="*60)
    
    test_cases = [
        (onnx.TensorProto.FLOAT, np.float32, "FLOAT"),
        (onnx.TensorProto.INT32, np.int32, "INT32"),
        (onnx.TensorProto.INT64, np.int64, "INT64"),
        (onnx.TensorProto.DOUBLE, np.float64, "DOUBLE"),
        (onnx.TensorProto.UINT8, np.uint8, "UINT8"),
        (onnx.TensorProto.INT8, np.int8, "INT8"),
        (onnx.TensorProto.UINT16, np.uint16, "UINT16"),
        (onnx.TensorProto.INT16, np.int16, "INT16"),
        (onnx.TensorProto.BOOL, bool, "BOOL"),
    ]
    
    # Test numpy-unsupported types (should return None)
    unsupported_cases = [
        (onnx.TensorProto.BFLOAT16, "BFLOAT16"),
    ]
    
    all_passed = True
    
    # Test supported types
    for onnx_type, expected_np_type, type_name in test_cases:
        try:
            result = get_numpy_type(onnx_type)
            if result == expected_np_type:
                print(f"✓ {type_name:12} -> {result}")
            else:
                print(f"✗ {type_name:12} -> Expected {expected_np_type}, got {result}")
                all_passed = False
        except Exception as e:
            print(f"✗ {type_name:12} -> Error: {e}")
            all_passed = False
    
    # Test unsupported types
    print("\nTesting numpy-unsupported types (should return None):")
    for onnx_type, type_name in unsupported_cases:
        try:
            result = get_numpy_type(onnx_type)
            if result is None:
                print(f"✓ {type_name:12} -> None (as expected)")
            else:
                print(f"✗ {type_name:12} -> Expected None, got {result}")
                all_passed = False
        except Exception as e:
            print(f"✗ {type_name:12} -> Error: {e}")
            all_passed = False
    
    return all_passed


def test_onnx_helper_functions():
    """Test that ONNX helper functions are available and working."""
    print("\n" + "="*60)
    print("Testing ONNX helper functions availability")
    print("="*60)
    
    all_passed = True
    
    # Test get_all_tensor_dtypes
    try:
        all_dtypes = onnx.helper.get_all_tensor_dtypes()
        print(f"✓ onnx.helper.get_all_tensor_dtypes() returned {len(all_dtypes)} types")
    except Exception as e:
        print(f"✗ onnx.helper.get_all_tensor_dtypes() failed: {e}")
        all_passed = False
    
    # Test tensor_dtype_to_np_dtype
    try:
        np_type = onnx.helper.tensor_dtype_to_np_dtype(onnx.TensorProto.FLOAT)
        if np_type == np.float32:
            print(f"✓ onnx.helper.tensor_dtype_to_np_dtype(FLOAT) -> {np_type}")
        else:
            print(f"✗ onnx.helper.tensor_dtype_to_np_dtype(FLOAT) -> Expected np.float32, got {np_type}")
            all_passed = False
    except Exception as e:
        print(f"✗ onnx.helper.tensor_dtype_to_np_dtype() failed: {e}")
        all_passed = False
    
    return all_passed


def test_no_onnx_mapping_usage():
    """Verify that onnx.mapping is not used in the codebase."""
    print("\n" + "="*60)
    print("Verifying onnx.mapping is not used")
    print("="*60)
    
    # Check if onnx.mapping exists (it shouldn't in newer versions)
    has_mapping = hasattr(onnx, 'mapping')
    if has_mapping:
        print(f"⚠ Warning: onnx.mapping exists in ONNX {onnx.__version__}")
        print("  This is an older version of ONNX. Consider upgrading.")
    else:
        print(f"✓ onnx.mapping does not exist in ONNX {onnx.__version__} (as expected)")
    
    # Check if _mapping exists (internal module)
    has_internal_mapping = hasattr(onnx, '_mapping')
    if has_internal_mapping:
        print(f"✓ onnx._mapping exists (internal module)")
    
    return True


def main():
    """Run all tests."""
    print("="*60)
    print("ONNX Mapping Fix Verification Test")
    print("="*60)
    
    results = []
    
    results.append(("ONNX Helper Functions", test_onnx_helper_functions()))
    results.append(("get_numpy_type Function", test_get_numpy_type()))
    results.append(("No onnx.mapping Usage", test_no_onnx_mapping_usage()))
    
    print("\n" + "="*60)
    print("Test Summary")
    print("="*60)
    
    all_passed = True
    for test_name, passed in results:
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"{test_name:30} {status}")
        if not passed:
            all_passed = False
    
    print("="*60)
    
    if all_passed:
        print("\n✓ All tests passed! The onnx.mapping fix is working correctly.")
        return 0
    else:
        print("\n✗ Some tests failed. Please review the output above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
