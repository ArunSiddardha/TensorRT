# RMSNormalization Support - Implementation Changes

## Overview
This implementation adds support for ONNX opset 23 RMSNormalization operator to the TensorRT ONNX parser, resolving GitHub Issue #4639.

## Files Modified

### 1. parsers/onnx/onnxOpImporters.cpp
**Changes**: Added RMSNormalization operator importer (85 lines)
**Location**: Line 5068 (between Resize and Reshape operators)

**Patch**: See `rmsnorm_importer.patch`

**Summary**:
- Implements ONNX RMSNormalization operator using TensorRT basic operations
- Supports FLOAT32, FLOAT16, and BFLOAT16 data types
- Handles axis attribute (including negative indices)
- Implements epsilon for numerical stability
- Supports stash_type attribute for compute precision
- Properly broadcasts scale tensor to input dimensions

### 2. parsers/onnx/onnxOpCheckers.cpp
**Changes**: Added RMSNormalization operator checker (1 line)
**Location**: Line 658 (between Reshape and ReverseSequence operators)

**Patch**: See `rmsnorm_checker.patch`

**Summary**:
- Registers RMSNormalization operator in the checker map
- Uses empty checker (no special validation needed)

## New Files Created

### 1. test_rmsnormalization.py
**Purpose**: Test script for RMSNormalization operator
**Features**:
- Creates ONNX models with RMSNormalization
- Provides NumPy reference implementation
- Validates ONNX model structure
- Demonstrates TensorRT usage

### 2. RMSNORMALIZATION_IMPLEMENTATION.md
**Purpose**: Detailed implementation documentation
**Contents**:
- ONNX specification reference
- Implementation details and code walkthrough
- Build and testing instructions
- Performance considerations
- Compatibility information

### 3. IMPLEMENTATION_SUMMARY.md
**Purpose**: High-level summary of changes
**Contents**:
- Problem statement and solution
- Technical details and data flow
- Testing and validation
- Benefits and usage examples

### 4. rmsnorm_importer.patch
**Purpose**: Git diff for onnxOpImporters.cpp changes

### 5. rmsnorm_checker.patch
**Purpose**: Git diff for onnxOpCheckers.cpp changes

## Implementation Details

### RMSNormalization Algorithm
```
Input: X (tensor), scale (tensor)
Attributes: axis (int), epsilon (float), stash_type (int)

1. Compute X² = X * X
2. Compute mean(X²) over axes [axis, ..., rank-1]
3. Add epsilon: mean(X²) + ε
4. Compute RMS = sqrt(mean(X²) + ε)
5. Normalize: X / RMS
6. Scale: (X / RMS) * scale
Output: Y
```

### TensorRT Operations Used
- `IElementWiseLayer` (PROD, SUM, DIV)
- `IReduceLayer` (AVG)
- `IUnaryLayer` (SQRT)
- `IConstantLayer`

### Key Features
✅ ONNX opset 23 compliant
✅ Multi-precision support (FP32, FP16, BF16)
✅ Axis handling (positive and negative)
✅ Broadcasting support
✅ Compute precision control
✅ Strongly-typed mode compatible

## Testing

### Unit Test
```bash
python test_rmsnormalization.py
```

### Integration Test
```bash
# Build TensorRT with changes
cd TensorRT/build
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=`pwd`/out
make -j$(nproc)

# Test with trtexec
trtexec --onnx=rmsnorm_test.onnx --saveEngine=rmsnorm.engine
```

## Applying the Changes

### Option 1: Manual Application
1. Copy the modified files:
   - `parsers/onnx/onnxOpImporters.cpp`
   - `parsers/onnx/onnxOpCheckers.cpp`

2. Build TensorRT:
   ```bash
   cd TensorRT
   mkdir -p build && cd build
   cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=`pwd`/out
   make -j$(nproc)
   ```

### Option 2: Using Patch Files
```bash
cd TensorRT/parsers/onnx
patch -p1 < /path/to/rmsnorm_importer.patch
patch -p1 < /path/to/rmsnorm_checker.patch
```

## Verification

### Check Compilation
```bash
cd TensorRT/build
make -j$(nproc)
# Should compile without errors
```

### Check Operator Registration
```bash
# After building, the RMSNormalization operator should be registered
# Test by loading an ONNX model with RMSNormalization
python test_rmsnormalization.py
trtexec --onnx=rmsnorm_test.onnx --verbose
```

### Expected Output
- No "unsupported op" errors
- Successful engine building
- Correct inference results

## Compatibility

| Component | Requirement |
|-----------|-------------|
| TensorRT | 10.14.1.48+ |
| ONNX Opset | 23+ |
| CUDA | 12.9 or 13.0 |
| Data Types | FP32, FP16, BF16 |
| Platforms | Linux x86_64, Linux aarch64, Windows x86_64 |

## Benefits

1. **Model Support**: Enables deployment of modern Transformer models using RMSNorm
2. **Performance**: Native TensorRT implementation with optimization opportunities
3. **Simplicity**: No custom plugins required
4. **Precision**: Configurable compute precision for accuracy/performance trade-offs

## References

- [GitHub Issue #4639](https://github.com/NVIDIA/TensorRT/issues/4639)
- [ONNX RMSNormalization Spec](https://onnx.ai/onnx/operators/onnx__RMSNormalization.html)
- [RMSNorm Paper](https://arxiv.org/pdf/1910.07467)
- [TensorRT Documentation](https://docs.nvidia.com/deeplearning/tensorrt/)

## Support

For issues or questions:
1. Check the detailed documentation in `RMSNORMALIZATION_IMPLEMENTATION.md`
2. Run the test script: `python test_rmsnormalization.py`
3. Review the implementation in the modified source files
4. Refer to the ONNX specification for operator details

## License

Apache 2.0 (consistent with TensorRT OSS license)
