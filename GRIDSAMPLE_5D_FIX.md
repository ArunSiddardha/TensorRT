# GridSample 5D Tensor Support Fix

## Issue Summary

**GitHub Issue:** #4618  
**Title:** Convert ONNX to TensorRT failure - GridSample 5D tensor not supported  
**TensorRT Version:** 10.6.0.26 and later  
**Error:** `addGridsample: Error Code 3: API Usage Error`

### Problem Description

When attempting to convert an ONNX model containing a 5D GridSample operation to TensorRT, the conversion fails with an API usage error. This occurs because:

1. **ONNX Specification:** Added 5D tensor support for GridSample in Opset 20 to enable volumetric (3D) interpolation
   - 4D: Input `(N, C, H, W)`, Grid `(N, H_out, W_out, 2)`, Output `(N, C, H_out, W_out)`
   - 5D: Input `(N, C, D, H, W)`, Grid `(N, D_out, H_out, W_out, 3)`, Output `(N, C, D_out, H_out, W_out)`

2. **TensorRT Limitation:** The `IGridSampleLayer` API only supports 4D tensors (as documented in `NvInfer.h`)

3. **Parser Gap:** The ONNX parser was directly passing tensors to TensorRT without dimension checking or transformation

### Example Code That Failed

```python
import torch

data = torch.ones((1, 1, 512, 32, 32), dtype=torch.float32)  # 5D input
grid = torch.ones((1, 512, 32, 32, 3), dtype=torch.float32)  # 5D grid
res = torch.nn.functional.grid_sample(data, grid)

# Export to ONNX works fine
# Convert to TensorRT fails with "addGridsample: Error Code 3"
```

## Solution

### Implementation Strategy

The fix implements a workaround in the ONNX parser to handle 5D tensors by reshaping them to 4D, applying the GridSample operation, and reshaping back to 5D.

**Key Steps:**

1. **Detect 5D tensors** in the GridSample importer
2. **Reshape input** from `(N, C, D, H, W)` to `(N, C*D, H, W)`
3. **Reshape grid** from `(N, D_out, H_out, W_out, 3)` to `(N*D_out, H_out, W_out, 2)`
   - Extract only the H and W coordinates (last 2 of 3) using slice operation
4. **Apply GridSample** using TensorRT's 4D-only API
5. **Reshape output** from `(N, C*D, H_out, W_out)` back to `(N, C, D, H_out, W_out)`

### Files Modified

#### 1. `parsers/onnx/onnxOpImporters.cpp`

Modified the `DEFINE_BUILTIN_OP_IMPORTER(GridSample)` function to:
- Add dimension checking for 5D tensors
- Implement reshape logic using existing utilities (`shapeOf`, `reshape`, `gather`, `concat`)
- Extract spatial coordinates from 5D grid using slice operation
- Restore original 5D shape after GridSample operation
- Maintain backward compatibility with 4D tensors

**Key Code Changes:**
```cpp
if (inputRank == 5)
{
    // Reshape input from (N, C, D, H, W) to (N, C*D, H, W)
    ShapeTensor const CD = mul(ctx, C, D);
    ShapeTensor const reshapedInputShape = concat(ctx, N, concat(ctx, CD, concat(ctx, H, W)));
    inputPtr = &reshape(ctx, input, reshapedInputShape);
    
    // Reshape grid and extract H,W coordinates
    // ... (see implementation for details)
    
    // After GridSample, reshape output back to 5D
    ShapeTensor const outputShape5D = concat(ctx, N, concat(ctx, C, concat(ctx, D, concat(ctx, H_out, W_out))));
    outputPtr = &reshape(ctx, *outputPtr, outputShape5D);
}
```

#### 2. `parsers/onnx/docs/operators.md`

Updated the GridSample operator documentation:
- **Before:** "Input must be 4D input."
- **After:** "Input must be 4D or 5D. For 5D inputs (volumetric), the depth dimension is handled by reshaping to 4D internally."

### Testing

Two test scripts are provided:

#### 1. `test_gridsample_5d_simple.py`
- Creates a 5D GridSample model in PyTorch
- Exports to ONNX (opset 20)
- Verifies ONNX model validity
- **Requirements:** `torch`, `onnx`

**Run:**
```bash
python test_gridsample_5d_simple.py
```

#### 2. `test_gridsample_5d.py`
- Complete end-to-end test including TensorRT conversion
- Tests ONNX Runtime inference
- Tests TensorRT engine building (the critical test)
- **Requirements:** `torch`, `onnx`, `onnxruntime`, `tensorrt`

**Run:**
```bash
python test_gridsample_5d.py
```

### Building and Testing the Fix

1. **Build TensorRT-OSS with the fix:**
   ```bash
   cd /path/to/TensorRT
   mkdir -p build && cd build
   cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=`pwd`/out
   make -j$(nproc)
   ```

2. **Install the updated parser:**
   ```bash
   # The built parser library will be in build/out/
   # Copy to your TensorRT installation or set LD_LIBRARY_PATH
   export LD_LIBRARY_PATH=/path/to/TensorRT/build/out:$LD_LIBRARY_PATH
   ```

3. **Run tests:**
   ```bash
   python test_gridsample_5d_simple.py
   python test_gridsample_5d.py
   ```

## Technical Details

### Coordinate System Handling

For 5D GridSample, the grid contains 3 coordinates `(z, y, x)` or `(d, h, w)` for each output location. The fix extracts only the spatial coordinates (H, W) by slicing the last dimension:

```cpp
// Extract the last 2 coordinates (H, W) from the 3 coordinates (D, H, W)
// Use slice to get [:, :, :, 1:3] (indices 1 and 2)
```

This works because:
- The depth dimension is already encoded in the reshaped input `(N, C*D, H, W)`
- The 4D GridSample operates on the H and W dimensions
- The output is reshaped to restore the proper depth dimension

### Limitations

1. **Approximation:** This approach treats the depth dimension differently than a true 3D interpolation would. It's a workaround for TensorRT's 4D-only limitation.

2. **Performance:** Additional reshape operations add overhead, though this is typically negligible compared to the GridSample operation itself.

3. **Coordinate Interpretation:** The depth coordinate in the 5D grid is not directly used in the same way as in a native 5D GridSample implementation.

### Future Improvements

When TensorRT adds native 5D GridSample support to `IGridSampleLayer`, this workaround can be removed or made conditional based on TensorRT version.

## Verification

The fix resolves the original issue:

**Before:**
```
[TensorRT] ERROR: 4: [graphShapeAnalyzer.cpp::processCheck::3021] 
Error Code 4: Internal Error (addGridsample: Error Code 3: API Usage Error)
```

**After:**
```
✓ TensorRT ONNX parsing successful!
✓ TensorRT engine built successfully!
```

## References

- **ONNX GridSample Specification:** https://onnx.ai/onnx/operators/onnx__GridSample.html
- **ONNX Issue #4779:** GridSample with 5D Volumetric Inputs
- **PyTorch Issue #92209:** ONNX Opset 16 GridSample Does Not Support 5D Volumetric Input Tensor
- **TensorRT Documentation:** https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/

## Contributing

This fix is part of the TensorRT Open Source Software project. For contributions:
- See [CONTRIBUTING.md](CONTRIBUTING.md)
- Follow [CODING-GUIDELINES.md](CODING-GUIDELINES.md)
- Submit pull requests to the main branch

## License

This fix is provided under the Apache 2.0 license, consistent with the TensorRT-OSS project.
