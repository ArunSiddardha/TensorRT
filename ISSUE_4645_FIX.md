# Fix for GitHub Issue #4645: Mixed Precision FP32/FP16 Layer Precision Constraints

## Issue Summary

When using TensorRT 10.12 with `trtexec` to build mixed-precision engines, users experienced unexpected behavior when trying to force all layers to FP32 while having FP16 enabled globally. Specifically, using:

```bash
trtexec.exe \
  --onnx="model.onnx" \
  --fp16 \
  --precisionConstraints=obey \
  --layerPrecisions="*:fp32" \
  --layerOutputTypes="*:fp32"
```

Did not produce outputs matching a pure FP32 engine, even though the intent was to set all layers to FP32 precision.

## Root Cause

The bug was located in the `setLayerOutputTypes()` function in `samples/common/sampleEngines.cpp` at line 577.

### The Bug

When processing wildcard patterns (like `*:fp32`) or any plausible pattern match, the code correctly:
1. Found the matching pattern using `findPlausible()`
2. Retrieved the output types from the match
3. Extracted the specific `outputType` for each output

However, it then **incorrectly used `globalOutputType` instead of `outputType`** when actually setting the layer's output type:

```cpp
// BEFORE (BUGGY CODE):
auto const outputType = outputTypes.at(isBroadcast ? 0 : outputIdx);
sample::gLogInfo << "Set output " << outputIdx << " of layer " << layerName 
                 << " to type " << outputType << std::endl;
layer->setOutputType(outputIdx, globalOutputType);  // BUG: Wrong variable!
```

This meant:
- The log message claimed to set the output to `outputType` (e.g., FP32)
- But the actual API call used `globalOutputType` (which defaults to FLOAT or the value of `*:` if present)
- The variable `outputType` was computed but never used

### Why This Happened

The `globalOutputType` variable is defined at the beginning of the function as a fallback default:

```cpp
bool const hasGlobalOutputType{layerOutputTypes.find("*") != layerOutputTypes.end()};
auto const globalOutputType = hasGlobalOutputType ? layerOutputTypes.at("*").at(0) : nvinfer1::DataType::kFLOAT;
```

This appears to be a copy-paste error or logic mistake where the developer intended to use `outputType` but accidentally used `globalOutputType` instead.

## The Fix

Changed line 577 in `samples/common/sampleEngines.cpp`:

```cpp
// AFTER (FIXED CODE):
auto const outputType = outputTypes.at(isBroadcast ? 0 : outputIdx);
sample::gLogInfo << "Set output " << outputIdx << " of layer " << layerName 
                 << " to type " << outputType << std::endl;
layer->setOutputType(outputIdx, outputType);  // FIXED: Use the correct variable
```

Now the code correctly uses the `outputType` extracted from the plausible match, which properly respects wildcard patterns like `*:fp32`.

## Impact and Expected Behavior

### Before the Fix
- `--layerOutputTypes=*:fp32` would NOT actually set layers to FP32 output types
- The log messages were misleading (claimed to set FP32 but didn't)
- Mixed precision builds with wildcard patterns didn't work as documented
- Users couldn't achieve "FP32 by default with selective FP16" configurations

### After the Fix
- `--layerOutputTypes=*:fp32` correctly sets all layers to FP32 output types
- Wildcard patterns work as documented and expected
- Users can now build engines with:
  - Global FP16 enabled (`--fp16`)
  - All layers forced to FP32 (`--layerPrecisions=*:fp32 --layerOutputTypes=*:fp32`)
  - Selective layers downgraded to FP16 by specifying them explicitly after the wildcard

### Recommended Workflow for Mixed Precision

To achieve "FP32 by default with selective FP16 layers":

```bash
trtexec.exe \
  --onnx="model.onnx" \
  --saveEngine="model_mixed.trt" \
  --fp16 \
  --precisionConstraints=obey \
  --layerPrecisions="*:fp32,/layer1:fp16,/layer2:fp16" \
  --layerOutputTypes="*:fp32,/layer1:fp16,/layer2:fp16" \
  --noTF32 \
  --profilingVerbosity=detailed
```

This will:
1. Enable FP16 kernels globally (`--fp16`)
2. Set all layers to FP32 by default (`*:fp32`)
3. Override specific layers to FP16 (`/layer1:fp16,/layer2:fp16`)
4. Enforce these constraints strictly (`--precisionConstraints=obey`)

## Additional Notes

### Why Both `--layerPrecisions` and `--layerOutputTypes`?

- `--layerPrecisions`: Controls the precision of the layer's internal computation
- `--layerOutputTypes`: Controls the data type of the layer's output tensors

For full control over mixed precision, both should be specified to ensure:
1. Layers compute in the desired precision
2. Output tensors are in the desired format
3. No implicit conversions introduce FP16 where FP32 is required

### Verification

After this fix, users should observe:
1. Log messages showing layers being set to the correct precision
2. Engine outputs matching pure FP32 engines when using `*:fp32`
3. Ability to selectively enable FP16 for specific layers while keeping others in FP32

### Related Code

The `setLayerPrecisions()` function (which handles `--layerPrecisions`) was already correct and did not have this bug. It properly uses `plausibleMatch->second` when setting layer precision.

## Testing Recommendations

To verify the fix works correctly:

1. **Build a pure FP32 engine** (baseline):
   ```bash
   trtexec --onnx=model.onnx --saveEngine=fp32.trt --noTF32
   ```

2. **Build a mixed engine with all layers forced to FP32**:
   ```bash
   trtexec --onnx=model.onnx --saveEngine=mixed_all_fp32.trt \
     --fp16 --precisionConstraints=obey \
     --layerPrecisions="*:fp32" --layerOutputTypes="*:fp32" --noTF32
   ```

3. **Compare outputs**: The outputs should now be numerically very close (within FP32 precision tolerance)

4. **Build with selective FP16**:
   ```bash
   trtexec --onnx=model.onnx --saveEngine=mixed_selective.trt \
     --fp16 --precisionConstraints=obey \
     --layerPrecisions="*:fp32,/specific_layer:fp16" \
     --layerOutputTypes="*:fp32,/specific_layer:fp16" --noTF32
   ```

5. **Verify logs**: Check that the verbose logs show the correct precision being set for each layer

## Files Modified

- `samples/common/sampleEngines.cpp`: Fixed line 577 to use `outputType` instead of `globalOutputType`

## Compatibility

This fix:
- ✅ Maintains backward compatibility (no API changes)
- ✅ Fixes documented behavior to match actual behavior
- ✅ Does not affect existing working configurations
- ✅ Only corrects the broken wildcard pattern matching for `--layerOutputTypes`
