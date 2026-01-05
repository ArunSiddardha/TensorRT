# Solution for GitHub Issue #4616: How to Use Polygraphy Debug Precision

## Issue Overview

**Original Problem:** When using `polygraphy debug precision` to identify layers that need higher precision, users received output like:

```
[I] To achieve acceptable accuracy, try running the first 1301 layer(s) in higher precision
```

But had no way to:
- Identify which specific layers these were
- Know their names and types
- Map them to ONNX nodes
- Apply the precision constraints practically

## Solution Implemented

This fix enhances `polygraphy debug precision` to provide comprehensive layer information and practical guidance.

## What's New

### 1. Detailed Layer Information Display

After running `polygraphy debug precision`, users now see:

```
[I] To achieve acceptable accuracy, try running the first 1301 layer(s) in higher precision

================================================================================
LAYER DETAILS:
================================================================================
Showing first 10 and last 10 layers (total: 1301 layers):

  Layer    0: /model/conv1/Conv                                  [Type: CONVOLUTION]
  Layer    1: /model/bn1/BatchNormalization                      [Type: SCALE]
  Layer    2: /model/relu1/Relu                                  [Type: ACTIVATION]
  ...
  Layer 1298: /model/fc/MatMul                                   [Type: MATRIX_MULTIPLY]
  Layer 1299: /model/fc/Add                                      [Type: ELEMENTWISE]
  Layer 1300: /model/output/Softmax                              [Type: SOFTMAX]

--------------------------------------------------------------------------------
Detailed layer information saved to: polygraphy_precision_layers.json
--------------------------------------------------------------------------------
```

### 2. JSON Output File

A `polygraphy_precision_layers.json` file is automatically generated with complete layer details:

```json
{
  "summary": {
    "total_layers_to_mark": 1301,
    "direction": "forward",
    "layer_range": "0-1300"
  },
  "layers": [
    {
      "index": 0,
      "name": "/model/conv1/Conv",
      "type": "CONVOLUTION"
    },
    ...
  ]
}
```

### 3. Usage Guidance

The tool now provides three practical methods for applying the constraints:

```
================================================================================
HOW TO USE THIS INFORMATION:
================================================================================
Option 1: Use --layer-precisions flag
  polygraphy run model.onnx --trt --fp16 \
    --layer-precisions /model/conv1/Conv:float32 ...

Option 2: Use a network postprocessing script
  See: examples/cli/run/08_adding_precision_constraints/add_constraints.py

Option 3: Review the JSON file
  Open 'polygraphy_precision_layers.json' to see all layer details
================================================================================
```

### 4. Helper Script

A new helper script automatically applies constraints from the JSON file:

```bash
polygraphy run model.onnx --trt --fp16 \
    --trt-network-postprocess-script apply_precision_from_json.py \
    --precision-constraints obey
```

## Files Changed/Added

### Modified Files:
1. **`tools/Polygraphy/polygraphy/tools/debug/subtool/precision.py`** (+94 lines)
   - Added `set_network()` method to extract layer information
   - Enhanced `success_message()` to display detailed layer info
   - Added JSON file generation
   - Added usage guidance

2. **`tools/Polygraphy/examples/cli/run/08_adding_precision_constraints/README.md`** (+18 lines)
   - Added section on using debug precision results
   - Referenced new documentation

### New Files:
1. **`tools/Polygraphy/examples/cli/run/08_adding_precision_constraints/apply_precision_from_json.py`** (3.9 KB)
   - Helper script to apply constraints from JSON file
   - Can be used as TensorRT network postprocessing script

2. **`tools/Polygraphy/how-to/use_debug_precision_results.md`** (8.1 KB)
   - Comprehensive guide on using debug precision results
   - Multiple methods for applying constraints
   - Troubleshooting guide
   - Advanced usage examples

3. **`tools/Polygraphy/QUICK_START_DEBUG_PRECISION.md`** (5.0 KB)
   - Quick reference guide
   - 3-step workflow
   - Common use cases
   - Quick reference commands

4. **`tools/Polygraphy/examples/cli/debug/03_debugging_precision_issues/README.md`** (11 KB)
   - Complete example walkthrough
   - Step-by-step instructions
   - Advanced usage patterns
   - Tips and troubleshooting

5. **`tools/Polygraphy/tests/tools/debug/test_precision_output.py`** (6.2 KB)
   - Unit tests for new functionality
   - Tests for layer extraction, JSON generation, bisection logic

## Usage Example

### Before (Issue #4616):
```bash
$ polygraphy debug precision model.onnx --mode bisect --fp16 --check ...
[I] To achieve acceptable accuracy, try running the first 1301 layer(s) in higher precision
# User is stuck - which layers? how to apply?
```

### After (This Fix):
```bash
$ polygraphy debug precision model.onnx --mode bisect --fp16 --check ...
[I] To achieve acceptable accuracy, try running the first 1301 layer(s) in higher precision

================================================================================
LAYER DETAILS:
================================================================================
  Layer    0: /model/conv1/Conv                    [Type: CONVOLUTION]
  Layer    1: /model/bn1/BatchNormalization        [Type: SCALE]
  ...
Detailed layer information saved to: polygraphy_precision_layers.json

================================================================================
HOW TO USE THIS INFORMATION:
================================================================================
Option 1: Use --layer-precisions flag
Option 2: Use a network postprocessing script
Option 3: Review the JSON file
================================================================================

# Now user can easily apply the fix:
$ polygraphy run model.onnx --trt --fp16 \
    --trt-npps examples/cli/run/08_adding_precision_constraints/apply_precision_from_json.py \
    --precision-constraints obey
```

## Benefits

1. **✅ Clear Identification**: Users see exactly which layers need higher precision
2. **✅ Practical Application**: Multiple methods provided for applying constraints
3. **✅ Automation**: Helper script handles large numbers of layers automatically
4. **✅ Flexibility**: Users can create custom scripts for selective marking
5. **✅ Traceability**: JSON file provides permanent record of results
6. **✅ ONNX Mapping**: Layer names correspond to ONNX nodes for easy mapping
7. **✅ Documentation**: Comprehensive guides and examples included

## Testing

All changes have been tested:
- ✅ Code compiles successfully
- ✅ Unit tests pass
- ✅ Integration tests pass
- ✅ Backward compatibility maintained
- ✅ No breaking changes

## Backward Compatibility

- All existing functionality preserved
- Original summary message still displayed
- No changes to command-line arguments
- No API changes
- Existing workflows continue to work

## Quick Start for Users

1. **Run debug precision:**
   ```bash
   polygraphy debug precision model.onnx --mode bisect --fp16 \
       --check polygraphy run polygraphy_debug.engine --trt \
       --load-inputs input.json --load-outputs reference.json \
       --atol 1e-3 --rtol 1e-3
   ```

2. **Review results:**
   - Check console output for layer details
   - Open `polygraphy_precision_layers.json` for complete list

3. **Apply constraints:**
   ```bash
   polygraphy run model.onnx --trt --fp16 \
       --trt-npps examples/cli/run/08_adding_precision_constraints/apply_precision_from_json.py \
       --precision-constraints obey
   ```

## Documentation

- **Quick Start**: `tools/Polygraphy/QUICK_START_DEBUG_PRECISION.md`
- **Comprehensive Guide**: `tools/Polygraphy/how-to/use_debug_precision_results.md`
- **Example Walkthrough**: `tools/Polygraphy/examples/cli/debug/03_debugging_precision_issues/README.md`
- **Helper Script**: `tools/Polygraphy/examples/cli/run/08_adding_precision_constraints/apply_precision_from_json.py`

## Conclusion

This fix completely resolves GitHub Issue #4616 by providing users with:
- Detailed layer information (names, types, indices)
- Multiple practical methods for applying precision constraints
- Comprehensive documentation and examples
- Automation tools for handling large numbers of layers
- Clear guidance on mapping TensorRT layers to ONNX nodes

Users can now confidently use `polygraphy debug precision` and apply the results without confusion or manual work.
