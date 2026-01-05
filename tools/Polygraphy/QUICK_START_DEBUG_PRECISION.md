# Quick Start: Using Polygraphy Debug Precision

## Problem
Your model runs with reduced precision (FP16/INT8) but has accuracy issues. You need to identify which layers should run in higher precision (FP32).

## Solution: 3 Simple Steps

### Step 1: Run Debug Precision
```bash
polygraphy debug precision model.onnx \
    --mode bisect \
    --fp16 \
    --check polygraphy run polygraphy_debug.engine \
        --trt \
        --load-inputs input.json \
        --load-outputs reference_outputs.json \
        --atol 1e-3 \
        --rtol 1e-3
```

**What this does:**
- Uses binary search to find which layers need higher precision
- Tests different layer combinations automatically
- Generates detailed results with layer names and types

### Step 2: Review the Results

After completion, you'll see:
```
[I] To achieve acceptable accuracy, try running the first 1301 layer(s) in higher precision

================================================================================
LAYER DETAILS:
================================================================================
  Layer    0: /model/conv1/Conv                    [Type: CONVOLUTION]
  Layer    1: /model/bn1/BatchNormalization        [Type: SCALE]
  ...

Detailed layer information saved to: polygraphy_precision_layers.json
```

**Key outputs:**
- Console shows first/last 10 layers
- `polygraphy_precision_layers.json` contains complete list
- Includes layer indices, names, and types

### Step 3: Apply the Fix

**For many layers (recommended):**
```bash
polygraphy run model.onnx --trt --fp16 \
    --trt-network-postprocess-script \
        examples/cli/run/08_adding_precision_constraints/apply_precision_from_json.py \
    --precision-constraints obey
```

**For few layers (manual):**
```bash
polygraphy run model.onnx --trt --fp16 \
    --layer-precisions \
        /model/conv1/Conv:float32 \
        /model/bn1/BatchNormalization:float32 \
    --precision-constraints obey
```

## What's New?

Previously, `polygraphy debug precision` would only tell you:
> "try running the first 1301 layer(s) in higher precision"

Now you get:
- ✅ Exact layer names (e.g., `/model/conv1/Conv`)
- ✅ Layer types (e.g., `CONVOLUTION`, `SCALE`)
- ✅ Layer indices for reference
- ✅ JSON file with complete details
- ✅ Ready-to-use helper script
- ✅ Multiple application methods
- ✅ Clear usage examples

## Common Use Cases

### Case 1: Large Model with Many Layers
Use the automated script approach (Step 3, option 1)

### Case 2: Selective Layer Marking
Edit the JSON file to remove layers you don't want to mark, then use the script

### Case 3: Custom Logic
Create your own postprocessing script based on layer types or patterns

### Case 4: Analysis Only
Review the JSON file to understand which parts of your model are precision-sensitive

## Files Generated

| File | Purpose |
|------|---------|
| `polygraphy_precision_layers.json` | Complete layer details in JSON format |
| `polygraphy_debug.engine` | TensorRT engine from each iteration |

## Need More Help?

- **Detailed Guide:** See `how-to/use_debug_precision_results.md`
- **Examples:** Check `examples/cli/run/08_adding_precision_constraints/`
- **General Precision Info:** Read `how-to/work_with_reduced_precision.md`

## Tips

1. **Save your inputs/outputs first:**
   ```bash
   polygraphy run model.onnx --onnxrt \
       --save-inputs input.json \
       --save-outputs reference_outputs.json
   ```

2. **Start with bisect mode** (faster than linear)

3. **Review the JSON file** to understand patterns in problematic layers

4. **Consider layer types** - some operations are more sensitive to precision

5. **Test incrementally** - you might not need all suggested layers

## Troubleshooting

**Q: Too many layers need higher precision?**
- Model might not be suitable for FP16
- Consider quantization-aware training
- Check input normalization

**Q: Layer names don't match?**
- Ensure same ONNX model is used
- Check for model modifications
- Use Netron to visualize: https://netron.app/

**Q: Script doesn't find layers?**
- Verify JSON file exists in current directory
- Check layer names match exactly (case-sensitive)
- Review script logs with `--verbose`

## Quick Reference Commands

```bash
# 1. Generate reference outputs
polygraphy run model.onnx --onnxrt --save-inputs in.json --save-outputs out.json

# 2. Debug precision
polygraphy debug precision model.onnx --mode bisect --fp16 \
    --check polygraphy run polygraphy_debug.engine --trt \
    --load-inputs in.json --load-outputs out.json --atol 1e-3 --rtol 1e-3

# 3. Apply constraints
polygraphy run model.onnx --trt --fp16 \
    --trt-npps examples/cli/run/08_adding_precision_constraints/apply_precision_from_json.py \
    --precision-constraints obey

# 4. Verify accuracy
polygraphy run model.onnx --trt --fp16 --onnxrt \
    --trt-npps examples/cli/run/08_adding_precision_constraints/apply_precision_from_json.py \
    --precision-constraints obey
```

---

**Note:** `--trt-npps` is shorthand for `--trt-network-postprocess-script`
