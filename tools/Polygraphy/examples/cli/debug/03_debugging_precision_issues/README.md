# Debugging Precision Issues

## Introduction

When running models with reduced precision (FP16 or INT8), some layers may need to run in higher precision (FP32) to maintain acceptable accuracy. This example demonstrates how to use `polygraphy debug precision` to identify these layers and apply the necessary constraints.

## The Problem

You have an ONNX model that runs correctly in FP32, but when you enable FP16 optimizations in TensorRT, the accuracy degrades. You need to find which specific layers are causing the accuracy issues.

## The Solution

Use `polygraphy debug precision` to automatically identify problematic layers through binary search (bisection) or linear search.

## Running The Example

### Step 1: Generate Reference Outputs

First, run your model with ONNX Runtime (or TensorRT in FP32) to generate reference outputs:

```bash
polygraphy run model.onnx --onnxrt \
    --save-inputs inputs.json \
    --save-outputs reference_outputs.json
```

This creates:
- `inputs.json`: Input data for reproducible testing
- `reference_outputs.json`: Expected outputs for comparison

### Step 2: Run Debug Precision

Now use the debug precision tool to identify which layers need higher precision:

```bash
polygraphy debug precision model.onnx \
    --mode bisect \
    --fp16 \
    --check polygraphy run polygraphy_debug.engine \
        --trt \
        --load-inputs inputs.json \
        --load-outputs reference_outputs.json \
        --atol 1e-3 \
        --rtol 1e-3
```

**Command breakdown:**
- `--mode bisect`: Use binary search (faster than `linear`)
- `--fp16`: Enable FP16 optimizations
- `--check`: Command to verify accuracy after each iteration
- `--atol 1e-3 --rtol 1e-3`: Accuracy thresholds

### Step 3: Review the Results

After the bisection completes, you'll see detailed output:

```
[I] To achieve acceptable accuracy, try running the first 150 layer(s) in higher precision

================================================================================
LAYER DETAILS:
================================================================================
Showing first 10 and last 10 layers (total: 150 layers):

  Layer    0: /model/stem/conv/Conv                              [Type: CONVOLUTION]
  Layer    1: /model/stem/bn/BatchNormalization                  [Type: SCALE]
  Layer    2: /model/stem/relu/Relu                              [Type: ACTIVATION]
  Layer    3: /model/block1/conv1/Conv                           [Type: CONVOLUTION]
  Layer    4: /model/block1/bn1/BatchNormalization               [Type: SCALE]
  Layer    5: /model/block1/relu1/Relu                           [Type: ACTIVATION]
  Layer    6: /model/block1/conv2/Conv                           [Type: CONVOLUTION]
  Layer    7: /model/block1/bn2/BatchNormalization               [Type: SCALE]
  Layer    8: /model/block1/add/Add                              [Type: ELEMENTWISE]
  Layer    9: /model/block1/relu2/Relu                           [Type: ACTIVATION]
  ... (130 layers omitted) ...
  Layer  140: /model/block15/conv2/Conv                          [Type: CONVOLUTION]
  Layer  141: /model/block15/bn2/BatchNormalization              [Type: SCALE]
  Layer  142: /model/block15/add/Add                             [Type: ELEMENTWISE]
  Layer  143: /model/block15/relu2/Relu                          [Type: ACTIVATION]
  Layer  144: /model/avgpool/GlobalAveragePool                   [Type: POOLING]
  Layer  145: /model/flatten/Flatten                             [Type: SHUFFLE]
  Layer  146: /model/fc/MatMul                                   [Type: MATRIX_MULTIPLY]
  Layer  147: /model/fc/Add                                      [Type: ELEMENTWISE]
  Layer  148: /model/dropout/Identity                            [Type: IDENTITY]
  Layer  149: /model/output/Softmax                              [Type: SOFTMAX]

--------------------------------------------------------------------------------
Detailed layer information saved to: polygraphy_precision_layers.json
--------------------------------------------------------------------------------

================================================================================
HOW TO USE THIS INFORMATION:
================================================================================
Option 1: Use --layer-precisions flag
  You can specify individual layers to run in higher precision:
  polygraphy run model.onnx --trt --fp16 \
    --layer-precisions /model/stem/conv/Conv:float32 /model/stem/bn/BatchNormalization:float32 ...

Option 2: Use a network postprocessing script
  Create a Python script to programmatically set layer precisions.
  See: examples/cli/run/08_adding_precision_constraints/add_constraints.py

Option 3: Review the JSON file
  Open 'polygraphy_precision_layers.json' to see all layer details
  and create a custom script to apply precision constraints.
================================================================================
```

### Step 4: Apply Precision Constraints

Now that you know which layers need higher precision, apply the constraints using the helper script:

```bash
polygraphy run model.onnx \
    --trt --fp16 \
    --trt-network-postprocess-script \
        ../../run/08_adding_precision_constraints/apply_precision_from_json.py \
    --precision-constraints obey \
    --save-engine model_constrained.engine
```

This will:
1. Read the layer information from `polygraphy_precision_layers.json`
2. Apply FP32 precision constraints to the identified layers
3. Build a TensorRT engine with the constraints
4. Save the engine for later use

### Step 5: Verify Accuracy

Finally, verify that the constrained engine meets your accuracy requirements:

```bash
polygraphy run model.onnx \
    --trt --fp16 \
    --onnxrt \
    --trt-network-postprocess-script \
        ../../run/08_adding_precision_constraints/apply_precision_from_json.py \
    --precision-constraints obey \
    --load-inputs inputs.json
```

This compares the TensorRT engine (with constraints) against ONNX Runtime to verify accuracy.

## Understanding the JSON Output

The `polygraphy_precision_layers.json` file contains structured information about the layers:

```json
{
  "summary": {
    "total_layers_to_mark": 150,
    "direction": "forward",
    "layer_range": "0-149"
  },
  "layers": [
    {
      "index": 0,
      "name": "/model/stem/conv/Conv",
      "type": "CONVOLUTION"
    },
    {
      "index": 1,
      "name": "/model/stem/bn/BatchNormalization",
      "type": "SCALE"
    },
    ...
  ]
}
```

You can use this file to:
- Analyze patterns in problematic layers
- Create custom precision constraint scripts
- Share results with your team
- Document precision requirements

## Advanced Usage

### Selective Layer Marking

You might want to mark only specific layer types. Create a custom postprocessing script:

```python
import json
import tensorrt as trt

def postprocess(network):
    with open("polygraphy_precision_layers.json", "r") as f:
        data = json.load(f)
    
    # Only mark CONVOLUTION layers
    layer_map = {}
    for index in range(network.num_layers):
        layer = network.get_layer(index)
        layer_map[layer.name] = layer
    
    for layer_info in data["layers"]:
        if layer_info["type"] == "CONVOLUTION":
            layer_name = layer_info["name"]
            if layer_name in layer_map:
                layer = layer_map[layer_name]
                layer.precision = trt.float32
    
    return network
```

Save as `selective_precision.py` and use:

```bash
polygraphy run model.onnx --trt --fp16 \
    --trt-network-postprocess-script selective_precision.py \
    --precision-constraints obey
```

### Using Linear Mode

For smaller models or when you want to find the minimal set of layers:

```bash
polygraphy debug precision model.onnx \
    --mode linear \
    --dir forward \
    --fp16 \
    --check polygraphy run polygraphy_debug.engine \
        --trt \
        --load-inputs inputs.json \
        --load-outputs reference_outputs.json \
        --atol 1e-3 \
        --rtol 1e-3
```

Linear mode tests layers one at a time from the beginning (or end with `--dir reverse`).

### Debugging INT8 Precision

To debug INT8 precision issues, mark layers to run in FP16 instead of FP32:

```bash
polygraphy debug precision model.onnx \
    --mode bisect \
    --int8 \
    --fp16 \
    --precision float16 \
    --check polygraphy run polygraphy_debug.engine \
        --trt \
        --load-inputs inputs.json \
        --load-outputs reference_outputs.json \
        --atol 1e-2 \
        --rtol 1e-2
```

## Tips and Best Practices

1. **Start with bisect mode** - It's much faster than linear for large models
2. **Use appropriate tolerances** - FP16 has ~3 decimal digits of precision
3. **Save your inputs** - Ensures reproducible results across runs
4. **Review the JSON file** - Look for patterns in problematic layer types
5. **Test incrementally** - You might not need all suggested layers
6. **Consider the trade-off** - More FP32 layers = better accuracy but slower inference

## Troubleshooting

### Issue: Too many layers need higher precision

**Possible causes:**
- Model not suitable for reduced precision
- Input data not properly normalized
- Accumulation of small errors

**Solutions:**
- Use quantization-aware training
- Normalize inputs to appropriate range
- Consider using FP16 instead of INT8

### Issue: Layer names don't match

**Possible causes:**
- Different ONNX model version
- Model was modified between debug and application

**Solutions:**
- Ensure same model file is used
- Re-run debug precision with current model
- Use layer indices as fallback

### Issue: Accuracy still not acceptable

**Possible causes:**
- Need more layers in higher precision
- Tolerance thresholds too strict
- TensorRT optimization issues

**Solutions:**
- Try marking additional layers
- Adjust `--atol` and `--rtol` values
- Use `--verbose` to see detailed logs
- Consider using `--precision-constraints prefer` instead of `obey`

## See Also

- [Using Debug Precision Results](../../../../how-to/use_debug_precision_results.md) - Comprehensive guide
- [Adding Precision Constraints](../../run/08_adding_precision_constraints/README.md) - Manual constraint examples
- [Working with Reduced Precision](../../../../how-to/work_with_reduced_precision.md) - General precision guide
- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#reduced-precision) - Official documentation
