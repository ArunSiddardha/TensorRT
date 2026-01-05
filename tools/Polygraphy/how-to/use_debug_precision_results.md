# Using Debug Precision Results

## Overview

When using `polygraphy debug precision` to identify layers that need to run in higher precision,
the tool now provides detailed information about which specific layers should be constrained,
including their names, types, and indices. This guide explains how to use this information
to apply precision constraints to your model.

## Running Debug Precision

First, run the debug precision command to identify problematic layers:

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

## Understanding the Output

After the bisection completes, you'll see output similar to:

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

================================================================================
HOW TO USE THIS INFORMATION:
================================================================================
Option 1: Use --layer-precisions flag
  You can specify individual layers to run in higher precision:
  polygraphy run model.onnx --trt --fp16 \
    --layer-precisions /model/conv1/Conv:float32 /model/bn1/BatchNormalization:float32 ...

Option 2: Use a network postprocessing script
  Create a Python script to programmatically set layer precisions.
  See: examples/cli/run/08_adding_precision_constraints/add_constraints.py

Option 3: Review the JSON file
  Open 'polygraphy_precision_layers.json' to see all layer details
  and create a custom script to apply precision constraints.
================================================================================
```

## Method 1: Using --layer-precisions Flag

For a small number of layers, you can directly specify them on the command line:

```bash
polygraphy run model.onnx \
    --trt --fp16 \
    --layer-precisions \
        /model/conv1/Conv:float32 \
        /model/bn1/BatchNormalization:float32 \
        /model/relu1/Relu:float32 \
    --precision-constraints obey
```

**Note:** This method becomes impractical for large numbers of layers (e.g., 1301 layers).

## Method 2: Using the JSON File with a Postprocessing Script

For large numbers of layers, use the provided helper script:

```bash
polygraphy run model.onnx \
    --trt --fp16 \
    --trt-network-postprocess-script examples/cli/run/08_adding_precision_constraints/apply_precision_from_json.py \
    --precision-constraints obey
```

This script automatically reads `polygraphy_precision_layers.json` and applies the precision
constraints to all identified layers.

## Method 3: Creating a Custom Postprocessing Script

You can create your own postprocessing script for more control. Here's a template:

```python
import json
import tensorrt as trt
from polygraphy.logger import G_LOGGER

def postprocess(network):
    # Read the JSON file
    with open("polygraphy_precision_layers.json", "r") as f:
        data = json.load(f)
    
    layers_to_mark = data["layers"]
    
    # Create a mapping of layer names
    layer_map = {}
    for index in range(network.num_layers):
        layer = network.get_layer(index)
        layer_map[layer.name] = layer
    
    # Apply precision constraints
    for layer_info in layers_to_mark:
        layer_name = layer_info["name"]
        if layer_name in layer_map:
            layer = layer_map[layer_name]
            layer.precision = trt.float32
            # Optionally set output type
            for i in range(layer.num_outputs):
                layer.set_output_type(i, trt.float32)
    
    return network
```

Save this as `my_precision_script.py` and use it:

```bash
polygraphy run model.onnx \
    --trt --fp16 \
    --trt-network-postprocess-script my_precision_script.py \
    --precision-constraints obey
```

## Understanding the JSON File

The `polygraphy_precision_layers.json` file contains:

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
    {
      "index": 1,
      "name": "/model/bn1/BatchNormalization",
      "type": "SCALE"
    },
    ...
  ]
}
```

You can use this file to:
- Analyze which layer types are most affected
- Create selective precision constraints (e.g., only mark CONVOLUTION layers)
- Generate reports or visualizations
- Share results with your team

## Advanced Usage: Selective Layer Marking

You might want to mark only specific layer types. Here's an example:

```python
import json
import tensorrt as trt

def postprocess(network):
    with open("polygraphy_precision_layers.json", "r") as f:
        data = json.load(f)
    
    # Only mark CONVOLUTION and MATRIX_MULTIPLY layers
    target_types = ["CONVOLUTION", "MATRIX_MULTIPLY"]
    
    layer_map = {}
    for index in range(network.num_layers):
        layer = network.get_layer(index)
        layer_map[layer.name] = layer
    
    for layer_info in data["layers"]:
        if layer_info["type"] in target_types:
            layer_name = layer_info["name"]
            if layer_name in layer_map:
                layer = layer_map[layer_name]
                layer.precision = trt.float32
    
    return network
```

## Mapping TensorRT Layers to ONNX Nodes

TensorRT layer names typically correspond to ONNX node names. The layer name format is usually:
- `/path/to/node/OperationType` for ONNX nodes
- The path reflects the model's structure

To find the corresponding ONNX node:
1. Open your ONNX model in Netron (https://netron.app/)
2. Search for the layer name (without the leading `/`)
3. The node properties will show you the operator type and connections

Alternatively, you can use `polygraphy inspect model` to see the ONNX model structure:

```bash
polygraphy inspect model model.onnx --show layers
```

## Troubleshooting

### Layer Names Don't Match

If layer names in the JSON don't match your network:
- Ensure you're using the same ONNX model
- Check if the model was modified between debug and application
- Use layer indices as a fallback (though less reliable)

### Too Many Layers to Mark

If the tool suggests marking most of your layers:
- The model might not be suitable for FP16
- Try using `--precision float16` to mark layers for FP32 while running in INT8
- Consider retraining the model with quantization-aware training
- Check if input normalization is appropriate

### Precision Constraints Not Applied

If constraints aren't being applied:
- Verify `--precision-constraints obey` is set
- Check TensorRT logs for warnings about unsupported precisions
- Ensure the layer names match exactly (case-sensitive)
- Try using `--verbose` to see detailed layer information

## See Also

- [Working with Reduced Precision](work_with_reduced_precision.md)
- [Adding Precision Constraints Example](../examples/cli/run/08_adding_precision_constraints/README.md)
- [TensorRT Developer Guide - Reduced Precision](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#reduced-precision)
