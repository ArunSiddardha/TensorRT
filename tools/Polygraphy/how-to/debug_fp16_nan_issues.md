# Debugging FP16 NaN Issues in TensorRT

## Overview

When running models in FP16 precision with TensorRT, you may encounter NaN (Not a Number) values in the outputs. This guide provides strategies for debugging such issues, especially when the standard layer-wise debugging approach (`--trt-outputs mark all`) fails due to Myelin optimizer errors or other limitations.

## Understanding the Problem

The issue typically manifests as:
1. NaN values detected in model outputs when running with `--fp16`
2. Inability to use `--trt-outputs mark all` for layer-wise debugging due to:
   - Myelin optimizer errors (e.g., "Operation is not supported")
   - Changes in layer fusion that hide the failure
   - Performance degradation or build failures

## Debugging Strategies

### Strategy 1: Use Debug Tensors Instead of Marking All Outputs

Instead of using `--trt-outputs mark all`, which can disable optimizations and cause Myelin errors, use the `--mark-debug` option to selectively mark specific tensors for inspection without affecting layer fusion:

```bash
# First, inspect the model to identify tensor names
polygraphy inspect model model.onnx --show layers

# Then mark specific tensors as debug tensors
polygraphy run model.onnx --trt --fp16 \
    --precision-constraints none \
    --data-loader-script loader.py \
    --mark-debug tensor1 tensor2 tensor3 \
    --validate --fail-fast -v
```

**Advantages:**
- Preserves TensorRT optimizations and layer fusion
- Avoids Myelin optimizer errors
- Allows selective inspection of suspicious layers

**How to identify which tensors to mark:**
1. Start with tensors near the model outputs
2. Progressively work backwards toward inputs
3. Focus on layers known to be sensitive to precision (e.g., exponentials, divisions, large multiplications)

### Strategy 2: Use the Debug Precision Tool

The `polygraphy debug precision` tool can automatically identify which layers need to run in higher precision (FP32) to avoid NaN issues:

```bash
polygraphy debug precision model.onnx \
    --fp16 \
    --precision-constraints obey \
    --data-loader-script loader.py \
    --check polygraphy run polygraphy_debug.engine \
        --trt \
        --data-loader-script loader.py \
        --validate \
        --fail-fast
```

**How it works:**
- Iteratively marks layers to run in FP32 while keeping others in FP16
- Uses binary search (bisect mode) or linear search to find the minimal set of layers
- Generates `polygraphy_debug.engine` for each iteration

**Options:**
- `--mode bisect`: Binary search (faster, default)
- `--mode linear`: Linear search (slower but more thorough)
- `--dir forward`: Start from input layers (default)
- `--dir reverse`: Start from output layers
- `--precision float32`: Use FP32 as higher precision (default)

### Strategy 3: Reduce the Model to Isolate the Problem

If the above strategies don't work, use `polygraphy debug reduce` to automatically find the smallest subgraph that reproduces the NaN issue:

```bash
polygraphy debug reduce model.onnx \
    --output reduced.onnx \
    --check polygraphy run {model} \
        --trt --fp16 \
        --precision-constraints none \
        --data-loader-script loader.py \
        --validate \
        --fail-fast \
        2>&1 | grep -q "NaN Detected"
```

**Advantages:**
- Creates a minimal failing case for bug reports
- Makes manual debugging easier
- Helps identify specific problematic operations

### Strategy 4: Compare with ONNX Runtime FP16

Verify if the NaN issue is TensorRT-specific or a general FP16 limitation:

```bash
# First, convert the model to FP16
polygraphy surgeon sanitize model.onnx \
    --fold-constants \
    --output model_folded.onnx

polygraphy convert model_folded.onnx \
    --convert-to fp16 \
    --output model_fp16.onnx

# Compare TensorRT FP16 with ONNX Runtime FP16
polygraphy run model_fp16.onnx \
    --trt --onnxrt \
    --data-loader-script loader.py \
    --validate --fail-fast -v
```

If ONNX Runtime also produces NaNs, the issue is likely a model limitation with FP16 precision, not a TensorRT bug.

### Strategy 5: Selective Layer Precision Constraints

Once you've identified problematic layers (using any of the above methods), you can create a script to set precision constraints:

```python
# precision_constraints.py
import tensorrt as trt

def set_precision_constraints(network):
    """
    Set precision constraints for specific layers.
    This function is called by Polygraphy via --trt-network-postprocess-script
    """
    # List of layer names that should run in FP32
    fp32_layers = [
        "layer_name_1",
        "layer_name_2",
        # Add more layer names as needed
    ]
    
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        if layer.name in fp32_layers:
            layer.precision = trt.float32
            layer.set_output_type(0, trt.float32)
            print(f"Set layer {layer.name} to FP32")
    
    return network

# Alias for Polygraphy
postprocess = set_precision_constraints
```

Use it with:

```bash
polygraphy run model.onnx \
    --trt --fp16 \
    --precision-constraints obey \
    --trt-network-postprocess-script precision_constraints.py \
    --data-loader-script loader.py \
    --validate --fail-fast -v
```

### Strategy 6: Inspect Intermediate Outputs Without Marking All

Instead of marking all outputs, selectively mark outputs of specific layers:

```bash
# Inspect model to find layer output names
polygraphy inspect model model.onnx --show layers --mode full

# Run with specific outputs marked
polygraphy run model.onnx \
    --trt --fp16 \
    --precision-constraints none \
    --trt-outputs output1 intermediate_tensor_1 intermediate_tensor_2 \
    --onnxrt \
    --onnx-outputs mark all \
    --data-loader-script loader.py \
    --validate --fail-fast -v
```

This approach:
- Compares specific TensorRT intermediate outputs with ONNX Runtime
- Avoids the issues caused by `--trt-outputs mark all`
- Allows progressive narrowing down of the problematic layer

## Recommended Workflow

1. **Initial Diagnosis**: Run with validation to confirm NaN issue
   ```bash
   polygraphy run model.onnx --trt --fp16 \
       --precision-constraints none \
       --data-loader-script loader.py \
       --validate --fail-fast -vv
   ```

2. **Quick Check**: Verify if it's a general FP16 issue (Strategy 4)

3. **Automated Search**: Use `debug precision` tool (Strategy 2) to automatically find layers that need FP32

4. **Manual Investigation**: If automated search fails, use `--mark-debug` (Strategy 1) to selectively inspect tensors

5. **Model Reduction**: If the issue is complex, use `debug reduce` (Strategy 3) to create a minimal failing case

6. **Apply Fix**: Use precision constraints (Strategy 5) to force problematic layers to FP32

## Common Causes of FP16 NaN Issues

1. **Exponential Operations**: `exp()`, `pow()` with large values
2. **Division by Small Numbers**: Can produce infinities that propagate to NaNs
3. **Large Intermediate Values**: Values exceeding FP16 range (±65504)
4. **Unstable Operations**: `sqrt()` of negative numbers, `log()` of zero/negative
5. **Accumulation Errors**: Long chains of operations where errors compound

## Tips and Best Practices

1. **Use `-vv` for Extra Verbosity**: Shows exact locations of NaNs
   ```bash
   polygraphy run model.onnx --trt --fp16 --validate -vv
   ```

2. **Save Outputs for Analysis**: Use `--save-outputs` to save intermediate results
   ```bash
   polygraphy run model.onnx --trt --fp16 \
       --save-outputs outputs.json \
       --data-loader-script loader.py
   ```

3. **Check Input Data Range**: Ensure input data is properly normalized
   ```python
   # In your data_loader.py
   def load_data():
       # Ensure inputs are in reasonable range for FP16
       data = {"input": np.random.randn(1, 3, 224, 224).astype(np.float32) * 0.1}
       return data
   ```

4. **Use `--precision-constraints obey`**: When applying layer-specific precision
   ```bash
   polygraphy run model.onnx --trt --fp16 \
       --precision-constraints obey \
       --layer-precisions problematic_layer:float32
   ```

5. **Inspect Model Structure**: Understand the model before debugging
   ```bash
   polygraphy inspect model model.onnx --show layers attrs weights
   ```

## Alternative: Using TensorRT Python API Directly

For complex debugging scenarios, you can use the TensorRT Python API with Polygraphy's utilities:

```python
import tensorrt as trt
from polygraphy.backend.trt import CreateConfig, EngineFromNetwork, TrtRunner
from polygraphy.backend.onnx import OnnxFromPath
from polygraphy import func
import numpy as np

# Load and build with custom debugging
@func.extend(OnnxFromPath("model.onnx"))
def load_network(builder, network, parser):
    # Parse the model
    return network

@func.extend(CreateConfig(fp16=True))
def create_config(config, builder, network):
    # Add custom debugging logic
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        # Check for specific layer types
        if layer.type in [trt.LayerType.UNARY, trt.LayerType.ELEMENTWISE]:
            print(f"Marking layer {layer.name} for FP32")
            layer.precision = trt.float32
    return config

# Build and run
build_engine = EngineFromNetwork(load_network, config=create_config)
with TrtRunner(build_engine) as runner:
    input_data = {"input": np.random.randn(1, 3, 224, 224).astype(np.float32)}
    outputs = runner.infer(input_data)
    
    # Check for NaNs
    for name, output in outputs.items():
        if np.isnan(output).any():
            print(f"NaN detected in {name}")
```

## Reporting Issues

If you've isolated a minimal failing case and believe it's a TensorRT bug, report it with:

1. The reduced ONNX model (from `debug reduce`)
2. The exact Polygraphy command that reproduces the issue
3. The data loader script
4. TensorRT version and GPU information
5. Full verbose output (`-vv`)

## Summary

When debugging FP16 NaN issues:
- **Don't rely solely on `--trt-outputs mark all`** - it can cause Myelin errors
- **Use `--mark-debug`** for selective tensor inspection
- **Use `debug precision`** for automated layer precision tuning
- **Compare with ONNX Runtime FP16** to determine if it's a TensorRT-specific issue
- **Use `debug reduce`** to create minimal failing cases
- **Apply targeted precision constraints** once problematic layers are identified

These strategies provide multiple paths to debug FP16 NaN issues without relying on the problematic `--trt-outputs mark all` approach.
