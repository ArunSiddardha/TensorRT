# ONNX Diagnostics Examples

This directory contains example scripts demonstrating how to diagnose and fix common ONNX to TensorRT conversion issues.

## Examples

### workaround_myelin_issue.py

Demonstrates 5 different workarounds for the "Could not find any implementation for node {ForeignNode[...]}" error.

**Usage:**
```bash
python workaround_myelin_issue.py model.onnx
```

**Workarounds Demonstrated:**

1. **Disable Myelin Optimization**
   - Builds engine without Myelin optimization
   - Most straightforward but may impact performance
   - Uses TF32 as alternative

2. **Simplify Model**
   - Removes problematic Cast operations
   - Folds constants
   - Cleans up unnecessary nodes

3. **Use FP16 Precision**
   - Builds engine with FP16 mode
   - May use different code paths that avoid issues
   - Requires FP16-capable hardware

4. **Isolate Problematic Subgraph**
   - Identifies the problematic node
   - Shows surrounding context
   - Helps with debugging

5. **Per-Layer Precision Control**
   - Forces specific layers to use FP16
   - Fine-grained control over optimization
   - Can avoid Myelin issues on specific operations

**Output:**
- `model_no_myelin.engine` - Engine with Myelin disabled
- `model_simplified.onnx` - Simplified ONNX model
- `model_fp16.engine` - FP16 precision engine
- `model_layer_precision.engine` - Per-layer precision engine

## Quick Start

### 1. Diagnose Your Model

```bash
cd /path/to/TensorRT/tools/onnx_diagnostics
python diagnose_onnx_model.py --model your_model.onnx --verbose
```

### 2. Try Automated Fixes

```bash
python fix_myelin_issues.py --input your_model.onnx --output fixed_model.onnx --strategy aggressive
```

### 3. Test Workarounds

```bash
cd examples
python workaround_myelin_issue.py ../fixed_model.onnx
```

### 4. Validate Results

```bash
# Check model validity
python -c "import onnx; onnx.checker.check_model(onnx.load('fixed_model.onnx'))"

# Test TensorRT conversion
trtexec --onnx=fixed_model.onnx --saveEngine=test.engine --verbose

# Compare with ONNX Runtime
polygraphy run fixed_model.onnx --trt --onnxrt --validate
```

## Common Scenarios

### Scenario 1: UINT8 Cast Error

**Error:**
```
Could not find any implementation for node {ForeignNode[...Cast_123]}
```

**Solution:**
```bash
# Use the fix script to remove UINT8 casts
python fix_myelin_issues.py --input model.onnx --output fixed.onnx --strategy aggressive

# Or manually with GraphSurgeon
python -c "
import onnx
import onnx_graphsurgeon as gs

graph = gs.import_onnx(onnx.load('model.onnx'))
for node in graph.nodes:
    if node.op == 'Cast' and node.attrs.get('to') == 2:
        # Remove UINT8 cast
        pass
graph.cleanup()
onnx.save(gs.export_onnx(graph), 'fixed.onnx')
"
```

### Scenario 2: Add Operation After Custom Plugin

**Error:**
```
Could not find any implementation for node {ForeignNode[...Add_1839]}
```

**Solution:**
```bash
# Try FP16 mode
python examples/workaround_myelin_issue.py model.onnx

# Or use trtexec with FP16
trtexec --onnx=model.onnx --fp16 --saveEngine=model.engine
```

### Scenario 3: Jetson Orin Compatibility

**Error:**
```
Could not find any implementation for node {ForeignNode[...]}
```

**Solution:**
```bash
# Simplify model first
python fix_myelin_issues.py --input model.onnx --output simplified.onnx

# Build with FP16 (better support on Jetson)
trtexec --onnx=simplified.onnx --fp16 --saveEngine=model.engine

# If still failing, disable timing cache
trtexec --onnx=simplified.onnx --fp16 --noBuilderCache --saveEngine=model.engine
```

## Advanced Usage

### Custom Workaround Script

```python
import tensorrt as trt
import onnx

# Custom logger
class Logger(trt.ILogger):
    def log(self, severity, msg):
        print(f"[{severity}] {msg}")

logger = Logger()
builder = trt.Builder(logger)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
parser = trt.OnnxParser(network, logger)

# Parse model
with open('model.onnx', 'rb') as f:
    parser.parse(f.read())

# Configure builder
config = builder.create_builder_config()
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)

# Workaround: Disable timing cache
config.set_flag(trt.BuilderFlag.DISABLE_TIMING_CACHE)

# Workaround: Use FP16
if builder.platform_has_fast_fp16:
    config.set_flag(trt.BuilderFlag.FP16)

# Build engine
engine = builder.build_serialized_network(network, config)
with open('model.engine', 'wb') as f:
    f.write(engine)
```

### Debugging with Polygraphy

```bash
# Inspect model
polygraphy inspect model model.onnx

# Check TensorRT support
polygraphy inspect capability model.onnx --trt

# Debug reduce to find minimal failing case
polygraphy debug reduce model.onnx -o reduced.onnx \
    --check polygraphy run polygraphy_debug.onnx --trt

# Compare layer outputs
polygraphy run model.onnx --trt --onnxrt \
    --trt-outputs mark all --onnx-outputs mark all \
    --validate
```

## Troubleshooting

### Issue: Script fails with "module not found"

**Solution:**
```bash
pip install tensorrt onnx onnx-graphsurgeon numpy polygraphy
```

### Issue: "Platform does not support FP16"

**Solution:**
Try other workarounds that don't require FP16, or use a GPU that supports FP16.

### Issue: Simplified model has different accuracy

**Solution:**
```bash
# Compare outputs
polygraphy run original.onnx --onnxrt --save-outputs original.json
polygraphy run simplified.onnx --onnxrt --save-outputs simplified.json
polygraphy run --load-outputs original.json simplified.json
```

### Issue: All workarounds fail

**Solution:**
1. Report the issue with minimal reproducible case
2. Use `polygraphy debug reduce` to create minimal model
3. Include full error logs and model info
4. Check TensorRT release notes for known issues

## Performance Comparison

After applying workarounds, compare performance:

```bash
# Benchmark original approach (if it works)
trtexec --onnx=model.onnx --saveEngine=original.engine
trtexec --loadEngine=original.engine --iterations=100

# Benchmark with workaround
trtexec --onnx=model.onnx --fp16 --saveEngine=fp16.engine
trtexec --loadEngine=fp16.engine --iterations=100

# Compare
echo "Original vs FP16 workaround performance comparison"
```

## Additional Resources

- [Main Troubleshooting Guide](../../../documents/ONNX_MYELIN_TROUBLESHOOTING.md)
- [Diagnostic Tool README](../README.md)
- [TensorRT Documentation](https://docs.nvidia.com/deeplearning/tensorrt/)
- [Polygraphy Examples](../../Polygraphy/examples/)
- [ONNX GraphSurgeon Examples](../../onnx-graphsurgeon/examples/)

## Contributing

To add new examples:

1. Create a new Python script in this directory
2. Follow the existing naming convention
3. Include comprehensive comments
4. Add usage instructions to this README
5. Test on multiple TensorRT versions

## Support

For issues specific to these examples:
- Check the main troubleshooting guide
- Run the diagnostic tool first
- Include full error logs when reporting issues
- Provide minimal reproducible model if possible
