# ONNX Diagnostics Tool

A diagnostic tool for identifying potential issues in ONNX models before TensorRT conversion.

## Purpose

This tool helps diagnose and prevent the common error:
```
Could not find any implementation for node {ForeignNode[...]}
```

It analyzes ONNX models to identify:
- Unsupported operations
- Problematic operation patterns
- Myelin optimization conflicts
- Hardware compatibility issues
- Model structure problems

## Installation

```bash
pip install onnx numpy
```

Optional dependencies for full functionality:
```bash
pip install onnx-graphsurgeon polygraphy
```

## Usage

### Basic Diagnostics

```bash
python diagnose_onnx_model.py --model your_model.onnx
```

### Save Report to JSON

```bash
python diagnose_onnx_model.py --model your_model.onnx --output report.json
```

### Verbose Output

```bash
python diagnose_onnx_model.py --model your_model.onnx --verbose
```

## Output

The tool generates a comprehensive report including:

1. **Model Information**
   - IR version
   - Opset version
   - Producer information
   - Node counts

2. **Critical Issues**
   - Unsupported operations
   - Problematic Cast operations
   - Known incompatibilities

3. **Warnings**
   - Myelin optimization conflicts
   - Hardware-specific operations
   - Dynamic shape considerations

4. **Recommendations**
   - Prioritized action items
   - Specific commands to fix issues
   - Alternative approaches

## Example Output

```
================================================================================
ONNX MODEL DIAGNOSTIC REPORT
================================================================================

Status: ⚠ WARNING
Critical Issues: 0
Total Issues: 0
Warnings: 2

--------------------------------------------------------------------------------
WARNINGS
--------------------------------------------------------------------------------

1. [WARNING] Myelin Optimization
   Node: Add_1839 (index: 245)
   Op Type: Add
   Message: Add operation near unusual operations may interrupt Myelin optimization
   → Consider simplifying the operation pattern or using explicit plugins

2. [WARNING] Hardware Compatibility
   Node: InstanceNorm_42 (index: 89)
   Op Type: InstanceNormalization
   Message: InstanceNormalization may not be supported on all hardware (e.g., Jetson devices)
   → Test on target hardware or consider alternative implementations

--------------------------------------------------------------------------------
RECOMMENDED ACTIONS
--------------------------------------------------------------------------------

1. [MEDIUM PRIORITY] Simplify Model
   Use ONNX GraphSurgeon to simplify problematic operation patterns
   Commands:
     $ polygraphy surgeon sanitize model.onnx --fold-constants -o fixed_model.onnx
```

## Integration with Workflow

### Step 1: Diagnose

```bash
python diagnose_onnx_model.py --model model.onnx --output report.json
```

### Step 2: Fix Issues

Follow the recommendations in the report. Common fixes:

```bash
# Simplify model
polygraphy surgeon sanitize model.onnx --fold-constants -o fixed_model.onnx

# Check TensorRT support
polygraphy inspect capability fixed_model.onnx --trt

# Test conversion
trtexec --onnx=fixed_model.onnx --verbose --saveEngine=model.engine
```

### Step 3: Verify

```bash
# Re-run diagnostics
python diagnose_onnx_model.py --model fixed_model.onnx

# Validate with Polygraphy
polygraphy run fixed_model.onnx --trt --onnxrt --validate
```

## Detected Issues

### Critical Issues (ERROR)

1. **Unsupported Cast Operations**
   - Cast to UINT8, INT8, UINT16, etc.
   - Common in models with quantization
   - **Fix**: Remove or replace Cast nodes

### Warnings

1. **Myelin Optimization Conflicts**
   - Elementwise operations near custom plugins
   - Complex operation patterns
   - **Fix**: Simplify model structure

2. **Hardware-Specific Operations**
   - Operations not supported on all devices
   - Jetson vs datacenter GPU differences
   - **Fix**: Test on target hardware or use alternatives

3. **Old Opset Versions**
   - Opset < 11 may have limited support
   - **Fix**: Re-export with opset 13+

4. **Dynamic Shapes**
   - Requires proper optimization profiles
   - **Fix**: Configure min/opt/max shapes

## Advanced Usage

### Programmatic Usage

```python
from diagnose_onnx_model import ONNXDiagnostics

# Run diagnostics
diagnostics = ONNXDiagnostics('model.onnx', verbose=True)
report = diagnostics.run_diagnostics()

# Access results
if report['summary']['status'] == 'FAIL':
    print(f"Found {report['summary']['critical_issues']} critical issues")
    for issue in report['issues']:
        print(f"- {issue['message']}")

# Get recommendations
for rec in report['recommendations']:
    if rec['priority'] == 'HIGH':
        print(f"Action: {rec['action']}")
        for cmd in rec['commands']:
            print(f"  {cmd}")
```

### Custom Checks

Extend the tool with custom checks:

```python
class CustomDiagnostics(ONNXDiagnostics):
    def check_custom_pattern(self):
        """Add custom diagnostic checks."""
        for node in self.graph.node:
            if node.op_type == 'MyCustomOp':
                self.warnings.append({
                    'severity': 'WARNING',
                    'category': 'Custom',
                    'message': 'Custom operation detected',
                    'node_name': node.name
                })
```

## Troubleshooting

### "onnx module not found"

```bash
pip install onnx
```

### "Failed to load model"

Ensure the ONNX model is valid:
```bash
python -c "import onnx; onnx.checker.check_model(onnx.load('model.onnx'))"
```

### False Positives

The tool may flag operations that work fine on your specific hardware/TensorRT version. Always test the actual conversion to confirm issues.

## Related Tools

- **Polygraphy**: Comprehensive TensorRT debugging toolkit
- **ONNX GraphSurgeon**: Model modification and optimization
- **trtexec**: TensorRT engine building and benchmarking
- **Netron**: Visual model inspection

## Contributing

To add new diagnostic checks:

1. Add operation patterns to class constants
2. Implement check method in `ONNXDiagnostics` class
3. Call check method in `run_diagnostics()`
4. Update documentation

## References

- [TensorRT ONNX Parser Documentation](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#onnx-parser)
- [ONNX Operator Schemas](https://github.com/onnx/onnx/blob/main/docs/Operators.md)
- [Troubleshooting Guide](../../documents/ONNX_MYELIN_TROUBLESHOOTING.md)
