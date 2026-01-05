# Integration Guide: ONNX Diagnostics with TensorRT Workflow

## Overview

The ONNX Diagnostics tool integrates seamlessly into the TensorRT development workflow, providing proactive issue detection and automated fixes for ONNX to TensorRT conversion problems.

## Integration Points

### 1. Model Export Phase

**Integration:** Run diagnostics immediately after exporting from training framework

```python
# PyTorch Example
import torch
import subprocess

# Export model
torch.onnx.export(model, dummy_input, "model.onnx", opset_version=13)

# Immediately diagnose
result = subprocess.run([
    "python", "tools/onnx_diagnostics/diagnose_onnx_model.py",
    "--model", "model.onnx",
    "--output", "diagnostic_report.json"
], capture_output=True)

if result.returncode != 0:
    print("⚠ Model has issues. Applying fixes...")
    subprocess.run([
        "python", "tools/onnx_diagnostics/fix_myelin_issues.py",
        "--input", "model.onnx",
        "--output", "model_fixed.onnx",
        "--strategy", "aggressive"
    ])
```

### 2. CI/CD Pipeline

**Integration:** Add diagnostic checks to continuous integration

```yaml
# .github/workflows/model_validation.yml
name: Model Validation

on: [push, pull_request]

jobs:
  validate-onnx:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2
      
      - name: Install dependencies
        run: |
          pip install onnx numpy tensorrt
      
      - name: Diagnose ONNX models
        run: |
          for model in models/*.onnx; do
            python tools/onnx_diagnostics/diagnose_onnx_model.py \
              --model "$model" \
              --output "reports/$(basename $model .onnx)_report.json"
          done
      
      - name: Check for critical issues
        run: |
          python -c "
          import json
          import sys
          for report_file in glob.glob('reports/*_report.json'):
              with open(report_file) as f:
                  report = json.load(f)
              if report['summary']['critical_issues'] > 0:
                  print(f'Critical issues in {report_file}')
                  sys.exit(1)
          "
      
      - name: Upload reports
        uses: actions/upload-artifact@v2
        with:
          name: diagnostic-reports
          path: reports/
```

### 3. Build Scripts

**Integration:** Incorporate into TensorRT engine build scripts

```python
#!/usr/bin/env python3
"""
build_engine.py - TensorRT engine builder with integrated diagnostics
"""

import tensorrt as trt
import subprocess
import sys
import os

def diagnose_and_fix(onnx_path):
    """Run diagnostics and apply fixes if needed."""
    print(f"Diagnosing {onnx_path}...")
    
    # Run diagnostics
    result = subprocess.run([
        "python", "tools/onnx_diagnostics/diagnose_onnx_model.py",
        "--model", onnx_path,
        "--output", "diagnostic_report.json"
    ], capture_output=True, text=True)
    
    if result.returncode != 0:
        print("⚠ Issues detected. Applying fixes...")
        
        # Apply fixes
        fixed_path = onnx_path.replace(".onnx", "_fixed.onnx")
        subprocess.run([
            "python", "tools/onnx_diagnostics/fix_myelin_issues.py",
            "--input", onnx_path,
            "--output", fixed_path,
            "--strategy", "aggressive"
        ])
        
        return fixed_path
    
    return onnx_path

def build_engine(onnx_path, engine_path, fp16=True):
    """Build TensorRT engine with diagnostics."""
    # Diagnose and fix if needed
    onnx_path = diagnose_and_fix(onnx_path)
    
    # Build engine
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, logger)
    
    # Parse ONNX
    with open(onnx_path, 'rb') as f:
        if not parser.parse(f.read()):
            print("Failed to parse ONNX. Trying workarounds...")
            
            # Try workarounds
            subprocess.run([
                "python", 
                "tools/onnx_diagnostics/examples/workaround_myelin_issue.py",
                onnx_path
            ])
            
            return False
    
    # Configure builder
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    
    if fp16 and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    
    # Build
    serialized_engine = builder.build_serialized_network(network, config)
    if serialized_engine is None:
        return False
    
    # Save
    with open(engine_path, 'wb') as f:
        f.write(serialized_engine)
    
    print(f"✓ Engine saved: {engine_path}")
    return True

if __name__ == '__main__':
    if len(sys.argv) < 3:
        print("Usage: python build_engine.py <model.onnx> <output.engine>")
        sys.exit(1)
    
    success = build_engine(sys.argv[1], sys.argv[2])
    sys.exit(0 if success else 1)
```

### 4. Polygraphy Integration

**Integration:** Use with Polygraphy workflows

```bash
#!/bin/bash
# polygraphy_workflow.sh - Complete validation workflow

MODEL=$1

echo "Step 1: Diagnose model"
python tools/onnx_diagnostics/diagnose_onnx_model.py --model "$MODEL" --verbose

echo "Step 2: Fix issues"
python tools/onnx_diagnostics/fix_myelin_issues.py \
    --input "$MODEL" \
    --output "${MODEL%.onnx}_fixed.onnx" \
    --strategy aggressive

echo "Step 3: Validate with Polygraphy"
polygraphy run "${MODEL%.onnx}_fixed.onnx" --trt --onnxrt --validate

echo "Step 4: Check TensorRT support"
polygraphy inspect capability "${MODEL%.onnx}_fixed.onnx" --trt

echo "Step 5: Build engine"
polygraphy convert "${MODEL%.onnx}_fixed.onnx" \
    --trt \
    --save-engine "${MODEL%.onnx}.engine" \
    --fp16 \
    --verbose

echo "Step 6: Inspect engine"
polygraphy inspect model "${MODEL%.onnx}.engine"
```

### 5. Python API Integration

**Integration:** Use as a library in Python applications

```python
from tools.onnx_diagnostics.diagnose_onnx_model import ONNXDiagnostics
from tools.onnx_diagnostics.fix_myelin_issues import MyelinIssueFixer

def validate_and_fix_model(model_path):
    """Validate ONNX model and apply fixes if needed."""
    
    # Run diagnostics
    diagnostics = ONNXDiagnostics(model_path, verbose=True)
    report = diagnostics.run_diagnostics()
    
    # Check status
    if report['summary']['status'] == 'FAIL':
        print(f"Found {report['summary']['critical_issues']} critical issues")
        
        # Apply fixes
        fixed_path = model_path.replace('.onnx', '_fixed.onnx')
        fixer = MyelinIssueFixer(model_path, fixed_path, verbose=True)
        fixer.fix_model(strategy='aggressive')
        
        return fixed_path
    
    return model_path

# Usage
model_path = validate_and_fix_model('model.onnx')
# Continue with TensorRT conversion...
```

## Workflow Examples

### Complete Development Workflow

```bash
# 1. Export model from training framework
python export_model.py --output model.onnx

# 2. Diagnose immediately
python tools/onnx_diagnostics/diagnose_onnx_model.py \
    --model model.onnx \
    --output diagnostic_report.json \
    --verbose

# 3. Apply fixes if needed
python tools/onnx_diagnostics/fix_myelin_issues.py \
    --input model.onnx \
    --output model_fixed.onnx \
    --strategy aggressive

# 4. Validate with Polygraphy
polygraphy run model_fixed.onnx --trt --onnxrt --validate

# 5. Build engine
trtexec --onnx=model_fixed.onnx --fp16 --saveEngine=model.engine --verbose

# 6. Benchmark
trtexec --loadEngine=model.engine --iterations=100
```

### Debugging Workflow

```bash
# 1. Diagnose with detailed output
python tools/onnx_diagnostics/diagnose_onnx_model.py \
    --model failing_model.onnx \
    --verbose

# 2. Try automated fixes
python tools/onnx_diagnostics/fix_myelin_issues.py \
    --input failing_model.onnx \
    --output fixed_model.onnx \
    --strategy aggressive

# 3. If still failing, try workarounds
python tools/onnx_diagnostics/examples/workaround_myelin_issue.py fixed_model.onnx

# 4. Use Polygraphy debug reduce for minimal case
polygraphy debug reduce fixed_model.onnx -o minimal.onnx \
    --check "polygraphy run polygraphy_debug.onnx --trt"

# 5. Inspect minimal failing case
polygraphy inspect model minimal.onnx
```

### Production Deployment Workflow

```python
#!/usr/bin/env python3
"""
production_build.py - Production-ready engine builder
"""

import os
import sys
import json
import subprocess
from pathlib import Path

def production_build(model_path, output_dir, target_platform='datacenter'):
    """Build production-ready TensorRT engine with validation."""
    
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # Step 1: Diagnose
    print("="*80)
    print("STEP 1: Diagnostics")
    print("="*80)
    
    report_path = output_dir / "diagnostic_report.json"
    result = subprocess.run([
        "python", "tools/onnx_diagnostics/diagnose_onnx_model.py",
        "--model", model_path,
        "--output", str(report_path),
        "--verbose"
    ])
    
    # Load report
    with open(report_path) as f:
        report = json.load(f)
    
    # Step 2: Fix if needed
    working_model = model_path
    if report['summary']['critical_issues'] > 0:
        print("\n" + "="*80)
        print("STEP 2: Applying Fixes")
        print("="*80)
        
        fixed_path = output_dir / "model_fixed.onnx"
        subprocess.run([
            "python", "tools/onnx_diagnostics/fix_myelin_issues.py",
            "--input", model_path,
            "--output", str(fixed_path),
            "--strategy", "aggressive"
        ])
        working_model = str(fixed_path)
    
    # Step 3: Build engine
    print("\n" + "="*80)
    print("STEP 3: Building Engine")
    print("="*80)
    
    engine_path = output_dir / "model.engine"
    
    # Platform-specific settings
    if target_platform == 'jetson':
        build_cmd = [
            "trtexec",
            "--onnx=" + working_model,
            "--fp16",
            "--noBuilderCache",
            "--saveEngine=" + str(engine_path),
            "--verbose"
        ]
    else:
        build_cmd = [
            "trtexec",
            "--onnx=" + working_model,
            "--fp16",
            "--saveEngine=" + str(engine_path),
            "--verbose"
        ]
    
    result = subprocess.run(build_cmd)
    
    if result.returncode != 0:
        print("\n⚠ Build failed. Trying workarounds...")
        subprocess.run([
            "python",
            "tools/onnx_diagnostics/examples/workaround_myelin_issue.py",
            working_model
        ])
        return False
    
    # Step 4: Validate
    print("\n" + "="*80)
    print("STEP 4: Validation")
    print("="*80)
    
    subprocess.run([
        "polygraphy", "run", working_model,
        "--trt", "--onnxrt",
        "--validate"
    ])
    
    # Step 5: Benchmark
    print("\n" + "="*80)
    print("STEP 5: Benchmarking")
    print("="*80)
    
    subprocess.run([
        "trtexec",
        "--loadEngine=" + str(engine_path),
        "--iterations=100"
    ])
    
    print("\n✓ Production build complete!")
    print(f"  Engine: {engine_path}")
    print(f"  Report: {report_path}")
    
    return True

if __name__ == '__main__':
    if len(sys.argv) < 3:
        print("Usage: python production_build.py <model.onnx> <output_dir> [platform]")
        print("Platforms: datacenter (default), jetson")
        sys.exit(1)
    
    platform = sys.argv[3] if len(sys.argv) > 3 else 'datacenter'
    success = production_build(sys.argv[1], sys.argv[2], platform)
    sys.exit(0 if success else 1)
```

## Best Practices

### 1. Always Diagnose First

```bash
# Before any conversion attempt
python tools/onnx_diagnostics/diagnose_onnx_model.py --model model.onnx
```

### 2. Use Appropriate Fix Strategy

- **basic**: For models that mostly work
- **conservative**: For production models (minimal changes)
- **aggressive**: For problematic models (recommended for debugging)
- **custom**: For specific known issues

### 3. Validate After Fixes

```bash
# Always validate fixed models
polygraphy run fixed_model.onnx --trt --onnxrt --validate
```

### 4. Keep Diagnostic Reports

```bash
# Save reports for debugging and tracking
python tools/onnx_diagnostics/diagnose_onnx_model.py \
    --model model.onnx \
    --output reports/$(date +%Y%m%d)_report.json
```

### 5. Platform-Specific Testing

```bash
# Test on target platform
# For Jetson:
trtexec --onnx=model.onnx --fp16 --noBuilderCache --saveEngine=model.engine

# For datacenter:
trtexec --onnx=model.onnx --fp16 --saveEngine=model.engine
```

## Troubleshooting Integration Issues

### Issue: Diagnostic tool not found

**Solution:**
```bash
# Ensure you're in the TensorRT root directory
cd /path/to/TensorRT
python tools/onnx_diagnostics/diagnose_onnx_model.py --model model.onnx
```

### Issue: Import errors in Python scripts

**Solution:**
```python
import sys
import os

# Add TensorRT tools to path
tensorrt_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(tensorrt_root, 'tools'))

from onnx_diagnostics.diagnose_onnx_model import ONNXDiagnostics
```

### Issue: Subprocess calls failing

**Solution:**
```python
import subprocess

# Use absolute paths
tensorrt_root = "/path/to/TensorRT"
diagnostic_script = os.path.join(tensorrt_root, "tools/onnx_diagnostics/diagnose_onnx_model.py")

result = subprocess.run([
    sys.executable,  # Use current Python interpreter
    diagnostic_script,
    "--model", model_path
], capture_output=True, text=True)
```

## Performance Considerations

### Diagnostic Tool Performance

- **Small models (<100 nodes)**: < 1 second
- **Medium models (100-1000 nodes)**: 1-5 seconds
- **Large models (>1000 nodes)**: 5-30 seconds

### Fix Tool Performance

- **Basic strategy**: < 5 seconds
- **Aggressive strategy**: 5-30 seconds (includes constant folding)
- **Custom strategy**: 10-60 seconds (depends on model size)

## Conclusion

The ONNX Diagnostics tool integrates seamlessly into existing TensorRT workflows, providing:

1. **Early Detection**: Identify issues before conversion attempts
2. **Automation**: Integrate into CI/CD pipelines
3. **Flexibility**: Use as CLI tool or Python library
4. **Compatibility**: Works with existing TensorRT tools (Polygraphy, trtexec)
5. **Production-Ready**: Suitable for development and deployment workflows

By incorporating these tools into your workflow, you can significantly reduce debugging time and improve the reliability of ONNX to TensorRT conversions.
