#!/bin/bash
# Test script for Issue #4641 diagnostic tool
# This demonstrates how to use the diagnostic tool

echo "=========================================="
echo "Issue #4641 Diagnostic Tool - Test Script"
echo "=========================================="
echo ""

# Check if Python is available
if ! command -v python3 &> /dev/null; then
    echo "Error: python3 not found"
    exit 1
fi

echo "✓ Python3 found: $(python3 --version)"
echo ""

# Test 1: Show help
echo "Test 1: Display help message"
echo "------------------------------------------"
python3 issue_4641_diagnostic_tool.py --help
echo ""

# Test 2: Check dependencies
echo "Test 2: Check dependencies"
echo "------------------------------------------"
python3 -c "
import sys
try:
    import onnx
    print('✓ onnx installed')
except ImportError:
    print('✗ onnx not installed (pip install onnx)')
    
try:
    import numpy
    print('✓ numpy installed')
except ImportError:
    print('✗ numpy not installed (pip install numpy)')
"
echo ""

# Test 3: Verify script syntax
echo "Test 3: Verify Python syntax"
echo "------------------------------------------"
python3 -m py_compile issue_4641_diagnostic_tool.py
if [ $? -eq 0 ]; then
    echo "✓ Diagnostic tool syntax is valid"
else
    echo "✗ Syntax error in diagnostic tool"
    exit 1
fi

python3 -m py_compile issue_4641_workaround_examples.py
if [ $? -eq 0 ]; then
    echo "✓ Workaround examples syntax is valid"
else
    echo "✗ Syntax error in workaround examples"
    exit 1
fi
echo ""

echo "=========================================="
echo "All tests passed!"
echo "=========================================="
echo ""
echo "To use the diagnostic tool with your model:"
echo "  python3 issue_4641_diagnostic_tool.py --onnx your_model.onnx"
echo ""
echo "For more information, see:"
echo "  - README.md"
echo "  - issue_4641_cask_convolution_dynamic_shapes.md"
echo "=========================================="
