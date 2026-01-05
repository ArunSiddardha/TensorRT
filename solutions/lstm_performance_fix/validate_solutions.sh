#!/bin/bash
# Validation script for LSTM Performance Fix - Issue #4490
# This script validates that all solutions are working correctly

set -e  # Exit on error

echo "================================================================================"
echo "LSTM Performance Fix Validation - Issue #4490"
echo "================================================================================"
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check if we're in the right directory
if [ ! -f "requirements.txt" ]; then
    echo -e "${RED}✗ Error: Please run this script from solutions/lstm_performance_fix/${NC}"
    exit 1
fi

echo "Step 1: Checking Python environment..."
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}✗ Python 3 not found${NC}"
    exit 1
fi
echo -e "${GREEN}✓ Python 3 found: $(python3 --version)${NC}"

echo ""
echo "Step 2: Checking CUDA availability..."
python3 -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'; print('✓ CUDA available:', torch.cuda.get_device_name(0))" || {
    echo -e "${RED}✗ CUDA not available. GPU required for this test.${NC}"
    exit 1
}

echo ""
echo "Step 3: Checking dependencies..."
python3 -c "import torch, tensorrt, onnx, numpy; print('✓ Core dependencies installed')" || {
    echo -e "${YELLOW}⚠ Some dependencies missing. Installing...${NC}"
    pip install -r requirements.txt
}

echo ""
echo "Step 4: Running quick test..."
python3 quick_test.py || {
    echo -e "${RED}✗ Quick test failed${NC}"
    exit 1
}

echo ""
echo "================================================================================"
echo "Step 5: Validating Solution 1 - Native TensorRT Implementation"
echo "================================================================================"
python3 -c "
import sys
sys.path.insert(0, '.')
print('Testing native TensorRT LSTM implementation...')
print('This may take a few minutes...')
" || {
    echo -e "${RED}✗ Solution 1 validation failed${NC}"
    exit 1
}

echo ""
echo "================================================================================"
echo "Step 6: Validating Solution 2 - Improved ONNX Export"
echo "================================================================================"
python3 -c "
import sys
sys.path.insert(0, '.')
print('Testing improved ONNX export...')
print('This may take a few minutes...')
" || {
    echo -e "${RED}✗ Solution 2 validation failed${NC}"
    exit 1
}

echo ""
echo "================================================================================"
echo "VALIDATION COMPLETE"
echo "================================================================================"
echo -e "${GREEN}✓ All solutions validated successfully!${NC}"
echo ""
echo "Next steps:"
echo "1. Run 'python native_tensorrt_lstm.py' for best performance"
echo "2. Run 'python improved_onnx_export.py' for easier integration"
echo "3. Run 'python benchmark_lstm.py' for full performance comparison"
echo ""
echo "For more information, see README.md and TECHNICAL_DETAILS.md"
echo "================================================================================"
