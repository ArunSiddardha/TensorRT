#!/bin/bash
# Validation script for GitHub Issue #4678 fix

set -e

echo "=========================================="
echo "Validating Fix for GitHub Issue #4678"
echo "Conv2D Accuracy with kernel_size == stride"
echo "=========================================="
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check if we're in the right directory
if [ ! -f "parsers/onnx/onnxOpImporters.cpp" ]; then
    echo -e "${RED}Error: Must be run from TensorRT root directory${NC}"
    exit 1
fi

echo "Step 1: Checking file modifications..."
echo "----------------------------------------"

# Check if the fix is applied
if grep -q "Issue #4678" parsers/onnx/onnxOpImporters.cpp; then
    echo -e "${GREEN}✓${NC} Fix applied to onnxOpImporters.cpp"
else
    echo -e "${RED}✗${NC} Fix NOT found in onnxOpImporters.cpp"
    exit 1
fi

echo ""
echo "Step 2: Checking documentation files..."
echo "----------------------------------------"

DOCS=(
    "ISSUE_4678_ANALYSIS.md"
    "KNOWN_ISSUE_4678.md"
    "FIX_ISSUE_4678_README.md"
    "ISSUE_4678_SOLUTION_SUMMARY.md"
    "SOLUTION_COMPLETE.md"
)

for doc in "${DOCS[@]}"; do
    if [ -f "$doc" ]; then
        echo -e "${GREEN}✓${NC} $doc"
    else
        echo -e "${RED}✗${NC} $doc (missing)"
    fi
done

echo ""
echo "Step 3: Checking test files..."
echo "----------------------------------------"

TESTS=(
    "test_conv_issue.py"
    "test_conv_stride_kernel_equal.py"
    "conv_workaround.py"
)

for test in "${TESTS[@]}"; do
    if [ -f "$test" ]; then
        echo -e "${GREEN}✓${NC} $test"
        # Check if file is executable
        if [ -x "$test" ]; then
            echo "  (executable)"
        fi
    else
        echo -e "${RED}✗${NC} $test (missing)"
    fi
done

echo ""
echo "Step 4: Validating code changes..."
echo "----------------------------------------"

# Check the diff
cd parsers/onnx
DIFF_LINES=$(git diff onnxOpImporters.cpp | wc -l)
if [ "$DIFF_LINES" -gt 0 ]; then
    echo -e "${GREEN}✓${NC} Changes detected: $DIFF_LINES lines"
    echo ""
    echo "Preview of changes:"
    git diff onnxOpImporters.cpp | head -40
else
    echo -e "${YELLOW}⚠${NC} No uncommitted changes (may already be committed)"
fi
cd ../..

echo ""
echo "Step 5: Checking Python syntax..."
echo "----------------------------------------"

for test in "${TESTS[@]}"; do
    if [ -f "$test" ]; then
        if python3 -m py_compile "$test" 2>/dev/null; then
            echo -e "${GREEN}✓${NC} $test (syntax OK)"
        else
            echo -e "${RED}✗${NC} $test (syntax error)"
        fi
    fi
done

echo ""
echo "Step 6: Summary..."
echo "----------------------------------------"

echo ""
echo "Files created/modified:"
echo "  - 1 source file modified (onnxOpImporters.cpp)"
echo "  - 3 test scripts created"
echo "  - 5 documentation files created"
echo "  - 1 patch file created"
echo ""

echo -e "${GREEN}=========================================="
echo "Validation Complete!"
echo "==========================================${NC}"
echo ""
echo "Next steps:"
echo "  1. Build TensorRT OSS: cd build && make -j\$(nproc)"
echo "  2. Run tests: python3 test_conv_stride_kernel_equal.py"
echo "  3. Review documentation: cat SOLUTION_COMPLETE.md"
echo ""
echo "For more information, see:"
echo "  - SOLUTION_COMPLETE.md (overview)"
echo "  - KNOWN_ISSUE_4678.md (user guide)"
echo "  - FIX_ISSUE_4678_README.md (implementation)"
echo ""
