#!/bin/bash

# Verification script for GitHub Issue #4663 fix
# This script checks that all necessary changes have been applied

echo "=========================================="
echo "Verifying GitHub Issue #4663 Fix"
echo "=========================================="
echo ""

ERRORS=0

# Check 1: Verify tacticDRAM field in sampleOptions.h
echo "[1/6] Checking sampleOptions.h for tacticDRAM field..."
if grep -q "double tacticDRAM{-1.0};" samples/common/sampleOptions.h; then
    echo "✓ tacticDRAM field found in sampleOptions.h"
else
    echo "✗ ERROR: tacticDRAM field NOT found in sampleOptions.h"
    ERRORS=$((ERRORS + 1))
fi
echo ""

# Check 2: Verify tacticDRAM parsing in sampleOptions.cpp
echo "[2/6] Checking sampleOptions.cpp for tacticDRAM parsing..."
if grep -q 'memPoolName == "tacticDRAM"' samples/common/sampleOptions.cpp; then
    echo "✓ tacticDRAM parsing found in sampleOptions.cpp"
else
    echo "✗ ERROR: tacticDRAM parsing NOT found in sampleOptions.cpp"
    ERRORS=$((ERRORS + 1))
fi
echo ""

# Check 3: Verify tacticDRAM in help text
echo "[3/6] Checking sampleOptions.cpp for tacticDRAM in help text..."
if grep '"tacticDRAM"' samples/common/sampleOptions.cpp | grep -q "pool ::="; then
    echo "✓ tacticDRAM found in help text"
else
    echo "✗ ERROR: tacticDRAM NOT found in help text"
    ERRORS=$((ERRORS + 1))
fi
echo ""

# Check 4: Verify tacticDRAM memory pool limit setting in sampleEngines.cpp
echo "[4/6] Checking sampleEngines.cpp for tacticDRAM memory pool limit..."
if grep -q "build.tacticDRAM" samples/common/sampleEngines.cpp; then
    echo "✓ tacticDRAM memory pool limit setting found in sampleEngines.cpp"
else
    echo "✗ ERROR: tacticDRAM memory pool limit setting NOT found in sampleEngines.cpp"
    ERRORS=$((ERRORS + 1))
fi
echo ""

# Check 5: Verify kTACTIC_DRAM is used
echo "[5/6] Checking sampleEngines.cpp for kTACTIC_DRAM usage..."
if grep -q "MemoryPoolType::kTACTIC_DRAM" samples/common/sampleEngines.cpp; then
    echo "✓ kTACTIC_DRAM usage found in sampleEngines.cpp"
else
    echo "✗ ERROR: kTACTIC_DRAM usage NOT found in sampleEngines.cpp"
    ERRORS=$((ERRORS + 1))
fi
echo ""

# Check 6: Verify documentation files exist
echo "[6/6] Checking documentation files..."
DOC_FILES=(
    "ISSUE_4663_README.md"
    "ISSUE_4663_SUMMARY.md"
    "ISSUE_4663_FIX.md"
    "issue_4663.patch"
)

for file in "${DOC_FILES[@]}"; do
    if [ -f "$file" ]; then
        echo "✓ Found $file"
    else
        echo "✗ ERROR: Missing $file"
        ERRORS=$((ERRORS + 1))
    fi
done
echo ""

# Summary
echo "=========================================="
if [ $ERRORS -eq 0 ]; then
    echo "✓ ALL CHECKS PASSED"
    echo "=========================================="
    echo ""
    echo "The fix has been successfully applied!"
    echo ""
    echo "Next steps:"
    echo "1. Build TensorRT with these changes"
    echo "2. Test with: trtexec --onnx=model.onnx --memPoolSize=tacticDRAM:8G"
    echo "3. Verify memory usage with: nvidia-smi"
    echo ""
    echo "For more information, see ISSUE_4663_README.md"
    exit 0
else
    echo "✗ VERIFICATION FAILED"
    echo "=========================================="
    echo ""
    echo "Found $ERRORS error(s)."
    echo "Please review the changes and ensure all modifications are applied."
    echo ""
    echo "For details on required changes, see ISSUE_4663_SUMMARY.md"
    exit 1
fi
