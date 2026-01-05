#!/bin/bash
#
# Test script for QDQ ONNX INT8 optimization
#
# This script demonstrates the complete workflow for building and benchmarking
# TensorRT engines from QDQ ONNX models.
#
# Usage:
#   ./test_qdq_optimization.sh model_qdq.onnx
#
# SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check arguments
if [ $# -lt 1 ]; then
    print_error "Usage: $0 <qdq_onnx_model>"
    echo ""
    echo "Example:"
    echo "  $0 model_qdq.onnx"
    exit 1
fi

ONNX_MODEL=$1
BASE_NAME=$(basename "$ONNX_MODEL" .onnx)

# Check if ONNX model exists
if [ ! -f "$ONNX_MODEL" ]; then
    print_error "ONNX model not found: $ONNX_MODEL"
    exit 1
fi

print_info "Starting QDQ optimization test for: $ONNX_MODEL"
echo ""

# Check TensorRT version
print_info "Checking TensorRT version..."
TRT_VERSION=$(python3 -c "import tensorrt as trt; print(trt.__version__)" 2>/dev/null || echo "not_found")

if [ "$TRT_VERSION" = "not_found" ]; then
    print_error "TensorRT not found. Please install TensorRT."
    exit 1
fi

print_success "TensorRT version: $TRT_VERSION"
echo ""

# Extract major version
TRT_MAJOR=$(echo $TRT_VERSION | cut -d. -f1)

# Determine build method
if [ "$TRT_MAJOR" -ge 10 ]; then
    BUILD_METHOD="strongly-typed"
    LEGACY_FLAG=""
    print_info "Using strongly-typed mode (TensorRT 10.x+)"
else
    BUILD_METHOD="legacy"
    LEGACY_FLAG="--legacy"
    print_info "Using legacy mode (TensorRT $TRT_MAJOR.x)"
fi
echo ""

# Step 1: Verify QDQ nodes
print_info "Step 1: Verifying QDQ nodes in ONNX model..."
python3 -c "
import onnx
model = onnx.load('$ONNX_MODEL')
q_nodes = [n for n in model.graph.node if n.op_type == 'QuantizeLinear']
dq_nodes = [n for n in model.graph.node if n.op_type == 'DequantizeLinear']
print(f'  QuantizeLinear nodes: {len(q_nodes)}')
print(f'  DequantizeLinear nodes: {len(dq_nodes)}')
if len(q_nodes) == 0 or len(dq_nodes) == 0:
    print('  WARNING: No QDQ nodes found!')
    exit(1)
" || {
    print_warning "Model may not contain QDQ nodes. Continuing anyway..."
}
echo ""

# Step 2: Build FP16 baseline engine
print_info "Step 2: Building FP16 baseline engine..."
FP16_ENGINE="${BASE_NAME}_fp16.engine"

if [ -f "$FP16_ENGINE" ]; then
    print_warning "FP16 engine already exists: $FP16_ENGINE"
    read -p "Rebuild? (y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        rm "$FP16_ENGINE"
    else
        print_info "Skipping FP16 engine build"
    fi
fi

if [ ! -f "$FP16_ENGINE" ]; then
    trtexec --onnx="$ONNX_MODEL" \
            --saveEngine="$FP16_ENGINE" \
            --fp16 \
            --workspace=4096 \
            --verbose 2>&1 | tee "${BASE_NAME}_fp16_build.log"
    
    if [ -f "$FP16_ENGINE" ]; then
        print_success "FP16 engine built: $FP16_ENGINE"
    else
        print_error "Failed to build FP16 engine"
        exit 1
    fi
fi
echo ""

# Step 3: Build INT8 engine with QDQ
print_info "Step 3: Building INT8 engine from QDQ ONNX..."
INT8_ENGINE="${BASE_NAME}_int8.engine"

if [ -f "$INT8_ENGINE" ]; then
    print_warning "INT8 engine already exists: $INT8_ENGINE"
    read -p "Rebuild? (y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        rm "$INT8_ENGINE"
    else
        print_info "Skipping INT8 engine build"
    fi
fi

if [ ! -f "$INT8_ENGINE" ]; then
    python3 qdq_engine_builder.py \
        --onnx "$ONNX_MODEL" \
        --engine "$INT8_ENGINE" \
        --fp16 \
        $LEGACY_FLAG \
        --verbose 2>&1 | tee "${BASE_NAME}_int8_build.log"
    
    if [ -f "$INT8_ENGINE" ]; then
        print_success "INT8 engine built: $INT8_ENGINE"
    else
        print_error "Failed to build INT8 engine"
        exit 1
    fi
fi
echo ""

# Step 4: Inspect INT8 engine
print_info "Step 4: Inspecting INT8 engine for INT8 layer usage..."
python3 qdq_engine_benchmark.py \
    --engine "$INT8_ENGINE" \
    --inspect-only \
    --verbose 2>&1 | tee "${BASE_NAME}_int8_inspect.log"
echo ""

# Step 5: Compare file sizes
print_info "Step 5: Comparing engine file sizes..."
FP16_SIZE=$(du -h "$FP16_ENGINE" | cut -f1)
INT8_SIZE=$(du -h "$INT8_ENGINE" | cut -f1)
echo "  FP16 engine: $FP16_SIZE"
echo "  INT8 engine: $INT8_SIZE"
echo ""

# Step 6: Benchmark engines
print_info "Step 6: Benchmarking engines..."
print_info "This may take a few minutes..."
echo ""

python3 qdq_engine_benchmark.py \
    --engine "$INT8_ENGINE" \
    --compare "$FP16_ENGINE" \
    --iterations 100 2>&1 | tee "${BASE_NAME}_benchmark.log"

echo ""
print_success "Test complete!"
echo ""

# Summary
print_info "Summary:"
echo "  ONNX Model:   $ONNX_MODEL"
echo "  FP16 Engine:  $FP16_ENGINE ($FP16_SIZE)"
echo "  INT8 Engine:  $INT8_ENGINE ($INT8_SIZE)"
echo "  Build Method: $BUILD_METHOD"
echo ""
echo "Log files:"
echo "  - ${BASE_NAME}_fp16_build.log"
echo "  - ${BASE_NAME}_int8_build.log"
echo "  - ${BASE_NAME}_int8_inspect.log"
echo "  - ${BASE_NAME}_benchmark.log"
echo ""

# Check if INT8 is actually being used
if grep -q "WARNING: No INT8 layers detected" "${BASE_NAME}_int8_inspect.log"; then
    print_error "INT8 layers not detected in engine!"
    echo ""
    echo "Possible solutions:"
    echo "  1. Verify QDQ nodes are present in ONNX model"
    echo "  2. Try rebuilding with different flags"
    echo "  3. Check TensorRT version compatibility"
    echo "  4. See ISSUE_4554_ANALYSIS_AND_SOLUTION.md for details"
    echo ""
    exit 1
else
    print_success "INT8 layers detected in engine!"
fi

# Check speedup
if grep -q "Speedup:" "${BASE_NAME}_benchmark.log"; then
    SPEEDUP=$(grep "Speedup:" "${BASE_NAME}_benchmark.log" | tail -1)
    echo ""
    echo "$SPEEDUP"
    echo ""
    
    # Extract speedup value
    SPEEDUP_VAL=$(echo "$SPEEDUP" | grep -oP '\d+\.\d+' | head -1)
    
    if (( $(echo "$SPEEDUP_VAL > 1.3" | bc -l) )); then
        print_success "Good speedup achieved! INT8 optimization is working."
    elif (( $(echo "$SPEEDUP_VAL > 1.0" | bc -l) )); then
        print_warning "Modest speedup. INT8 may not be fully utilized."
        echo "  Consider checking layer precision distribution."
    else
        print_error "No speedup detected. INT8 optimization may not be working."
        echo "  Please review the logs and see ISSUE_4554_ANALYSIS_AND_SOLUTION.md"
    fi
fi

echo ""
print_info "For more information, see:"
echo "  - ISSUE_4554_ANALYSIS_AND_SOLUTION.md"
echo "  - examples/README_QDQ_OPTIMIZATION.md"
