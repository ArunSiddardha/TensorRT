#!/bin/bash

# Automated script for debugging FP16 NaN issues in TensorRT
# 
# Usage: ./debug_fp16.sh <model.onnx> [data_loader.py]
#
# This script automates the debugging workflow for FP16 NaN issues:
# 1. Initial detection
# 2. FP16 compatibility check with ONNX-Runtime
# 3. Generate FP32 baseline
# 4. Reduce to minimal failing case
# 5. Inspect and suggest fixes

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_step() {
    echo -e "${BLUE}==== $1 ====${NC}"
}

print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}⚠ $1${NC}"
}

print_error() {
    echo -e "${RED}✗ $1${NC}"
}

# Check arguments
if [ $# -lt 1 ]; then
    echo "Usage: $0 <model.onnx> [data_loader.py]"
    echo ""
    echo "Arguments:"
    echo "  model.onnx      - Path to ONNX model"
    echo "  data_loader.py  - (Optional) Custom data loader script"
    exit 1
fi

MODEL="$1"
LOADER_ARG=""

if [ $# -ge 2 ]; then
    LOADER="$2"
    LOADER_ARG="--data-loader-script $LOADER"
    print_success "Using custom data loader: $LOADER"
fi

# Check if model exists
if [ ! -f "$MODEL" ]; then
    print_error "Model file not found: $MODEL"
    exit 1
fi

print_success "Model found: $MODEL"

# Create output directory
OUTPUT_DIR="fp16_debug_output"
mkdir -p "$OUTPUT_DIR"
print_success "Output directory: $OUTPUT_DIR"

# Step 1: Initial detection
print_step "Step 1: Detecting FP16 NaN issues"
echo "Running model with FP16 precision and validation..."

if polygraphy run "$MODEL" --trt --fp16 \
    $LOADER_ARG \
    --validate --fail-fast -v \
    > "$OUTPUT_DIR/step1_initial_detection.log" 2>&1; then
    print_success "No NaN detected! Model works fine in FP16."
    echo "Check $OUTPUT_DIR/step1_initial_detection.log for details."
    exit 0
else
    print_warning "NaN or accuracy issues detected in FP16 mode."
    echo "See $OUTPUT_DIR/step1_initial_detection.log for details."
fi

# Step 2: Verify FP16 compatibility with ONNX-Runtime
print_step "Step 2: Checking FP16 compatibility with ONNX-Runtime"
echo "Converting model to FP16..."

polygraphy surgeon sanitize "$MODEL" -o "$OUTPUT_DIR/model_fp16.onnx" \
    --fold-constants --convert-to-fp16 \
    > "$OUTPUT_DIR/step2_convert_fp16.log" 2>&1

print_success "Model converted to FP16: $OUTPUT_DIR/model_fp16.onnx"

echo "Testing with ONNX-Runtime..."
if polygraphy run "$OUTPUT_DIR/model_fp16.onnx" --onnxrt \
    $LOADER_ARG \
    --validate -v \
    > "$OUTPUT_DIR/step2_onnxrt_fp16.log" 2>&1; then
    print_success "ONNX-Runtime FP16 works fine - This is a TensorRT-specific issue"
else
    print_warning "ONNX-Runtime FP16 also fails - Model has inherent FP16 limitations"
    echo "You may need to modify the model architecture or training process."
fi

# Step 3: Generate FP32 baseline
print_step "Step 3: Generating FP32 baseline outputs"
echo "Running with ONNX-Runtime in FP32..."

polygraphy run "$MODEL" --onnxrt \
    $LOADER_ARG \
    --save-inputs "$OUTPUT_DIR/inputs.json" \
    --save-outputs "$OUTPUT_DIR/golden_outputs.json" \
    > "$OUTPUT_DIR/step3_generate_baseline.log" 2>&1

print_success "Baseline generated: $OUTPUT_DIR/golden_outputs.json"
print_success "Inputs saved: $OUTPUT_DIR/inputs.json"

# Step 4: Sanitize model for reduction
print_step "Step 4: Preparing model for reduction"
echo "Sanitizing model (folding constants)..."

# Try to auto-detect input shapes from the model
INPUT_SHAPES=$(polygraphy inspect model "$MODEL" --show layers 2>/dev/null | grep -A 5 "Input Tensor" | grep "shape" | head -1 || echo "")

if [ -z "$INPUT_SHAPES" ]; then
    print_warning "Could not auto-detect input shapes. Using default [1,3,224,224]"
    SHAPE_ARG="--override-input-shapes input:[1,3,224,224]"
else
    print_success "Detected input shapes from model"
    SHAPE_ARG=""
fi

polygraphy surgeon sanitize "$MODEL" -o "$OUTPUT_DIR/folded.onnx" \
    --fold-constants $SHAPE_ARG \
    > "$OUTPUT_DIR/step4_sanitize.log" 2>&1

print_success "Sanitized model: $OUTPUT_DIR/folded.onnx"

# Step 5: Reduce to minimal failing case
print_step "Step 5: Reducing to minimal failing case (this may take a while)"
echo "Running debug reduce in bisect mode..."

if polygraphy debug reduce "$OUTPUT_DIR/folded.onnx" -o "$OUTPUT_DIR/reduced.onnx" \
    --mode=bisect \
    --load-inputs "$OUTPUT_DIR/inputs.json" \
    --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
        --load-inputs "$OUTPUT_DIR/inputs.json" \
        --load-outputs "$OUTPUT_DIR/golden_outputs.json" \
        --atol 1e-2 --rtol 1e-2 \
    > "$OUTPUT_DIR/step5_reduce_bisect.log" 2>&1; then
    print_success "Bisect reduction complete: $OUTPUT_DIR/reduced.onnx"
    
    echo "Refining with linear mode..."
    if polygraphy debug reduce "$OUTPUT_DIR/reduced.onnx" -o "$OUTPUT_DIR/minimal.onnx" \
        --mode=linear \
        --load-inputs "$OUTPUT_DIR/inputs.json" \
        --check polygraphy run polygraphy_debug.onnx --trt --fp16 \
            --load-inputs "$OUTPUT_DIR/inputs.json" \
            --load-outputs "$OUTPUT_DIR/golden_outputs.json" \
            --atol 1e-2 --rtol 1e-2 \
        > "$OUTPUT_DIR/step5_reduce_linear.log" 2>&1; then
        print_success "Linear reduction complete: $OUTPUT_DIR/minimal.onnx"
    else
        print_warning "Linear reduction failed, using bisect result"
        cp "$OUTPUT_DIR/reduced.onnx" "$OUTPUT_DIR/minimal.onnx"
    fi
else
    print_error "Debug reduce failed. Check $OUTPUT_DIR/step5_reduce_bisect.log"
    print_warning "Trying manual inspection instead..."
    cp "$OUTPUT_DIR/folded.onnx" "$OUTPUT_DIR/minimal.onnx"
fi

# Step 6: Inspect the minimal model
print_step "Step 6: Inspecting minimal failing model"

polygraphy inspect model "$OUTPUT_DIR/minimal.onnx" --show layers \
    > "$OUTPUT_DIR/step6_inspect_minimal.txt" 2>&1

print_success "Inspection complete: $OUTPUT_DIR/step6_inspect_minimal.txt"

echo ""
echo "Problematic layers:"
grep "Op:" "$OUTPUT_DIR/step6_inspect_minimal.txt" | head -10

# Step 7: Test with precision constraints
print_step "Step 7: Testing with precision constraints"
echo "Running with 'prefer' precision constraints..."

if polygraphy run "$MODEL" --trt --fp16 \
    --precision-constraints prefer \
    $LOADER_ARG \
    --validate \
    > "$OUTPUT_DIR/step7_precision_prefer.log" 2>&1; then
    print_success "Model works with 'prefer' precision constraints!"
    echo "This allows TensorRT to use FP32 where needed."
else
    print_warning "Still failing with 'prefer' constraints."
    echo "You may need to manually constrain specific layers."
fi

# Summary
print_step "Summary"
echo ""
echo "Debugging complete! Results saved in: $OUTPUT_DIR/"
echo ""
echo "Key files:"
echo "  - minimal.onnx              : Minimal failing subgraph"
echo "  - step6_inspect_minimal.txt : Layers in minimal model"
echo "  - inputs.json               : Input data used"
echo "  - golden_outputs.json       : FP32 baseline outputs"
echo ""
echo "Next steps:"
echo "  1. Review $OUTPUT_DIR/step6_inspect_minimal.txt to identify problematic layers"
echo "  2. Create a layer precision script to constrain those layers to FP32"
echo "  3. Use: polygraphy run $MODEL --trt --fp16 \\"
echo "          --trt-network-postprocess-script layer_precisions.py \\"
echo "          --precision-constraints obey"
echo ""
echo "For more information, see:"
echo "  - how-to/debug_fp16_nan_issues.md"
echo "  - examples/cli/debug/03_debugging_fp16_nan_issues/"
echo ""

if [ -f "$OUTPUT_DIR/step7_precision_prefer.log" ]; then
    if grep -q "PASSED" "$OUTPUT_DIR/step7_precision_prefer.log"; then
        print_success "Quick fix: Use --precision-constraints prefer"
    fi
fi
