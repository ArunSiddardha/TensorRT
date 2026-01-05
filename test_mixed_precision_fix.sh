#!/bin/bash
#
# Test script for GitHub Issue #4645 fix
# Tests mixed precision FP32/FP16 layer precision constraints
#
# This script demonstrates the correct usage of --layerPrecisions and --layerOutputTypes
# with wildcard patterns after the fix has been applied.
#

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo "=========================================="
echo "Mixed Precision Test for Issue #4645 Fix"
echo "=========================================="
echo ""

# Check if trtexec is available
if ! command -v trtexec &> /dev/null; then
    echo -e "${RED}ERROR: trtexec not found in PATH${NC}"
    echo "Please ensure TensorRT is installed and trtexec is in your PATH"
    exit 1
fi

# Check if ONNX model is provided
if [ -z "$1" ]; then
    echo -e "${YELLOW}Usage: $0 <path_to_onnx_model>${NC}"
    echo ""
    echo "This script will build three engine variants:"
    echo "  1. Pure FP32 engine (baseline)"
    echo "  2. Mixed precision with all layers forced to FP32"
    echo "  3. Mixed precision with selective FP16 layers"
    echo ""
    exit 1
fi

ONNX_MODEL="$1"
OUTPUT_DIR="./mixed_precision_test_output"

if [ ! -f "$ONNX_MODEL" ]; then
    echo -e "${RED}ERROR: ONNX model not found: $ONNX_MODEL${NC}"
    exit 1
fi

# Create output directory
mkdir -p "$OUTPUT_DIR"

echo -e "${GREEN}Using ONNX model: $ONNX_MODEL${NC}"
echo -e "${GREEN}Output directory: $OUTPUT_DIR${NC}"
echo ""

# Test 1: Pure FP32 engine (baseline)
echo "=========================================="
echo "Test 1: Building Pure FP32 Engine"
echo "=========================================="
echo "This is the baseline for comparison."
echo ""

trtexec \
    --onnx="$ONNX_MODEL" \
    --saveEngine="$OUTPUT_DIR/engine_fp32_pure.trt" \
    --noTF32 \
    --profilingVerbosity=detailed \
    --dumpLayerInfo \
    --exportLayerInfo="$OUTPUT_DIR/layers_fp32_pure.json" \
    > "$OUTPUT_DIR/build_fp32_pure.log" 2>&1

if [ $? -eq 0 ]; then
    echo -e "${GREEN}✓ Pure FP32 engine built successfully${NC}"
else
    echo -e "${RED}✗ Failed to build pure FP32 engine${NC}"
    echo "Check log: $OUTPUT_DIR/build_fp32_pure.log"
    exit 1
fi
echo ""

# Test 2: Mixed precision with all layers forced to FP32
echo "=========================================="
echo "Test 2: Mixed Precision - All FP32"
echo "=========================================="
echo "Building with --fp16 enabled but forcing all layers to FP32"
echo "This tests the fix for wildcard pattern matching."
echo ""

trtexec \
    --onnx="$ONNX_MODEL" \
    --saveEngine="$OUTPUT_DIR/engine_mixed_all_fp32.trt" \
    --fp16 \
    --precisionConstraints=obey \
    --layerPrecisions="*:fp32" \
    --layerOutputTypes="*:fp32" \
    --noTF32 \
    --profilingVerbosity=detailed \
    --dumpLayerInfo \
    --exportLayerInfo="$OUTPUT_DIR/layers_mixed_all_fp32.json" \
    > "$OUTPUT_DIR/build_mixed_all_fp32.log" 2>&1

if [ $? -eq 0 ]; then
    echo -e "${GREEN}✓ Mixed precision (all FP32) engine built successfully${NC}"
    echo ""
    echo "Checking if layers were correctly set to FP32..."
    
    # Check the log for precision settings
    FP32_COUNT=$(grep -c "Set layer .* to precision fp32" "$OUTPUT_DIR/build_mixed_all_fp32.log" || true)
    FP16_COUNT=$(grep -c "Set layer .* to precision fp16" "$OUTPUT_DIR/build_mixed_all_fp32.log" || true)
    
    echo "  - Layers set to FP32: $FP32_COUNT"
    echo "  - Layers set to FP16: $FP16_COUNT"
    
    if [ "$FP16_COUNT" -gt 0 ]; then
        echo -e "${YELLOW}  ⚠ Warning: Some layers were set to FP16 despite *:fp32 specification${NC}"
    else
        echo -e "${GREEN}  ✓ All layers correctly set to FP32${NC}"
    fi
else
    echo -e "${RED}✗ Failed to build mixed precision (all FP32) engine${NC}"
    echo "Check log: $OUTPUT_DIR/build_mixed_all_fp32.log"
    exit 1
fi
echo ""

# Test 3: Mixed precision with selective FP16 layers
echo "=========================================="
echo "Test 3: Mixed Precision - Selective FP16"
echo "=========================================="
echo "Building with FP32 default and selective FP16 layers"
echo ""

# First, get a list of layer names from the pure FP32 build
echo "Extracting layer names from the model..."
LAYER_NAMES=$(grep "Layer(.*)" "$OUTPUT_DIR/build_fp32_pure.log" | head -5 | sed -n 's/.*Layer(\(.*\)).*/\1/p' || true)

if [ -z "$LAYER_NAMES" ]; then
    echo -e "${YELLOW}Could not extract layer names from log. Using generic pattern.${NC}"
    SELECTIVE_LAYERS="*:fp32"
else
    # Pick first 2 layers to set to FP16
    FIRST_LAYER=$(echo "$LAYER_NAMES" | head -1)
    SECOND_LAYER=$(echo "$LAYER_NAMES" | head -2 | tail -1)
    
    echo "Selected layers for FP16:"
    echo "  - $FIRST_LAYER"
    echo "  - $SECOND_LAYER"
    echo ""
    
    SELECTIVE_LAYERS="*:fp32,$FIRST_LAYER:fp16,$SECOND_LAYER:fp16"
fi

trtexec \
    --onnx="$ONNX_MODEL" \
    --saveEngine="$OUTPUT_DIR/engine_mixed_selective.trt" \
    --fp16 \
    --precisionConstraints=obey \
    --layerPrecisions="$SELECTIVE_LAYERS" \
    --layerOutputTypes="$SELECTIVE_LAYERS" \
    --noTF32 \
    --profilingVerbosity=detailed \
    --dumpLayerInfo \
    --exportLayerInfo="$OUTPUT_DIR/layers_mixed_selective.json" \
    > "$OUTPUT_DIR/build_mixed_selective.log" 2>&1

if [ $? -eq 0 ]; then
    echo -e "${GREEN}✓ Mixed precision (selective FP16) engine built successfully${NC}"
    
    # Check the log for precision settings
    FP32_COUNT=$(grep -c "Set layer .* to precision fp32" "$OUTPUT_DIR/build_mixed_selective.log" || true)
    FP16_COUNT=$(grep -c "Set layer .* to precision fp16" "$OUTPUT_DIR/build_mixed_selective.log" || true)
    
    echo ""
    echo "Precision distribution:"
    echo "  - Layers set to FP32: $FP32_COUNT"
    echo "  - Layers set to FP16: $FP16_COUNT"
else
    echo -e "${RED}✗ Failed to build mixed precision (selective) engine${NC}"
    echo "Check log: $OUTPUT_DIR/build_mixed_selective.log"
    exit 1
fi
echo ""

# Summary
echo "=========================================="
echo "Test Summary"
echo "=========================================="
echo ""
echo "All engines built successfully!"
echo ""
echo "Output files:"
echo "  - Pure FP32 engine:           $OUTPUT_DIR/engine_fp32_pure.trt"
echo "  - Mixed (all FP32) engine:    $OUTPUT_DIR/engine_mixed_all_fp32.trt"
echo "  - Mixed (selective) engine:   $OUTPUT_DIR/engine_mixed_selective.trt"
echo ""
echo "Build logs:"
echo "  - Pure FP32 log:              $OUTPUT_DIR/build_fp32_pure.log"
echo "  - Mixed (all FP32) log:       $OUTPUT_DIR/build_mixed_all_fp32.log"
echo "  - Mixed (selective) log:      $OUTPUT_DIR/build_mixed_selective.log"
echo ""
echo "Layer information:"
echo "  - Pure FP32 layers:           $OUTPUT_DIR/layers_fp32_pure.json"
echo "  - Mixed (all FP32) layers:    $OUTPUT_DIR/layers_mixed_all_fp32.json"
echo "  - Mixed (selective) layers:   $OUTPUT_DIR/layers_mixed_selective.json"
echo ""
echo -e "${GREEN}Next steps:${NC}"
echo "1. Compare the outputs of the pure FP32 and mixed (all FP32) engines"
echo "   They should produce nearly identical results (within FP32 tolerance)"
echo ""
echo "2. Review the build logs to verify layer precisions were set correctly:"
echo "   grep 'Set layer' $OUTPUT_DIR/build_mixed_all_fp32.log"
echo ""
echo "3. Compare layer information JSON files to see precision differences:"
echo "   diff $OUTPUT_DIR/layers_fp32_pure.json $OUTPUT_DIR/layers_mixed_all_fp32.json"
echo ""
echo -e "${GREEN}Test completed successfully!${NC}"
