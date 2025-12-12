#!/bin/bash
#
# Quick fix script for GitHub Issue #3610
# Automatically diagnoses and fixes LayerNormalization issues
#
# Usage:
#   ./apply_fix.sh [path/to/model.onnx]
#

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Print colored output
print_header() {
    echo -e "${BLUE}========================================${NC}"
    echo -e "${BLUE}$1${NC}"
    echo -e "${BLUE}========================================${NC}"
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

print_info() {
    echo -e "${BLUE}ℹ $1${NC}"
}

# Check if Python is available
check_python() {
    if ! command -v python3 &> /dev/null; then
        print_error "Python 3 is not installed"
        echo "Please install Python 3 to use this script"
        exit 1
    fi
    print_success "Python 3 found: $(python3 --version)"
}

# Check if ONNX is installed
check_onnx() {
    if ! python3 -c "import onnx" 2>/dev/null; then
        print_warning "ONNX package not found"
        echo ""
        echo "Installing ONNX..."
        pip3 install onnx
        
        if [ $? -eq 0 ]; then
            print_success "ONNX installed successfully"
        else
            print_error "Failed to install ONNX"
            echo "Please install manually: pip3 install onnx"
            exit 1
        fi
    else
        print_success "ONNX package found"
    fi
}

# Check if TensorRT is installed
check_tensorrt() {
    if python3 -c "import tensorrt" 2>/dev/null; then
        TRT_VERSION=$(python3 -c "import tensorrt; print(tensorrt.__version__)" 2>/dev/null)
        print_success "TensorRT found: version $TRT_VERSION"
        
        # Parse version
        MAJOR=$(echo $TRT_VERSION | cut -d. -f1)
        MINOR=$(echo $TRT_VERSION | cut -d. -f2)
        
        if [ "$MAJOR" -gt 8 ] || ([ "$MAJOR" -eq 8 ] && [ "$MINOR" -ge 6 ]); then
            print_info "TensorRT 8.6.0+: Native LayerNormalization support"
            echo ""
            print_warning "You don't need to fix your ONNX model!"
            echo "TensorRT 8.6.0+ supports LayerNormalization natively."
            echo "Just use your original ONNX model."
            return 1
        elif [ "$MAJOR" -eq 8 ] && [ "$MINOR" -eq 5 ]; then
            print_info "TensorRT 8.5.x: Plugin-based support"
            echo "Your ONNX model needs to be fixed to use LayerNorm plugin."
            return 0
        else
            print_warning "TensorRT version may not support LayerNormalization"
            echo "Consider upgrading to TensorRT 8.6.0+"
            return 0
        fi
    else
        print_warning "TensorRT not found (optional for this script)"
        echo "The fix will still work, but you won't be able to test it immediately."
        return 0
    fi
}

# Main script
main() {
    print_header "LayerNormalization Fix Script"
    echo ""
    
    # Check prerequisites
    print_header "Step 1: Checking Prerequisites"
    check_python
    check_onnx
    
    echo ""
    print_header "Step 2: Checking TensorRT"
    if ! check_tensorrt; then
        echo ""
        print_success "No action needed - you have TensorRT 8.6.0+"
        exit 0
    fi
    
    # Check if model path provided
    if [ -z "$1" ]; then
        echo ""
        print_header "Step 3: Model Analysis"
        print_warning "No model path provided"
        echo ""
        echo "Usage: $0 <path/to/model.onnx>"
        echo ""
        echo "Example:"
        echo "  $0 my_model.onnx"
        echo ""
        echo "The script will:"
        echo "  1. Analyze your model"
        echo "  2. Fix LayerNormalization operators"
        echo "  3. Save as my_model_fixed.onnx"
        exit 1
    fi
    
    MODEL_PATH="$1"
    
    # Check if model exists
    if [ ! -f "$MODEL_PATH" ]; then
        print_error "Model file not found: $MODEL_PATH"
        exit 1
    fi
    
    print_success "Model file found: $MODEL_PATH"
    
    # Generate output filename
    MODEL_DIR=$(dirname "$MODEL_PATH")
    MODEL_NAME=$(basename "$MODEL_PATH" .onnx)
    OUTPUT_PATH="${MODEL_DIR}/${MODEL_NAME}_fixed.onnx"
    
    echo ""
    print_header "Step 3: Analyzing Model"
    
    # Run diagnostic
    if [ -f "test_layernorm_fix.py" ]; then
        python3 test_layernorm_fix.py --model "$MODEL_PATH"
    else
        print_warning "Diagnostic script not found, proceeding with fix..."
    fi
    
    echo ""
    print_header "Step 4: Fixing Model"
    
    # Check if fix script exists
    if [ ! -f "fix_layernorm_onnx.py" ]; then
        print_error "fix_layernorm_onnx.py not found in current directory"
        echo "Please ensure all fix scripts are in the same directory"
        exit 1
    fi
    
    # Run the fix
    echo "Input:  $MODEL_PATH"
    echo "Output: $OUTPUT_PATH"
    echo ""
    
    python3 fix_layernorm_onnx.py "$MODEL_PATH" "$OUTPUT_PATH" --verbose
    
    if [ $? -eq 0 ]; then
        echo ""
        print_header "Success!"
        print_success "Model fixed and saved to: $OUTPUT_PATH"
        echo ""
        echo "Next steps:"
        echo "1. Use the fixed model in your application"
        echo "2. Ensure plugin initialization in your code:"
        echo "   C++:    initLibNvInferPlugins(&logger, \"\");"
        echo "   Python: trt.init_libnvinfer_plugins(None, \"\")"
        echo ""
        echo "3. Test with trtexec:"
        echo "   trtexec --onnx=$OUTPUT_PATH --saveEngine=test.engine --verbose"
        echo ""
        print_info "Or consider upgrading to TensorRT 8.6.0+ for native support"
    else
        print_error "Failed to fix model"
        exit 1
    fi
}

# Run main function
main "$@"
