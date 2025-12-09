#!/bin/bash
#
# Script to restore and build LayerNorm plugin for TensorRT 8.5.3.1
# 
# This script automates the process of:
# 1. Restoring LayerNormPlugin from git history
# 2. Configuring the build
# 3. Compiling the plugin
# 4. Installing the plugin library
#
# Usage: ./restore_layernorm_plugin.sh [TRT_LIB_PATH] [GPU_ARCH]
#
# Example: ./restore_layernorm_plugin.sh /usr/local/TensorRT-8.5.3.1 61
#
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

# Function to print section headers
print_section() {
    echo ""
    echo -e "${BLUE}========================================${NC}"
    echo -e "${BLUE}$1${NC}"
    echo -e "${BLUE}========================================${NC}"
}

# Check if we're in a TensorRT repository
if [ ! -f "CMakeLists.txt" ] || [ ! -d "plugin" ]; then
    print_error "This script must be run from the TensorRT repository root directory"
    print_info "Expected structure: CMakeLists.txt, plugin/, parsers/, etc."
    exit 1
fi

# Parse arguments
TRT_LIB_PATH=${1:-""}
GPU_ARCH=${2:-"61"}  # Default to GTX 1080 Ti

if [ -z "$TRT_LIB_PATH" ]; then
    print_warning "TRT_LIB_PATH not provided"
    print_info "Usage: $0 <TRT_LIB_PATH> [GPU_ARCH]"
    print_info "Example: $0 /usr/local/TensorRT-8.5.3.1 61"
    
    # Try to find TensorRT installation
    if [ -d "/usr/local/TensorRT-8.5.3.1" ]; then
        TRT_LIB_PATH="/usr/local/TensorRT-8.5.3.1"
        print_info "Found TensorRT at: $TRT_LIB_PATH"
    elif [ -d "/usr/lib/x86_64-linux-gnu" ] && [ -f "/usr/lib/x86_64-linux-gnu/libnvinfer.so" ]; then
        TRT_LIB_PATH="/usr/lib/x86_64-linux-gnu"
        print_info "Using system TensorRT at: $TRT_LIB_PATH"
    else
        print_error "Could not find TensorRT installation"
        exit 1
    fi
fi

# Verify TensorRT path exists
if [ ! -d "$TRT_LIB_PATH" ]; then
    print_error "TensorRT path does not exist: $TRT_LIB_PATH"
    exit 1
fi

print_section "TensorRT LayerNorm Plugin Restoration"
print_info "TensorRT Library Path: $TRT_LIB_PATH"
print_info "GPU Architecture: $GPU_ARCH (Compute Capability)"
print_info "Repository: $(pwd)"

# Step 1: Check if plugin already exists
print_section "Step 1: Checking Current State"

if [ -d "plugin/layerNormPlugin" ]; then
    print_warning "layerNormPlugin directory already exists"
    read -p "Do you want to overwrite it? (y/N) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        print_info "Skipping plugin restoration"
    else
        print_info "Removing existing plugin directory"
        rm -rf plugin/layerNormPlugin
    fi
fi

# Step 2: Restore plugin from git history
if [ ! -d "plugin/layerNormPlugin" ]; then
    print_section "Step 2: Restoring Plugin from Git History"
    
    # Check if we're in a git repository
    if [ ! -d ".git" ]; then
        print_error "Not a git repository. Cannot restore plugin from history."
        print_info "Please clone the TensorRT repository:"
        print_info "  git clone https://github.com/NVIDIA/TensorRT.git"
        exit 1
    fi
    
    # Check if the commit exists
    if ! git cat-file -e 7a5c5fe1^ 2>/dev/null; then
        print_error "Required git commit not found"
        print_info "Make sure you have the full git history:"
        print_info "  git fetch --unshallow"
        exit 1
    fi
    
    print_info "Restoring layerNormPlugin from commit 7a5c5fe1^"
    git checkout 7a5c5fe1^ -- plugin/layerNormPlugin
    
    if [ -d "plugin/layerNormPlugin" ]; then
        print_success "Plugin restored successfully"
        print_info "Files restored:"
        ls -la plugin/layerNormPlugin/
    else
        print_error "Failed to restore plugin"
        exit 1
    fi
else
    print_info "Plugin directory already exists, skipping restoration"
fi

# Step 3: Update CMakeLists.txt
print_section "Step 3: Updating Build Configuration"

if grep -q "add_subdirectory(layerNormPlugin)" plugin/CMakeLists.txt; then
    print_info "layerNormPlugin already in CMakeLists.txt"
else
    print_info "Adding layerNormPlugin to plugin/CMakeLists.txt"
    
    # Find a good place to add it (after another plugin)
    if grep -q "add_subdirectory(skipLayerNormPlugin)" plugin/CMakeLists.txt; then
        # Add after skipLayerNormPlugin
        sed -i '/add_subdirectory(skipLayerNormPlugin)/a add_subdirectory(layerNormPlugin)' plugin/CMakeLists.txt
        print_success "Added to CMakeLists.txt"
    else
        print_warning "Could not automatically add to CMakeLists.txt"
        print_info "Please manually add this line to plugin/CMakeLists.txt:"
        print_info "  add_subdirectory(layerNormPlugin)"
    fi
fi

# Step 4: Create build directory
print_section "Step 4: Configuring Build"

BUILD_DIR="build_layernorm_plugin"
mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"

print_info "Build directory: $(pwd)"
print_info "Configuring CMake..."

# Run CMake
cmake .. \
    -DTRT_LIB_DIR="$TRT_LIB_PATH" \
    -DTRT_OUT_DIR="$(pwd)/out" \
    -DGPU_ARCHS="$GPU_ARCH" \
    -DCMAKE_BUILD_TYPE=Release

if [ $? -eq 0 ]; then
    print_success "CMake configuration successful"
else
    print_error "CMake configuration failed"
    exit 1
fi

# Step 5: Build the plugin
print_section "Step 5: Building Plugin"

print_info "Building with $(nproc) parallel jobs..."
make -j$(nproc)

if [ $? -eq 0 ]; then
    print_success "Build successful"
else
    print_error "Build failed"
    exit 1
fi

# Step 6: Verify plugin was built
print_section "Step 6: Verifying Plugin"

PLUGIN_LIB="out/libnvinfer_plugin.so"
if [ -f "$PLUGIN_LIB" ]; then
    print_success "Plugin library built: $PLUGIN_LIB"
    
    # Check if LayerNorm symbols are in the library
    if nm -D "$PLUGIN_LIB" | grep -q "LayerNorm"; then
        print_success "LayerNorm symbols found in library"
        print_info "Symbol count: $(nm -D "$PLUGIN_LIB" | grep -c "LayerNorm")"
    else
        print_warning "LayerNorm symbols not found in library"
        print_info "This might indicate a build issue"
    fi
else
    print_error "Plugin library not found: $PLUGIN_LIB"
    exit 1
fi

# Step 7: Install plugin
print_section "Step 7: Installing Plugin"

INSTALL_PATH="/usr/lib/x86_64-linux-gnu"
print_info "Install path: $INSTALL_PATH"

if [ -w "$INSTALL_PATH" ]; then
    SUDO=""
else
    SUDO="sudo"
    print_warning "Need sudo privileges to install to $INSTALL_PATH"
fi

read -p "Install plugin library to $INSTALL_PATH? (Y/n) " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Nn]$ ]]; then
    print_info "Installing plugin library..."
    $SUDO cp -v out/libnvinfer_plugin.so* "$INSTALL_PATH/"
    $SUDO ldconfig
    print_success "Plugin installed"
else
    print_info "Skipping installation"
    print_warning "You'll need to set LD_LIBRARY_PATH to use the plugin:"
    print_info "  export LD_LIBRARY_PATH=$(pwd)/out:\$LD_LIBRARY_PATH"
fi

# Step 8: Test plugin
print_section "Step 8: Testing Plugin"

print_info "Creating test script..."

cat > test_plugin.py << 'EOF'
#!/usr/bin/env python3
import sys
try:
    import tensorrt as trt
    
    logger = trt.Logger(trt.Logger.WARNING)
    trt.init_libnvinfer_plugins(logger, '')
    
    registry = trt.get_plugin_registry()
    creator = registry.get_plugin_creator('LayerNorm', '1', '')
    
    if creator:
        print("✓ SUCCESS: LayerNorm plugin found!")
        print(f"  Name: {creator.name}")
        print(f"  Version: {creator.plugin_version}")
        print(f"  Namespace: '{creator.plugin_namespace}'")
        sys.exit(0)
    else:
        print("✗ FAILED: LayerNorm plugin not found")
        sys.exit(1)
        
except Exception as e:
    print(f"✗ ERROR: {e}")
    sys.exit(1)
EOF

chmod +x test_plugin.py

if command -v python3 &> /dev/null; then
    print_info "Running plugin test..."
    if python3 test_plugin.py; then
        print_success "Plugin test passed!"
    else
        print_error "Plugin test failed"
        print_info "Make sure TensorRT Python package is installed:"
        print_info "  pip install tensorrt"
    fi
else
    print_warning "Python3 not found, skipping test"
    print_info "You can manually test with: python3 test_plugin.py"
fi

# Final summary
print_section "Installation Complete"

print_success "LayerNorm plugin has been restored and built!"
echo ""
print_info "Next steps:"
echo "  1. Test with your ONNX model:"
echo "     trtexec --onnx=your_model.onnx --saveEngine=engine.trt --verbose"
echo ""
echo "  2. Or use the Python example:"
echo "     python3 ISSUE_3610_PYTHON_EXAMPLE.py build your_model.onnx engine.trt"
echo ""
echo "  3. In your code, make sure to initialize plugins:"
echo "     Python: trt.init_libnvinfer_plugins(logger, '')"
echo "     C++:    initLibNvInferPlugins(&logger, \"\");"
echo ""

print_info "Build artifacts location: $(pwd)/out"
print_info "Plugin library: $(pwd)/out/libnvinfer_plugin.so"

if [ -f "$INSTALL_PATH/libnvinfer_plugin.so" ]; then
    print_info "Installed library: $INSTALL_PATH/libnvinfer_plugin.so"
fi

echo ""
print_info "For troubleshooting, see: ISSUE_3610_FIX_README.md"
print_success "Done!"
