#!/bin/bash

#
# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# TensorRT Quick Setup Script for SM 7.5+ GPUs with ONNX Support
# This script automates the installation of TensorRT on Linux systems
#

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Print functions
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

print_header() {
    echo ""
    echo "=========================================="
    echo "$1"
    echo "=========================================="
    echo ""
}

# Check if running as root
if [ "$EUID" -eq 0 ]; then 
    print_error "Please do not run this script as root"
    exit 1
fi

print_header "TensorRT Setup Script for SM 7.5+ GPUs"

# Detect OS
if [ -f /etc/os-release ]; then
    . /etc/os-release
    OS=$ID
    OS_VERSION=$VERSION_ID
    print_info "Detected OS: $OS $OS_VERSION"
else
    print_error "Cannot detect OS. This script supports Ubuntu and Amazon Linux."
    exit 1
fi

# Check for NVIDIA GPU
print_info "Checking for NVIDIA GPU..."
if ! command -v nvidia-smi &> /dev/null; then
    print_error "nvidia-smi not found. Please install NVIDIA drivers first."
    print_info "Visit: https://www.nvidia.com/Download/index.aspx"
    exit 1
fi

# Get GPU info
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)
print_success "Found GPU: $GPU_NAME"

# Check compute capability
print_info "Checking GPU compute capability..."
if command -v python3 &> /dev/null; then
    COMPUTE_CAP=$(python3 -c "
try:
    import pycuda.driver as cuda
    import pycuda.autoinit
    device = cuda.Device(0)
    cc = device.compute_capability()
    print(f'{cc[0]}.{cc[1]}')
except:
    print('unknown')
" 2>/dev/null || echo "unknown")
    
    if [ "$COMPUTE_CAP" != "unknown" ]; then
        print_success "GPU Compute Capability: SM $COMPUTE_CAP"
        
        # Check if SM >= 7.5
        MAJOR=$(echo $COMPUTE_CAP | cut -d. -f1)
        MINOR=$(echo $COMPUTE_CAP | cut -d. -f2)
        SM_VALUE=$((MAJOR * 10 + MINOR))
        
        if [ $SM_VALUE -lt 75 ]; then
            print_error "Your GPU has compute capability SM $COMPUTE_CAP, but SM 7.5 or higher is required."
            exit 1
        fi
    else
        print_warning "Could not determine compute capability. Continuing anyway..."
    fi
else
    print_warning "Python3 not found. Skipping compute capability check."
fi

# Installation method selection
print_header "Installation Method Selection"
echo "Choose installation method:"
echo "1) Quick Install - Python Package (Recommended for most users)"
echo "2) Full Install - Build from Source (For developers)"
echo "3) Docker Install - Containerized Environment (For development)"
echo ""
read -p "Enter choice [1-3]: " INSTALL_METHOD

case $INSTALL_METHOD in
    1)
        print_header "Quick Install - Python Package"
        
        # Check Python version
        if ! command -v python3 &> /dev/null; then
            print_info "Installing Python3..."
            if [ "$OS" = "ubuntu" ] || [ "$OS" = "debian" ]; then
                sudo apt-get update
                sudo apt-get install -y python3 python3-pip python3-dev
            elif [ "$OS" = "amzn" ]; then
                sudo dnf install -y python3 python3-pip python3-devel
            fi
        fi
        
        PYTHON_VERSION=$(python3 --version | cut -d' ' -f2 | cut -d'.' -f1,2)
        print_info "Python version: $PYTHON_VERSION"
        
        # Upgrade pip
        print_info "Upgrading pip..."
        python3 -m pip install --upgrade pip
        
        # Install TensorRT
        print_info "Installing TensorRT Python package..."
        pip install tensorrt
        
        # Install ONNX support
        print_info "Installing ONNX and related packages..."
        pip install onnx onnxruntime numpy
        
        # Install pycuda for GPU testing
        print_info "Installing PyCUDA..."
        pip install pycuda || print_warning "PyCUDA installation failed. You can install it later if needed."
        
        print_success "TensorRT installation complete!"
        
        # Verify installation
        print_info "Verifying installation..."
        python3 -c "import tensorrt as trt; print(f'TensorRT version: {trt.__version__}')" && \
            print_success "TensorRT is working!" || \
            print_error "TensorRT verification failed"
        
        ;;
        
    2)
        print_header "Full Install - Build from Source"
        
        # Install build dependencies
        print_info "Installing build dependencies..."
        if [ "$OS" = "ubuntu" ] || [ "$OS" = "debian" ]; then
            sudo apt-get update
            sudo apt-get install -y \
                build-essential \
                cmake \
                git \
                wget \
                pkg-config \
                libssl-dev \
                python3 \
                python3-pip \
                python3-dev
        elif [ "$OS" = "amzn" ]; then
            sudo dnf groupinstall -y "Development Tools"
            sudo dnf install -y \
                cmake \
                git \
                wget \
                openssl-devel \
                python3 \
                python3-pip \
                python3-devel
        fi
        
        # Check CUDA installation
        if [ ! -d "/usr/local/cuda" ]; then
            print_warning "CUDA not found in /usr/local/cuda"
            print_info "Please install CUDA Toolkit 12.9 or 13.0 first"
            print_info "Visit: https://developer.nvidia.com/cuda-downloads"
            exit 1
        fi
        
        CUDA_VERSION=$(cat /usr/local/cuda/version.txt 2>/dev/null | cut -d' ' -f3 || echo "unknown")
        print_info "CUDA version: $CUDA_VERSION"
        
        # Create working directory
        WORK_DIR="$HOME/tensorrt_install"
        mkdir -p "$WORK_DIR"
        cd "$WORK_DIR"
        
        # Download TensorRT GA release
        print_info "Downloading TensorRT GA release..."
        TRT_VERSION="10.14.1.48"
        
        # Determine CUDA major version
        if [[ $CUDA_VERSION == 13.* ]]; then
            CUDA_MAJOR="13.0"
            TRT_URL="https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/10.14.1/tars/TensorRT-10.14.1.48.Linux.x86_64-gnu.cuda-13.0.tar.gz"
        else
            CUDA_MAJOR="12.9"
            TRT_URL="https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/10.14.1/tars/TensorRT-10.14.1.48.Linux.x86_64-gnu.cuda-12.9.tar.gz"
        fi
        
        print_info "Downloading TensorRT for CUDA $CUDA_MAJOR..."
        wget -O TensorRT-${TRT_VERSION}.tar.gz "$TRT_URL" || {
            print_error "Failed to download TensorRT. You may need to download it manually from:"
            print_error "https://developer.nvidia.com/tensorrt"
            exit 1
        }
        
        print_info "Extracting TensorRT..."
        tar -xzf TensorRT-${TRT_VERSION}.tar.gz
        
        export TRT_LIBPATH="$WORK_DIR/TensorRT-${TRT_VERSION}"
        
        # Clone TensorRT OSS
        print_info "Cloning TensorRT OSS repository..."
        if [ ! -d "TensorRT" ]; then
            git clone -b main https://github.com/nvidia/TensorRT TensorRT
        fi
        cd TensorRT
        git submodule update --init --recursive
        
        # Build TensorRT OSS
        print_info "Building TensorRT OSS with ONNX support..."
        mkdir -p build && cd build
        
        cmake .. \
            -DTRT_LIB_DIR=$TRT_LIBPATH/lib \
            -DTRT_OUT_DIR=$(pwd)/out \
            -DGPU_ARCHS="75 80 86 87 89 90" \
            -DBUILD_PARSERS=ON \
            -DBUILD_PLUGINS=ON \
            -DBUILD_SAMPLES=ON
        
        print_info "Compiling (this may take a while)..."
        make -j$(nproc)
        
        # Install Python bindings
        print_info "Installing Python bindings..."
        pip install $TRT_LIBPATH/python/tensorrt-${TRT_VERSION}-cp*-none-linux_x86_64.whl
        pip install onnx onnxruntime numpy
        
        # Set environment variables
        print_info "Setting up environment variables..."
        cat >> ~/.bashrc << EOF

# TensorRT Environment Variables
export TRT_LIBPATH=$TRT_LIBPATH
export TRT_OSSPATH=$WORK_DIR/TensorRT
export PATH=\$TRT_OSSPATH/build/out:\$PATH
export LD_LIBRARY_PATH=\$TRT_LIBPATH/lib:\$TRT_OSSPATH/build/out:\$LD_LIBRARY_PATH
EOF
        
        print_success "TensorRT build complete!"
        print_info "Please run: source ~/.bashrc"
        
        ;;
        
    3)
        print_header "Docker Install - Containerized Environment"
        
        # Check if Docker is installed
        if ! command -v docker &> /dev/null; then
            print_info "Installing Docker..."
            if [ "$OS" = "ubuntu" ] || [ "$OS" = "debian" ]; then
                curl -fsSL https://get.docker.com -o get-docker.sh
                sudo sh get-docker.sh
                sudo usermod -aG docker $USER
            elif [ "$OS" = "amzn" ]; then
                sudo dnf install -y docker
                sudo systemctl start docker
                sudo systemctl enable docker
                sudo usermod -aG docker $USER
            fi
        fi
        
        # Check if NVIDIA Container Toolkit is installed
        if ! docker run --rm --gpus all nvidia/cuda:12.9.0-base-ubuntu22.04 nvidia-smi &> /dev/null; then
            print_info "Installing NVIDIA Container Toolkit..."
            if [ "$OS" = "ubuntu" ] || [ "$OS" = "debian" ]; then
                distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
                curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
                curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | \
                    sudo tee /etc/apt/sources.list.d/nvidia-docker.list
                sudo apt-get update
                sudo apt-get install -y nvidia-container-toolkit
                sudo systemctl restart docker
            elif [ "$OS" = "amzn" ]; then
                distribution=rhel9.0
                curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.repo | \
                    sudo tee /etc/yum.repos.d/nvidia-docker.repo
                sudo dnf clean expire-cache
                sudo dnf install -y nvidia-container-toolkit
                sudo systemctl restart docker
            fi
        fi
        
        # Clone TensorRT repository
        WORK_DIR="$HOME/tensorrt_docker"
        mkdir -p "$WORK_DIR"
        cd "$WORK_DIR"
        
        print_info "Cloning TensorRT repository..."
        if [ ! -d "TensorRT" ]; then
            git clone -b main https://github.com/nvidia/TensorRT TensorRT
        fi
        cd TensorRT
        git submodule update --init --recursive
        
        # Build Docker container
        print_info "Building Docker container (this may take a while)..."
        ./docker/build.sh --file docker/ubuntu-24.04.Dockerfile --tag tensorrt-ubuntu24.04-cuda13.0
        
        print_success "Docker container built successfully!"
        print_info "To launch the container, run:"
        print_info "  cd $WORK_DIR/TensorRT"
        print_info "  ./docker/launch.sh --tag tensorrt-ubuntu24.04-cuda13.0 --gpus all"
        
        ;;
        
    *)
        print_error "Invalid choice"
        exit 1
        ;;
esac

# Create verification script
print_info "Creating verification script..."
cat > /tmp/verify_tensorrt.py << 'EOF'
#!/usr/bin/env python3
import sys

def verify_tensorrt():
    print("=" * 50)
    print("TensorRT Installation Verification")
    print("=" * 50)
    print()
    
    # Test 1: Import TensorRT
    print("[1/5] Testing TensorRT import...")
    try:
        import tensorrt as trt
        print(f"✓ TensorRT version: {trt.__version__}")
    except ImportError as e:
        print(f"✗ Failed to import TensorRT: {e}")
        return False
    
    # Test 2: Create logger and builder
    print("\n[2/5] Testing TensorRT builder...")
    try:
        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        print("✓ TensorRT builder created successfully")
    except Exception as e:
        print(f"✗ Failed to create builder: {e}")
        return False
    
    # Test 3: Check ONNX parser
    print("\n[3/5] Testing ONNX parser...")
    try:
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        parser = trt.OnnxParser(network, logger)
        print("✓ ONNX parser available")
    except Exception as e:
        print(f"✗ ONNX parser not available: {e}")
        return False
    
    # Test 4: Check GPU
    print("\n[4/5] Testing GPU access...")
    try:
        import pycuda.driver as cuda
        import pycuda.autoinit
        device = cuda.Device(0)
        compute_capability = device.compute_capability()
        sm_version = compute_capability[0] * 10 + compute_capability[1]
        
        print(f"✓ GPU: {device.name()}")
        print(f"  Compute Capability: SM {compute_capability[0]}.{compute_capability[1]}")
        print(f"  Total Memory: {device.total_memory() / 1024**3:.2f} GB")
        
        if sm_version >= 75:
            print(f"  ✓ Meets SM 7.5+ requirement")
        else:
            print(f"  ✗ Does not meet SM 7.5+ requirement")
            return False
    except Exception as e:
        print(f"⚠ Could not test GPU (PyCUDA not available): {e}")
        print("  This is optional - TensorRT should still work")
    
    # Test 5: Check ONNX
    print("\n[5/5] Testing ONNX support...")
    try:
        import onnx
        print(f"✓ ONNX version: {onnx.__version__}")
    except ImportError:
        print("⚠ ONNX not installed (optional)")
    
    print("\n" + "=" * 50)
    print("✓ All critical tests passed!")
    print("=" * 50)
    return True

if __name__ == "__main__":
    success = verify_tensorrt()
    sys.exit(0 if success else 1)
EOF

chmod +x /tmp/verify_tensorrt.py

print_header "Installation Complete!"
print_info "Running verification tests..."
python3 /tmp/verify_tensorrt.py

print_info ""
print_info "Next steps:"
print_info "1. Read the full setup guide: cat TENSORRT_SETUP_GUIDE.md"
print_info "2. Try converting an ONNX model: trtexec --onnx=model.onnx --saveEngine=model.trt"
print_info "3. Check out samples in: samples/python/"
print_info ""
print_success "Happy optimizing with TensorRT!"
