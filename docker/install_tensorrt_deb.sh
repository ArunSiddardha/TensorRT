#!/bin/bash
#
# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

# TensorRT Debian Package Installation Helper Script
# This script helps install TensorRT on Ubuntu systems using the correct package names
# to avoid issues with non-existent cross-compilation packages.

set -e

# Default values
TRT_VERSION=""
CUDA_VERSION="12.9"
INSTALL_PYTHON="yes"
INSTALL_SAMPLES="no"
DRY_RUN="no"

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print colored messages
print_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Function to display usage
usage() {
    cat << EOF
Usage: $0 [OPTIONS]

Install TensorRT Debian packages on Ubuntu systems.

OPTIONS:
    -v, --version VERSION       TensorRT version (e.g., 10.13.3.9-1)
    -c, --cuda VERSION          CUDA version (default: 12.9)
    -p, --python yes|no         Install Python bindings (default: yes)
    -s, --samples yes|no        Install samples (default: no)
    -d, --dry-run               Show commands without executing
    -h, --help                  Display this help message

EXAMPLES:
    # Install TensorRT 10.13.3.9 with CUDA 12.9 and Python support
    $0 --version 10.13.3.9-1 --cuda 12.9

    # Install without Python bindings
    $0 --version 10.13.3.9-1 --cuda 12.9 --python no

    # Dry run to see what would be installed
    $0 --version 10.13.3.9-1 --cuda 12.9 --dry-run

NOTES:
    - This script requires sudo privileges
    - CUDA and cuDNN should be installed before running this script
    - For more information, see documents/UBUNTU_INSTALLATION_GUIDE.md

EOF
    exit 1
}

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -v|--version)
            TRT_VERSION="$2"
            shift 2
            ;;
        -c|--cuda)
            CUDA_VERSION="$2"
            shift 2
            ;;
        -p|--python)
            INSTALL_PYTHON="$2"
            shift 2
            ;;
        -s|--samples)
            INSTALL_SAMPLES="$2"
            shift 2
            ;;
        -d|--dry-run)
            DRY_RUN="yes"
            shift
            ;;
        -h|--help)
            usage
            ;;
        *)
            print_error "Unknown option: $1"
            usage
            ;;
    esac
done

# Validate required parameters
if [ -z "$TRT_VERSION" ]; then
    print_error "TensorRT version is required"
    usage
fi

# Construct full version string
FULL_VERSION="${TRT_VERSION}+cuda${CUDA_VERSION}"

print_info "TensorRT Installation Configuration:"
echo "  TensorRT Version: ${TRT_VERSION}"
echo "  CUDA Version: ${CUDA_VERSION}"
echo "  Full Version String: ${FULL_VERSION}"
echo "  Install Python: ${INSTALL_PYTHON}"
echo "  Install Samples: ${INSTALL_SAMPLES}"
echo "  Dry Run: ${DRY_RUN}"
echo ""

# Check if running as root or with sudo
if [ "$DRY_RUN" != "yes" ] && [ "$EUID" -ne 0 ]; then
    print_error "This script must be run with sudo privileges"
    exit 1
fi

# Function to execute or print command
run_cmd() {
    if [ "$DRY_RUN" = "yes" ]; then
        echo "[DRY RUN] $@"
    else
        print_info "Executing: $@"
        eval "$@"
    fi
}

# Core TensorRT packages (always installed)
CORE_PACKAGES=(
    "libnvinfer10=${FULL_VERSION}"
    "libnvinfer-headers-dev=${FULL_VERSION}"
    "libnvinfer-dev=${FULL_VERSION}"
    "libnvinfer-lean10=${FULL_VERSION}"
    "libnvinfer-lean-dev=${FULL_VERSION}"
    "libnvinfer-dispatch10=${FULL_VERSION}"
    "libnvinfer-dispatch-dev=${FULL_VERSION}"
    "libnvinfer-plugin10=${FULL_VERSION}"
    "libnvinfer-plugin-dev=${FULL_VERSION}"
    "libnvinfer-vc-plugin10=${FULL_VERSION}"
    "libnvinfer-vc-plugin-dev=${FULL_VERSION}"
    "libnvonnxparsers10=${FULL_VERSION}"
    "libnvonnxparsers-dev=${FULL_VERSION}"
)

# Python packages
PYTHON_PACKAGES=(
    "python3-libnvinfer=${FULL_VERSION}"
    "python3-libnvinfer-lean=${FULL_VERSION}"
    "python3-libnvinfer-dispatch=${FULL_VERSION}"
)

# Sample packages
SAMPLE_PACKAGES=(
    "libnvinfer-samples=${FULL_VERSION}"
    "libnvinfer-bin=${FULL_VERSION}"
)

# Build package list
PACKAGES=("${CORE_PACKAGES[@]}")

if [ "$INSTALL_PYTHON" = "yes" ]; then
    PACKAGES+=("${PYTHON_PACKAGES[@]}")
fi

if [ "$INSTALL_SAMPLES" = "yes" ]; then
    PACKAGES+=("${SAMPLE_PACKAGES[@]}")
fi

# Update package lists
print_info "Updating package lists..."
run_cmd "apt-get update"

# Check if packages are available
if [ "$DRY_RUN" != "yes" ]; then
    print_info "Checking package availability..."
    MISSING_PACKAGES=()
    for pkg in "${PACKAGES[@]}"; do
        PKG_NAME=$(echo "$pkg" | cut -d'=' -f1)
        if ! apt-cache show "$PKG_NAME" &> /dev/null; then
            MISSING_PACKAGES+=("$PKG_NAME")
        fi
    done
    
    if [ ${#MISSING_PACKAGES[@]} -gt 0 ]; then
        print_warning "The following packages are not available in the repository:"
        for pkg in "${MISSING_PACKAGES[@]}"; do
            echo "  - $pkg"
        done
        print_warning "Installation will continue with available packages only."
        echo ""
    fi
fi

# Install packages
print_info "Installing TensorRT packages..."
INSTALL_CMD="DEBIAN_FRONTEND=noninteractive apt-get install -y --allow-downgrades"

for pkg in "${PACKAGES[@]}"; do
    INSTALL_CMD="$INSTALL_CMD $pkg"
done

run_cmd "$INSTALL_CMD"

if [ "$DRY_RUN" != "yes" ]; then
    print_info "Installation completed successfully!"
    echo ""
    print_info "Verifying installation..."
    
    # Verify installation
    if dpkg -l | grep -q "libnvinfer10"; then
        print_info "✓ TensorRT core libraries installed"
    else
        print_error "✗ TensorRT core libraries not found"
    fi
    
    if [ "$INSTALL_PYTHON" = "yes" ]; then
        if dpkg -l | grep -q "python3-libnvinfer"; then
            print_info "✓ Python bindings installed"
        else
            print_warning "✗ Python bindings not found"
        fi
    fi
    
    echo ""
    print_info "To verify Python installation, run:"
    echo "  python3 -c 'import tensorrt as trt; print(trt.__version__)'"
    echo ""
    print_info "For more information, see: documents/UBUNTU_INSTALLATION_GUIDE.md"
else
    echo ""
    print_info "Dry run completed. No packages were installed."
    print_info "Remove --dry-run flag to perform actual installation."
fi
