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

# TensorRT Installation Script for Ubuntu 24.04
# This script addresses Issue #4593: Broken deb repo for Ubuntu 24.04 (trt 10.13.3.9-1+cuda12.9)
# 
# Usage: ./install_tensorrt_ubuntu2404.sh [VERSION] [CUDA_VERSION]
# Example: ./install_tensorrt_ubuntu2404.sh 10.13.3.9-1 12.9
#          ./install_tensorrt_ubuntu2404.sh 10.14.1.48-1 12.9

set -e

# Default versions
TRT_VERSION="${1:-10.14.1.48-1}"
CUDA_VERSION="${2:-12.9}"
FULL_VERSION="${TRT_VERSION}+cuda${CUDA_VERSION}"

echo "=========================================="
echo "TensorRT Installation Script for Ubuntu 24.04"
echo "=========================================="
echo "TensorRT Version: ${FULL_VERSION}"
echo "CUDA Version: ${CUDA_VERSION}"
echo ""

# Check if running on Ubuntu 24.04
if [ -f /etc/os-release ]; then
    . /etc/os-release
    if [ "$ID" != "ubuntu" ] || [ "$VERSION_ID" != "24.04" ]; then
        echo "Warning: This script is designed for Ubuntu 24.04"
        echo "Current OS: $ID $VERSION_ID"
        read -p "Continue anyway? (y/n) " -n 1 -r
        echo
        if [[ ! $REPLY =~ ^[Yy]$ ]]; then
            exit 1
        fi
    fi
fi

# Update package lists
echo "Updating package lists..."
sudo apt-get update

# Function to check if a package exists in the repository
package_exists() {
    apt-cache madison "$1" 2>/dev/null | grep -q "$2"
}

# List of core packages to install (excluding problematic ones)
CORE_PACKAGES=(
    "tensorrt=${FULL_VERSION}"
    "libnvinfer10=${FULL_VERSION}"
    "libnvinfer-dev=${FULL_VERSION}"
    "libnvinfer-plugin10=${FULL_VERSION}"
    "libnvinfer-plugin-dev=${FULL_VERSION}"
    "libnvinfer-lean10=${FULL_VERSION}"
    "libnvinfer-lean-dev=${FULL_VERSION}"
    "libnvinfer-dispatch10=${FULL_VERSION}"
    "libnvinfer-dispatch-dev=${FULL_VERSION}"
    "libnvinfer-vc-plugin10=${FULL_VERSION}"
    "libnvinfer-vc-plugin-dev=${FULL_VERSION}"
    "libnvonnxparsers10=${FULL_VERSION}"
    "libnvonnxparsers-dev=${FULL_VERSION}"
    "python3-libnvinfer=${FULL_VERSION}"
    "python3-libnvinfer-dev=${FULL_VERSION}"
    "python3-libnvinfer-lean=${FULL_VERSION}"
    "python3-libnvinfer-dispatch=${FULL_VERSION}"
)

# Optional packages (may not exist in all versions)
OPTIONAL_PACKAGES=(
    "libnvinfer-bin=${FULL_VERSION}"
    "libnvinfer-headers-dev=${FULL_VERSION}"
    "libnvinfer-headers-plugin-dev=${FULL_VERSION}"
)

# Packages to EXCLUDE (known to be missing in 10.13.3.9-1+cuda12.9)
EXCLUDED_PACKAGES=(
    "libnvinfer-doc"
    "libnvinfer-lean-dev-cross-amd64"
    "libnvinfer-dev-cross-amd64"
    "libnvonnxparsers-dev-cross-amd64"
    "libnvinfer-dispatch-dev-cross-amd64"
    "libnvinfer-plugin-dev-cross-amd64"
    "libnvinfer-vc-plugin-dev-cross-amd64"
)

echo ""
echo "Checking package availability..."
INSTALL_PACKAGES=()

# Check core packages
for pkg in "${CORE_PACKAGES[@]}"; do
    pkg_name=$(echo "$pkg" | cut -d'=' -f1)
    if package_exists "$pkg_name" "$FULL_VERSION"; then
        INSTALL_PACKAGES+=("$pkg")
        echo "  ✓ $pkg_name"
    else
        echo "  ✗ $pkg_name (not available)"
    fi
done

# Check optional packages
for pkg in "${OPTIONAL_PACKAGES[@]}"; do
    pkg_name=$(echo "$pkg" | cut -d'=' -f1)
    if package_exists "$pkg_name" "$FULL_VERSION"; then
        INSTALL_PACKAGES+=("$pkg")
        echo "  ✓ $pkg_name (optional)"
    else
        echo "  - $pkg_name (optional, not available)"
    fi
done

# Show excluded packages
echo ""
echo "Excluded packages (known to be missing):"
for pkg in "${EXCLUDED_PACKAGES[@]}"; do
    echo "  - $pkg"
done

if [ ${#INSTALL_PACKAGES[@]} -eq 0 ]; then
    echo ""
    echo "Error: No packages available for version ${FULL_VERSION}"
    echo "Please check:"
    echo "  1. The version number is correct"
    echo "  2. The NVIDIA repository is properly configured"
    echo "  3. apt-get update has been run"
    exit 1
fi

echo ""
echo "Installing ${#INSTALL_PACKAGES[@]} packages..."
echo ""

# Install packages
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y --allow-downgrades "${INSTALL_PACKAGES[@]}"

echo ""
echo "=========================================="
echo "Installation complete!"
echo "=========================================="
echo ""

# Verify installation
echo "Verifying installation..."
if dpkg -l | grep -q tensorrt; then
    echo "  ✓ TensorRT packages installed"
    dpkg -l | grep -E "tensorrt|libnvinfer" | awk '{print "    " $2 " " $3}'
else
    echo "  ✗ TensorRT installation verification failed"
    exit 1
fi

# Check Python bindings
if python3 -c "import tensorrt" 2>/dev/null; then
    TRT_PY_VERSION=$(python3 -c "import tensorrt; print(tensorrt.__version__)" 2>/dev/null)
    echo "  ✓ Python bindings working (version: ${TRT_PY_VERSION})"
else
    echo "  ⚠ Python bindings not available or not working"
    echo "    You may need to install via pip: pip install tensorrt"
fi

echo ""
echo "Installation successful!"
echo ""
echo "Note: The following packages were excluded due to repository issues:"
echo "  - libnvinfer-doc (documentation)"
echo "  - *-cross-amd64 packages (cross-compilation tools)"
echo ""
echo "For more information, see: documents/UBUNTU_24.04_INSTALLATION_GUIDE.md"
