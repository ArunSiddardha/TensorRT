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

# Verification script for TensorRT Multi-Modal Deploy installation

set -e

echo "=========================================="
echo "TensorRT Multi-Modal Deploy"
echo "Installation Verification"
echo "=========================================="
echo ""

# Check directory structure
echo "Checking directory structure..."
if [ -d "multimodal_deploy" ]; then
    echo "  ✓ multimodal_deploy/ directory exists"
else
    echo "  ✗ multimodal_deploy/ directory not found"
    exit 1
fi

if [ -d "docker" ]; then
    echo "  ✓ docker/ directory exists"
else
    echo "  ✗ docker/ directory not found"
    exit 1
fi

if [ -d "configs" ]; then
    echo "  ✓ configs/ directory exists"
else
    echo "  ✗ configs/ directory not found"
    exit 1
fi

if [ -d "examples" ]; then
    echo "  ✓ examples/ directory exists"
else
    echo "  ✗ examples/ directory not found"
    exit 1
fi

echo ""

# Check core files
echo "Checking core files..."
files=(
    "setup.py"
    "requirements.txt"
    "README.md"
    "multimodal_deploy/__init__.py"
    "multimodal_deploy/cli.py"
    "multimodal_deploy/model_loader.py"
    "multimodal_deploy/onnx_exporter.py"
    "multimodal_deploy/trt_builder.py"
    "multimodal_deploy/triton_config.py"
    "multimodal_deploy/validator.py"
    "multimodal_deploy/utils.py"
)

for file in "${files[@]}"; do
    if [ -f "$file" ]; then
        echo "  ✓ $file"
    else
        echo "  ✗ $file not found"
        exit 1
    fi
done

echo ""

# Check Docker files
echo "Checking Docker files..."
docker_files=(
    "docker/Dockerfile.multimodal"
    "docker/docker-compose.yml"
)

for file in "${docker_files[@]}"; do
    if [ -f "$file" ]; then
        echo "  ✓ $file"
    else
        echo "  ✗ $file not found"
        exit 1
    fi
done

echo ""

# Check configuration files
echo "Checking configuration files..."
config_files=(
    "configs/flux_config.yaml"
    "configs/qwen_vl_config.yaml"
    "configs/whisper_config.yaml"
)

for file in "${config_files[@]}"; do
    if [ -f "$file" ]; then
        echo "  ✓ $file"
    else
        echo "  ✗ $file not found"
        exit 1
    fi
done

echo ""

# Check example scripts
echo "Checking example scripts..."
example_files=(
    "examples/deploy_flux.sh"
    "examples/deploy_qwen_vl.sh"
    "examples/deploy_whisper.sh"
    "examples/docker_deploy.sh"
)

for file in "${example_files[@]}"; do
    if [ -f "$file" ] && [ -x "$file" ]; then
        echo "  ✓ $file (executable)"
    elif [ -f "$file" ]; then
        echo "  ⚠ $file (not executable)"
    else
        echo "  ✗ $file not found"
        exit 1
    fi
done

echo ""

# Check documentation
echo "Checking documentation..."
doc_files=(
    "README.md"
    "DEPLOYMENT_GUIDE.md"
    "ARCHITECTURE.md"
    "RELEASE_NOTES.md"
    "IMPLEMENTATION_SUMMARY.md"
)

for file in "${doc_files[@]}"; do
    if [ -f "$file" ]; then
        lines=$(wc -l < "$file")
        echo "  ✓ $file ($lines lines)"
    else
        echo "  ✗ $file not found"
        exit 1
    fi
done

echo ""

# Count files
echo "File statistics:"
py_files=$(find . -name "*.py" | wc -l)
yaml_files=$(find . -name "*.yaml" -o -name "*.yml" | wc -l)
sh_files=$(find . -name "*.sh" | wc -l)
md_files=$(find . -name "*.md" | wc -l)

echo "  Python files: $py_files"
echo "  YAML files: $yaml_files"
echo "  Shell scripts: $sh_files"
echo "  Markdown files: $md_files"

echo ""
echo "=========================================="
echo "✓ Installation verification complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "  1. Install the package: pip install -e ."
echo "  2. Run tests: python tests/test_installation.py"
echo "  3. Try an example: ./examples/deploy_flux.sh"
echo "  4. Read the guide: cat DEPLOYMENT_GUIDE.md"
echo ""
