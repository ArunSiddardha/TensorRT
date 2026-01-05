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

# Example: Docker-based deployment

set -e

echo "=========================================="
echo "Docker-based Multi-Modal Deployment"
echo "=========================================="

# Build Docker image
echo "Building Docker image..."
docker build -f ../docker/Dockerfile.multimodal -t trt-multimodal:latest ..

# Run deployment in container
echo ""
echo "Running deployment in container..."
docker run --rm --gpus all \
  -v $(pwd)/models:/models \
  -v $(pwd)/../configs:/workspace/configs \
  trt-multimodal:latest \
  trt-multimodal-deploy \
    --model black-forest-labs/FLUX.1-dev \
    --config /workspace/configs/flux_config.yaml \
    --output-dir /models \
    --enable-triton \
    --enable-fp16 \
    --verbose

echo ""
echo "=========================================="
echo "Docker Deployment Complete!"
echo "=========================================="
echo ""
echo "To start Triton Server with deployed models:"
echo "  docker-compose -f ../docker/docker-compose.yml up triton-server"
echo ""
echo "Or use the full stack:"
echo "  docker-compose -f ../docker/docker-compose.yml up"
echo "=========================================="
