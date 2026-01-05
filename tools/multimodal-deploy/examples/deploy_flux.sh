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

# Example: Deploy FLUX.1 Diffusion Model

set -e

echo "=========================================="
echo "FLUX.1 Model Deployment"
echo "=========================================="

# Configuration
MODEL_NAME="black-forest-labs/FLUX.1-dev"
MODEL_REVISION="357b94aee9d50ec88e5e6dd9550fd7f957cb1baa"
OUTPUT_DIR="./models/flux"
CONFIG_FILE="../configs/flux_config.yaml"

# Create output directory
mkdir -p ${OUTPUT_DIR}

# Deploy model
echo "Deploying FLUX.1 model..."
trt-multimodal-deploy \
  --model ${MODEL_NAME} \
  --revision ${MODEL_REVISION} \
  --config ${CONFIG_FILE} \
  --output-dir ${OUTPUT_DIR} \
  --enable-triton \
  --enable-fp16 \
  --auto-profiles \
  --validate \
  --verbose

echo ""
echo "=========================================="
echo "Deployment Complete!"
echo "=========================================="
echo "Model artifacts saved to: ${OUTPUT_DIR}"
echo ""
echo "To start Triton Server:"
echo "  tritonserver --model-repository=${OUTPUT_DIR}/triton_models"
echo ""
echo "To test the deployment:"
echo "  curl -X POST http://localhost:8000/v2/models/flux-1-dev/infer"
echo "=========================================="
