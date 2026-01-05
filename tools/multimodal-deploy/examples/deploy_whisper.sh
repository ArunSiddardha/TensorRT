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

# Example: Deploy Whisper Audio Model

set -e

echo "=========================================="
echo "Whisper Model Deployment"
echo "=========================================="

# Configuration
MODEL_NAME="openai/whisper-large-v3"
OUTPUT_DIR="./models/whisper"
CONFIG_FILE="../configs/whisper_config.yaml"

# Create output directory
mkdir -p ${OUTPUT_DIR}

# Deploy model
echo "Deploying Whisper model..."
trt-multimodal-deploy \
  --model ${MODEL_NAME} \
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
echo "  curl -X POST http://localhost:8000/v2/models/whisper-large-v3/infer"
echo "=========================================="
