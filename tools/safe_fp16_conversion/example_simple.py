#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""
Simple example demonstrating safe FP16 conversion.

This is a minimal example showing how to use the safe FP16 conversion tools.
"""

import os
import sys

# Example: Convert a ResNet50 model to safe FP16

def main():
    print("="*70)
    print("Safe FP16 Conversion - Simple Example")
    print("="*70)
    print()
    print("This example demonstrates converting an ONNX model to TensorRT FP16")
    print("while preserving FP32 precision for numerically sensitive operations.")
    print()
    
    # Check if model exists
    model_path = "resnet50.onnx"
    
    if not os.path.exists(model_path):
        print(f"Note: Example model '{model_path}' not found.")
        print()
        print("To use this example:")
        print("  1. Download or export your ONNX model")
        print("  2. Update 'model_path' variable in this script")
        print("  3. Run this script again")
        print()
        print("For now, here's what the workflow would look like:")
        print()
    
    print("Step 1: Analyze ONNX Model")
    print("-" * 70)
    print("Command:")
    print(f"  python analyze_onnx_model.py \\")
    print(f"      --model {model_path} \\")
    print(f"      --output precision_config.json \\")
    print(f"      --amp-mode balanced")
    print()
    print("This will:")
    print("  - Scan all operations in your model")
    print("  - Identify which should stay in FP32 (based on PyTorch AMP)")
    print("  - Generate precision_config.json with recommendations")
    print()
    
    print("Step 2: Build TensorRT Engine")
    print("-" * 70)
    print("Command:")
    print(f"  python build_safe_fp16_engine.py \\")
    print(f"      --model {model_path} \\")
    print(f"      --precision-config precision_config.json \\")
    print(f"      --output model_fp16_safe.engine")
    print()
    print("This will:")
    print("  - Parse your ONNX model")
    print("  - Apply precision constraints from config")
    print("  - Build optimized FP16 engine with safe FP32 operations")
    print()
    
    print("Step 3: Validate (Optional but Recommended)")
    print("-" * 70)
    print("Command:")
    print(f"  python validate_engine.py \\")
    print(f"      --fp32-model {model_path} \\")
    print(f"      --fp16-engine model_fp16_safe.engine \\")
    print(f"      --test-data test_input.npy")
    print()
    print("This will:")
    print("  - Compare FP16 engine outputs with FP32 baseline")
    print("  - Check for NaN/Inf values")
    print("  - Report accuracy metrics")
    print()
    
    print("Quick Workflow (All Steps at Once)")
    print("-" * 70)
    print("Command:")
    print(f"  python example_workflow.py \\")
    print(f"      --model {model_path} \\")
    print(f"      --amp-mode balanced")
    print()
    
    print("="*70)
    print("Understanding AMP Modes")
    print("="*70)
    print()
    print("Conservative Mode:")
    print("  - Keeps MORE layers in FP32")
    print("  - Safest option, best accuracy")
    print("  - Slower performance")
    print("  - Use when: Accuracy is critical")
    print()
    print("Balanced Mode (Recommended):")
    print("  - Follows PyTorch AMP defaults")
    print("  - Good balance of accuracy and speed")
    print("  - Use when: General purpose conversion")
    print()
    print("Aggressive Mode:")
    print("  - Converts MORE layers to FP16")
    print("  - Fastest performance")
    print("  - May have accuracy issues")
    print("  - Use when: Speed is critical, can tolerate accuracy loss")
    print()
    
    print("="*70)
    print("What Gets Kept in FP32?")
    print("="*70)
    print()
    print("Based on PyTorch AMP behavior, these operations stay in FP32:")
    print()
    print("✓ Normalization: BatchNorm, LayerNorm, InstanceNorm, GroupNorm")
    print("✓ Softmax and LogSoftmax")
    print("✓ Reductions: ReduceSum, ReduceMean, ReduceMax, etc.")
    print("✓ Math ops: Exp, Log, Sqrt, Pow, Reciprocal")
    print("✓ Loss functions: CrossEntropy, NLLLoss, MSE")
    print()
    print("These operations are safe for FP16:")
    print()
    print("✓ Convolutions and Linear layers")
    print("✓ Activations: ReLU, GELU, SiLU, etc.")
    print("✓ Pooling: MaxPool, AvgPool")
    print("✓ Element-wise: Add, Sub, Mul")
    print()
    
    print("="*70)
    print("Expected Results")
    print("="*70)
    print()
    print("After conversion, you should see:")
    print("  ✓ No NaN or Inf values in outputs")
    print("  ✓ <1% accuracy difference from FP32")
    print("  ✓ 1.5x - 3x speedup (GPU dependent)")
    print("  ✓ ~50% memory reduction")
    print()
    
    print("="*70)
    print("Troubleshooting")
    print("="*70)
    print()
    print("If you still get NaN/Inf after conversion:")
    print("  1. Try conservative mode: --amp-mode conservative")
    print("  2. Check validation output for problematic layers")
    print("  3. Manually add layers to precision_config.json")
    print()
    print("If performance doesn't improve:")
    print("  1. Check how many layers are in FP32 (in config)")
    print("  2. Try aggressive mode if accuracy allows")
    print("  3. Profile to identify bottlenecks")
    print()
    
    print("="*70)
    print("Next Steps")
    print("="*70)
    print()
    print("1. Prepare your ONNX model")
    print("2. Run: python example_workflow.py --model your_model.onnx")
    print("3. Test the generated engine in your application")
    print("4. Validate accuracy with your test data")
    print()
    print("For detailed documentation, see:")
    print("  - README.md: User guide")
    print("  - SOLUTION_GUIDE.md: Technical details")
    print("  - ISSUE_4662_SOLUTION.md: Issue summary")
    print()
    print("="*70)


if __name__ == "__main__":
    main()
