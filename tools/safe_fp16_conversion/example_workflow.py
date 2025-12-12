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
Complete example workflow for safe FP16 conversion.

This script demonstrates the end-to-end process of converting an ONNX model
to a safe FP16 TensorRT engine.
"""

import argparse
import os
import sys
import subprocess
import numpy as np


def run_command(cmd, description):
    """Run a shell command and handle errors."""
    print(f"\n{'='*70}")
    print(f"Step: {description}")
    print(f"{'='*70}")
    print(f"Command: {' '.join(cmd)}\n")
    
    result = subprocess.run(cmd, capture_output=False, text=True)
    
    if result.returncode != 0:
        print(f"\n❌ Error: {description} failed")
        sys.exit(1)
    
    print(f"\n✓ {description} completed successfully")
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Complete workflow for safe FP16 conversion",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
This script automates the complete workflow:
  1. Analyze ONNX model
  2. Generate precision configuration
  3. Build TensorRT FP16 engine with safe precision settings
  
Example:
  python example_workflow.py --model model.onnx --amp-mode balanced
        """
    )
    
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to ONNX model file"
    )
    
    parser.add_argument(
        "--amp-mode",
        type=str,
        choices=["conservative", "balanced", "aggressive"],
        default="balanced",
        help="AMP mode for precision analysis"
    )
    
    parser.add_argument(
        "--workspace",
        type=int,
        default=4096,
        help="TensorRT workspace size in MB"
    )
    
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./output",
        help="Output directory for generated files"
    )
    
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose output"
    )
    
    args = parser.parse_args()
    
    # Validate model exists
    if not os.path.exists(args.model):
        print(f"Error: Model file not found: {args.model}")
        sys.exit(1)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Define output paths
    model_name = os.path.splitext(os.path.basename(args.model))[0]
    config_path = os.path.join(args.output_dir, f"{model_name}_precision_config.json")
    engine_path = os.path.join(args.output_dir, f"{model_name}_fp16_safe.engine")
    
    print("="*70)
    print("Safe FP16 Conversion - Complete Workflow")
    print("="*70)
    print(f"\nModel: {args.model}")
    print(f"AMP Mode: {args.amp_mode}")
    print(f"Output Directory: {args.output_dir}")
    print(f"Workspace: {args.workspace} MB")
    
    # Step 1: Analyze ONNX model
    analyze_cmd = [
        "python",
        "analyze_onnx_model.py",
        "--model", args.model,
        "--output", config_path,
        "--amp-mode", args.amp_mode,
    ]
    if args.verbose:
        analyze_cmd.append("--verbose")
    
    run_command(analyze_cmd, "Analyzing ONNX model")
    
    # Step 2: Build TensorRT engine
    build_cmd = [
        "python",
        "build_safe_fp16_engine.py",
        "--model", args.model,
        "--precision-config", config_path,
        "--output", engine_path,
        "--workspace", str(args.workspace),
    ]
    if args.verbose:
        build_cmd.append("--verbose")
    
    run_command(build_cmd, "Building TensorRT FP16 engine")
    
    # Summary
    print("\n" + "="*70)
    print("Workflow Complete!")
    print("="*70)
    print(f"\nGenerated files:")
    print(f"  1. Precision config: {config_path}")
    print(f"  2. TensorRT engine: {engine_path}")
    
    print(f"\nNext steps:")
    print(f"  1. Review precision configuration: {config_path}")
    print(f"  2. Test the engine with your inference code")
    print(f"  3. Validate outputs against FP32 baseline")
    print(f"  4. If accuracy issues persist, try 'conservative' mode or manual tuning")
    
    print(f"\nTo use the engine in your application:")
    print(f"  import tensorrt as trt")
    print(f"  runtime = trt.Runtime(trt.Logger())")
    print(f"  with open('{engine_path}', 'rb') as f:")
    print(f"      engine = runtime.deserialize_cuda_engine(f.read())")


if __name__ == "__main__":
    main()
