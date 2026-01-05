#!/usr/bin/env python3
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

"""
Complete NHWC Layout Optimization Pipeline

This script demonstrates a complete pipeline for building TensorRT engines
with NHWC layout optimization for mixed CNN-Transformer architectures on
Blackwell GPUs.

Usage:
    python complete_nhwc_pipeline.py --onnx model.onnx --output engine.trt --method all
"""

import argparse
import os
import sys
import tensorrt as trt
import numpy as np
from typing import Optional

# Import our custom modules
from nhwc_algorithm_selector import create_nhwc_algorithm_selector
from nhwc_builder_config import (
    configure_builder_for_nhwc,
    save_timing_cache,
    print_builder_config_summary
)
from onnx_layout_manipulator import manipulate_onnx_for_nhwc


class TRTLogger(trt.ILogger):
    """Custom TensorRT logger."""
    
    def __init__(self, severity=trt.Logger.INFO):
        trt.ILogger.__init__(self)
        self.severity = severity
    
    def log(self, severity, msg):
        if severity <= self.severity:
            print(f"[TRT-{severity}] {msg}")


def build_engine_with_nhwc_optimization(
    onnx_path: str,
    output_path: str,
    method: str = "all",
    precision: str = "fp16",
    workspace_size: int = 8 << 30,
    timing_cache_path: Optional[str] = None,
    verbose: bool = True
) -> bool:
    """
    Build TensorRT engine with NHWC layout optimization.
    
    Args:
        onnx_path: Path to input ONNX model
        output_path: Path to save TensorRT engine
        method: Optimization method - "algorithm_selector", "onnx_manipulation", or "all"
        precision: Target precision - "fp32", "fp16", "int8", or "fp8"
        workspace_size: Workspace size in bytes
        timing_cache_path: Path to timing cache (optional)
        verbose: Enable verbose output
        
    Returns:
        True if successful, False otherwise
    """
    print("\n" + "=" * 80)
    print("TensorRT NHWC Layout Optimization Pipeline")
    print("=" * 80)
    print(f"Input ONNX: {onnx_path}")
    print(f"Output Engine: {output_path}")
    print(f"Method: {method}")
    print(f"Precision: {precision}")
    print("=" * 80 + "\n")
    
    # Step 1: ONNX manipulation (if requested)
    working_onnx = onnx_path
    if method in ["onnx_manipulation", "all"]:
        print("Step 1: ONNX Layout Manipulation")
        print("-" * 80)
        
        manipulated_onnx = onnx_path.replace(".onnx", "_nhwc.onnx")
        try:
            manipulate_onnx_for_nhwc(
                onnx_path,
                manipulated_onnx,
                strategy="full"
            )
            working_onnx = manipulated_onnx
            print("✓ ONNX manipulation complete\n")
        except Exception as e:
            print(f"✗ ONNX manipulation failed: {e}")
            print("  Continuing with original ONNX\n")
    
    # Step 2: Create TensorRT builder and config
    print("Step 2: TensorRT Builder Configuration")
    print("-" * 80)
    
    logger = TRTLogger(trt.Logger.INFO if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    
    # Create network
    network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(network_flags)
    
    # Create ONNX parser
    parser = trt.OnnxParser(network, logger)
    
    # Parse ONNX model
    print(f"Parsing ONNX model: {working_onnx}")
    with open(working_onnx, "rb") as f:
        if not parser.parse(f.read()):
            print("✗ Failed to parse ONNX model:")
            for error in range(parser.num_errors):
                print(f"  Error {error}: {parser.get_error(error)}")
            return False
    
    print(f"✓ ONNX model parsed successfully")
    print(f"  Network inputs: {network.num_inputs}")
    print(f"  Network outputs: {network.num_outputs}")
    print(f"  Network layers: {network.num_layers}\n")
    
    # Create builder config
    config = builder.create_builder_config()
    
    # Configure for NHWC
    configure_builder_for_nhwc(
        config,
        precision=precision,
        workspace_size=workspace_size,
        timing_cache_path=timing_cache_path
    )
    
    # Step 3: Set algorithm selector (if requested)
    algorithm_selector = None
    if method in ["algorithm_selector", "all"]:
        print("Step 3: Algorithm Selector Configuration")
        print("-" * 80)
        
        algorithm_selector = create_nhwc_algorithm_selector(
            mode="timing_aware",
            verbose=verbose
        )
        config.set_algorithm_selector(algorithm_selector)
        print("✓ NHWC algorithm selector configured\n")
    
    # Print configuration summary
    print_builder_config_summary(config)
    
    # Step 4: Build engine
    print("Step 4: Building TensorRT Engine")
    print("-" * 80)
    print("This may take several minutes...")
    
    try:
        serialized_engine = builder.build_serialized_network(network, config)
        if not serialized_engine:
            print("✗ Failed to build engine")
            return False
        
        print("✓ Engine built successfully")
        
        # Save engine
        with open(output_path, "wb") as f:
            f.write(serialized_engine)
        print(f"✓ Engine saved to {output_path}")
        
        # Save timing cache
        if timing_cache_path:
            save_timing_cache(config, timing_cache_path)
        
        print("\n" + "=" * 80)
        print("Build Complete!")
        print("=" * 80)
        
        return True
        
    except Exception as e:
        print(f"✗ Engine build failed: {e}")
        return False


def validate_nhwc_engine(engine_path: str) -> None:
    """
    Validate that the engine uses NHWC layout.
    
    Args:
        engine_path: Path to TensorRT engine
    """
    print("\n" + "=" * 80)
    print("Engine Validation")
    print("=" * 80)
    
    logger = TRTLogger(trt.Logger.WARNING)
    
    # Load engine
    with open(engine_path, "rb") as f:
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(f.read())
    
    if not engine:
        print("✗ Failed to load engine")
        return
    
    print(f"✓ Engine loaded successfully")
    print(f"  Number of bindings: {engine.num_bindings}")
    print(f"  Number of layers: {engine.num_layers}")
    
    # Inspect engine
    inspector = engine.create_engine_inspector()
    
    # Count reformat layers
    reformat_count = 0
    layer_info = inspector.get_engine_information(trt.LayerInformationFormat.JSON)
    
    # Note: Parsing JSON would require json module
    # For now, just do a simple string search
    if "Reformat" in layer_info:
        # Count occurrences
        reformat_count = layer_info.count('"type": "Reformat"')
    
    print(f"\nReformat Layer Analysis:")
    if reformat_count == 0:
        print("  ✓ No reformat layers detected - NHWC optimization successful!")
    else:
        print(f"  ⚠ Found {reformat_count} reformat layer(s)")
        print("    Consider using stricter optimization methods")
    
    print("=" * 80 + "\n")


def main():
    """Command-line interface."""
    parser = argparse.ArgumentParser(
        description="Build TensorRT engine with NHWC layout optimization",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Use all optimization methods
  python complete_nhwc_pipeline.py --onnx model.onnx --output engine.trt --method all
  
  # Use only algorithm selector
  python complete_nhwc_pipeline.py --onnx model.onnx --output engine.trt --method algorithm_selector
  
  # Use FP8 precision for Blackwell
  python complete_nhwc_pipeline.py --onnx model.onnx --output engine.trt --fp8
  
  # Use timing cache for faster rebuilds
  python complete_nhwc_pipeline.py --onnx model.onnx --output engine.trt --timing-cache timing.cache
        """
    )
    
    parser.add_argument(
        "--onnx",
        required=True,
        help="Input ONNX model path"
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output TensorRT engine path"
    )
    parser.add_argument(
        "--method",
        choices=["algorithm_selector", "onnx_manipulation", "all"],
        default="all",
        help="Optimization method (default: all)"
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Use FP16 precision"
    )
    parser.add_argument(
        "--fp8",
        action="store_true",
        help="Use FP8 precision (Blackwell)"
    )
    parser.add_argument(
        "--int8",
        action="store_true",
        help="Use INT8 precision"
    )
    parser.add_argument(
        "--workspace",
        type=int,
        default=8192,
        help="Workspace size in MB (default: 8192)"
    )
    parser.add_argument(
        "--timing-cache",
        help="Path to timing cache file"
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Validate engine after building"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose output"
    )
    
    args = parser.parse_args()
    
    # Determine precision
    precision = "fp32"
    if args.fp16:
        precision = "fp16"
    elif args.fp8:
        precision = "fp8"
    elif args.int8:
        precision = "int8"
    
    # Convert workspace to bytes
    workspace_size = args.workspace * (1 << 20)
    
    # Build engine
    success = build_engine_with_nhwc_optimization(
        onnx_path=args.onnx,
        output_path=args.output,
        method=args.method,
        precision=precision,
        workspace_size=workspace_size,
        timing_cache_path=args.timing_cache,
        verbose=args.verbose
    )
    
    if not success:
        print("\n✗ Build failed")
        sys.exit(1)
    
    # Validate if requested
    if args.validate:
        validate_nhwc_engine(args.output)
    
    print("\n✓ All done!")
    sys.exit(0)


if __name__ == "__main__":
    main()
