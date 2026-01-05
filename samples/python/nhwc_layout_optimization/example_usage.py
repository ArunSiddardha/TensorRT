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
Example Usage of NHWC Layout Optimization

This script demonstrates various ways to use the NHWC layout optimization
tools for different scenarios.
"""

import tensorrt as trt
import numpy as np
from nhwc_algorithm_selector import NHWCAlgorithmSelector
from nhwc_builder_config import configure_builder_for_nhwc
from onnx_layout_manipulator import ONNXLayoutManipulator


def example_1_basic_algorithm_selector():
    """
    Example 1: Basic usage with algorithm selector only.
    
    This is the simplest approach - just add the algorithm selector
    to your existing TensorRT build pipeline.
    """
    print("\n" + "=" * 80)
    print("Example 1: Basic Algorithm Selector")
    print("=" * 80)
    
    # Create logger
    logger = trt.Logger(trt.Logger.INFO)
    
    # Create builder
    builder = trt.Builder(logger)
    
    # Create network (assuming you have an ONNX model)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    
    # Create config
    config = builder.create_builder_config()
    
    # Add NHWC algorithm selector
    selector = NHWCAlgorithmSelector(verbose=True, strict_nhwc=False)
    config.set_algorithm_selector(selector)
    
    # Set other config options
    config.set_flag(trt.BuilderFlag.FP16)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    
    print("✓ Algorithm selector configured")
    print("  Now parse your ONNX model and build the engine as usual")
    print("  The selector will automatically prefer NHWC tactics")


def example_2_full_pipeline():
    """
    Example 2: Full pipeline with all optimizations.
    
    This demonstrates using all available optimization techniques together
    for maximum NHWC enforcement.
    """
    print("\n" + "=" * 80)
    print("Example 2: Full Optimization Pipeline")
    print("=" * 80)
    
    # Step 1: Manipulate ONNX model
    print("\nStep 1: ONNX Manipulation")
    onnx_input = "model.onnx"
    onnx_output = "model_nhwc.onnx"
    
    # Note: This would actually run if you have a real ONNX file
    print(f"  Would manipulate {onnx_input} -> {onnx_output}")
    print("  Strategy: Insert NHWC transposes")
    
    # Step 2: Configure builder
    print("\nStep 2: Builder Configuration")
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    config = builder.create_builder_config()
    
    # Apply NHWC configuration
    configure_builder_for_nhwc(
        config,
        precision="fp16",
        workspace_size=8 << 30,
        enable_tactics_optimization=True
    )
    
    # Step 3: Add algorithm selector
    print("\nStep 3: Algorithm Selector")
    selector = NHWCAlgorithmSelector(verbose=True, strict_nhwc=False)
    config.set_algorithm_selector(selector)
    
    print("\n✓ Full pipeline configured")
    print("  This combination provides the strongest NHWC enforcement")


def example_3_quantized_model():
    """
    Example 3: NHWC optimization for quantized models.
    
    Shows how to handle INT8/FP8 quantized models with Q/DQ nodes.
    """
    print("\n" + "=" * 80)
    print("Example 3: Quantized Model Optimization")
    print("=" * 80)
    
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    config = builder.create_builder_config()
    
    # Configure for FP8 (Blackwell native)
    print("\nConfiguring for FP8 quantization (Blackwell optimized)")
    config.set_flag(trt.BuilderFlag.FP8)
    config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
    config.set_flag(trt.BuilderFlag.DIRECT_IO)
    
    # Add algorithm selector
    selector = NHWCAlgorithmSelector(verbose=True)
    config.set_algorithm_selector(selector)
    
    print("✓ Quantized model configuration complete")
    print("  FP8 on Blackwell has excellent NHWC support")
    print("  Q/DQ nodes should not interfere with layout selection")


def example_4_mixed_cnn_transformer():
    """
    Example 4: Specific configuration for mixed CNN-Transformer architectures.
    
    This is the exact use case from GitHub issue #4677.
    """
    print("\n" + "=" * 80)
    print("Example 4: Mixed CNN-Transformer Architecture")
    print("=" * 80)
    print("Architecture: RGB Input → CNN Backbone → BiFPN → Transformer → 3D Deconv")
    
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    config = builder.create_builder_config()
    
    # Optimal configuration for this architecture
    print("\nOptimal Configuration:")
    
    # 1. Use FP16 or FP8 for Blackwell
    config.set_flag(trt.BuilderFlag.FP16)
    print("  ✓ FP16 precision")
    
    # 2. Enable layout consistency flags
    config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
    config.set_flag(trt.BuilderFlag.DIRECT_IO)
    print("  ✓ Layout consistency flags")
    
    # 3. Large workspace for complex graphs
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)
    print("  ✓ 8GB workspace")
    
    # 4. Algorithm selector with timing awareness
    from nhwc_algorithm_selector import NHWCAlgorithmSelectorWithTiming
    selector = NHWCAlgorithmSelectorWithTiming(verbose=True)
    config.set_algorithm_selector(selector)
    print("  ✓ Timing-aware NHWC selector")
    
    # 5. Increase timing iterations for accuracy
    config.avg_timing_iterations = 8
    print("  ✓ 8 timing iterations")
    
    print("\n✓ Configuration optimized for mixed CNN-Transformer")
    print("  This should eliminate reformats between stages")


def example_5_debugging():
    """
    Example 5: Debugging NHWC optimization issues.
    
    Shows how to diagnose and fix NHWC optimization problems.
    """
    print("\n" + "=" * 80)
    print("Example 5: Debugging NHWC Optimization")
    print("=" * 80)
    
    print("\nDebugging Steps:")
    print("1. Build engine with verbose algorithm selector")
    print("2. Inspect engine with TensorRT inspector")
    print("3. Use validation script to check for reformats")
    print("4. Analyze layer-by-layer format selection")
    
    print("\nCommands:")
    print("  # Build with verbose output")
    print("  python complete_nhwc_pipeline.py --onnx model.onnx --output engine.trt --verbose")
    print()
    print("  # Validate engine")
    print("  python validate_nhwc.py --engine engine.trt")
    print()
    print("  # Use trtexec for detailed profiling")
    print("  trtexec --loadEngine=engine.trt --dumpLayerInfo --exportLayerInfo=layers.json")
    print("  python validate_nhwc.py --layer-info layers.json")
    
    print("\n✓ Use these tools to identify and fix NHWC issues")


def main():
    """Run all examples."""
    print("\n" + "=" * 80)
    print("NHWC Layout Optimization - Example Usage")
    print("=" * 80)
    print("\nThis script demonstrates various usage patterns for NHWC optimization.")
    print("Each example shows a different scenario and configuration.")
    
    # Run examples
    example_1_basic_algorithm_selector()
    example_2_full_pipeline()
    example_3_quantized_model()
    example_4_mixed_cnn_transformer()
    example_5_debugging()
    
    print("\n" + "=" * 80)
    print("Examples Complete")
    print("=" * 80)
    print("\nFor more information, see README.md")
    print("For the complete pipeline, use: python complete_nhwc_pipeline.py --help")
    print()


if __name__ == "__main__":
    main()
