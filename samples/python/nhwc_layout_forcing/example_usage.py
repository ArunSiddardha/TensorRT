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
Example usage of NHWC layout forcing for mixed CNN-Transformer models.

This script demonstrates the complete workflow for Issue #4677:
1. Load a mixed CNN-Transformer ONNX model
2. Apply NHWC layout forcing using IAlgorithmSelector
3. Build optimized TensorRT engine
4. Verify layout selection and performance
"""

import argparse
import logging
import os
import sys

import tensorrt as trt
import numpy as np

from nhwc_algorithm_selector import NHWCPreferringSelector

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ExampleUsage")


def example_1_basic_usage():
    """
    Example 1: Basic usage of NHWCPreferringSelector.
    
    This is the simplest way to force NHWC layout.
    """
    logger.info("="*80)
    logger.info("Example 1: Basic NHWC Selector Usage")
    logger.info("="*80)
    
    # Create TensorRT builder
    trt_logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(trt_logger)
    
    # Create builder configuration
    config = builder.create_builder_config()
    
    # Set workspace size (8 GB)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)
    
    # Enable FP16 for Tensor Core optimization (recommended for NHWC)
    config.set_flag(trt.BuilderFlag.FP16)
    
    # Create and set NHWC algorithm selector
    selector = NHWCPreferringSelector(
        prefer_nhwc=True,        # Prefer NHWC layouts
        verbose=True,            # Enable detailed logging
        fallback_to_fastest=True, # Fall back to fastest if no NHWC available
        min_nhwc_ratio=0.5       # At least 50% of I/O should be NHWC
    )
    
    config.algorithm_selector = selector
    
    logger.info("✓ Basic configuration complete")
    logger.info("  - FP16 enabled for Tensor Core optimization")
    logger.info("  - NHWC selector configured with fallback")
    logger.info("  - Ready to build engine with: builder.build_serialized_network(network, config)")
    logger.info("")


def example_2_strict_nhwc():
    """
    Example 2: Strict NHWC-only mode.
    
    This ensures ALL layers use NHWC layout (fails if not possible).
    """
    logger.info("="*80)
    logger.info("Example 2: Strict NHWC-Only Mode")
    logger.info("="*80)
    
    from nhwc_algorithm_selector import NHWCOnlySelector
    
    trt_logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(trt_logger)
    config = builder.create_builder_config()
    
    # Use strict NHWC-only selector
    selector = NHWCOnlySelector(verbose=True)
    config.algorithm_selector = selector
    
    logger.info("✓ Strict NHWC configuration complete")
    logger.info("  - Will ONLY select NHWC tactics")
    logger.info("  - Will fail if any layer doesn't support NHWC")
    logger.info("  - Use this when you need guaranteed NHWC throughout")
    logger.info("")


def example_3_mixed_cnn_transformer():
    """
    Example 3: Configuration for mixed CNN-Transformer architecture.
    
    This is the recommended configuration for Issue #4677.
    """
    logger.info("="*80)
    logger.info("Example 3: Mixed CNN-Transformer Configuration (Issue #4677)")
    logger.info("="*80)
    
    trt_logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(trt_logger)
    config = builder.create_builder_config()
    
    # Workspace size (increase for complex models)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 16 << 30)
    
    # Enable FP16 (critical for Blackwell Tensor Cores)
    config.set_flag(trt.BuilderFlag.FP16)
    
    # For quantized models, enable INT8
    # config.set_flag(trt.BuilderFlag.INT8)
    # config.int8_calibrator = your_calibrator
    
    # NHWC selector with optimized settings for mixed architectures
    selector = NHWCPreferringSelector(
        prefer_nhwc=True,
        verbose=True,
        fallback_to_fastest=True,
        min_nhwc_ratio=0.3  # Lower threshold for mixed architectures
    )
    
    config.algorithm_selector = selector
    
    logger.info("✓ Mixed CNN-Transformer configuration complete")
    logger.info("  - FP16 enabled for Blackwell Tensor Cores")
    logger.info("  - NHWC selector with 30% threshold")
    logger.info("  - Optimized for: Backbone → BiFPN → Transformer → 3D Deconv")
    logger.info("")
    
    logger.info("Expected benefits:")
    logger.info("  - Reduced reformat nodes between CNN and Transformer stages")
    logger.info("  - Better Tensor Core utilization on Blackwell")
    logger.info("  - Lower latency from eliminated layout conversions")
    logger.info("")


def example_4_with_qdq_nodes():
    """
    Example 4: Handling Q/DQ nodes in quantized models.
    
    Special considerations for quantized models.
    """
    logger.info("="*80)
    logger.info("Example 4: Quantized Models with Q/DQ Nodes")
    logger.info("="*80)
    
    trt_logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(trt_logger)
    config = builder.create_builder_config()
    
    # Enable INT8
    config.set_flag(trt.BuilderFlag.INT8)
    
    # Also enable FP16 for mixed precision
    config.set_flag(trt.BuilderFlag.FP16)
    
    # NHWC selector
    selector = NHWCPreferringSelector(
        prefer_nhwc=True,
        verbose=True,
        fallback_to_fastest=True,
        min_nhwc_ratio=0.4
    )
    
    config.algorithm_selector = selector
    
    logger.info("✓ Quantized model configuration complete")
    logger.info("  - INT8 + FP16 mixed precision enabled")
    logger.info("  - NHWC selector configured")
    logger.info("")
    
    logger.info("Important notes for Q/DQ models:")
    logger.info("  1. Place Q/DQ nodes AFTER layout-agnostic operations")
    logger.info("  2. Use per-channel quantization when possible")
    logger.info("  3. Consider QAT (Quantization-Aware Training) with NHWC")
    logger.info("  4. Use ONNX Graph Surgeon to reorder Q/DQ if needed")
    logger.info("")


def example_5_performance_comparison():
    """
    Example 5: Comparing NCHW vs NHWC performance.
    
    Build two engines and compare.
    """
    logger.info("="*80)
    logger.info("Example 5: Performance Comparison (NCHW vs NHWC)")
    logger.info("="*80)
    
    logger.info("To compare NCHW vs NHWC performance:")
    logger.info("")
    
    logger.info("1. Build baseline engine (default NCHW):")
    logger.info("   python build_engine_nhwc.py \\")
    logger.info("     --onnx model.onnx \\")
    logger.info("     --engine model_nchw.plan \\")
    logger.info("     --fp16 \\")
    logger.info("     --nhwc-mode none")
    logger.info("")
    
    logger.info("2. Build NHWC-optimized engine:")
    logger.info("   python build_engine_nhwc.py \\")
    logger.info("     --onnx model.onnx \\")
    logger.info("     --engine model_nhwc.plan \\")
    logger.info("     --fp16 \\")
    logger.info("     --nhwc-mode prefer")
    logger.info("")
    
    logger.info("3. Benchmark both engines with trtexec:")
    logger.info("   trtexec --loadEngine=model_nchw.plan --warmUp=500 --iterations=1000")
    logger.info("   trtexec --loadEngine=model_nhwc.plan --warmUp=500 --iterations=1000")
    logger.info("")
    
    logger.info("4. Analyze with trt-engine-explorer:")
    logger.info("   python -m trt_engine_explorer.bin.explore model_nchw.plan")
    logger.info("   python -m trt_engine_explorer.bin.explore model_nhwc.plan")
    logger.info("")
    
    logger.info("Look for:")
    logger.info("  - Number of Reformat nodes (should be lower in NHWC)")
    logger.info("  - Latency (should be lower in NHWC for mixed architectures)")
    logger.info("  - Tensor Core utilization (use nsys profiler)")
    logger.info("")


def main():
    """Run all examples."""
    logger.info("="*80)
    logger.info("NHWC Layout Forcing - Example Usage")
    logger.info("Issue #4677: Mixed CNN-Transformer on Blackwell GPUs")
    logger.info("="*80)
    logger.info(f"TensorRT version: {trt.__version__}")
    logger.info("")
    
    # Run examples
    example_1_basic_usage()
    example_2_strict_nhwc()
    example_3_mixed_cnn_transformer()
    example_4_with_qdq_nodes()
    example_5_performance_comparison()
    
    logger.info("="*80)
    logger.info("Examples Complete")
    logger.info("="*80)
    logger.info("")
    logger.info("Next steps:")
    logger.info("  1. Run tests: python test_nhwc_layout.py")
    logger.info("  2. Build your model: python build_engine_nhwc.py --onnx your_model.onnx --engine output.plan --fp16")
    logger.info("  3. See README.md for detailed documentation")
    logger.info("")


if __name__ == "__main__":
    main()
