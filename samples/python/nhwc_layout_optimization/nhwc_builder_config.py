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
TensorRT Builder Configuration for NHWC Layout Optimization

This module provides utilities to configure TensorRT builder for optimal
NHWC layout selection on Blackwell GPUs.

Usage:
    config = builder.create_builder_config()
    configure_builder_for_nhwc(config, precision="fp16")
"""

import tensorrt as trt
from typing import Optional, List
import os


def configure_builder_for_nhwc(
    config: trt.IBuilderConfig,
    precision: str = "fp16",
    workspace_size: int = 8 << 30,  # 8 GB
    dla_core: Optional[int] = None,
    enable_tactics_optimization: bool = True,
    timing_cache_path: Optional[str] = None
) -> None:
    """
    Configure TensorRT builder for NHWC layout preference.
    
    Args:
        config: TensorRT builder configuration
        precision: Target precision - "fp32", "fp16", "int8", or "fp8"
        workspace_size: Maximum workspace size in bytes
        dla_core: DLA core to use (None for GPU)
        enable_tactics_optimization: Enable advanced tactic optimization
        timing_cache_path: Path to timing cache file
    """
    print("Configuring TensorRT builder for NHWC layout optimization")
    print("=" * 80)
    
    # Set workspace size
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_size)
    print(f"✓ Workspace size: {workspace_size / (1 << 30):.1f} GB")
    
    # Configure precision
    if precision == "fp16":
        config.set_flag(trt.BuilderFlag.FP16)
        print("✓ FP16 precision enabled")
    elif precision == "int8":
        config.set_flag(trt.BuilderFlag.INT8)
        print("✓ INT8 precision enabled")
    elif precision == "fp8":
        config.set_flag(trt.BuilderFlag.FP8)
        print("✓ FP8 precision enabled (Blackwell optimized)")
    elif precision == "fp32":
        print("✓ FP32 precision (default)")
    else:
        raise ValueError(f"Unknown precision: {precision}")
    
    # Enable TF32 for better performance on Ampere and later
    config.set_flag(trt.BuilderFlag.TF32)
    print("✓ TF32 enabled for FP32 operations")
    
    # Disable cuDNN tactics if they interfere with NHWC
    # Note: This may reduce performance for some layers, use with caution
    # config.clear_flag(trt.BuilderFlag.DISABLE_TIMING_CACHE)
    
    # Enable profiling for debugging
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    print("✓ Detailed profiling enabled")
    
    # Configure for Blackwell-specific optimizations
    if enable_tactics_optimization:
        # Prefer precision constraints to maintain format consistency
        config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
        print("✓ Precision constraints preferred")
        
        # Enable direct I/O to reduce reformats
        config.set_flag(trt.BuilderFlag.DIRECT_IO)
        print("✓ Direct I/O enabled")
        
        # Reject empty algorithms to ensure valid tactics
        config.set_flag(trt.BuilderFlag.REJECT_EMPTY_ALGORITHMS)
        print("✓ Empty algorithms rejected")
    
    # Load timing cache if provided
    if timing_cache_path and os.path.exists(timing_cache_path):
        with open(timing_cache_path, "rb") as f:
            timing_cache_data = f.read()
        timing_cache = config.create_timing_cache(timing_cache_data)
        config.set_timing_cache(timing_cache, ignore_mismatch=False)
        print(f"✓ Timing cache loaded from {timing_cache_path}")
    else:
        # Create empty timing cache
        timing_cache = config.create_timing_cache(b"")
        config.set_timing_cache(timing_cache, ignore_mismatch=False)
        print("✓ New timing cache created")
    
    # Configure DLA if specified
    if dla_core is not None:
        config.default_device_type = trt.DeviceType.DLA
        config.DLA_core = dla_core
        config.set_flag(trt.BuilderFlag.GPU_FALLBACK)
        print(f"✓ DLA core {dla_core} configured with GPU fallback")
    
    # Set builder optimization level
    config.builder_optimization_level = 5  # Maximum optimization
    print("✓ Builder optimization level: 5 (maximum)")
    
    # Configure for mixed CNN-Transformer architectures
    # Increase average timing iterations for more accurate tactic selection
    config.avg_timing_iterations = 8
    print("✓ Average timing iterations: 8")
    
    print("=" * 80)
    print("Builder configuration complete\n")


def save_timing_cache(config: trt.IBuilderConfig, output_path: str) -> None:
    """
    Save timing cache to file for reuse.
    
    Args:
        config: Builder configuration with timing cache
        output_path: Path to save timing cache
    """
    timing_cache = config.get_timing_cache()
    if timing_cache:
        with open(output_path, "wb") as f:
            f.write(memoryview(timing_cache.serialize()))
        print(f"Timing cache saved to {output_path}")
    else:
        print("Warning: No timing cache available to save")


def filter_timing_cache_for_nhwc(timing_cache_path: str, output_path: str) -> None:
    """
    Filter timing cache to remove NCHW tactics.
    
    This is an advanced technique that modifies the timing cache to exclude
    NCHW tactics, forcing TensorRT to select NHWC alternatives.
    
    Note: This is experimental and may not work with all TensorRT versions.
    
    Args:
        timing_cache_path: Input timing cache path
        output_path: Output filtered timing cache path
    """
    print("Warning: Timing cache filtering is experimental")
    print("This feature requires TensorRT internal knowledge and may not work")
    
    # Read timing cache
    with open(timing_cache_path, "rb") as f:
        cache_data = f.read()
    
    # Note: Timing cache format is internal to TensorRT and not documented
    # This is a placeholder for the concept - actual implementation would
    # require reverse engineering the timing cache format
    
    print("Timing cache filtering not implemented - using original cache")
    
    # For now, just copy the cache
    with open(output_path, "wb") as f:
        f.write(cache_data)


def create_builder_with_nhwc_config(
    logger: trt.ILogger,
    precision: str = "fp16",
    workspace_size: int = 8 << 30,
    use_algorithm_selector: bool = True,
    algorithm_selector_mode: str = "standard"
) -> tuple:
    """
    Create a TensorRT builder and config optimized for NHWC.
    
    Args:
        logger: TensorRT logger
        precision: Target precision
        workspace_size: Workspace size in bytes
        use_algorithm_selector: Whether to use custom algorithm selector
        algorithm_selector_mode: Algorithm selector mode
        
    Returns:
        Tuple of (builder, config, algorithm_selector)
    """
    # Create builder
    builder = trt.Builder(logger)
    
    # Create config
    config = builder.create_builder_config()
    
    # Configure for NHWC
    configure_builder_for_nhwc(
        config,
        precision=precision,
        workspace_size=workspace_size
    )
    
    # Set algorithm selector if requested
    algorithm_selector = None
    if use_algorithm_selector:
        from nhwc_algorithm_selector import create_nhwc_algorithm_selector
        algorithm_selector = create_nhwc_algorithm_selector(
            mode=algorithm_selector_mode,
            verbose=True
        )
        config.set_algorithm_selector(algorithm_selector)
        print(f"✓ NHWC algorithm selector configured (mode: {algorithm_selector_mode})")
    
    return builder, config, algorithm_selector


def configure_for_quantized_model(
    config: trt.IBuilderConfig,
    calibration_cache_path: Optional[str] = None,
    quantization_type: str = "int8"
) -> None:
    """
    Additional configuration for quantized models (INT8/FP8).
    
    Args:
        config: Builder configuration
        calibration_cache_path: Path to INT8 calibration cache
        quantization_type: "int8" or "fp8"
    """
    if quantization_type == "int8":
        config.set_flag(trt.BuilderFlag.INT8)
        
        if calibration_cache_path:
            # Note: Calibration cache setup requires IInt8Calibrator
            # This is a placeholder for the concept
            print(f"INT8 calibration cache: {calibration_cache_path}")
        
        print("✓ INT8 quantization configured")
        print("  Note: Ensure Q/DQ nodes don't force NCHW layout")
    
    elif quantization_type == "fp8":
        config.set_flag(trt.BuilderFlag.FP8)
        print("✓ FP8 quantization configured (Blackwell native)")
        print("  FP8 on Blackwell has excellent NHWC support")
    
    # Ensure quantization doesn't override layout preferences
    config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)


def print_builder_config_summary(config: trt.IBuilderConfig) -> None:
    """
    Print a summary of the builder configuration.
    
    Args:
        config: Builder configuration to summarize
    """
    print("\nBuilder Configuration Summary")
    print("=" * 80)
    
    # Check flags
    flags = []
    if config.get_flag(trt.BuilderFlag.FP16):
        flags.append("FP16")
    if config.get_flag(trt.BuilderFlag.INT8):
        flags.append("INT8")
    if config.get_flag(trt.BuilderFlag.FP8):
        flags.append("FP8")
    if config.get_flag(trt.BuilderFlag.TF32):
        flags.append("TF32")
    if config.get_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS):
        flags.append("PREFER_PRECISION_CONSTRAINTS")
    if config.get_flag(trt.BuilderFlag.DIRECT_IO):
        flags.append("DIRECT_IO")
    if config.get_flag(trt.BuilderFlag.REJECT_EMPTY_ALGORITHMS):
        flags.append("REJECT_EMPTY_ALGORITHMS")
    
    print(f"Enabled flags: {', '.join(flags)}")
    
    # Workspace
    workspace = config.get_memory_pool_limit(trt.MemoryPoolType.WORKSPACE)
    print(f"Workspace size: {workspace / (1 << 30):.2f} GB")
    
    # Optimization level
    print(f"Optimization level: {config.builder_optimization_level}")
    
    # Timing iterations
    print(f"Average timing iterations: {config.avg_timing_iterations}")
    
    # Profiling
    print(f"Profiling verbosity: {config.profiling_verbosity}")
    
    print("=" * 80 + "\n")


if __name__ == "__main__":
    # Example usage
    print("NHWC Builder Configuration Module")
    print("=" * 80)
    print("\nThis module provides utilities to configure TensorRT builder")
    print("for optimal NHWC layout selection on Blackwell GPUs.")
    print("\nExample usage:")
    print("  config = builder.create_builder_config()")
    print("  configure_builder_for_nhwc(config, precision='fp16')")
    print("\nOr use the convenience function:")
    print("  builder, config, selector = create_builder_with_nhwc_config(logger)")
    print("=" * 80)
