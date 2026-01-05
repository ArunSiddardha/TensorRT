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
NHWC Algorithm Selector for TensorRT

This module provides an IAlgorithmSelector implementation that prefers NHWC (channel-last)
layout for convolution and other operations in mixed CNN-Transformer architectures.

Addresses GitHub Issue #4677: Forcing NHWC layout for convolutions in mixed graphs
on Blackwell GPUs (SM 100/120) with TensorRT 10.10+.
"""

import tensorrt as trt
from typing import List, Tuple
import numpy as np


class NHWCAlgorithmSelector(trt.IAlgorithmSelector):
    """
    Custom algorithm selector that prefers NHWC (channel-last) tensor formats.
    
    This selector analyzes the stride patterns of algorithm I/O tensors to identify
    NHWC layouts and ranks them higher than NCHW layouts. This helps eliminate
    unnecessary Reformat nodes in mixed CNN-Transformer architectures.
    
    Key Features:
    - Detects NHWC format by analyzing tensor strides
    - Prefers algorithms with NHWC I/O over NCHW
    - Falls back to fastest algorithm if no NHWC option exists
    - Provides detailed logging for debugging
    
    Usage:
        selector = NHWCAlgorithmSelector(verbose=True)
        config.algorithm_selector = selector
    """
    
    def __init__(self, verbose: bool = False, strict: bool = False):
        """
        Initialize the NHWC algorithm selector.
        
        Args:
            verbose: Enable detailed logging of algorithm selection
            strict: If True, only select NHWC algorithms (may fail build if none exist)
                   If False, fall back to fastest algorithm when no NHWC option available
        """
        trt.IAlgorithmSelector.__init__(self)
        self.verbose = verbose
        self.strict = strict
        self.selection_count = 0
        self.nhwc_selected = 0
        self.fallback_count = 0
        
    def select_algorithms(self, context: trt.IAlgorithmContext, 
                         choices: List[trt.IAlgorithm]) -> List[int]:
        """
        Select algorithms that prefer NHWC layout.
        
        Args:
            context: Algorithm context containing layer information
            choices: List of available algorithm choices
            
        Returns:
            List of selected algorithm indices (in preference order)
        """
        self.selection_count += 1
        
        if self.verbose:
            print(f"\n[NHWCSelector] Layer: {context.name}")
            print(f"  Num choices: {len(choices)}")
            print(f"  Num inputs: {context.num_inputs}")
            print(f"  Num outputs: {context.num_outputs}")
        
        # Score each algorithm based on NHWC compatibility
        scored_choices = []
        
        for idx, algo in enumerate(choices):
            score = self._score_algorithm(algo, context)
            scored_choices.append((idx, score, algo))
            
            if self.verbose:
                timing = algo.timing_msec
                workspace = algo.workspace_size / (1024 * 1024)  # MB
                impl = algo.algorithm_variant.implementation
                tactic = algo.algorithm_variant.tactic
                print(f"  Choice {idx}: score={score:.2f}, "
                      f"time={timing:.4f}ms, workspace={workspace:.2f}MB, "
                      f"impl={impl}, tactic={tactic}")
        
        # Sort by score (descending), then by timing (ascending)
        scored_choices.sort(key=lambda x: (-x[1], x[2].timing_msec))
        
        # Select algorithms
        if self.strict:
            # Only select NHWC algorithms (score > 0)
            selected = [idx for idx, score, _ in scored_choices if score > 0]
            if not selected:
                raise RuntimeError(
                    f"No NHWC algorithm found for layer {context.name} in strict mode"
                )
        else:
            # Select all algorithms in preference order (NHWC first, then others)
            selected = [idx for idx, _, _ in scored_choices]
        
        if scored_choices[0][1] > 0:
            self.nhwc_selected += 1
        else:
            self.fallback_count += 1
            
        if self.verbose:
            print(f"  Selected: {selected[:3]}... (showing top 3)")
            if scored_choices[0][1] > 0:
                print(f"  ✓ NHWC algorithm selected")
            else:
                print(f"  ⚠ No NHWC algorithm available, using fallback")
        
        return selected
    
    def _score_algorithm(self, algo: trt.IAlgorithm, 
                        context: trt.IAlgorithmContext) -> float:
        """
        Score an algorithm based on NHWC compatibility.
        
        Scoring:
        - +10.0: All I/O tensors are NHWC
        - +5.0: Majority of I/O tensors are NHWC
        - +2.0: At least one I/O tensor is NHWC
        - 0.0: No NHWC tensors (NCHW or other format)
        
        Args:
            algo: Algorithm to score
            context: Algorithm context
            
        Returns:
            Score value (higher is better)
        """
        num_ios = context.num_inputs + context.num_outputs
        nhwc_count = 0
        
        # Check inputs
        for i in range(context.num_inputs):
            io_info = algo.get_algorithm_io_info(i)
            if self._is_nhwc_format(io_info):
                nhwc_count += 1
        
        # Check outputs
        for i in range(context.num_outputs):
            io_info = algo.get_algorithm_io_info(context.num_inputs + i)
            if self._is_nhwc_format(io_info):
                nhwc_count += 1
        
        # Calculate score
        if nhwc_count == num_ios:
            return 10.0  # All NHWC
        elif nhwc_count > num_ios / 2:
            return 5.0   # Majority NHWC
        elif nhwc_count > 0:
            return 2.0   # Some NHWC
        else:
            return 0.0   # No NHWC
    
    def _is_nhwc_format(self, io_info: trt.IAlgorithmIOInfo) -> bool:
        """
        Determine if an I/O tensor uses NHWC format based on strides.
        
        NHWC format characteristics:
        - For 4D tensor [N, C, H, W] in NCHW notation
        - Strides should be [H*W*C, 1, W*C, C] (channel-last)
        - Compare with NCHW strides: [C*H*W, H*W, W, 1] (channel-first)
        
        Args:
            io_info: Algorithm I/O information
            
        Returns:
            True if tensor appears to be in NHWC format
        """
        strides = io_info.strides
        
        # Need at least 3D tensor for meaningful layout detection
        if len(strides) < 3:
            return False
        
        # For 4D tensors (most common case)
        if len(strides) == 4:
            # NHWC: strides = [H*W*C, 1, W*C, C]
            # Check if stride[1] == 1 (channel has unit stride)
            # This is the key indicator of channel-last format
            if strides[1] == 1:
                return True
            
            # Additional check: stride[3] should be small (channel stride)
            # and stride[0] should be large (batch stride)
            if len(strides) == 4 and strides[3] < strides[2] < strides[0]:
                # This pattern suggests NHWC: [large, small, medium, smallest]
                # vs NCHW: [large, medium, small, 1]
                if strides[3] > 1:  # Not NCHW (which has stride[3]=1)
                    return True
        
        # For 3D tensors [C, H, W] or [H, W, C]
        if len(strides) == 3:
            # HWC: strides = [W*C, C, 1]
            if strides[2] == 1 and strides[1] < strides[0]:
                return True
        
        return False
    
    def report_algorithms(self, contexts: List[trt.IAlgorithmContext],
                         choices: List[trt.IAlgorithm]) -> None:
        """
        Report final algorithm selections (called after build).
        
        Args:
            contexts: List of algorithm contexts
            choices: List of selected algorithms
        """
        if self.verbose:
            print("\n" + "="*80)
            print("NHWC Algorithm Selector - Final Report")
            print("="*80)
            print(f"Total layers processed: {self.selection_count}")
            print(f"NHWC algorithms selected: {self.nhwc_selected}")
            print(f"Fallback algorithms used: {self.fallback_count}")
            print(f"NHWC selection rate: {100.0 * self.nhwc_selected / max(1, self.selection_count):.1f}%")
            print("="*80 + "\n")


class NHWCConvolutionSelector(NHWCAlgorithmSelector):
    """
    Specialized selector that only applies NHWC preference to convolution layers.
    
    This is useful when you want to force NHWC for CNN stages but allow other
    layers (e.g., fully connected, attention) to use their preferred formats.
    
    Usage:
        selector = NHWCConvolutionSelector(verbose=True)
        config.algorithm_selector = selector
    """
    
    def __init__(self, verbose: bool = False, strict: bool = False):
        super().__init__(verbose, strict)
        self.conv_layers = 0
        
    def select_algorithms(self, context: trt.IAlgorithmContext,
                         choices: List[trt.IAlgorithm]) -> List[int]:
        """
        Select algorithms, applying NHWC preference only to convolution layers.
        """
        # Check if this is a convolution layer
        layer_name = context.name.lower()
        is_conv = any(keyword in layer_name for keyword in 
                     ['conv', 'convolution', 'deconv', 'deconvolution'])
        
        if is_conv:
            self.conv_layers += 1
            if self.verbose:
                print(f"[NHWCConvSelector] Detected convolution layer: {context.name}")
            return super().select_algorithms(context, choices)
        else:
            # For non-convolution layers, return all choices in original order
            if self.verbose:
                print(f"[NHWCConvSelector] Skipping non-conv layer: {context.name}")
            return list(range(len(choices)))
    
    def report_algorithms(self, contexts: List[trt.IAlgorithmContext],
                         choices: List[trt.IAlgorithm]) -> None:
        """Report with convolution-specific statistics."""
        if self.verbose:
            print("\n" + "="*80)
            print("NHWC Convolution Selector - Final Report")
            print("="*80)
            print(f"Total layers processed: {self.selection_count}")
            print(f"Convolution layers: {self.conv_layers}")
            print(f"NHWC algorithms selected: {self.nhwc_selected}")
            print(f"Fallback algorithms used: {self.fallback_count}")
            if self.conv_layers > 0:
                print(f"Conv NHWC selection rate: {100.0 * self.nhwc_selected / self.conv_layers:.1f}%")
            print("="*80 + "\n")


def create_nhwc_optimized_engine(onnx_path: str, 
                                 engine_path: str,
                                 fp16: bool = True,
                                 int8: bool = False,
                                 workspace_size: int = 4 << 30,  # 4 GB
                                 verbose: bool = True,
                                 strict_nhwc: bool = False,
                                 conv_only: bool = False) -> trt.ICudaEngine:
    """
    Build a TensorRT engine with NHWC layout optimization.
    
    This is a convenience function that demonstrates the complete workflow
    for building an NHWC-optimized engine from an ONNX model.
    
    Args:
        onnx_path: Path to input ONNX model
        engine_path: Path to save output engine
        fp16: Enable FP16 precision
        int8: Enable INT8 precision (requires calibration)
        workspace_size: Maximum workspace size in bytes
        verbose: Enable verbose logging
        strict_nhwc: Only select NHWC algorithms (may fail if unavailable)
        conv_only: Only apply NHWC preference to convolution layers
        
    Returns:
        Built TensorRT engine
        
    Example:
        engine = create_nhwc_optimized_engine(
            "model.onnx",
            "model_nhwc.engine",
            fp16=True,
            verbose=True
        )
    """
    # Create logger
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    
    # Create builder
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, logger)
    
    # Parse ONNX model
    print(f"Parsing ONNX model: {onnx_path}")
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            print("Failed to parse ONNX model:")
            for i in range(parser.num_errors):
                print(f"  Error {i}: {parser.get_error(i)}")
            raise RuntimeError("ONNX parsing failed")
    
    print(f"Successfully parsed ONNX model")
    print(f"  Inputs: {network.num_inputs}")
    print(f"  Outputs: {network.num_outputs}")
    print(f"  Layers: {network.num_layers}")
    
    # Configure builder
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_size)
    
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
        print("FP16 mode enabled")
    
    if int8:
        config.set_flag(trt.BuilderFlag.INT8)
        print("INT8 mode enabled (calibration required)")
    
    # Set NHWC algorithm selector
    if conv_only:
        selector = NHWCConvolutionSelector(verbose=verbose, strict=strict_nhwc)
        print("Using NHWC Convolution Selector (conv layers only)")
    else:
        selector = NHWCAlgorithmSelector(verbose=verbose, strict=strict_nhwc)
        print("Using NHWC Algorithm Selector (all layers)")
    
    config.algorithm_selector = selector
    
    # Optionally set allowed formats on tensors
    # This provides an additional hint to the builder
    print("Setting allowed formats on network tensors...")
    for i in range(network.num_inputs):
        inp = network.get_input(i)
        # Allow both HWC and LINEAR for flexibility
        inp.allowed_formats = (1 << int(trt.TensorFormat.HWC)) | \
                             (1 << int(trt.TensorFormat.LINEAR))
    
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        for j in range(layer.num_outputs):
            output = layer.get_output(j)
            output.allowed_formats = (1 << int(trt.TensorFormat.HWC)) | \
                                    (1 << int(trt.TensorFormat.LINEAR))
    
    # Build engine
    print("Building TensorRT engine (this may take a while)...")
    serialized_engine = builder.build_serialized_network(network, config)
    
    if serialized_engine is None:
        raise RuntimeError("Failed to build engine")
    
    print(f"Successfully built engine")
    
    # Save engine
    with open(engine_path, "wb") as f:
        f.write(serialized_engine)
    print(f"Engine saved to: {engine_path}")
    
    # Deserialize for return
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(serialized_engine)
    
    return engine


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Build TensorRT engine with NHWC layout optimization"
    )
    parser.add_argument("onnx_model", help="Path to input ONNX model")
    parser.add_argument("--output", "-o", default="model_nhwc.engine",
                       help="Path to output engine file")
    parser.add_argument("--fp16", action="store_true",
                       help="Enable FP16 precision")
    parser.add_argument("--int8", action="store_true",
                       help="Enable INT8 precision")
    parser.add_argument("--workspace", type=int, default=4,
                       help="Workspace size in GB (default: 4)")
    parser.add_argument("--verbose", "-v", action="store_true",
                       help="Enable verbose logging")
    parser.add_argument("--strict", action="store_true",
                       help="Strict NHWC mode (fail if NHWC unavailable)")
    parser.add_argument("--conv-only", action="store_true",
                       help="Apply NHWC only to convolution layers")
    
    args = parser.parse_args()
    
    try:
        engine = create_nhwc_optimized_engine(
            args.onnx_model,
            args.output,
            fp16=args.fp16,
            int8=args.int8,
            workspace_size=args.workspace << 30,  # Convert GB to bytes
            verbose=args.verbose,
            strict_nhwc=args.strict,
            conv_only=args.conv_only
        )
        print("\n✓ Engine build completed successfully!")
        
    except Exception as e:
        print(f"\n✗ Engine build failed: {e}")
        import traceback
        traceback.print_exc()
        exit(1)
