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
Custom IAlgorithmSelector for forcing NHWC layout in TensorRT engines.

This module provides a custom algorithm selector that prefers NHWC (channels-last)
layout for convolution operations, particularly useful for mixed CNN-Transformer
architectures on Blackwell GPUs with TensorRT 10.10+.
"""

import tensorrt as trt
from typing import List, Optional, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("NHWCSelector")


class TensorFormatInfo:
    """Helper class to analyze tensor format from strides."""
    
    @staticmethod
    def is_nhwc_format(strides: Tuple[int, ...]) -> bool:
        """
        Detect if a tensor uses NHWC layout based on strides.
        
        For 4D tensors:
        - NHWC: strides = [H*W*C, W*C, C, 1] (smallest stride on last dimension)
        - NCHW: strides = [C*H*W, H*W, W, 1] (smallest stride on last dimension, but different pattern)
        
        Args:
            strides: Tuple of stride values for each dimension
            
        Returns:
            True if tensor appears to be in NHWC format, False otherwise
        """
        if len(strides) != 4:
            return False
        
        # NHWC has strides where the last dimension has stride 1
        # and the pattern is [H*W*C, W*C, C, 1]
        if strides[-1] != 1:
            return False
        
        # Check if strides follow NHWC pattern
        # In NHWC: stride[2] should be smaller than stride[1]
        # In NCHW: stride[1] should be smaller than stride[2]
        if len(strides) >= 3:
            return strides[2] < strides[1]
        
        return False
    
    @staticmethod
    def is_nchw_format(strides: Tuple[int, ...]) -> bool:
        """
        Detect if a tensor uses NCHW layout based on strides.
        
        Args:
            strides: Tuple of stride values for each dimension
            
        Returns:
            True if tensor appears to be in NCHW format, False otherwise
        """
        if len(strides) != 4:
            return False
        
        if strides[-1] != 1:
            return False
        
        # In NCHW: stride[1] should be smaller than stride[2]
        if len(strides) >= 3:
            return strides[1] < strides[2]
        
        return False
    
    @staticmethod
    def get_format_string(strides: Tuple[int, ...]) -> str:
        """
        Get a human-readable format string.
        
        Args:
            strides: Tuple of stride values
            
        Returns:
            Format string like "NHWC", "NCHW", or "UNKNOWN"
        """
        if TensorFormatInfo.is_nhwc_format(strides):
            return "NHWC"
        elif TensorFormatInfo.is_nchw_format(strides):
            return "NCHW"
        else:
            return "UNKNOWN"


class NHWCPreferringSelector(trt.IAlgorithmSelector):
    """
    Custom TensorRT Algorithm Selector that prefers NHWC layout.
    
    This selector analyzes available tactics for each layer and prefers those
    that use NHWC (channels-last) layout for inputs and outputs. This is
    particularly beneficial for:
    
    1. Mixed CNN-Transformer architectures
    2. Models with 3D convolutions
    3. Deployment on Blackwell GPUs with Tensor Cores
    4. Reducing reformat nodes between different layer types
    
    Usage:
        selector = NHWCPreferringSelector(prefer_nhwc=True, verbose=True)
        config.algorithm_selector = selector
    """
    
    def __init__(
        self,
        prefer_nhwc: bool = True,
        verbose: bool = False,
        fallback_to_fastest: bool = True,
        min_nhwc_ratio: float = 0.5
    ):
        """
        Initialize the NHWC-preferring algorithm selector.
        
        Args:
            prefer_nhwc: If True, prefer NHWC tactics. If False, prefer NCHW.
            verbose: If True, log detailed information about tactic selection.
            fallback_to_fastest: If no preferred format tactics found, select fastest.
            min_nhwc_ratio: Minimum ratio of NHWC I/O tensors to consider a tactic as NHWC.
                           Range: 0.0 to 1.0. Default: 0.5 (at least half of I/O should be NHWC)
        """
        trt.IAlgorithmSelector.__init__(self)
        self.prefer_nhwc = prefer_nhwc
        self.verbose = verbose
        self.fallback_to_fastest = fallback_to_fastest
        self.min_nhwc_ratio = min_nhwc_ratio
        
        # Statistics
        self.layers_processed = 0
        self.nhwc_tactics_selected = 0
        self.nchw_tactics_selected = 0
        self.fallback_selections = 0
        
        if self.verbose:
            logger.setLevel(logging.DEBUG)
            logger.info(f"NHWCPreferringSelector initialized:")
            logger.info(f"  prefer_nhwc: {prefer_nhwc}")
            logger.info(f"  fallback_to_fastest: {fallback_to_fastest}")
            logger.info(f"  min_nhwc_ratio: {min_nhwc_ratio}")
    
    def _analyze_algorithm_format(
        self,
        context: trt.IAlgorithmContext,
        algorithm: trt.IAlgorithm
    ) -> Tuple[int, int, float]:
        """
        Analyze the tensor format of an algorithm's inputs and outputs.
        
        Args:
            context: Algorithm context containing layer information
            algorithm: Algorithm to analyze
            
        Returns:
            Tuple of (nhwc_count, nchw_count, nhwc_ratio)
        """
        nhwc_count = 0
        nchw_count = 0
        total_tensors = context.num_inputs + context.num_outputs
        
        # Analyze inputs
        for i in range(context.num_inputs):
            io_info = algorithm.get_algorithm_io_info(i)
            strides = io_info.strides
            
            if TensorFormatInfo.is_nhwc_format(strides):
                nhwc_count += 1
            elif TensorFormatInfo.is_nchw_format(strides):
                nchw_count += 1
        
        # Analyze outputs
        for i in range(context.num_outputs):
            io_info = algorithm.get_algorithm_io_info(context.num_inputs + i)
            strides = io_info.strides
            
            if TensorFormatInfo.is_nhwc_format(strides):
                nhwc_count += 1
            elif TensorFormatInfo.is_nchw_format(strides):
                nchw_count += 1
        
        nhwc_ratio = nhwc_count / total_tensors if total_tensors > 0 else 0.0
        
        return nhwc_count, nchw_count, nhwc_ratio
    
    def _score_algorithm(
        self,
        context: trt.IAlgorithmContext,
        algorithm: trt.IAlgorithm,
        nhwc_count: int,
        nchw_count: int,
        nhwc_ratio: float
    ) -> float:
        """
        Score an algorithm based on format preference and performance.
        
        Higher score is better.
        
        Args:
            context: Algorithm context
            algorithm: Algorithm to score
            nhwc_count: Number of NHWC tensors
            nchw_count: Number of NCHW tensors
            nhwc_ratio: Ratio of NHWC tensors
            
        Returns:
            Score value (higher is better)
        """
        # Base score from timing (inverse, so faster is better)
        timing_ms = algorithm.timing_msec
        if timing_ms > 0:
            timing_score = 1000.0 / timing_ms  # Normalize
        else:
            timing_score = 0.0
        
        # Format preference score
        if self.prefer_nhwc:
            format_score = nhwc_ratio * 1000.0  # Scale to be comparable with timing
        else:
            format_score = (1.0 - nhwc_ratio) * 1000.0
        
        # Combine scores: format preference is weighted higher
        # Format weight: 2.0, Timing weight: 1.0
        total_score = (format_score * 2.0) + (timing_score * 1.0)
        
        return total_score
    
    def select_algorithms(
        self,
        context: trt.IAlgorithmContext,
        choices: List[trt.IAlgorithm]
    ) -> List[int]:
        """
        Select algorithms for a layer, preferring NHWC format.
        
        This method is called by TensorRT during engine building for each layer.
        
        Args:
            context: Algorithm context containing layer information
            choices: List of available algorithm choices
            
        Returns:
            List of indices of selected algorithms (usually just one)
        """
        self.layers_processed += 1
        layer_name = context.name
        
        if self.verbose:
            logger.debug(f"\n{'='*80}")
            logger.debug(f"Layer: {layer_name}")
            logger.debug(f"  Inputs: {context.num_inputs}, Outputs: {context.num_outputs}")
            logger.debug(f"  Available tactics: {len(choices)}")
        
        if not choices:
            logger.warning(f"No algorithm choices for layer: {layer_name}")
            return []
        
        # Analyze all choices
        best_idx = 0
        best_score = -1.0
        best_format = "UNKNOWN"
        
        preferred_format_found = False
        
        for idx, algo in enumerate(choices):
            nhwc_count, nchw_count, nhwc_ratio = self._analyze_algorithm_format(context, algo)
            score = self._score_algorithm(context, algo, nhwc_count, nchw_count, nhwc_ratio)
            
            # Determine if this algorithm matches our preference
            is_preferred = (
                (self.prefer_nhwc and nhwc_ratio >= self.min_nhwc_ratio) or
                (not self.prefer_nhwc and nhwc_ratio < self.min_nhwc_ratio)
            )
            
            if is_preferred:
                preferred_format_found = True
            
            if self.verbose:
                variant = algo.algorithm_variant
                impl = variant.implementation
                tactic = variant.tactic
                timing = algo.timing_msec
                workspace = algo.workspace_size / (1024 * 1024)  # MB
                
                logger.debug(f"  Tactic {idx}:")
                logger.debug(f"    Implementation: {impl}, Tactic: {tactic}")
                logger.debug(f"    NHWC tensors: {nhwc_count}, NCHW tensors: {nchw_count}, Ratio: {nhwc_ratio:.2f}")
                logger.debug(f"    Timing: {timing:.4f} ms, Workspace: {workspace:.2f} MB")
                logger.debug(f"    Score: {score:.2f}, Preferred: {is_preferred}")
            
            # Update best choice
            if score > best_score:
                best_score = score
                best_idx = idx
                best_format = "NHWC" if nhwc_ratio >= 0.5 else "NCHW"
        
        # Update statistics
        if best_format == "NHWC":
            self.nhwc_tactics_selected += 1
        elif best_format == "NCHW":
            self.nchw_tactics_selected += 1
        
        if not preferred_format_found and self.fallback_to_fastest:
            self.fallback_selections += 1
            if self.verbose:
                logger.debug(f"  No preferred format found, falling back to fastest")
        
        if self.verbose:
            logger.debug(f"  Selected: Tactic {best_idx} ({best_format}), Score: {best_score:.2f}")
        
        return [best_idx]
    
    def report_algorithms(
        self,
        contexts: List[trt.IAlgorithmContext],
        choices: List[trt.IAlgorithm]
    ) -> None:
        """
        Report selected algorithms after engine building.
        
        This method is called by TensorRT after engine building completes.
        
        Args:
            contexts: List of algorithm contexts for all layers
            choices: List of selected algorithms for each layer
        """
        if self.verbose or True:  # Always show summary
            logger.info(f"\n{'='*80}")
            logger.info("Algorithm Selection Summary:")
            logger.info(f"  Total layers processed: {self.layers_processed}")
            logger.info(f"  NHWC tactics selected: {self.nhwc_tactics_selected}")
            logger.info(f"  NCHW tactics selected: {self.nchw_tactics_selected}")
            logger.info(f"  Fallback selections: {self.fallback_selections}")
            
            if self.layers_processed > 0:
                nhwc_percentage = (self.nhwc_tactics_selected / self.layers_processed) * 100
                logger.info(f"  NHWC coverage: {nhwc_percentage:.1f}%")
            
            logger.info(f"{'='*80}\n")
        
        # Detailed per-layer report
        if self.verbose and len(contexts) == len(choices):
            logger.debug("\nDetailed Layer Report:")
            for context, choice in zip(contexts, choices):
                nhwc_count, nchw_count, nhwc_ratio = self._analyze_algorithm_format(context, choice)
                format_str = "NHWC" if nhwc_ratio >= 0.5 else "NCHW"
                
                logger.debug(f"  {context.name}:")
                logger.debug(f"    Format: {format_str} (ratio: {nhwc_ratio:.2f})")
                logger.debug(f"    Timing: {choice.timing_msec:.4f} ms")
                logger.debug(f"    Workspace: {choice.workspace_size / (1024*1024):.2f} MB")


class NHWCOnlySelector(trt.IAlgorithmSelector):
    """
    Strict NHWC-only algorithm selector.
    
    This selector ONLY selects tactics that use NHWC format for all I/O tensors.
    If no NHWC tactics are available for a layer, it will fail with an error.
    
    Use this when you want to ensure the entire network uses NHWC layout.
    
    Usage:
        selector = NHWCOnlySelector(verbose=True)
        config.algorithm_selector = selector
    """
    
    def __init__(self, verbose: bool = False):
        """
        Initialize the NHWC-only algorithm selector.
        
        Args:
            verbose: If True, log detailed information about tactic selection.
        """
        trt.IAlgorithmSelector.__init__(self)
        self.verbose = verbose
        
        if self.verbose:
            logger.setLevel(logging.DEBUG)
            logger.info("NHWCOnlySelector initialized (strict NHWC mode)")
    
    def select_algorithms(
        self,
        context: trt.IAlgorithmContext,
        choices: List[trt.IAlgorithm]
    ) -> List[int]:
        """
        Select only NHWC algorithms.
        
        Args:
            context: Algorithm context
            choices: List of available algorithms
            
        Returns:
            List of indices of NHWC algorithms
            
        Raises:
            RuntimeError: If no NHWC algorithms are available
        """
        layer_name = context.name
        
        if self.verbose:
            logger.debug(f"\nLayer: {layer_name}")
            logger.debug(f"  Available tactics: {len(choices)}")
        
        nhwc_indices = []
        
        for idx, algo in enumerate(choices):
            all_nhwc = True
            
            # Check all inputs
            for i in range(context.num_inputs):
                io_info = algo.get_algorithm_io_info(i)
                if not TensorFormatInfo.is_nhwc_format(io_info.strides):
                    all_nhwc = False
                    break
            
            # Check all outputs
            if all_nhwc:
                for i in range(context.num_outputs):
                    io_info = algo.get_algorithm_io_info(context.num_inputs + i)
                    if not TensorFormatInfo.is_nhwc_format(io_info.strides):
                        all_nhwc = False
                        break
            
            if all_nhwc:
                nhwc_indices.append(idx)
                if self.verbose:
                    logger.debug(f"  Tactic {idx}: NHWC ✓")
        
        if not nhwc_indices:
            error_msg = f"No NHWC tactics available for layer: {layer_name}"
            logger.error(error_msg)
            logger.error("Consider using NHWCPreferringSelector with fallback enabled")
            raise RuntimeError(error_msg)
        
        if self.verbose:
            logger.debug(f"  Selected {len(nhwc_indices)} NHWC tactics")
        
        return nhwc_indices
    
    def report_algorithms(
        self,
        contexts: List[trt.IAlgorithmContext],
        choices: List[trt.IAlgorithm]
    ) -> None:
        """Report selected algorithms."""
        logger.info(f"NHWCOnlySelector: Successfully built engine with {len(contexts)} NHWC layers")


# Convenience function
def create_nhwc_selector(
    mode: str = "prefer",
    verbose: bool = False,
    **kwargs
) -> trt.IAlgorithmSelector:
    """
    Factory function to create an NHWC algorithm selector.
    
    Args:
        mode: Selection mode - "prefer" (prefer NHWC with fallback) or "only" (strict NHWC)
        verbose: Enable verbose logging
        **kwargs: Additional arguments passed to the selector constructor
        
    Returns:
        Configured IAlgorithmSelector instance
        
    Raises:
        ValueError: If mode is not recognized
    """
    if mode == "prefer":
        return NHWCPreferringSelector(verbose=verbose, **kwargs)
    elif mode == "only":
        return NHWCOnlySelector(verbose=verbose)
    else:
        raise ValueError(f"Unknown mode: {mode}. Use 'prefer' or 'only'")


if __name__ == "__main__":
    # Example usage
    print("NHWC Algorithm Selector")
    print("=" * 80)
    print("\nThis module provides custom TensorRT algorithm selectors for forcing")
    print("NHWC layout in mixed CNN-Transformer architectures.")
    print("\nUsage:")
    print("  from nhwc_algorithm_selector import NHWCPreferringSelector")
    print("  selector = NHWCPreferringSelector(prefer_nhwc=True, verbose=True)")
    print("  config.algorithm_selector = selector")
    print("\nSee README.md for complete documentation and examples.")
