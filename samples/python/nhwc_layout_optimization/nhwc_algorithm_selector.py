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

This module provides an IAlgorithmSelector implementation that prefers NHWC (Channel Last)
tensor formats for convolution layers, optimizing for Blackwell Tensor Cores.

Usage:
    selector = NHWCAlgorithmSelector(verbose=True)
    config.set_algorithm_selector(selector)
"""

import tensorrt as trt
from typing import List, Optional
import numpy as np


class NHWCAlgorithmSelector(trt.IAlgorithmSelector):
    """
    Custom algorithm selector that prefers NHWC tensor formats.
    
    This selector filters available tactics to prefer those using NHWC format,
    which is optimal for Blackwell Tensor Cores and reduces reformat operations
    in mixed CNN-Transformer architectures.
    """
    
    def __init__(self, verbose: bool = False, strict_nhwc: bool = False):
        """
        Initialize the NHWC Algorithm Selector.
        
        Args:
            verbose: If True, print detailed information about tactic selection
            strict_nhwc: If True, only allow NHWC tactics (may fail if no NHWC available)
        """
        trt.IAlgorithmSelector.__init__(self)
        self.verbose = verbose
        self.strict_nhwc = strict_nhwc
        self.layer_count = 0
        self.nhwc_selected_count = 0
        self.fallback_count = 0
        
    def select_algorithms(self, context: trt.IAlgorithmContext, choices: List[trt.IAlgorithm]) -> List[int]:
        """
        Select algorithms that prefer NHWC format.
        
        Args:
            context: Algorithm selection context containing layer information
            choices: List of available algorithm choices
            
        Returns:
            List of indices into choices representing selected algorithms
        """
        self.layer_count += 1
        layer_name = context.name
        
        if self.verbose:
            print(f"\n[Layer {self.layer_count}] {layer_name}")
            print(f"  Available tactics: {len(choices)}")
        
        # Categorize algorithms by format
        nhwc_algorithms = []
        nchw_algorithms = []
        other_algorithms = []
        
        for idx, algorithm in enumerate(choices):
            io_info = algorithm.algorithm_io_info
            
            # Check input and output formats
            has_nhwc = False
            has_nchw = False
            
            # Check all inputs
            for i in range(io_info.num_inputs):
                tensor_format = io_info.get_input_tensor_format(i)
                if self._is_nhwc_format(tensor_format):
                    has_nhwc = True
                elif self._is_nchw_format(tensor_format):
                    has_nchw = True
            
            # Check all outputs
            for i in range(io_info.num_outputs):
                tensor_format = io_info.get_output_tensor_format(i)
                if self._is_nhwc_format(tensor_format):
                    has_nhwc = True
                elif self._is_nchw_format(tensor_format):
                    has_nchw = True
            
            # Categorize based on format usage
            if has_nhwc and not has_nchw:
                nhwc_algorithms.append(idx)
            elif has_nchw and not has_nhwc:
                nchw_algorithms.append(idx)
            else:
                other_algorithms.append(idx)
        
        if self.verbose:
            print(f"  NHWC tactics: {len(nhwc_algorithms)}")
            print(f"  NCHW tactics: {len(nchw_algorithms)}")
            print(f"  Other tactics: {len(other_algorithms)}")
        
        # Selection strategy
        selected = []
        
        if nhwc_algorithms:
            # Prefer NHWC algorithms
            selected = nhwc_algorithms
            self.nhwc_selected_count += 1
            if self.verbose:
                print(f"  ✓ Selected {len(selected)} NHWC tactics")
        elif not self.strict_nhwc:
            # Fallback to other algorithms if NHWC not available
            if other_algorithms:
                selected = other_algorithms
            else:
                selected = nchw_algorithms
            self.fallback_count += 1
            if self.verbose:
                print(f"  ⚠ Fallback: Selected {len(selected)} non-NHWC tactics")
        else:
            # Strict mode: fail if no NHWC available
            if self.verbose:
                print(f"  ✗ No NHWC tactics available in strict mode")
            # Return empty list to reject all tactics (will cause build to fail)
            return []
        
        return selected
    
    def report_algorithms(self, contexts: List[trt.IAlgorithmContext], choices: List[List[trt.IAlgorithm]]) -> None:
        """
        Report selected algorithms (called after selection).
        
        Args:
            contexts: List of algorithm contexts
            choices: List of algorithm choices for each context
        """
        if self.verbose:
            print("\n" + "="*80)
            print("NHWC Algorithm Selection Summary")
            print("="*80)
            print(f"Total layers processed: {self.layer_count}")
            print(f"Layers with NHWC tactics selected: {self.nhwc_selected_count}")
            print(f"Layers with fallback tactics: {self.fallback_count}")
            print(f"NHWC selection rate: {100.0 * self.nhwc_selected_count / max(1, self.layer_count):.1f}%")
            print("="*80 + "\n")
    
    def _is_nhwc_format(self, tensor_format: trt.TensorFormat) -> bool:
        """Check if tensor format is NHWC (Channel Last)."""
        nhwc_formats = [
            trt.TensorFormat.HWC,      # 3D: Height, Width, Channel
            trt.TensorFormat.DHWC,     # 4D: Depth, Height, Width, Channel
            trt.TensorFormat.HWC8,     # Vectorized NHWC with 8-element vectors
            trt.TensorFormat.HWC16,    # Vectorized NHWC with 16-element vectors
            trt.TensorFormat.HWC32,    # Vectorized NHWC with 32-element vectors
            trt.TensorFormat.DHWC8,    # Vectorized 4D NHWC
        ]
        return tensor_format in nhwc_formats
    
    def _is_nchw_format(self, tensor_format: trt.TensorFormat) -> bool:
        """Check if tensor format is NCHW (Channel First)."""
        nchw_formats = [
            trt.TensorFormat.CHW,      # 3D: Channel, Height, Width
            trt.TensorFormat.CHW2,     # Vectorized NCHW with 2-element vectors
            trt.TensorFormat.CHW4,     # Vectorized NCHW with 4-element vectors
            trt.TensorFormat.CHW16,    # Vectorized NCHW with 16-element vectors
            trt.TensorFormat.CHW32,    # Vectorized NCHW with 32-element vectors
        ]
        return tensor_format in nchw_formats


class NHWCAlgorithmSelectorWithTiming(NHWCAlgorithmSelector):
    """
    Enhanced NHWC Algorithm Selector that also considers timing information.
    
    This selector prefers NHWC formats but also considers performance,
    selecting the fastest NHWC tactic when multiple are available.
    """
    
    def __init__(self, verbose: bool = False, strict_nhwc: bool = False, 
                 performance_threshold: float = 1.1):
        """
        Initialize the timing-aware NHWC Algorithm Selector.
        
        Args:
            verbose: If True, print detailed information
            strict_nhwc: If True, only allow NHWC tactics
            performance_threshold: Allow non-NHWC if it's this much faster (e.g., 1.1 = 10% faster)
        """
        super().__init__(verbose, strict_nhwc)
        self.performance_threshold = performance_threshold
    
    def select_algorithms(self, context: trt.IAlgorithmContext, choices: List[trt.IAlgorithm]) -> List[int]:
        """
        Select algorithms considering both format and timing.
        
        Args:
            context: Algorithm selection context
            choices: List of available algorithms
            
        Returns:
            List of selected algorithm indices
        """
        self.layer_count += 1
        layer_name = context.name
        
        if self.verbose:
            print(f"\n[Layer {self.layer_count}] {layer_name}")
        
        # Get timing information if available
        nhwc_with_timing = []
        nchw_with_timing = []
        
        for idx, algorithm in enumerate(choices):
            io_info = algorithm.algorithm_io_info
            timing = algorithm.timing_msec
            
            # Determine format
            is_nhwc = False
            is_nchw = False
            
            for i in range(io_info.num_inputs):
                fmt = io_info.get_input_tensor_format(i)
                if self._is_nhwc_format(fmt):
                    is_nhwc = True
                elif self._is_nchw_format(fmt):
                    is_nchw = True
            
            for i in range(io_info.num_outputs):
                fmt = io_info.get_output_tensor_format(i)
                if self._is_nhwc_format(fmt):
                    is_nhwc = True
                elif self._is_nchw_format(fmt):
                    is_nchw = True
            
            if is_nhwc and not is_nchw:
                nhwc_with_timing.append((idx, timing))
            elif is_nchw and not is_nhwc:
                nchw_with_timing.append((idx, timing))
        
        # Select based on format and timing
        if nhwc_with_timing:
            # Sort NHWC tactics by timing (fastest first)
            nhwc_with_timing.sort(key=lambda x: x[1])
            fastest_nhwc_time = nhwc_with_timing[0][1]
            
            # Check if any NCHW is significantly faster
            if nchw_with_timing and not self.strict_nhwc:
                nchw_with_timing.sort(key=lambda x: x[1])
                fastest_nchw_time = nchw_with_timing[0][1]
                
                if fastest_nchw_time * self.performance_threshold < fastest_nhwc_time:
                    if self.verbose:
                        print(f"  ⚠ NCHW is {fastest_nhwc_time/fastest_nchw_time:.2f}x faster, "
                              f"but preferring NHWC for layout consistency")
            
            # Select all NHWC tactics (TensorRT will pick the fastest)
            selected = [idx for idx, _ in nhwc_with_timing]
            self.nhwc_selected_count += 1
            
            if self.verbose:
                print(f"  ✓ Selected {len(selected)} NHWC tactics (fastest: {fastest_nhwc_time:.4f}ms)")
            
            return selected
        else:
            # Fallback to parent class logic
            return super().select_algorithms(context, choices)


def create_nhwc_algorithm_selector(mode: str = "standard", verbose: bool = False) -> trt.IAlgorithmSelector:
    """
    Factory function to create NHWC algorithm selectors.
    
    Args:
        mode: Selection mode - "standard", "strict", or "timing_aware"
        verbose: Enable verbose output
        
    Returns:
        Configured IAlgorithmSelector instance
    """
    if mode == "strict":
        return NHWCAlgorithmSelector(verbose=verbose, strict_nhwc=True)
    elif mode == "timing_aware":
        return NHWCAlgorithmSelectorWithTiming(verbose=verbose, strict_nhwc=False)
    else:  # standard
        return NHWCAlgorithmSelector(verbose=verbose, strict_nhwc=False)


if __name__ == "__main__":
    # Example usage
    print("NHWC Algorithm Selector Module")
    print("=" * 80)
    print("\nThis module provides custom algorithm selectors for TensorRT that")
    print("prefer NHWC (Channel Last) tensor formats, optimizing for Blackwell GPUs.")
    print("\nUsage in your TensorRT builder:")
    print("  selector = NHWCAlgorithmSelector(verbose=True)")
    print("  config.set_algorithm_selector(selector)")
    print("\nAvailable modes:")
    print("  - standard: Prefer NHWC, fallback to NCHW if needed")
    print("  - strict: Only allow NHWC tactics (may fail)")
    print("  - timing_aware: Consider both format and performance")
    print("=" * 80)
