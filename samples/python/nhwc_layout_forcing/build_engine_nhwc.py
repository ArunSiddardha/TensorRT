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
Complete example of building a TensorRT engine with NHWC layout forcing.

This script demonstrates how to:
1. Load an ONNX model
2. Configure TensorRT builder for NHWC preference
3. Use custom IAlgorithmSelector to force NHWC layout
4. Build and save the optimized engine
5. Verify layout selection

Usage:
    python build_engine_nhwc.py --onnx model.onnx --engine model.plan --fp16
"""

import argparse
import logging
import os
import sys
from typing import Optional

import tensorrt as trt

# Import custom algorithm selector
from nhwc_algorithm_selector import NHWCPreferringSelector, NHWCOnlySelector

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("EngineBuilder")


class NHWCEngineBuilder:
    """
    TensorRT engine builder with NHWC layout forcing capabilities.
    """
    
    def __init__(
        self,
        onnx_path: str,
        engine_path: str,
        verbose: bool = False,
        workspace_gb: int = 8
    ):
        """
        Initialize the engine builder.
        
        Args:
            onnx_path: Path to input ONNX model
            engine_path: Path to output TensorRT engine
            verbose: Enable verbose logging
            workspace_gb: Workspace size in GB
        """
        self.onnx_path = onnx_path
        self.engine_path = engine_path
        self.verbose = verbose
        self.workspace_gb = workspace_gb
        
        # Create TensorRT logger
        if verbose:
            self.trt_logger = trt.Logger(trt.Logger.VERBOSE)
        else:
            self.trt_logger = trt.Logger(trt.Logger.INFO)
        
        # Initialize TensorRT plugins
        trt.init_libnvinfer_plugins(self.trt_logger, namespace="")
        
        logger.info(f"TensorRT version: {trt.__version__}")
        logger.info(f"ONNX model: {onnx_path}")
        logger.info(f"Output engine: {engine_path}")
    
    def build_engine(
        self,
        fp16: bool = False,
        int8: bool = False,
        strict_types: bool = False,
        use_nhwc_selector: bool = True,
        nhwc_mode: str = "prefer",
        min_nhwc_ratio: float = 0.5,
        dynamic_shapes: Optional[dict] = None
    ) -> bool:
        """
        Build TensorRT engine with NHWC layout forcing.
        
        Args:
            fp16: Enable FP16 precision mode
            int8: Enable INT8 precision mode
            strict_types: Enable strict type constraints
            use_nhwc_selector: Use custom NHWC algorithm selector
            nhwc_mode: NHWC selection mode - "prefer" or "only"
            min_nhwc_ratio: Minimum NHWC ratio for "prefer" mode
            dynamic_shapes: Dictionary of dynamic shape profiles
            
        Returns:
            True if engine built successfully, False otherwise
        """
        logger.info("="*80)
        logger.info("Building TensorRT Engine with NHWC Layout Forcing")
        logger.info("="*80)
        
        # Create builder
        builder = trt.Builder(self.trt_logger)
        
        # Create network with explicit batch
        network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        network = builder.create_network(network_flags)
        
        # Create ONNX parser
        parser = trt.OnnxParser(network, self.trt_logger)
        
        # Parse ONNX model
        logger.info(f"Parsing ONNX model: {self.onnx_path}")
        with open(self.onnx_path, 'rb') as f:
            if not parser.parse(f.read()):
                logger.error("Failed to parse ONNX model")
                for error_idx in range(parser.num_errors):
                    error = parser.get_error(error_idx)
                    logger.error(f"  Error {error_idx}: {error}")
                return False
        
        logger.info(f"Successfully parsed ONNX model")
        logger.info(f"  Network inputs: {network.num_inputs}")
        logger.info(f"  Network outputs: {network.num_outputs}")
        logger.info(f"  Network layers: {network.num_layers}")
        
        # Create builder configuration
        config = builder.create_builder_config()
        
        # Set workspace size
        workspace_bytes = self.workspace_gb * (1 << 30)
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_bytes)
        logger.info(f"Workspace size: {self.workspace_gb} GB")
        
        # Configure precision modes
        if fp16:
            config.set_flag(trt.BuilderFlag.FP16)
            logger.info("FP16 mode enabled (Tensor Cores prefer NHWC)")
        
        if int8:
            config.set_flag(trt.BuilderFlag.INT8)
            logger.info("INT8 mode enabled")
            logger.warning("INT8 requires calibration - not implemented in this example")
        
        if strict_types:
            config.set_flag(trt.BuilderFlag.STRICT_TYPES)
            logger.info("Strict types enabled")
        
        # Configure dynamic shapes if provided
        if dynamic_shapes:
            logger.info("Configuring dynamic shapes:")
            profile = builder.create_optimization_profile()
            
            for input_name, shapes in dynamic_shapes.items():
                min_shape = shapes.get('min')
                opt_shape = shapes.get('opt')
                max_shape = shapes.get('max')
                
                if min_shape and opt_shape and max_shape:
                    profile.set_shape(input_name, min_shape, opt_shape, max_shape)
                    logger.info(f"  {input_name}:")
                    logger.info(f"    min: {min_shape}")
                    logger.info(f"    opt: {opt_shape}")
                    logger.info(f"    max: {max_shape}")
            
            config.add_optimization_profile(profile)
        
        # Configure NHWC algorithm selector
        if use_nhwc_selector:
            logger.info(f"Configuring NHWC algorithm selector (mode: {nhwc_mode})")
            
            if nhwc_mode == "prefer":
                selector = NHWCPreferringSelector(
                    prefer_nhwc=True,
                    verbose=self.verbose,
                    fallback_to_fastest=True,
                    min_nhwc_ratio=min_nhwc_ratio
                )
                logger.info(f"  Using NHWCPreferringSelector with min_ratio={min_nhwc_ratio}")
            elif nhwc_mode == "only":
                selector = NHWCOnlySelector(verbose=self.verbose)
                logger.info(f"  Using NHWCOnlySelector (strict mode)")
            else:
                logger.error(f"Unknown NHWC mode: {nhwc_mode}")
                return False
            
            config.algorithm_selector = selector
        else:
            logger.info("Using default TensorRT algorithm selection")
        
        # Build engine
        logger.info("Building TensorRT engine (this may take a while)...")
        logger.info("  TensorRT will profile all available tactics")
        logger.info("  Custom selector will prefer NHWC layouts")
        
        try:
            serialized_engine = builder.build_serialized_network(network, config)
            
            if serialized_engine is None:
                logger.error("Failed to build engine")
                return False
            
            logger.info("Engine built successfully!")
            
            # Save engine to file
            logger.info(f"Saving engine to: {self.engine_path}")
            with open(self.engine_path, 'wb') as f:
                f.write(serialized_engine)
            
            engine_size_mb = len(serialized_engine) / (1024 * 1024)
            logger.info(f"Engine size: {engine_size_mb:.2f} MB")
            
            return True
            
        except Exception as e:
            logger.error(f"Exception during engine building: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def inspect_engine(self) -> None:
        """
        Inspect the built engine to verify layout selection.
        """
        if not os.path.exists(self.engine_path):
            logger.error(f"Engine file not found: {self.engine_path}")
            return
        
        logger.info("="*80)
        logger.info("Inspecting Built Engine")
        logger.info("="*80)
        
        # Load engine
        runtime = trt.Runtime(self.trt_logger)
        with open(self.engine_path, 'rb') as f:
            engine = runtime.deserialize_cuda_engine(f.read())
        
        if engine is None:
            logger.error("Failed to load engine")
            return
        
        logger.info(f"Engine loaded successfully")
        logger.info(f"  Number of bindings: {engine.num_bindings}")
        logger.info(f"  Number of layers: {engine.num_layers}")
        
        # Inspect bindings (inputs/outputs)
        logger.info("\nEngine Bindings:")
        for i in range(engine.num_bindings):
            name = engine.get_binding_name(i)
            shape = engine.get_binding_shape(i)
            dtype = engine.get_binding_dtype(i)
            is_input = engine.binding_is_input(i)
            
            binding_type = "Input" if is_input else "Output"
            logger.info(f"  {binding_type} {i}: {name}")
            logger.info(f"    Shape: {shape}")
            logger.info(f"    Dtype: {dtype}")
        
        logger.info("\nNote: Use 'trt-engine-explorer' for detailed layer-by-layer analysis")
        logger.info("  python -m trt_engine_explorer.bin.explore " + self.engine_path)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Build TensorRT engine with NHWC layout forcing",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--onnx',
        type=str,
        required=True,
        help='Path to input ONNX model'
    )
    
    parser.add_argument(
        '--engine',
        type=str,
        required=True,
        help='Path to output TensorRT engine'
    )
    
    parser.add_argument(
        '--fp16',
        action='store_true',
        help='Enable FP16 precision mode (recommended for NHWC on Tensor Cores)'
    )
    
    parser.add_argument(
        '--int8',
        action='store_true',
        help='Enable INT8 precision mode'
    )
    
    parser.add_argument(
        '--strict-types',
        action='store_true',
        help='Enable strict type constraints'
    )
    
    parser.add_argument(
        '--workspace',
        type=int,
        default=8,
        help='Workspace size in GB'
    )
    
    parser.add_argument(
        '--nhwc-mode',
        type=str,
        choices=['prefer', 'only', 'none'],
        default='prefer',
        help='NHWC selection mode: prefer (with fallback), only (strict), none (disabled)'
    )
    
    parser.add_argument(
        '--min-nhwc-ratio',
        type=float,
        default=0.5,
        help='Minimum NHWC ratio for prefer mode (0.0-1.0)'
    )
    
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )
    
    parser.add_argument(
        '--inspect',
        action='store_true',
        help='Inspect engine after building'
    )
    
    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()
    
    # Validate inputs
    if not os.path.exists(args.onnx):
        logger.error(f"ONNX model not found: {args.onnx}")
        return 1
    
    # Create output directory if needed
    engine_dir = os.path.dirname(args.engine)
    if engine_dir and not os.path.exists(engine_dir):
        os.makedirs(engine_dir)
        logger.info(f"Created output directory: {engine_dir}")
    
    # Create builder
    builder = NHWCEngineBuilder(
        onnx_path=args.onnx,
        engine_path=args.engine,
        verbose=args.verbose,
        workspace_gb=args.workspace
    )
    
    # Build engine
    use_nhwc_selector = (args.nhwc_mode != 'none')
    
    success = builder.build_engine(
        fp16=args.fp16,
        int8=args.int8,
        strict_types=args.strict_types,
        use_nhwc_selector=use_nhwc_selector,
        nhwc_mode=args.nhwc_mode,
        min_nhwc_ratio=args.min_nhwc_ratio
    )
    
    if not success:
        logger.error("Engine building failed")
        return 1
    
    # Inspect engine if requested
    if args.inspect:
        builder.inspect_engine()
    
    logger.info("="*80)
    logger.info("Engine building completed successfully!")
    logger.info("="*80)
    logger.info("\nNext steps:")
    logger.info("  1. Test the engine with your inference code")
    logger.info("  2. Profile with trtexec:")
    logger.info(f"     trtexec --loadEngine={args.engine} --warmUp=500 --iterations=1000")
    logger.info("  3. Analyze with trt-engine-explorer:")
    logger.info(f"     python -m trt_engine_explorer.bin.explore {args.engine}")
    logger.info("  4. Compare performance with NCHW baseline")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
