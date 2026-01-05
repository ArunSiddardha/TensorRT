#!/usr/bin/env python3
"""
TensorRT Engine Builder for QDQ ONNX Models

This script builds optimized TensorRT engines from QDQ (Quantize-Dequantize) ONNX models
with proper INT8 support for maximum performance.

Usage:
    python build_qdq_engine.py --onnx model.onnx --engine model.engine --precision int8
    python build_qdq_engine.py --onnx model.onnx --engine model.engine --precision fp16
    
For dynamic shapes:
    python build_qdq_engine.py --onnx model.onnx --engine model.engine --precision int8 \\
        --min-shape 1,3,640,640 --opt-shape 1,3,640,640 --max-shape 8,3,640,640

SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
"""

import argparse
import os
import sys
import time
import tensorrt as trt
import numpy as np


class EngineBuilder:
    """Builder for TensorRT engines from QDQ ONNX models."""
    
    def __init__(self, onnx_path, verbose=False):
        """
        Initialize the engine builder.
        
        Args:
            onnx_path: Path to the QDQ ONNX model
            verbose: Enable verbose logging
        """
        self.onnx_path = onnx_path
        self.logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.INFO)
        
        # Check TensorRT version
        trt_version = [int(x) for x in trt.__version__.split('.')]
        self.trt_major = trt_version[0]
        self.trt_minor = trt_version[1] if len(trt_version) > 1 else 0
        
        print(f"TensorRT Version: {trt.__version__}")
        print(f"Building engine from: {onnx_path}")
    
    def build_engine(self, engine_path, precision='int8', workspace_size=4,
                    min_shape=None, opt_shape=None, max_shape=None,
                    enable_tactics_optimization=True, timing_cache_path=None):
        """
        Build TensorRT engine from QDQ ONNX model.
        
        Args:
            engine_path: Path to save the TensorRT engine
            precision: Precision mode ('int8', 'fp16', 'fp32')
            workspace_size: Workspace size in GB
            min_shape: Minimum input shape for dynamic shapes (dict or tuple)
            opt_shape: Optimal input shape for dynamic shapes (dict or tuple)
            max_shape: Maximum input shape for dynamic shapes (dict or tuple)
            enable_tactics_optimization: Enable tactics optimization
            timing_cache_path: Path to timing cache file
            
        Returns:
            Serialized engine bytes or None on failure
        """
        builder = trt.Builder(self.logger)
        
        # Create network with appropriate flags
        network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        
        # CRITICAL: Enable strongly-typed mode for QDQ models (TensorRT 10.x+)
        if self.trt_major >= 10:
            print("Enabling STRONGLY_TYPED mode for QDQ model (TensorRT 10.x+)")
            network_flags |= 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
        
        network = builder.create_network(network_flags)
        parser = trt.OnnxParser(network, self.logger)
        
        # Parse ONNX model
        print("Parsing ONNX model...")
        with open(self.onnx_path, 'rb') as model_file:
            if not parser.parse(model_file.read()):
                print('ERROR: Failed to parse the ONNX file.')
                for error_idx in range(parser.num_errors):
                    print(parser.get_error(error_idx))
                return None
        
        print(f"Successfully parsed ONNX model with {network.num_layers} layers")
        
        # Create builder config
        config = builder.create_builder_config()
        
        # Set workspace size
        workspace_bytes = int(workspace_size * (1024 ** 3))
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_bytes)
        print(f"Workspace size: {workspace_size} GB")
        
        # Configure precision
        print(f"Target precision: {precision.upper()}")
        
        if precision.lower() == 'int8':
            config.set_flag(trt.BuilderFlag.INT8)
            print("INT8 mode enabled")
            
            # IMPORTANT: For pure INT8 QDQ models, do NOT enable FP16
            # Enabling FP16 creates mixed precision which reduces INT8 benefits
            print("Note: FP16 flag NOT set for pure INT8 execution")
            
        elif precision.lower() == 'fp16':
            config.set_flag(trt.BuilderFlag.FP16)
            print("FP16 mode enabled")
            
        elif precision.lower() == 'mixed':
            # Mixed precision: INT8 + FP16 fallback
            config.set_flag(trt.BuilderFlag.INT8)
            config.set_flag(trt.BuilderFlag.FP16)
            print("Mixed precision mode enabled (INT8 + FP16)")
        
        # Set precision constraints (for TensorRT < 10.12)
        if self.trt_major < 10 or (self.trt_major == 10 and self.trt_minor < 12):
            try:
                config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
                config.set_flag(trt.BuilderFlag.DIRECT_IO)
                print("Precision constraint flags enabled (TensorRT < 10.12)")
            except:
                pass
        
        # Optimize tactics
        if enable_tactics_optimization:
            # Disable CUDNN tactics for better INT8 performance
            tactic_sources = config.get_tactic_sources()
            tactic_sources &= ~(1 << int(trt.TacticSource.CUDNN))
            config.set_tactic_sources(tactic_sources)
            print("CUDNN tactics disabled for better INT8 performance")
        
        # Setup timing cache
        if timing_cache_path:
            if os.path.exists(timing_cache_path):
                print(f"Loading timing cache from: {timing_cache_path}")
                with open(timing_cache_path, 'rb') as cache_file:
                    cache = config.create_timing_cache(cache_file.read())
                    config.set_timing_cache(cache, ignore_mismatch=False)
            else:
                print(f"Creating new timing cache: {timing_cache_path}")
                cache = config.create_timing_cache(b"")
                config.set_timing_cache(cache, ignore_mismatch=False)
        
        # Handle dynamic shapes
        if min_shape is not None and opt_shape is not None and max_shape is not None:
            print("Configuring dynamic shapes...")
            profile = builder.create_optimization_profile()
            
            # Get input names
            num_inputs = network.num_inputs
            
            if isinstance(min_shape, dict):
                # Dictionary format: {input_name: shape}
                for input_name, min_s in min_shape.items():
                    opt_s = opt_shape[input_name]
                    max_s = max_shape[input_name]
                    profile.set_shape(input_name, min=min_s, opt=opt_s, max=max_s)
                    print(f"  {input_name}: min={min_s}, opt={opt_s}, max={max_s}")
            else:
                # Tuple/list format: assume single input
                if num_inputs == 1:
                    input_name = network.get_input(0).name
                    profile.set_shape(input_name, min=min_shape, opt=opt_shape, max=max_shape)
                    print(f"  {input_name}: min={min_shape}, opt={opt_shape}, max={max_shape}")
                else:
                    print(f"ERROR: Model has {num_inputs} inputs but shapes provided as tuple/list")
                    print("Please provide shapes as dictionary: {input_name: shape}")
                    return None
            
            config.add_optimization_profile(profile)
        
        # Build engine
        print("\n" + "="*60)
        print("Building TensorRT engine...")
        print("This may take several minutes depending on model complexity...")
        print("="*60 + "\n")
        
        start_time = time.time()
        serialized_engine = builder.build_serialized_network(network, config)
        build_time = time.time() - start_time
        
        if serialized_engine is None:
            print("ERROR: Failed to build engine")
            return None
        
        print(f"\nEngine built successfully in {build_time:.2f} seconds")
        
        # Save timing cache
        if timing_cache_path:
            cache = config.get_timing_cache()
            if cache:
                with cache.serialize() as buffer:
                    with open(timing_cache_path, 'wb') as cache_file:
                        cache_file.write(buffer)
                print(f"Timing cache saved to: {timing_cache_path}")
        
        # Save engine
        print(f"Saving engine to: {engine_path}")
        with open(engine_path, 'wb') as engine_file:
            engine_file.write(serialized_engine)
        
        # Print engine info
        engine_size_mb = len(serialized_engine) / (1024 ** 2)
        print(f"Engine size: {engine_size_mb:.2f} MB")
        
        return serialized_engine
    
    def inspect_engine(self, engine_path):
        """
        Inspect the built engine to verify INT8 usage.
        
        Args:
            engine_path: Path to the TensorRT engine file
        """
        print("\n" + "="*60)
        print("Inspecting Engine")
        print("="*60 + "\n")
        
        with open(engine_path, 'rb') as f:
            runtime = trt.Runtime(self.logger)
            engine = runtime.deserialize_cuda_engine(f.read())
        
        if engine is None:
            print("ERROR: Failed to load engine")
            return
        
        print(f"Engine name: {engine.name}")
        print(f"Number of bindings: {engine.num_bindings}")
        print(f"Number of optimization profiles: {engine.num_optimization_profiles}")
        
        # Print binding information
        print("\nBindings:")
        for i in range(engine.num_bindings):
            binding_name = engine.get_binding_name(i)
            binding_shape = engine.get_binding_shape(i)
            binding_dtype = engine.get_binding_dtype(i)
            is_input = engine.binding_is_input(i)
            
            print(f"  [{i}] {binding_name}:")
            print(f"      Shape: {binding_shape}")
            print(f"      Type: {binding_dtype}")
            print(f"      Direction: {'INPUT' if is_input else 'OUTPUT'}")
        
        # Inspect layers (if available)
        try:
            inspector = engine.create_engine_inspector()
            layer_info = inspector.get_engine_information(trt.LayerInformationFormat.JSON)
            
            # Count precision usage
            import json
            info_dict = json.loads(layer_info)
            
            precision_count = {}
            if 'Layers' in info_dict:
                for layer in info_dict['Layers']:
                    if 'Precision' in layer:
                        prec = layer['Precision']
                        precision_count[prec] = precision_count.get(prec, 0) + 1
            
            if precision_count:
                print("\nLayer Precision Distribution:")
                for prec, count in sorted(precision_count.items()):
                    print(f"  {prec}: {count} layers")
            
            # Save detailed inspection to file
            inspection_file = engine_path.replace('.engine', '_inspection.json')
            with open(inspection_file, 'w') as f:
                f.write(layer_info)
            print(f"\nDetailed inspection saved to: {inspection_file}")
            
        except Exception as e:
            print(f"\nNote: Detailed layer inspection not available: {e}")


def parse_shape(shape_str):
    """Parse shape string like '1,3,640,640' to tuple."""
    if not shape_str:
        return None
    return tuple(map(int, shape_str.split(',')))


def main():
    parser = argparse.ArgumentParser(
        description='Build TensorRT engine from QDQ ONNX model',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Build INT8 engine
  python build_qdq_engine.py --onnx model.onnx --engine model_int8.engine --precision int8
  
  # Build FP16 engine
  python build_qdq_engine.py --onnx model.onnx --engine model_fp16.engine --precision fp16
  
  # Build with dynamic shapes
  python build_qdq_engine.py --onnx model.onnx --engine model.engine --precision int8 \\
      --min-shape 1,3,640,640 --opt-shape 1,3,640,640 --max-shape 8,3,640,640
  
  # Build with timing cache
  python build_qdq_engine.py --onnx model.onnx --engine model.engine --precision int8 \\
      --timing-cache timing.cache
        """
    )
    
    parser.add_argument('--onnx', required=True, help='Path to QDQ ONNX model')
    parser.add_argument('--engine', required=True, help='Path to save TensorRT engine')
    parser.add_argument('--precision', default='int8', choices=['int8', 'fp16', 'fp32', 'mixed'],
                       help='Precision mode (default: int8)')
    parser.add_argument('--workspace', type=float, default=4.0,
                       help='Workspace size in GB (default: 4.0)')
    parser.add_argument('--min-shape', type=str, default=None,
                       help='Minimum input shape (e.g., 1,3,640,640)')
    parser.add_argument('--opt-shape', type=str, default=None,
                       help='Optimal input shape (e.g., 1,3,640,640)')
    parser.add_argument('--max-shape', type=str, default=None,
                       help='Maximum input shape (e.g., 8,3,640,640)')
    parser.add_argument('--timing-cache', type=str, default=None,
                       help='Path to timing cache file')
    parser.add_argument('--no-tactics-opt', action='store_true',
                       help='Disable tactics optimization')
    parser.add_argument('--inspect', action='store_true',
                       help='Inspect the built engine')
    parser.add_argument('--verbose', action='store_true',
                       help='Enable verbose logging')
    
    args = parser.parse_args()
    
    # Validate inputs
    if not os.path.exists(args.onnx):
        print(f"ERROR: ONNX file not found: {args.onnx}")
        sys.exit(1)
    
    # Parse shapes
    min_shape = parse_shape(args.min_shape)
    opt_shape = parse_shape(args.opt_shape)
    max_shape = parse_shape(args.max_shape)
    
    # Validate shape arguments
    if any([min_shape, opt_shape, max_shape]):
        if not all([min_shape, opt_shape, max_shape]):
            print("ERROR: If using dynamic shapes, must provide --min-shape, --opt-shape, and --max-shape")
            sys.exit(1)
    
    # Build engine
    builder = EngineBuilder(args.onnx, verbose=args.verbose)
    
    serialized_engine = builder.build_engine(
        engine_path=args.engine,
        precision=args.precision,
        workspace_size=args.workspace,
        min_shape=min_shape,
        opt_shape=opt_shape,
        max_shape=max_shape,
        enable_tactics_optimization=not args.no_tactics_opt,
        timing_cache_path=args.timing_cache
    )
    
    if serialized_engine is None:
        print("\nEngine build FAILED")
        sys.exit(1)
    
    print("\n" + "="*60)
    print("Engine build SUCCESSFUL")
    print("="*60)
    
    # Inspect engine if requested
    if args.inspect:
        builder.inspect_engine(args.engine)
    
    print("\nNext steps:")
    print(f"1. Test the engine with your inference code")
    print(f"2. Compare performance with FP16/FP32 engines")
    print(f"3. Use --inspect flag to verify INT8 layer usage")
    print(f"\nEngine saved to: {args.engine}")


if __name__ == '__main__':
    main()
