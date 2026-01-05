#!/usr/bin/env python3
"""
QDQ ONNX to TensorRT Engine Builder

This script demonstrates how to properly build TensorRT engines from QDQ ONNX models
to achieve optimal INT8 performance.

Usage:
    python qdq_engine_builder.py --onnx model_qdq.onnx --engine model_int8.engine
    python qdq_engine_builder.py --onnx model_qdq.onnx --engine model_int8_fp16.engine --fp16

SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
"""

import argparse
import os
import sys
import tensorrt as trt
import onnx


def check_qdq_model(onnx_file_path):
    """
    Verify that the ONNX model contains QDQ nodes.
    
    Args:
        onnx_file_path: Path to ONNX model file
        
    Returns:
        bool: True if model has QDQ nodes, False otherwise
    """
    print(f"Checking ONNX model: {onnx_file_path}")
    
    try:
        model = onnx.load(onnx_file_path)
    except Exception as e:
        print(f"ERROR: Failed to load ONNX model: {e}")
        return False
    
    quantize_nodes = []
    dequantize_nodes = []
    
    for node in model.graph.node:
        if node.op_type == "QuantizeLinear":
            quantize_nodes.append(node.name)
        elif node.op_type == "DequantizeLinear":
            dequantize_nodes.append(node.name)
    
    print(f"  Found {len(quantize_nodes)} QuantizeLinear nodes")
    print(f"  Found {len(dequantize_nodes)} DequantizeLinear nodes")
    
    if len(quantize_nodes) == 0 or len(dequantize_nodes) == 0:
        print("  WARNING: No QDQ nodes found! This may not be a properly quantized model.")
        print("  The engine will be built, but INT8 performance may not be optimal.")
        return False
    
    print("  ✓ Model contains QDQ nodes")
    return True


def build_engine_strongly_typed(onnx_file_path, engine_file_path, fp16=False, 
                                workspace_size=4, verbose=False):
    """
    Build TensorRT engine from QDQ ONNX model using strongly-typed mode.
    This is the recommended approach for TensorRT 10.x and later.
    
    Args:
        onnx_file_path: Path to the QDQ ONNX model
        engine_file_path: Path to save the TensorRT engine
        fp16: Whether to enable FP16 mode (for mixed precision)
        workspace_size: Workspace size in GB
        verbose: Enable verbose logging
        
    Returns:
        bool: True if successful, False otherwise
    """
    # Set up logger
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.INFO)
    
    print("\n" + "="*80)
    print("Building TensorRT Engine from QDQ ONNX Model")
    print("="*80)
    print(f"Input ONNX: {onnx_file_path}")
    print(f"Output Engine: {engine_file_path}")
    print(f"Mode: Strongly-Typed (INT8 from QDQ nodes)")
    print(f"FP16 Enabled: {fp16}")
    print(f"Workspace Size: {workspace_size} GB")
    print("="*80 + "\n")
    
    # Create builder
    builder = trt.Builder(logger)
    
    # CRITICAL: Use STRONGLY_TYPED flag for QDQ models
    # This ensures TensorRT respects the quantization annotations in the ONNX graph
    print("Creating network with STRONGLY_TYPED flag...")
    network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(network_flags)
    
    # Parse ONNX model
    print("Parsing ONNX model...")
    parser = trt.OnnxParser(network, logger)
    
    try:
        with open(onnx_file_path, 'rb') as model:
            if not parser.parse(model.read()):
                print('ERROR: Failed to parse the ONNX file.')
                for error in range(parser.num_errors):
                    print(f"  Error {error}: {parser.get_error(error)}")
                return False
    except Exception as e:
        print(f"ERROR: Failed to read ONNX file: {e}")
        return False
    
    print(f"  ✓ Successfully parsed ONNX model")
    print(f"  Network has {network.num_layers} layers")
    print(f"  Network has {network.num_inputs} inputs")
    print(f"  Network has {network.num_outputs} outputs")
    
    # Configure builder
    print("\nConfiguring builder...")
    config = builder.create_builder_config()
    
    # Set memory pool limit
    workspace_bytes = int(workspace_size * (1024 ** 3))
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_bytes)
    print(f"  Workspace size: {workspace_size} GB")
    
    # Enable FP16 if requested (for mixed INT8/FP16 precision)
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
        print(f"  ✓ FP16 mode enabled (mixed INT8/FP16 precision)")
    
    # IMPORTANT: For strongly-typed networks, do NOT set INT8 flag
    # The precision is already defined in the QDQ nodes
    print(f"  Note: INT8 flag NOT set (precision defined by QDQ nodes)")
    
    # Set optimization profiles for dynamic shapes (if needed)
    print("\nChecking for dynamic shapes...")
    has_dynamic_shapes = False
    for i in range(network.num_inputs):
        input_tensor = network.get_input(i)
        if -1 in input_tensor.shape:
            has_dynamic_shapes = True
            print(f"  Input '{input_tensor.name}' has dynamic shape: {input_tensor.shape}")
    
    if has_dynamic_shapes:
        print("  WARNING: Dynamic shapes detected. You may need to set optimization profiles.")
        print("  This script uses default profiles. Adjust for your specific use case.")
        
        profile = builder.create_optimization_profile()
        for i in range(network.num_inputs):
            input_tensor = network.get_input(i)
            if -1 in input_tensor.shape:
                # Default profile: batch size 1, 4, 8
                # Adjust these values based on your actual usage
                shape_list = list(input_tensor.shape)
                
                min_shape = tuple(1 if x == -1 else x for x in shape_list)
                opt_shape = tuple(4 if x == -1 else x for x in shape_list)
                max_shape = tuple(8 if x == -1 else x for x in shape_list)
                
                profile.set_shape(input_tensor.name, min_shape, opt_shape, max_shape)
                print(f"    Profile for '{input_tensor.name}':")
                print(f"      Min: {min_shape}")
                print(f"      Opt: {opt_shape}")
                print(f"      Max: {max_shape}")
        
        config.add_optimization_profile(profile)
    else:
        print("  ✓ No dynamic shapes detected")
    
    # Build engine
    print("\n" + "="*80)
    print("Building TensorRT engine...")
    print("This may take several minutes depending on model complexity...")
    print("="*80 + "\n")
    
    try:
        serialized_engine = builder.build_serialized_network(network, config)
    except Exception as e:
        print(f"ERROR: Failed to build engine: {e}")
        return False
    
    if serialized_engine is None:
        print("ERROR: Failed to build engine (returned None)")
        return False
    
    # Save engine
    print(f"\nSaving engine to {engine_file_path}...")
    try:
        with open(engine_file_path, 'wb') as f:
            f.write(serialized_engine)
    except Exception as e:
        print(f"ERROR: Failed to save engine: {e}")
        return False
    
    # Get file size
    engine_size_mb = os.path.getsize(engine_file_path) / (1024 ** 2)
    
    print("\n" + "="*80)
    print("✓ Engine built successfully!")
    print("="*80)
    print(f"Engine file: {engine_file_path}")
    print(f"Engine size: {engine_size_mb:.2f} MB")
    print("="*80 + "\n")
    
    return True


def build_engine_legacy(onnx_file_path, engine_file_path, fp16=True, 
                       workspace_size=4, verbose=False):
    """
    Build TensorRT engine from QDQ ONNX model using legacy method.
    This is for TensorRT 8.x/9.x without strongly-typed support.
    
    Args:
        onnx_file_path: Path to the QDQ ONNX model
        engine_file_path: Path to save the TensorRT engine
        fp16: Whether to enable FP16 mode
        workspace_size: Workspace size in GB
        verbose: Enable verbose logging
        
    Returns:
        bool: True if successful, False otherwise
    """
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.INFO)
    
    print("\n" + "="*80)
    print("Building TensorRT Engine (Legacy Method)")
    print("="*80)
    print(f"Input ONNX: {onnx_file_path}")
    print(f"Output Engine: {engine_file_path}")
    print(f"Mode: Legacy (INT8 + Precision Constraints)")
    print(f"FP16 Enabled: {fp16}")
    print("="*80 + "\n")
    
    builder = trt.Builder(logger)
    
    # Use explicit batch
    network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(network_flags)
    
    parser = trt.OnnxParser(network, logger)
    
    try:
        with open(onnx_file_path, 'rb') as model:
            if not parser.parse(model.read()):
                print('ERROR: Failed to parse the ONNX file.')
                for error in range(parser.num_errors):
                    print(f"  Error {error}: {parser.get_error(error)}")
                return False
    except Exception as e:
        print(f"ERROR: Failed to read ONNX file: {e}")
        return False
    
    print(f"  ✓ Successfully parsed ONNX model")
    
    config = builder.create_builder_config()
    workspace_bytes = int(workspace_size * (1024 ** 3))
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_bytes)
    
    # Enable INT8 and FP16
    config.set_flag(trt.BuilderFlag.INT8)
    print("  ✓ INT8 flag enabled")
    
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
        print("  ✓ FP16 flag enabled")
    
    # CRITICAL: Set precision constraints for QDQ models
    # These flags ensure TensorRT respects the quantization annotations
    config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
    config.set_flag(trt.BuilderFlag.DIRECT_IO)
    print("  ✓ Precision constraints enabled")
    
    print("\nBuilding engine...")
    try:
        serialized_engine = builder.build_serialized_network(network, config)
    except Exception as e:
        print(f"ERROR: Failed to build engine: {e}")
        return False
    
    if serialized_engine is None:
        print("ERROR: Failed to build engine")
        return False
    
    try:
        with open(engine_file_path, 'wb') as f:
            f.write(serialized_engine)
    except Exception as e:
        print(f"ERROR: Failed to save engine: {e}")
        return False
    
    engine_size_mb = os.path.getsize(engine_file_path) / (1024 ** 2)
    
    print("\n" + "="*80)
    print("✓ Engine built successfully!")
    print("="*80)
    print(f"Engine file: {engine_file_path}")
    print(f"Engine size: {engine_size_mb:.2f} MB")
    print("="*80 + "\n")
    
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Build TensorRT engine from QDQ ONNX model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Build INT8 engine from QDQ ONNX (recommended for TensorRT 10.x+)
  python qdq_engine_builder.py --onnx model_qdq.onnx --engine model_int8.engine
  
  # Build mixed INT8/FP16 engine
  python qdq_engine_builder.py --onnx model_qdq.onnx --engine model_int8_fp16.engine --fp16
  
  # Use legacy method (for TensorRT 8.x/9.x)
  python qdq_engine_builder.py --onnx model_qdq.onnx --engine model_int8.engine --legacy
  
  # Enable verbose logging
  python qdq_engine_builder.py --onnx model_qdq.onnx --engine model_int8.engine --verbose
        """
    )
    
    parser.add_argument(
        "--onnx",
        type=str,
        required=True,
        help="Path to input QDQ ONNX model"
    )
    
    parser.add_argument(
        "--engine",
        type=str,
        required=True,
        help="Path to output TensorRT engine file"
    )
    
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Enable FP16 mode for mixed INT8/FP16 precision (recommended)"
    )
    
    parser.add_argument(
        "--workspace",
        type=int,
        default=4,
        help="Workspace size in GB (default: 4)"
    )
    
    parser.add_argument(
        "--legacy",
        action="store_true",
        help="Use legacy build method (for TensorRT 8.x/9.x)"
    )
    
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )
    
    parser.add_argument(
        "--skip-check",
        action="store_true",
        help="Skip QDQ node verification"
    )
    
    args = parser.parse_args()
    
    # Check if ONNX file exists
    if not os.path.exists(args.onnx):
        print(f"ERROR: ONNX file not found: {args.onnx}")
        return 1
    
    # Check TensorRT version
    trt_version = trt.__version__
    print(f"TensorRT version: {trt_version}")
    
    major_version = int(trt_version.split('.')[0])
    
    # Verify QDQ model
    if not args.skip_check:
        check_qdq_model(args.onnx)
    
    # Build engine
    if args.legacy or major_version < 10:
        if major_version >= 10 and args.legacy:
            print("\nWARNING: Using legacy method with TensorRT 10.x+")
            print("Consider using strongly-typed mode (remove --legacy flag) for better performance\n")
        
        success = build_engine_legacy(
            args.onnx,
            args.engine,
            fp16=args.fp16,
            workspace_size=args.workspace,
            verbose=args.verbose
        )
    else:
        success = build_engine_strongly_typed(
            args.onnx,
            args.engine,
            fp16=args.fp16,
            workspace_size=args.workspace,
            verbose=args.verbose
        )
    
    if success:
        print("\nNext steps:")
        print("1. Verify INT8 usage with: trtexec --loadEngine={} --dumpLayerInfo".format(args.engine))
        print("2. Benchmark performance with: trtexec --loadEngine={} --iterations=100".format(args.engine))
        print("3. Compare with FP16 engine to measure speedup")
        return 0
    else:
        print("\nEngine build failed. Please check the error messages above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
