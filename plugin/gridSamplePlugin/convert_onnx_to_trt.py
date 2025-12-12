#!/usr/bin/env python3
"""
Simple script to convert ONNX models with GridSample to TensorRT

This script helps users convert their ONNX models that contain GridSample
operators to TensorRT engines, even on older TensorRT versions (< 8.5).

Usage:
    python convert_onnx_to_trt.py model.onnx model.trt [--fp16]

Requirements:
    - TensorRT 8.2.x or compatible
    - libnvinfer_plugin.so with GridSample plugin
"""

import argparse
import sys
import os
import tensorrt as trt
import ctypes


def load_plugins():
    """Load TensorRT plugin library"""
    try:
        # Try to load from standard locations
        plugin_paths = [
            "libnvinfer_plugin.so",
            "/usr/lib/aarch64-linux-gnu/libnvinfer_plugin.so",
            "/usr/lib/x86_64-linux-gnu/libnvinfer_plugin.so",
        ]
        
        loaded = False
        for path in plugin_paths:
            try:
                ctypes.CDLL(path)
                print(f"✓ Loaded plugin library: {path}")
                loaded = True
                break
            except:
                continue
        
        if not loaded:
            print("✗ Could not load libnvinfer_plugin.so")
            print("  Please ensure the plugin library is in your LD_LIBRARY_PATH")
            return False
        
        return True
    except Exception as e:
        print(f"✗ Error loading plugins: {e}")
        return False


def convert_onnx_to_tensorrt(onnx_path, engine_path, fp16_mode=False, 
                             workspace_size=1<<30, verbose=False):
    """
    Convert ONNX model to TensorRT engine
    
    Args:
        onnx_path: Path to input ONNX model
        engine_path: Path to output TensorRT engine
        fp16_mode: Enable FP16 precision
        workspace_size: Maximum workspace size in bytes (default: 1GB)
        verbose: Enable verbose logging
    
    Returns:
        True if successful, False otherwise
    """
    
    if not os.path.exists(onnx_path):
        print(f"✗ ONNX file not found: {onnx_path}")
        return False
    
    print(f"\n{'='*60}")
    print(f"Converting ONNX to TensorRT")
    print(f"{'='*60}")
    print(f"Input:  {onnx_path}")
    print(f"Output: {engine_path}")
    print(f"FP16:   {fp16_mode}")
    print(f"{'='*60}\n")
    
    # Create logger
    log_level = trt.Logger.VERBOSE if verbose else trt.Logger.WARNING
    logger = trt.Logger(log_level)
    
    # Initialize plugins
    print("🔌 Initializing TensorRT plugins...")
    trt.init_libnvinfer_plugins(logger, "")
    print("✓ Plugins initialized\n")
    
    # Create builder
    print("🏗️  Creating TensorRT builder...")
    builder = trt.Builder(logger)
    
    # Create network with explicit batch
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    
    # Create ONNX parser
    parser = trt.OnnxParser(network, logger)
    
    # Parse ONNX model
    print(f"📖 Parsing ONNX model: {onnx_path}")
    with open(onnx_path, "rb") as f:
        onnx_data = f.read()
        if not parser.parse(onnx_data):
            print("✗ Failed to parse ONNX model!")
            print("\nErrors:")
            for error_idx in range(parser.num_errors):
                error = parser.get_error(error_idx)
                print(f"  [{error_idx}] {error}")
            return False
    
    print("✓ ONNX model parsed successfully\n")
    
    # Print network information
    print(f"📊 Network Information:")
    print(f"  Inputs: {network.num_inputs}")
    for i in range(network.num_inputs):
        input_tensor = network.get_input(i)
        print(f"    [{i}] {input_tensor.name}: {input_tensor.shape}")
    
    print(f"  Outputs: {network.num_outputs}")
    for i in range(network.num_outputs):
        output_tensor = network.get_output(i)
        print(f"    [{i}] {output_tensor.name}: {output_tensor.shape}")
    
    print(f"  Layers: {network.num_layers}")
    
    # Check for GridSample layers
    has_grid_sample = False
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        if "GridSample" in layer.name or layer.type == trt.LayerType.PLUGIN_V2:
            has_grid_sample = True
            print(f"    Found layer: {layer.name} (type: {layer.type})")
    
    if has_grid_sample:
        print("  ✓ GridSample layer detected - plugin will be used")
    print()
    
    # Configure builder
    print("⚙️  Configuring builder...")
    config = builder.create_builder_config()
    config.max_workspace_size = workspace_size
    
    if fp16_mode:
        if builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
            print("  ✓ FP16 mode enabled")
        else:
            print("  ⚠ FP16 not supported on this platform, using FP32")
    
    print(f"  Workspace size: {workspace_size / (1<<20):.0f} MB\n")
    
    # Build engine
    print("🔨 Building TensorRT engine...")
    print("  This may take several minutes depending on model complexity...")
    
    engine = builder.build_engine(network, config)
    
    if engine is None:
        print("✗ Failed to build TensorRT engine!")
        return False
    
    print("✓ Engine built successfully\n")
    
    # Serialize and save engine
    print(f"💾 Saving engine to: {engine_path}")
    with open(engine_path, "wb") as f:
        f.write(engine.serialize())
    
    file_size = os.path.getsize(engine_path) / (1024 * 1024)
    print(f"✓ Engine saved ({file_size:.2f} MB)\n")
    
    print(f"{'='*60}")
    print("✓ Conversion completed successfully!")
    print(f"{'='*60}\n")
    
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Convert ONNX models with GridSample to TensorRT",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic conversion
  python convert_onnx_to_trt.py model.onnx model.trt
  
  # Enable FP16 precision
  python convert_onnx_to_trt.py model.onnx model.trt --fp16
  
  # Increase workspace size and enable verbose logging
  python convert_onnx_to_trt.py model.onnx model.trt --workspace 2048 --verbose

Note:
  This script requires the GridSample plugin to be compiled into
  libnvinfer_plugin.so. Make sure you have built TensorRT-OSS with
  the GridSample plugin included.
        """
    )
    
    parser.add_argument("onnx_model", help="Path to input ONNX model")
    parser.add_argument("trt_engine", help="Path to output TensorRT engine")
    parser.add_argument("--fp16", action="store_true", 
                       help="Enable FP16 precision mode")
    parser.add_argument("--workspace", type=int, default=1024,
                       help="Maximum workspace size in MB (default: 1024)")
    parser.add_argument("--verbose", action="store_true",
                       help="Enable verbose logging")
    
    args = parser.parse_args()
    
    # Load plugins
    if not load_plugins():
        print("\n⚠ Warning: Could not load plugin library")
        print("  Conversion may fail if model contains GridSample operators")
        response = input("\nContinue anyway? (y/N): ")
        if response.lower() != 'y':
            return 1
    
    # Convert model
    workspace_bytes = args.workspace * (1 << 20)  # Convert MB to bytes
    
    success = convert_onnx_to_tensorrt(
        args.onnx_model,
        args.trt_engine,
        fp16_mode=args.fp16,
        workspace_size=workspace_bytes,
        verbose=args.verbose
    )
    
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
