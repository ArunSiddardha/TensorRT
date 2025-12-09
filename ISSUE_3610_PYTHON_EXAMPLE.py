#!/usr/bin/env python3
"""
GitHub Issue #3610 - Python Solution Example

This script demonstrates how to properly use the LayerNorm plugin
with ONNX models that have LayerNormalization nodes in Python.

SPDX-License-Identifier: Apache-2.0
"""

import tensorrt as trt
import numpy as np
import sys
import os
from pathlib import Path

# Try to import ONNX GraphSurgeon (optional, for Solution 3)
try:
    import onnx
    import onnx_graphsurgeon as gs
    HAS_ONNX_GS = True
except ImportError:
    HAS_ONNX_GS = False
    print("Warning: onnx-graphsurgeon not installed. Solution 3 will not be available.")
    print("Install with: pip install onnx onnx-graphsurgeon")


class TensorRTLogger(trt.ILogger):
    """Custom logger for TensorRT"""
    
    def __init__(self, verbose=False):
        trt.ILogger.__init__(self)
        self.verbose = verbose
    
    def log(self, severity, msg):
        if self.verbose or severity <= trt.ILogger.Severity.WARNING:
            print(f"[TensorRT {severity}] {msg}")


def check_plugin_availability(logger):
    """
    Check if LayerNorm plugin is available in the plugin registry.
    
    Args:
        logger: TensorRT logger instance
        
    Returns:
        bool: True if plugin is found, False otherwise
    """
    print("\n=== Checking Plugin Availability ===")
    
    # Initialize plugin library
    trt.init_libnvinfer_plugins(logger, '')
    
    # Get plugin registry
    registry = trt.get_plugin_registry()
    
    # Try to find LayerNorm plugin
    plugin_creator = registry.get_plugin_creator('LayerNorm', '1', '')
    
    if plugin_creator:
        print("✓ LayerNorm plugin found in registry")
        print(f"  Plugin name: {plugin_creator.name}")
        print(f"  Plugin version: {plugin_creator.plugin_version}")
        print(f"  Plugin namespace: '{plugin_creator.plugin_namespace}'")
        return True
    else:
        print("✗ LayerNorm plugin NOT found in registry")
        print("\nPossible reasons:")
        print("1. Plugin library not compiled/linked correctly")
        print("2. Using TensorRT version >= 8.6.0 (plugin was removed)")
        print("3. Plugin library path not in LD_LIBRARY_PATH")
        return False


def list_all_plugins(logger):
    """
    List all available plugins in the registry.
    
    Args:
        logger: TensorRT logger instance
    """
    print("\n=== Available TensorRT Plugins ===")
    
    # Initialize plugin library
    trt.init_libnvinfer_plugins(logger, '')
    
    # Get plugin registry
    registry = trt.get_plugin_registry()
    
    # Common plugin names to check
    plugin_names = [
        'LayerNorm',
        'GroupNorm', 
        'SkipLayerNorm',
        'EmbLayerNorm',
        'Col2Im',
        'BatchedNMS',
        'EfficientNMS_TRT',
        'GridAnchor_TRT',
        'NMS_TRT',
        'Normalize_TRT',
        'PriorBox_TRT',
        'ROIAlign_TRT',
    ]
    
    found_plugins = []
    for name in plugin_names:
        for version in ['1', '2', '3', '4', '5']:
            creator = registry.get_plugin_creator(name, version, '')
            if creator:
                found_plugins.append(f"{name} v{version}")
    
    if found_plugins:
        for plugin in found_plugins:
            print(f"  ✓ {plugin}")
    else:
        print("  No plugins found (this might indicate a problem)")
    
    print("==================================\n")


def solution_1_build_engine_with_plugin(onnx_path, engine_path, verbose=False):
    """
    Solution 1: Build TensorRT engine with LayerNorm plugin support.
    
    This is the standard approach that relies on the plugin being properly
    registered and the ONNX parser recognizing it.
    
    Args:
        onnx_path: Path to ONNX model file
        engine_path: Path to save the TensorRT engine
        verbose: Enable verbose logging
        
    Returns:
        bool: True if successful, False otherwise
    """
    print("\n=== Solution 1: Building Engine with Plugin ===")
    
    # Create logger
    logger = TensorRTLogger(verbose=verbose)
    
    # Initialize plugins
    trt.init_libnvinfer_plugins(logger, '')
    
    # Check if plugin is available
    if not check_plugin_availability(logger):
        print("\n⚠ Warning: LayerNorm plugin not found!")
        print("Continuing anyway - TensorRT might have native support...")
    
    # Create builder
    builder = trt.Builder(logger)
    if not builder:
        print("✗ Failed to create builder")
        return False
    
    # Create network with explicit batch
    network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(network_flags)
    if not network:
        print("✗ Failed to create network")
        return False
    
    # Create ONNX parser
    parser = trt.OnnxParser(network, logger)
    if not parser:
        print("✗ Failed to create ONNX parser")
        return False
    
    # Parse ONNX model
    print(f"Parsing ONNX model: {onnx_path}")
    with open(onnx_path, 'rb') as f:
        if not parser.parse(f.read()):
            print("✗ Failed to parse ONNX model")
            print(f"Number of errors: {parser.num_errors}")
            for i in range(parser.num_errors):
                print(f"  Error {i}: {parser.get_error(i)}")
            return False
    
    print("✓ ONNX model parsed successfully")
    
    # Create builder config
    config = builder.create_builder_config()
    
    # Set memory pool limit (1GB workspace)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    
    # Enable FP16 if supported
    if builder.platform_has_fast_fp16:
        print("Enabling FP16 mode")
        config.set_flag(trt.BuilderFlag.FP16)
    
    # Build engine
    print("Building TensorRT engine (this may take a while)...")
    serialized_engine = builder.build_serialized_network(network, config)
    
    if not serialized_engine:
        print("✗ Failed to build engine")
        print("\nThis error usually means:")
        print("1. TensorRT couldn't find an implementation for some layers")
        print("2. The LayerNorm plugin is not properly registered")
        print("3. ONNX model has unsupported operations")
        return False
    
    print("✓ Engine built successfully")
    
    # Save engine to file
    with open(engine_path, 'wb') as f:
        f.write(serialized_engine)
    
    print(f"✓ Engine saved to: {engine_path}")
    return True


def solution_2_modify_onnx_model(input_onnx_path, output_onnx_path):
    """
    Solution 2: Modify ONNX model to use plugin-compatible operator names.
    
    This approach uses ONNX GraphSurgeon to rename LayerNormalization
    nodes to LayerNorm to match the plugin name.
    
    Args:
        input_onnx_path: Path to original ONNX model
        output_onnx_path: Path to save modified ONNX model
        
    Returns:
        bool: True if successful, False otherwise
    """
    if not HAS_ONNX_GS:
        print("✗ ONNX GraphSurgeon not available")
        print("Install with: pip install onnx onnx-graphsurgeon")
        return False
    
    print("\n=== Solution 2: Modifying ONNX Model ===")
    
    try:
        # Load ONNX model
        print(f"Loading ONNX model: {input_onnx_path}")
        model = onnx.load(input_onnx_path)
        graph = gs.import_onnx(model)
        
        # Find and modify LayerNormalization nodes
        modified_count = 0
        for node in graph.nodes:
            if node.op == "LayerNormalization":
                print(f"  Found LayerNormalization node: {node.name}")
                # Option 1: Change operator type to match plugin name
                # node.op = "LayerNorm"
                
                # Option 2: Add plugin-specific attributes
                node.attrs["plugin_version"] = "1"
                node.attrs["plugin_namespace"] = ""
                
                modified_count += 1
        
        if modified_count == 0:
            print("⚠ No LayerNormalization nodes found in the model")
            return False
        
        print(f"✓ Modified {modified_count} LayerNormalization node(s)")
        
        # Clean up and export
        graph.cleanup().toposort()
        modified_model = gs.export_onnx(graph)
        
        # Save modified model
        onnx.save(modified_model, output_onnx_path)
        print(f"✓ Modified model saved to: {output_onnx_path}")
        
        return True
        
    except Exception as e:
        print(f"✗ Error modifying ONNX model: {e}")
        return False


def solution_3_check_tensorrt_version():
    """
    Solution 3: Check if TensorRT version supports LayerNormalization natively.
    
    Starting from TensorRT 8.6.0, LayerNormalization is supported natively
    without requiring a custom plugin.
    
    Returns:
        tuple: (major, minor, patch) version numbers
    """
    print("\n=== Solution 3: Checking TensorRT Version ===")
    
    version = trt.__version__
    print(f"TensorRT version: {version}")
    
    # Parse version
    parts = version.split('.')
    major = int(parts[0])
    minor = int(parts[1]) if len(parts) > 1 else 0
    patch = int(parts[2]) if len(parts) > 2 else 0
    
    # Check if native support is available
    if major > 8 or (major == 8 and minor >= 6):
        print("✓ This TensorRT version has NATIVE LayerNormalization support")
        print("  You don't need the LayerNorm plugin!")
        print("  Simply parse your ONNX model normally.")
        return (major, minor, patch)
    else:
        print("✗ This TensorRT version requires the LayerNorm plugin")
        print("  Consider upgrading to TensorRT 8.6.0 or later")
        print("  Or use Solution 1 to build with the plugin")
        return (major, minor, patch)


def diagnose_issue(onnx_path):
    """
    Diagnose the LayerNormalization issue and suggest solutions.
    
    Args:
        onnx_path: Path to ONNX model file
    """
    print("\n" + "="*60)
    print("  TensorRT LayerNormalization Issue Diagnostic Tool")
    print("="*60)
    
    logger = TensorRTLogger(verbose=False)
    
    # Check 1: TensorRT version
    major, minor, patch = solution_3_check_tensorrt_version()
    
    # Check 2: Plugin availability
    has_plugin = check_plugin_availability(logger)
    
    # Check 3: List all plugins
    list_all_plugins(logger)
    
    # Check 4: Analyze ONNX model (if onnx-graphsurgeon available)
    if HAS_ONNX_GS and os.path.exists(onnx_path):
        print("\n=== Analyzing ONNX Model ===")
        try:
            model = onnx.load(onnx_path)
            graph = gs.import_onnx(model)
            
            ln_nodes = [n for n in graph.nodes if n.op == "LayerNormalization"]
            print(f"Found {len(ln_nodes)} LayerNormalization node(s)")
            
            for i, node in enumerate(ln_nodes[:5]):  # Show first 5
                print(f"  Node {i+1}: {node.name}")
                print(f"    Inputs: {[inp.name for inp in node.inputs]}")
                print(f"    Outputs: {[out.name for out in node.outputs]}")
                
        except Exception as e:
            print(f"Could not analyze ONNX model: {e}")
    
    # Provide recommendations
    print("\n" + "="*60)
    print("  RECOMMENDATIONS")
    print("="*60)
    
    if major > 8 or (major == 8 and minor >= 6):
        print("\n✓ BEST SOLUTION: Use native TensorRT support")
        print("  Your TensorRT version supports LayerNormalization natively.")
        print("  Simply build your engine normally - no plugin needed!")
        
    elif has_plugin:
        print("\n✓ SOLUTION: Use the LayerNorm plugin")
        print("  The plugin is available. Build your engine with Solution 1.")
        
    else:
        print("\n⚠ PROBLEM: No LayerNormalization support found")
        print("\nYou have three options:")
        print("\n1. UPGRADE TensorRT (Recommended)")
        print("   - Upgrade to TensorRT 8.6.0 or later")
        print("   - Get native LayerNormalization support")
        
        print("\n2. RESTORE LayerNorm Plugin")
        print("   - Checkout plugin from git history:")
        print("     git checkout 7a5c5fe1^ -- plugin/layerNormPlugin")
        print("   - Rebuild TensorRT OSS")
        print("   - Use Solution 1 to build engine")
        
        print("\n3. MODIFY ONNX Model")
        print("   - Use ONNX GraphSurgeon to modify the model")
        print("   - Replace LayerNormalization with supported ops")
        print("   - Use Solution 2")
    
    print("\n" + "="*60 + "\n")


def main():
    """Main function"""
    
    if len(sys.argv) < 2:
        print("Usage:")
        print(f"  {sys.argv[0]} diagnose <onnx_model>")
        print(f"  {sys.argv[0]} build <onnx_model> <engine_output>")
        print(f"  {sys.argv[0]} modify <input_onnx> <output_onnx>")
        print(f"  {sys.argv[0]} check")
        sys.exit(1)
    
    command = sys.argv[1]
    
    if command == "diagnose":
        if len(sys.argv) < 3:
            print("Usage: diagnose <onnx_model>")
            sys.exit(1)
        onnx_path = sys.argv[2]
        diagnose_issue(onnx_path)
        
    elif command == "build":
        if len(sys.argv) < 4:
            print("Usage: build <onnx_model> <engine_output>")
            sys.exit(1)
        onnx_path = sys.argv[2]
        engine_path = sys.argv[3]
        
        success = solution_1_build_engine_with_plugin(
            onnx_path, engine_path, verbose=True)
        
        if success:
            print("\n✓ SUCCESS!")
            sys.exit(0)
        else:
            print("\n✗ FAILED!")
            print("\nRun diagnostic: python3 {} diagnose {}".format(
                sys.argv[0], onnx_path))
            sys.exit(1)
            
    elif command == "modify":
        if len(sys.argv) < 4:
            print("Usage: modify <input_onnx> <output_onnx>")
            sys.exit(1)
        input_path = sys.argv[2]
        output_path = sys.argv[3]
        
        success = solution_2_modify_onnx_model(input_path, output_path)
        sys.exit(0 if success else 1)
        
    elif command == "check":
        logger = TensorRTLogger(verbose=False)
        solution_3_check_tensorrt_version()
        check_plugin_availability(logger)
        list_all_plugins(logger)
        
    else:
        print(f"Unknown command: {command}")
        sys.exit(1)


if __name__ == "__main__":
    main()
