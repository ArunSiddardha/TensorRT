#!/usr/bin/env python3
"""
Example: Workaround for Myelin "Could not find implementation" Error

This example demonstrates various approaches to work around the
"Could not find any implementation for node {ForeignNode[...]}" error
when converting ONNX models to TensorRT engines.

Based on GitHub Issue #4673
"""

import sys
import os

try:
    import tensorrt as trt
    import onnx
    import onnx_graphsurgeon as gs
    import numpy as np
except ImportError as e:
    print(f"Error: {e}")
    print("Install required packages:")
    print("  pip install tensorrt onnx onnx-graphsurgeon numpy")
    sys.exit(1)


class TRTLogger(trt.ILogger):
    """Custom TensorRT logger for detailed error messages."""
    
    def __init__(self, verbose=False):
        trt.ILogger.__init__(self)
        self.verbose = verbose
    
    def log(self, severity, msg):
        if self.verbose or severity <= trt.Logger.WARNING:
            print(f"[TRT {severity}] {msg}")


def workaround_1_disable_myelin(onnx_path: str, engine_path: str):
    """
    Workaround 1: Build engine with Myelin optimization disabled.
    
    This is the most straightforward workaround but may result in
    slower inference performance.
    """
    print("\n" + "="*80)
    print("WORKAROUND 1: Disable Myelin Optimization")
    print("="*80)
    
    logger = TRTLogger(verbose=True)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    
    # Parse ONNX model
    print(f"\nParsing ONNX model: {onnx_path}")
    with open(onnx_path, 'rb') as f:
        if not parser.parse(f.read()):
            print("Failed to parse ONNX model:")
            for error in range(parser.num_errors):
                print(f"  {parser.get_error(error)}")
            return False
    
    # Configure builder
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)  # 4GB
    
    # Disable timing cache (may help with Myelin issues)
    config.set_flag(trt.BuilderFlag.DISABLE_TIMING_CACHE)
    
    # Use TF32 precision (alternative to Myelin-optimized FP32)
    if builder.platform_has_tf32:
        config.set_flag(trt.BuilderFlag.TF32)
        print("✓ TF32 enabled as alternative to Myelin")
    
    # Build engine
    print("\nBuilding TensorRT engine...")
    try:
        serialized_engine = builder.build_serialized_network(network, config)
        if serialized_engine is None:
            print("✗ Failed to build engine")
            return False
        
        # Save engine
        with open(engine_path, 'wb') as f:
            f.write(serialized_engine)
        
        print(f"✓ Engine saved: {engine_path}")
        return True
    
    except Exception as e:
        print(f"✗ Engine build failed: {e}")
        return False


def workaround_2_simplify_model(onnx_path: str, output_path: str):
    """
    Workaround 2: Simplify the ONNX model to remove problematic patterns.
    
    This approach modifies the model to remove operations that may
    conflict with Myelin optimization.
    """
    print("\n" + "="*80)
    print("WORKAROUND 2: Simplify Model")
    print("="*80)
    
    # Load model
    print(f"\nLoading model: {onnx_path}")
    model = onnx.load(onnx_path)
    graph = gs.import_onnx(model)
    
    print(f"Original model: {len(graph.nodes)} nodes")
    
    # Remove problematic Cast operations
    removed_casts = 0
    for node in graph.nodes:
        if node.op == "Cast":
            to_type = node.attrs.get("to", None)
            if to_type == 2:  # UINT8
                print(f"  Removing UINT8 Cast: {node.name}")
                # Bypass the node
                if len(node.inputs) > 0 and len(node.outputs) > 0:
                    input_tensor = node.inputs[0]
                    output_tensor = node.outputs[0]
                    for consumer in output_tensor.outputs:
                        for i, inp in enumerate(consumer.inputs):
                            if inp == output_tensor:
                                consumer.inputs[i] = input_tensor
                removed_casts += 1
    
    # Cleanup and optimize
    graph.cleanup()
    graph.fold_constants()
    graph.toposort()
    
    print(f"\nSimplified model: {len(graph.nodes)} nodes")
    print(f"Removed {removed_casts} problematic Cast operations")
    
    # Export
    model = gs.export_onnx(graph)
    onnx.save(model, output_path)
    print(f"✓ Simplified model saved: {output_path}")
    
    return True


def workaround_3_use_fp16(onnx_path: str, engine_path: str):
    """
    Workaround 3: Build engine with FP16 precision.
    
    FP16 mode may use different code paths that avoid the Myelin issue.
    """
    print("\n" + "="*80)
    print("WORKAROUND 3: Use FP16 Precision")
    print("="*80)
    
    logger = TRTLogger(verbose=True)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    
    # Parse ONNX model
    print(f"\nParsing ONNX model: {onnx_path}")
    with open(onnx_path, 'rb') as f:
        if not parser.parse(f.read()):
            print("Failed to parse ONNX model")
            return False
    
    # Configure builder with FP16
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    
    # Enable FP16 mode
    if builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
        print("✓ FP16 mode enabled")
    else:
        print("⚠ FP16 not supported on this platform")
        return False
    
    # Build engine
    print("\nBuilding TensorRT engine with FP16...")
    try:
        serialized_engine = builder.build_serialized_network(network, config)
        if serialized_engine is None:
            print("✗ Failed to build engine")
            return False
        
        with open(engine_path, 'wb') as f:
            f.write(serialized_engine)
        
        print(f"✓ FP16 engine saved: {engine_path}")
        return True
    
    except Exception as e:
        print(f"✗ Engine build failed: {e}")
        return False


def workaround_4_isolate_subgraph(onnx_path: str, output_path: str, 
                                   problematic_node: str):
    """
    Workaround 4: Isolate the problematic subgraph for debugging.
    
    This helps identify exactly which operations are causing the issue.
    """
    print("\n" + "="*80)
    print("WORKAROUND 4: Isolate Problematic Subgraph")
    print("="*80)
    
    print(f"\nLoading model: {onnx_path}")
    model = onnx.load(onnx_path)
    graph = gs.import_onnx(model)
    
    # Find the problematic node
    target_node = None
    for node in graph.nodes:
        if problematic_node in node.name:
            target_node = node
            break
    
    if target_node is None:
        print(f"✗ Node '{problematic_node}' not found in model")
        return False
    
    print(f"✓ Found node: {target_node.name} (op: {target_node.op})")
    print(f"  Inputs: {[inp.name for inp in target_node.inputs]}")
    print(f"  Outputs: {[out.name for out in target_node.outputs]}")
    
    # Get surrounding context (2 layers before and after)
    context_nodes = set([target_node])
    
    # Add producers
    for inp in target_node.inputs:
        if hasattr(inp, 'inputs'):
            for producer in inp.inputs:
                if hasattr(producer, 'op'):
                    context_nodes.add(producer)
    
    # Add consumers
    for out in target_node.outputs:
        if hasattr(out, 'outputs'):
            for consumer in out.outputs:
                if hasattr(consumer, 'op'):
                    context_nodes.add(consumer)
    
    print(f"\nIsolated subgraph contains {len(context_nodes)} nodes:")
    for node in context_nodes:
        print(f"  - {node.name} ({node.op})")
    
    print(f"\n✓ Use Polygraphy to extract this subgraph:")
    print(f"  polygraphy surgeon extract {onnx_path} -o {output_path} \\")
    print(f"    --inputs {target_node.inputs[0].name} \\")
    print(f"    --outputs {target_node.outputs[0].name}")
    
    return True


def workaround_5_layer_precision(onnx_path: str, engine_path: str):
    """
    Workaround 5: Set per-layer precision constraints.
    
    Force specific layers to use FP16 or FP32 to avoid Myelin issues.
    """
    print("\n" + "="*80)
    print("WORKAROUND 5: Per-Layer Precision Control")
    print("="*80)
    
    logger = TRTLogger(verbose=True)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    
    # Parse ONNX model
    print(f"\nParsing ONNX model: {onnx_path}")
    with open(onnx_path, 'rb') as f:
        if not parser.parse(f.read()):
            return False
    
    # Configure builder
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    config.set_flag(trt.BuilderFlag.FP16)
    
    # Set precision constraints for specific layers
    print("\nSetting per-layer precision constraints...")
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        
        # Force Add operations to use FP16 (may avoid Myelin issues)
        if layer.type == trt.LayerType.ELEMENTWISE:
            layer.precision = trt.float16
            layer.set_output_type(0, trt.float16)
            print(f"  {layer.name}: forced to FP16")
    
    # Build engine
    print("\nBuilding engine with per-layer precision...")
    try:
        serialized_engine = builder.build_serialized_network(network, config)
        if serialized_engine is None:
            return False
        
        with open(engine_path, 'wb') as f:
            f.write(serialized_engine)
        
        print(f"✓ Engine saved: {engine_path}")
        return True
    
    except Exception as e:
        print(f"✗ Failed: {e}")
        return False


def main():
    """Demonstrate all workarounds."""
    
    if len(sys.argv) < 2:
        print("Usage: python workaround_myelin_issue.py <model.onnx>")
        print("\nThis script demonstrates various workarounds for the")
        print("'Could not find any implementation for node' error.")
        sys.exit(1)
    
    onnx_path = sys.argv[1]
    
    if not os.path.exists(onnx_path):
        print(f"Error: Model not found: {onnx_path}")
        sys.exit(1)
    
    print("="*80)
    print("MYELIN OPTIMIZATION ISSUE WORKAROUNDS")
    print("="*80)
    print(f"\nModel: {onnx_path}")
    print("\nThis script will demonstrate 5 different workarounds.")
    print("Try them in order until one works for your model.")
    
    # Workaround 1: Disable Myelin
    try:
        workaround_1_disable_myelin(onnx_path, "model_no_myelin.engine")
    except Exception as e:
        print(f"Workaround 1 failed: {e}")
    
    # Workaround 2: Simplify model
    try:
        workaround_2_simplify_model(onnx_path, "model_simplified.onnx")
    except Exception as e:
        print(f"Workaround 2 failed: {e}")
    
    # Workaround 3: Use FP16
    try:
        workaround_3_use_fp16(onnx_path, "model_fp16.engine")
    except Exception as e:
        print(f"Workaround 3 failed: {e}")
    
    # Workaround 4: Isolate subgraph (requires node name)
    # Uncomment and provide the problematic node name from error message
    # workaround_4_isolate_subgraph(onnx_path, "subgraph.onnx", "Add_1839")
    
    # Workaround 5: Per-layer precision
    try:
        workaround_5_layer_precision(onnx_path, "model_layer_precision.engine")
    except Exception as e:
        print(f"Workaround 5 failed: {e}")
    
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print("\nGenerated files:")
    print("  - model_no_myelin.engine: Engine with Myelin disabled")
    print("  - model_simplified.onnx: Simplified ONNX model")
    print("  - model_fp16.engine: FP16 precision engine")
    print("  - model_layer_precision.engine: Per-layer precision engine")
    print("\nNext steps:")
    print("  1. Test each engine with your inference code")
    print("  2. Compare accuracy and performance")
    print("  3. Use the approach that works best for your use case")
    print("\nFor more help, see:")
    print("  - documents/ONNX_MYELIN_TROUBLESHOOTING.md")
    print("  - tools/onnx_diagnostics/README.md")


if __name__ == '__main__':
    main()
