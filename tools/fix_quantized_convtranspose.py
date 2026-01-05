#!/usr/bin/env python3
"""
Fix for GitHub Issue #4658: Remove quantization from ConvTranspose layers in ONNX models

This script helps users work around the TensorRT limitation with quantized ConvTranspose
operations by automatically removing Q/DQ nodes around ConvTranspose layers.

Usage:
    python fix_quantized_convtranspose.py input_model.onnx output_model.onnx [--verbose]

Requirements:
    pip install onnx onnx-graphsurgeon
"""

import argparse
import sys
from typing import List, Tuple

try:
    import onnx
    import onnx_graphsurgeon as gs
    import numpy as np
except ImportError as e:
    print(f"Error: Required package not found: {e}")
    print("Please install required packages:")
    print("  pip install onnx onnx-graphsurgeon")
    sys.exit(1)


def find_quantized_convtranspose_patterns(graph: gs.Graph) -> List[Tuple[gs.Node, gs.Node, gs.Node]]:
    """
    Find patterns of QuantizeLinear -> ConvTranspose -> DequantizeLinear
    
    Returns:
        List of tuples (quantize_node, convtranspose_node, dequantize_node)
    """
    patterns = []
    
    for node in graph.nodes:
        if node.op == "ConvTranspose":
            # Check if input comes from QuantizeLinear
            quantize_node = None
            if len(node.inputs) > 0 and len(node.inputs[0].inputs) > 0:
                prev_node = node.inputs[0].inputs[0]
                if prev_node.op == "QuantizeLinear":
                    quantize_node = prev_node
            
            # Check if output goes to DequantizeLinear
            dequantize_node = None
            if len(node.outputs) > 0 and len(node.outputs[0].outputs) > 0:
                next_node = node.outputs[0].outputs[0]
                if next_node.op == "DequantizeLinear":
                    dequantize_node = next_node
            
            if quantize_node or dequantize_node:
                patterns.append((quantize_node, node, dequantize_node))
    
    return patterns


def remove_qdq_around_convtranspose(graph: gs.Graph, verbose: bool = False) -> int:
    """
    Remove QuantizeLinear and DequantizeLinear nodes around ConvTranspose layers
    
    Returns:
        Number of patterns fixed
    """
    patterns = find_quantized_convtranspose_patterns(graph)
    
    if not patterns:
        if verbose:
            print("No quantized ConvTranspose patterns found.")
        return 0
    
    fixed_count = 0
    
    for q_node, conv_node, dq_node in patterns:
        if verbose:
            print(f"\nFound quantized ConvTranspose: {conv_node.name}")
        
        # Remove QuantizeLinear before ConvTranspose
        if q_node:
            if verbose:
                print(f"  Removing QuantizeLinear: {q_node.name}")
            # Bypass the quantize node by connecting its input directly to ConvTranspose
            original_input = q_node.inputs[0]
            conv_node.inputs[0] = original_input
            fixed_count += 1
        
        # Remove DequantizeLinear after ConvTranspose
        if dq_node:
            if verbose:
                print(f"  Removing DequantizeLinear: {dq_node.name}")
            # Bypass the dequantize node by connecting ConvTranspose output to dequantize's outputs
            conv_output = conv_node.outputs[0]
            for consumer in dq_node.outputs[0].outputs:
                # Find which input of the consumer is the dequantize output
                for i, inp in enumerate(consumer.inputs):
                    if inp == dq_node.outputs[0]:
                        consumer.inputs[i] = conv_output
            fixed_count += 1
    
    # Clean up the graph
    graph.cleanup()
    
    return fixed_count


def analyze_model(model_path: str, verbose: bool = False) -> None:
    """
    Analyze an ONNX model for quantized ConvTranspose issues
    """
    print(f"Analyzing model: {model_path}")
    
    try:
        model = onnx.load(model_path)
        graph = gs.import_onnx(model)
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)
    
    # Find all ConvTranspose nodes
    convtranspose_nodes = [node for node in graph.nodes if node.op == "ConvTranspose"]
    print(f"Found {len(convtranspose_nodes)} ConvTranspose layer(s)")
    
    # Find quantized patterns
    patterns = find_quantized_convtranspose_patterns(graph)
    
    if patterns:
        print(f"\n⚠️  WARNING: Found {len(patterns)} quantized ConvTranspose pattern(s)")
        print("These patterns may cause 'Could not find any implementation' errors in TensorRT.")
        print("\nDetails:")
        
        for i, (q_node, conv_node, dq_node) in enumerate(patterns, 1):
            print(f"\n  Pattern {i}:")
            print(f"    ConvTranspose: {conv_node.name}")
            if q_node:
                print(f"    Input QuantizeLinear: {q_node.name}")
            if dq_node:
                print(f"    Output DequantizeLinear: {dq_node.name}")
            
            # Check for grouped convolution
            if "group" in conv_node.attrs:
                groups = conv_node.attrs["group"]
                if groups > 1:
                    print(f"    ⚠️  CRITICAL: Uses grouped convolution (groups={groups})")
                    print(f"       Grouped quantized ConvTranspose is NOT supported!")
    else:
        print("\n✓ No quantized ConvTranspose patterns found.")
        print("  Model should work with TensorRT.")


def fix_model(input_path: str, output_path: str, verbose: bool = False) -> None:
    """
    Fix quantized ConvTranspose issues in an ONNX model
    """
    print(f"Loading model: {input_path}")
    
    try:
        model = onnx.load(input_path)
        graph = gs.import_onnx(model)
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)
    
    # Remove Q/DQ around ConvTranspose
    fixed_count = remove_qdq_around_convtranspose(graph, verbose)
    
    if fixed_count > 0:
        print(f"\n✓ Fixed {fixed_count} quantization node(s) around ConvTranspose layers")
        
        # Export the fixed model
        try:
            fixed_model = gs.export_onnx(graph)
            onnx.save(fixed_model, output_path)
            print(f"✓ Saved fixed model to: {output_path}")
            
            # Verify the fixed model
            try:
                onnx.checker.check_model(output_path)
                print("✓ Fixed model passed ONNX validation")
            except Exception as e:
                print(f"⚠️  Warning: Fixed model validation failed: {e}")
                print("   The model may still work, but please verify manually.")
        except Exception as e:
            print(f"Error saving fixed model: {e}")
            sys.exit(1)
    else:
        print("\nNo quantized ConvTranspose patterns found to fix.")
        print("Model does not need modification.")


def main():
    parser = argparse.ArgumentParser(
        description="Fix quantized ConvTranspose issues in ONNX models (Issue #4658)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze a model for issues
  python fix_quantized_convtranspose.py model.onnx --analyze
  
  # Fix a model
  python fix_quantized_convtranspose.py model.onnx fixed_model.onnx
  
  # Fix with verbose output
  python fix_quantized_convtranspose.py model.onnx fixed_model.onnx --verbose

For more information, see: ISSUE_4658_FIX.md
        """
    )
    
    parser.add_argument("input_model", help="Input ONNX model path")
    parser.add_argument("output_model", nargs="?", help="Output ONNX model path (required unless --analyze)")
    parser.add_argument("--analyze", action="store_true", help="Only analyze the model without fixing")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    
    args = parser.parse_args()
    
    if args.analyze:
        analyze_model(args.input_model, args.verbose)
    else:
        if not args.output_model:
            parser.error("output_model is required unless --analyze is specified")
        fix_model(args.input_model, args.output_model, args.verbose)


if __name__ == "__main__":
    main()
