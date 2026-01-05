#!/usr/bin/env python3
"""
Example: Fixing Myelin-related TensorRT Conversion Issues

This script demonstrates how to programmatically fix common issues that cause
"Could not find any implementation for node {ForeignNode[...]}" errors.

Usage:
    python example_fix_myelin_issue.py input_model.onnx output_model.onnx
"""

import sys
import argparse
from typing import List, Tuple

try:
    import onnx
    from onnx import helper, numpy_helper, shape_inference
    import onnx.checker
except ImportError:
    print("Error: onnx package required. Install with: pip install onnx")
    sys.exit(1)


def remove_problematic_casts(model: onnx.ModelProto) -> Tuple[onnx.ModelProto, int]:
    """
    Remove or fix problematic Cast operations, especially uint8 casts.
    
    This is a common cause of Myelin failures as TensorRT doesn't support
    uint8 Cast operations.
    
    Args:
        model: Input ONNX model
        
    Returns:
        Tuple of (modified model, number of fixes applied)
    """
    graph = model.graph
    fixes = 0
    nodes_to_remove = []
    
    for i, node in enumerate(graph.node):
        if node.op_type == 'Cast':
            # Check target type
            target_type = None
            for attr in node.attribute:
                if attr.name == 'to':
                    target_type = attr.i
                    break
            
            # Fix uint8 casts
            if target_type == onnx.TensorProto.UINT8:
                print(f"  Found problematic uint8 Cast: {node.name or f'node_{i}'}")
                
                # Strategy 1: If it's for a mask, try to remove it
                if 'mask' in node.name.lower() if node.name else False:
                    print(f"    -> Removing mask-related Cast")
                    nodes_to_remove.append(i)
                    
                    # Redirect connections
                    for next_node in graph.node:
                        for j, input_name in enumerate(next_node.input):
                            if input_name == node.output[0]:
                                next_node.input[j] = node.input[0]
                    fixes += 1
                
                # Strategy 2: Replace with int8
                else:
                    print(f"    -> Replacing uint8 with int8")
                    for attr in node.attribute:
                        if attr.name == 'to':
                            attr.i = onnx.TensorProto.INT8
                    fixes += 1
    
    # Remove marked nodes
    for idx in sorted(nodes_to_remove, reverse=True):
        del graph.node[idx]
    
    return model, fixes


def remove_redundant_identity_ops(model: onnx.ModelProto) -> Tuple[onnx.ModelProto, int]:
    """
    Remove redundant Identity operations that can disrupt Myelin optimization.
    
    Identity operations between compute-intensive layers can prevent TensorRT
    from fusing those layers, leading to suboptimal performance and potential
    Myelin failures.
    
    Args:
        model: Input ONNX model
        
    Returns:
        Tuple of (modified model, number of removals)
    """
    graph = model.graph
    removed = 0
    nodes_to_remove = []
    
    # Get graph outputs
    output_names = {output.name for output in graph.output}
    
    for i, node in enumerate(graph.node):
        if node.op_type == 'Identity':
            # Don't remove if it's a graph output
            if node.output[0] not in output_names:
                print(f"  Removing redundant Identity: {node.name or f'node_{i}'}")
                nodes_to_remove.append(i)
                
                # Redirect all uses of this Identity's output to its input
                for next_node in graph.node:
                    for j, input_name in enumerate(next_node.input):
                        if input_name == node.output[0]:
                            next_node.input[j] = node.input[0]
                removed += 1
    
    # Remove marked nodes
    for idx in sorted(nodes_to_remove, reverse=True):
        del graph.node[idx]
    
    return model, removed


def optimize_reshape_sequences(model: onnx.ModelProto) -> Tuple[onnx.ModelProto, int]:
    """
    Identify and log Reshape/Transpose sequences that may disrupt fusion.
    
    Sequences like Reshape -> Transpose -> Reshape between compute operations
    can prevent layer fusion and cause Myelin issues.
    
    Args:
        model: Input ONNX model
        
    Returns:
        Tuple of (model, number of patterns found)
    """
    graph = model.graph
    patterns_found = 0
    
    # Build output to node mapping
    output_to_node = {}
    for node in graph.node:
        for output in node.output:
            output_to_node[output] = node
    
    # Look for problematic patterns
    for i in range(len(graph.node) - 2):
        node1 = graph.node[i]
        node2 = graph.node[i + 1]
        node3 = graph.node[i + 2]
        
        # Pattern: Reshape -> Transpose -> Reshape
        if (node1.op_type == 'Reshape' and 
            node2.op_type == 'Transpose' and 
            node3.op_type == 'Reshape'):
            
            # Check if connected
            if (node1.output[0] in node2.input and 
                node2.output[0] in node3.input):
                
                print(f"  Found Reshape-Transpose-Reshape pattern at nodes {i}-{i+2}")
                print(f"    Nodes: {node1.name or 'unnamed'} -> {node2.name or 'unnamed'} -> {node3.name or 'unnamed'}")
                print(f"    Note: This pattern may prevent layer fusion")
                patterns_found += 1
    
    return model, patterns_found


def remove_unused_nodes(model: onnx.ModelProto) -> Tuple[onnx.ModelProto, int]:
    """
    Remove nodes that don't contribute to any output.
    
    Unused nodes can sometimes cause issues during optimization.
    
    Args:
        model: Input ONNX model
        
    Returns:
        Tuple of (modified model, number of removals)
    """
    graph = model.graph
    
    # Build set of used tensors
    used_tensors = set()
    
    # Start with graph outputs
    for output in graph.output:
        used_tensors.add(output.name)
    
    # Work backwards to find all contributing nodes
    changed = True
    while changed:
        changed = False
        for node in graph.node:
            if any(output in used_tensors for output in node.output):
                for input_name in node.input:
                    if input_name and input_name not in used_tensors:
                        used_tensors.add(input_name)
                        changed = True
    
    # Remove unused nodes
    nodes_to_remove = []
    for i, node in enumerate(graph.node):
        if not any(output in used_tensors for output in node.output):
            print(f"  Removing unused node: {node.name or node.op_type}_{i}")
            nodes_to_remove.append(i)
    
    # Remove marked nodes
    for idx in sorted(nodes_to_remove, reverse=True):
        del graph.node[idx]
    
    return model, len(nodes_to_remove)


def apply_shape_inference(model: onnx.ModelProto) -> Tuple[onnx.ModelProto, bool]:
    """
    Apply ONNX shape inference to the model.
    
    Shape inference can help TensorRT better understand the model structure
    and may resolve some conversion issues.
    
    Args:
        model: Input ONNX model
        
    Returns:
        Tuple of (model with inferred shapes, success flag)
    """
    try:
        print("  Applying shape inference...")
        model = shape_inference.infer_shapes(model)
        print("  Shape inference successful")
        return model, True
    except Exception as e:
        print(f"  Shape inference failed: {e}")
        print("  Continuing without shape inference...")
        return model, False


def fix_myelin_issues(input_path: str, output_path: str, verbose: bool = True) -> bool:
    """
    Apply all fixes for Myelin-related issues.
    
    Args:
        input_path: Path to input ONNX model
        output_path: Path to save fixed model
        verbose: Whether to print detailed information
        
    Returns:
        True if successful
    """
    if verbose:
        print(f"Loading model: {input_path}")
    
    try:
        model = onnx.load(input_path)
        onnx.checker.check_model(model)
    except Exception as e:
        print(f"Error loading model: {e}")
        return False
    
    if verbose:
        print(f"Model loaded successfully")
        print(f"  IR version: {model.ir_version}")
        print(f"  Opset version: {model.opset_import[0].version if model.opset_import else 'Unknown'}")
        print(f"  Producer: {model.producer_name} {model.producer_version}")
        print(f"  Nodes: {len(model.graph.node)}")
        print()
    
    total_fixes = 0
    
    # Apply fixes
    if verbose:
        print("Step 1: Removing problematic Cast operations...")
    model, cast_fixes = remove_problematic_casts(model)
    total_fixes += cast_fixes
    if verbose:
        print(f"  Fixed {cast_fixes} Cast operations\n")
    
    if verbose:
        print("Step 2: Removing redundant Identity operations...")
    model, identity_removals = remove_redundant_identity_ops(model)
    total_fixes += identity_removals
    if verbose:
        print(f"  Removed {identity_removals} Identity operations\n")
    
    if verbose:
        print("Step 3: Checking for problematic Reshape/Transpose patterns...")
    model, patterns = optimize_reshape_sequences(model)
    if verbose:
        print(f"  Found {patterns} patterns (manual review recommended)\n")
    
    if verbose:
        print("Step 4: Removing unused nodes...")
    model, unused_removals = remove_unused_nodes(model)
    total_fixes += unused_removals
    if verbose:
        print(f"  Removed {unused_removals} unused nodes\n")
    
    if verbose:
        print("Step 5: Applying shape inference...")
    model, shape_success = apply_shape_inference(model)
    print()
    
    # Save the modified model
    if verbose:
        print(f"Saving modified model to: {output_path}")
    
    try:
        onnx.checker.check_model(model)
        onnx.save(model, output_path)
        if verbose:
            print("Model saved successfully")
    except Exception as e:
        print(f"Warning: Model validation failed: {e}")
        print("Saving anyway (use with caution)...")
        onnx.save(model, output_path)
    
    if verbose:
        print()
        print("=" * 80)
        print("SUMMARY")
        print("=" * 80)
        print(f"Total fixes applied: {total_fixes}")
        print(f"  - Cast operations fixed: {cast_fixes}")
        print(f"  - Identity operations removed: {identity_removals}")
        print(f"  - Unused nodes removed: {unused_removals}")
        print(f"  - Reshape/Transpose patterns found: {patterns}")
        print(f"  - Shape inference: {'Success' if shape_success else 'Failed'}")
        print()
        print("Next steps:")
        print(f"  1. Test conversion: trtexec --onnx={output_path} --verbose")
        print(f"  2. Validate accuracy: polygraphy run {output_path} --onnxrt --trt")
        print(f"  3. If issues persist, use: python myelin_debugger.py {output_path}")
        print("=" * 80)
    
    return True


def main():
    parser = argparse.ArgumentParser(
        description='Fix Myelin-related TensorRT conversion issues in ONNX models',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example:
  python example_fix_myelin_issue.py input.onnx output.onnx
  
This script will:
  1. Remove problematic uint8 Cast operations
  2. Remove redundant Identity operations
  3. Identify problematic Reshape/Transpose patterns
  4. Remove unused nodes
  5. Apply shape inference
  
After running this script, test your model with:
  trtexec --onnx=output.onnx --verbose
        """
    )
    
    parser.add_argument('input', help='Input ONNX model file')
    parser.add_argument('output', help='Output ONNX model file')
    parser.add_argument('--quiet', '-q', action='store_true',
                       help='Suppress detailed output')
    
    args = parser.parse_args()
    
    success = fix_myelin_issues(args.input, args.output, verbose=not args.quiet)
    
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
