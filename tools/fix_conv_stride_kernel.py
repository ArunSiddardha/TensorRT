#!/usr/bin/env python3
"""
Workaround tool for GitHub Issue #4678
Modifies ONNX models to work around Conv2D stride == kernel_size issue
"""

import onnx
import onnx.helper as helper
import onnx.numpy_helper as numpy_helper
import numpy as np
import sys
import argparse
from typing import List, Tuple

def create_unfold_matmul_decomposition(
    model: onnx.ModelProto,
    conv_node: onnx.NodeProto,
    node_index: int
) -> List[onnx.NodeProto]:
    """
    Decompose a Conv node with stride == kernel_size into:
    1. Unfold (im2col) operation
    2. Matrix multiplication
    3. Reshape
    
    This provides a workaround for the TensorRT bug.
    """
    
    # Extract Conv attributes
    kernel_shape = None
    strides = None
    pads = [0, 0, 0, 0]
    dilations = [1, 1]
    group = 1
    
    for attr in conv_node.attribute:
        if attr.name == 'kernel_shape':
            kernel_shape = list(attr.ints)
        elif attr.name == 'strides':
            strides = list(attr.ints)
        elif attr.name == 'pads':
            pads = list(attr.ints)
        elif attr.name == 'dilations':
            dilations = list(attr.ints)
        elif attr.name == 'group':
            group = attr.i
    
    if not kernel_shape or not strides:
        return None
    
    # Only decompose if stride == kernel_shape
    if kernel_shape != strides:
        return None
    
    print(f"  Decomposing Conv node: {conv_node.name or conv_node.output[0]}")
    print(f"    kernel_shape={kernel_shape}, strides={strides}")
    
    # Create new nodes for decomposition
    new_nodes = []
    
    # Note: Full implementation would require:
    # 1. Unfold/Im2Col operation (not standard in ONNX, would need custom op or SpaceToDepth)
    # 2. Reshape operations
    # 3. MatMul operation
    # 4. Reshape back to output shape
    
    # For now, we'll add a comment node and keep the original
    # A full implementation would require more complex graph manipulation
    
    return None

def fix_model(input_path: str, output_path: str, strategy: str = 'warn'):
    """
    Fix an ONNX model affected by Issue #4678
    
    Args:
        input_path: Path to input ONNX model
        output_path: Path to output fixed ONNX model
        strategy: 'warn' (add metadata), 'decompose' (decompose conv), or 'adjust' (adjust stride)
    """
    model = onnx.load(input_path)
    modified = False
    problematic_nodes = []
    
    # Scan for problematic Conv nodes
    for i, node in enumerate(model.graph.node):
        if node.op_type == 'Conv':
            kernel_shape = None
            strides = None
            
            for attr in node.attribute:
                if attr.name == 'kernel_shape':
                    kernel_shape = list(attr.ints)
                elif attr.name == 'strides':
                    strides = list(attr.ints)
            
            if kernel_shape and strides and kernel_shape == strides:
                problematic_nodes.append((i, node, kernel_shape, strides))
    
    if not problematic_nodes:
        print("No problematic Conv nodes found. Model is not affected by Issue #4678.")
        return False
    
    print(f"Found {len(problematic_nodes)} Conv node(s) with stride == kernel_size")
    
    if strategy == 'warn':
        # Add metadata to warn about the issue
        metadata = model.metadata_props.add()
        metadata.key = "tensorrt_issue_4678"
        metadata.value = f"Model contains {len(problematic_nodes)} Conv layers with stride == kernel_size"
        
        for i, node, kernel_shape, strides in problematic_nodes:
            print(f"  - {node.name or node.output[0]}: kernel={kernel_shape}, stride={strides}")
        
        modified = True
        
    elif strategy == 'adjust':
        # Adjust stride to be slightly different from kernel_shape
        # This may change model behavior but avoids the bug
        print("Adjusting strides to avoid stride == kernel_size...")
        
        for i, node, kernel_shape, strides in problematic_nodes:
            for attr in node.attribute:
                if attr.name == 'strides':
                    # Reduce stride by 1
                    new_strides = [max(1, s - 1) for s in strides]
                    attr.ints[:] = new_strides
                    print(f"  - {node.name or node.output[0]}: stride {strides} -> {new_strides}")
                    print(f"    WARNING: This changes model behavior!")
                    modified = True
        
    elif strategy == 'decompose':
        print("Decomposition strategy not fully implemented yet.")
        print("This would require complex graph manipulation.")
        return False
    
    if modified:
        # Validate and save
        onnx.checker.check_model(model)
        onnx.save(model, output_path)
        print(f"\nModified model saved to: {output_path}")
        return True
    
    return False

def main():
    parser = argparse.ArgumentParser(
        description='Fix ONNX models affected by TensorRT Issue #4678',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Strategies:
  warn      - Add metadata warning (default, safe, no behavior change)
  adjust    - Adjust stride to avoid bug (WARNING: changes model behavior)
  decompose - Decompose conv into unfold+matmul (not yet implemented)

Examples:
  # Check and add warning metadata
  python fix_conv_stride_kernel.py model.onnx model_fixed.onnx

  # Adjust strides (changes behavior)
  python fix_conv_stride_kernel.py model.onnx model_fixed.onnx --strategy adjust
        """
    )
    parser.add_argument('input', help='Input ONNX model path')
    parser.add_argument('output', help='Output ONNX model path')
    parser.add_argument('--strategy', choices=['warn', 'adjust', 'decompose'],
                       default='warn', help='Fix strategy (default: warn)')
    
    args = parser.parse_args()
    
    try:
        success = fix_model(args.input, args.output, args.strategy)
        return 0 if success else 1
        
    except FileNotFoundError:
        print(f"Error: Input file not found: {args.input}", file=sys.stderr)
        return 2
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 2

if __name__ == '__main__':
    sys.exit(main())
