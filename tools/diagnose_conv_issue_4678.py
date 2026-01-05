#!/usr/bin/env python3
"""
Diagnostic tool for GitHub Issue #4678
Detects and reports Conv2D layers with stride == kernel_size that may have accuracy issues
"""

import onnx
import sys
import argparse
from typing import List, Tuple, Dict

def analyze_conv_node(node: onnx.NodeProto) -> Dict:
    """
    Analyze a Conv node to check if it has stride == kernel_size
    
    Returns:
        Dictionary with analysis results
    """
    result = {
        'name': node.name or node.output[0],
        'has_issue': False,
        'kernel_shape': None,
        'strides': None,
        'pads': None,
        'dilations': None,
        'group': 1,
    }
    
    # Extract attributes
    for attr in node.attribute:
        if attr.name == 'kernel_shape':
            result['kernel_shape'] = list(attr.ints)
        elif attr.name == 'strides':
            result['strides'] = list(attr.ints)
        elif attr.name == 'pads':
            result['pads'] = list(attr.ints)
        elif attr.name == 'dilations':
            result['dilations'] = list(attr.ints)
        elif attr.name == 'group':
            result['group'] = attr.i
    
    # Check if stride == kernel_shape
    if result['kernel_shape'] and result['strides']:
        if result['kernel_shape'] == result['strides']:
            result['has_issue'] = True
    
    return result

def diagnose_onnx_model(model_path: str) -> List[Dict]:
    """
    Diagnose an ONNX model for Conv layers with stride == kernel_size
    
    Args:
        model_path: Path to ONNX model file
        
    Returns:
        List of problematic Conv nodes
    """
    model = onnx.load(model_path)
    problematic_nodes = []
    
    for node in model.graph.node:
        if node.op_type == 'Conv':
            analysis = analyze_conv_node(node)
            if analysis['has_issue']:
                problematic_nodes.append(analysis)
    
    return problematic_nodes

def print_report(model_path: str, problematic_nodes: List[Dict]):
    """Print diagnostic report"""
    print("="*80)
    print("TensorRT Issue #4678 Diagnostic Report")
    print("="*80)
    print(f"Model: {model_path}")
    print(f"Total problematic Conv layers found: {len(problematic_nodes)}")
    print("="*80)
    
    if not problematic_nodes:
        print("\n✓ No Conv layers with stride == kernel_size detected.")
        print("  Your model should not be affected by Issue #4678.")
        return
    
    print("\n⚠️  WARNING: Found Conv layers with stride == kernel_size")
    print("   These layers may produce incorrect results in TensorRT.")
    print()
    
    for i, node in enumerate(problematic_nodes, 1):
        print(f"\n{i}. Conv Layer: {node['name']}")
        print(f"   Kernel Shape: {node['kernel_shape']}")
        print(f"   Strides:      {node['strides']}")
        print(f"   Pads:         {node['pads']}")
        print(f"   Dilations:    {node['dilations']}")
        print(f"   Group:        {node['group']}")
        print(f"   ⚠️  stride == kernel_shape detected!")
    
    print("\n" + "="*80)
    print("Recommendations:")
    print("="*80)
    print("1. Verify TensorRT output against ONNX Runtime or PyTorch")
    print("2. Consider using a different kernel/stride combination if possible")
    print("3. Report to NVIDIA if you observe accuracy issues")
    print("4. Monitor https://github.com/NVIDIA/TensorRT/issues/4678 for updates")
    print()

def main():
    parser = argparse.ArgumentParser(
        description='Diagnose ONNX models for TensorRT Issue #4678 (Conv stride == kernel_size)'
    )
    parser.add_argument('model', help='Path to ONNX model file')
    parser.add_argument('--verbose', '-v', action='store_true', 
                       help='Verbose output')
    
    args = parser.parse_args()
    
    try:
        problematic_nodes = diagnose_onnx_model(args.model)
        print_report(args.model, problematic_nodes)
        
        # Exit with error code if issues found
        return 1 if problematic_nodes else 0
        
    except FileNotFoundError:
        print(f"Error: Model file not found: {args.model}", file=sys.stderr)
        return 2
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 2

if __name__ == '__main__':
    sys.exit(main())
