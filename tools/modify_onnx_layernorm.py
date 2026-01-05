#!/usr/bin/env python3
"""
ONNX Model LayerNormalization Operator Renamer

This script helps fix GitHub Issue #3610 by renaming LayerNormalization
operators in ONNX models to match TensorRT plugin names.

Usage:
    python modify_onnx_layernorm.py input.onnx output.onnx [--op-name LayerNorm]

SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
"""

import argparse
import sys
from pathlib import Path

try:
    import onnx
    from onnx import helper, checker
except ImportError:
    print("Error: ONNX package not found. Please install it:")
    print("  pip install onnx")
    sys.exit(1)


def rename_layernorm_operators(
    input_model_path: str,
    output_model_path: str,
    new_op_name: str = "LayerNorm",
    verbose: bool = True
) -> bool:
    """
    Rename LayerNormalization operators in an ONNX model.
    
    Args:
        input_model_path: Path to input ONNX model
        output_model_path: Path to save modified ONNX model
        new_op_name: New operator name (default: "LayerNorm")
        verbose: Print detailed information
        
    Returns:
        True if successful, False otherwise
    """
    try:
        # Load the model
        if verbose:
            print(f"Loading ONNX model from: {input_model_path}")
        model = onnx.load(input_model_path)
        
        # Track changes
        changes_made = 0
        nodes_found = []
        
        # Iterate through all nodes in the graph
        for node in model.graph.node:
            if node.op_type == "LayerNormalization":
                nodes_found.append(node.name if node.name else f"<unnamed_{changes_made}>")
                if verbose:
                    print(f"\nFound LayerNormalization node:")
                    print(f"  Name: {node.name if node.name else '<unnamed>'}")
                    print(f"  Inputs: {list(node.input)}")
                    print(f"  Outputs: {list(node.output)}")
                    print(f"  Domain: '{node.domain}'")
                
                # Rename the operator
                node.op_type = new_op_name
                # Keep the domain empty for standard plugins
                node.domain = ""
                changes_made += 1
                
                if verbose:
                    print(f"  -> Renamed to: {new_op_name}")
        
        if changes_made == 0:
            print("\nNo LayerNormalization operators found in the model.")
            print("The model may already be compatible or use a different operator name.")
            return True
        
        print(f"\n{'='*60}")
        print(f"Summary:")
        print(f"  Total LayerNormalization nodes found: {changes_made}")
        print(f"  All renamed to: {new_op_name}")
        print(f"{'='*60}")
        
        # Verify the model is still valid
        if verbose:
            print("\nValidating modified model...")
        try:
            checker.check_model(model)
            print("✓ Model validation: PASSED")
        except Exception as e:
            print(f"✗ Model validation: FAILED")
            print(f"  Error: {e}")
            print("\nWarning: The modified model may have issues.")
            print("Please review the changes carefully.")
            return False
        
        # Save the modified model
        if verbose:
            print(f"\nSaving modified model to: {output_model_path}")
        onnx.save(model, output_model_path)
        
        print(f"\n{'='*60}")
        print("SUCCESS!")
        print(f"{'='*60}")
        print(f"Modified model saved to: {output_model_path}")
        print("\nYou can now use this model with TensorRT:")
        print(f"  trtexec --onnx={output_model_path} --saveEngine=model.trt")
        print(f"{'='*60}")
        
        return True
        
    except FileNotFoundError:
        print(f"Error: Input file not found: {input_model_path}")
        return False
    except Exception as e:
        print(f"Error: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return False


def analyze_model(model_path: str) -> None:
    """
    Analyze an ONNX model and report normalization operators.
    
    Args:
        model_path: Path to ONNX model
    """
    try:
        print(f"Analyzing ONNX model: {model_path}")
        print(f"{'='*60}")
        
        model = onnx.load(model_path)
        
        # Find all normalization-related operators
        norm_ops = {}
        for node in model.graph.node:
            if "Norm" in node.op_type or "norm" in node.op_type.lower():
                op_type = node.op_type
                if op_type not in norm_ops:
                    norm_ops[op_type] = []
                norm_ops[op_type].append({
                    'name': node.name if node.name else '<unnamed>',
                    'domain': node.domain if node.domain else '<empty>',
                    'inputs': len(node.input),
                    'outputs': len(node.output)
                })
        
        if not norm_ops:
            print("No normalization operators found in the model.")
        else:
            print(f"Found {sum(len(v) for v in norm_ops.values())} normalization operator(s):\n")
            for op_type, nodes in norm_ops.items():
                print(f"  {op_type}: {len(nodes)} node(s)")
                for i, node_info in enumerate(nodes, 1):
                    print(f"    {i}. Name: {node_info['name']}")
                    print(f"       Domain: {node_info['domain']}")
                    print(f"       Inputs: {node_info['inputs']}, Outputs: {node_info['outputs']}")
        
        print(f"{'='*60}")
        
    except Exception as e:
        print(f"Error analyzing model: {e}")


def main():
    parser = argparse.ArgumentParser(
        description="Rename LayerNormalization operators in ONNX models for TensorRT compatibility",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Rename LayerNormalization to LayerNorm (default)
  python modify_onnx_layernorm.py input.onnx output.onnx
  
  # Use a custom operator name
  python modify_onnx_layernorm.py input.onnx output.onnx --op-name CustomLayerNorm
  
  # Analyze a model without modifying it
  python modify_onnx_layernorm.py input.onnx --analyze
  
  # Quiet mode (minimal output)
  python modify_onnx_layernorm.py input.onnx output.onnx --quiet

For more information, see: https://github.com/NVIDIA/TensorRT/issues/3610
        """
    )
    
    parser.add_argument(
        "input",
        type=str,
        help="Path to input ONNX model"
    )
    
    parser.add_argument(
        "output",
        type=str,
        nargs="?",
        help="Path to save modified ONNX model (required unless --analyze is used)"
    )
    
    parser.add_argument(
        "--op-name",
        type=str,
        default="LayerNorm",
        help="New operator name to use (default: LayerNorm)"
    )
    
    parser.add_argument(
        "--analyze",
        action="store_true",
        help="Analyze the model without modifying it"
    )
    
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Minimal output (only errors and summary)"
    )
    
    args = parser.parse_args()
    
    # Validate arguments
    if not args.analyze and not args.output:
        parser.error("output path is required unless --analyze is used")
    
    # Check if input file exists
    if not Path(args.input).exists():
        print(f"Error: Input file not found: {args.input}")
        sys.exit(1)
    
    # Analyze mode
    if args.analyze:
        analyze_model(args.input)
        sys.exit(0)
    
    # Rename mode
    verbose = not args.quiet
    success = rename_layernorm_operators(
        args.input,
        args.output,
        args.op_name,
        verbose
    )
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
