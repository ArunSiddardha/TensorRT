#!/usr/bin/env python3
"""
Script to fix LayerNormalization operator names in ONNX models for TensorRT 8.5.x compatibility.

This script renames 'LayerNormalization' operators to 'LayerNorm' to match the TensorRT 8.5.x
plugin name, allowing the model to be properly parsed and executed.

Usage:
    python fix_layernorm_onnx.py input_model.onnx output_model.onnx
    
Requirements:
    pip install onnx
"""

import sys
import argparse
import onnx
from onnx import helper, checker


def fix_layernorm_operators(input_model_path, output_model_path, verbose=False):
    """
    Load an ONNX model and rename LayerNormalization operators to LayerNorm.
    
    Args:
        input_model_path: Path to input ONNX model
        output_model_path: Path to save modified ONNX model
        verbose: Print detailed information about changes
    
    Returns:
        Number of operators renamed
    """
    print(f"Loading ONNX model from: {input_model_path}")
    model = onnx.load(input_model_path)
    
    # Track changes
    renamed_count = 0
    renamed_nodes = []
    
    # Iterate through all nodes in the graph
    for node in model.graph.node:
        if node.op_type == "LayerNormalization":
            if verbose:
                print(f"  Found LayerNormalization node: {node.name}")
                print(f"    Inputs: {list(node.input)}")
                print(f"    Outputs: {list(node.output)}")
            
            # Rename the operator type
            node.op_type = "LayerNorm"
            renamed_count += 1
            renamed_nodes.append(node.name if node.name else f"unnamed_node_{renamed_count}")
            
            if verbose:
                print(f"    -> Renamed to: LayerNorm")
    
    if renamed_count == 0:
        print("No LayerNormalization operators found in the model.")
        return 0
    
    print(f"\nRenamed {renamed_count} LayerNormalization operator(s) to LayerNorm:")
    for node_name in renamed_nodes:
        print(f"  - {node_name}")
    
    # Validate the modified model
    try:
        checker.check_model(model)
        print("\nModel validation: PASSED")
    except Exception as e:
        print(f"\nWarning: Model validation failed: {e}")
        print("The model may still work, but please verify carefully.")
    
    # Save the modified model
    print(f"\nSaving modified model to: {output_model_path}")
    onnx.save(model, output_model_path)
    print("Done!")
    
    return renamed_count


def print_model_info(model_path):
    """Print information about LayerNormalization operators in the model."""
    print(f"\nAnalyzing model: {model_path}")
    model = onnx.load(model_path)
    
    layernorm_nodes = [node for node in model.graph.node if node.op_type == "LayerNormalization"]
    
    if not layernorm_nodes:
        print("No LayerNormalization operators found.")
        return
    
    print(f"\nFound {len(layernorm_nodes)} LayerNormalization operator(s):")
    for i, node in enumerate(layernorm_nodes, 1):
        print(f"\n{i}. Node: {node.name if node.name else '(unnamed)'}")
        print(f"   Inputs: {list(node.input)}")
        print(f"   Outputs: {list(node.output)}")
        
        # Print attributes
        if node.attribute:
            print("   Attributes:")
            for attr in node.attribute:
                if attr.HasField('f'):
                    print(f"     - {attr.name}: {attr.f}")
                elif attr.HasField('i'):
                    print(f"     - {attr.name}: {attr.i}")
                elif attr.HasField('s'):
                    print(f"     - {attr.name}: {attr.s}")


def main():
    parser = argparse.ArgumentParser(
        description="Fix LayerNormalization operators in ONNX models for TensorRT 8.5.x compatibility",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Fix a model
  python fix_layernorm_onnx.py model.onnx model_fixed.onnx
  
  # Fix with verbose output
  python fix_layernorm_onnx.py model.onnx model_fixed.onnx --verbose
  
  # Analyze a model without modifying it
  python fix_layernorm_onnx.py model.onnx --info-only
        """
    )
    
    parser.add_argument(
        "input_model",
        help="Path to input ONNX model"
    )
    
    parser.add_argument(
        "output_model",
        nargs='?',
        help="Path to save modified ONNX model (required unless --info-only is used)"
    )
    
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Print detailed information about changes"
    )
    
    parser.add_argument(
        "-i", "--info-only",
        action="store_true",
        help="Only print information about LayerNormalization operators without modifying the model"
    )
    
    args = parser.parse_args()
    
    # Validate arguments
    if not args.info_only and not args.output_model:
        parser.error("output_model is required unless --info-only is specified")
    
    try:
        if args.info_only:
            print_model_info(args.input_model)
        else:
            renamed_count = fix_layernorm_operators(
                args.input_model,
                args.output_model,
                verbose=args.verbose
            )
            
            if renamed_count > 0:
                print("\n" + "="*60)
                print("SUCCESS: Model has been fixed!")
                print("="*60)
                print("\nNext steps:")
                print("1. Ensure you have TensorRT 8.5.x with LayerNorm plugin")
                print("2. Initialize plugins in your code:")
                print("   #include \"NvInferPlugin.h\"")
                print("   initLibNvInferPlugins(&logger, \"\");")
                print("3. Build your engine with the modified model")
                print("\nAlternatively, consider upgrading to TensorRT 8.6.0+")
                print("which supports LayerNormalization natively.")
            
    except FileNotFoundError as e:
        print(f"Error: File not found - {e}", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
