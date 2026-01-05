#!/usr/bin/env python3
"""
ONNX Model Modifier for TensorRT Compatibility

This tool automatically fixes common issues in ONNX models that cause
TensorRT conversion failures, particularly Myelin-related issues.

Usage:
    python onnx_model_modifier.py input.onnx --output fixed.onnx --fix-myelin-issues
"""

import argparse
import sys
from typing import List, Set, Dict, Any

try:
    import onnx
    from onnx import helper, numpy_helper
    import onnx.shape_inference
except ImportError:
    print("Error: onnx package not found. Install with: pip install onnx")
    sys.exit(1)


class ONNXModelModifier:
    """Modifies ONNX models to fix TensorRT compatibility issues."""
    
    def __init__(self, model_path: str, verbose: bool = False):
        """Initialize the modifier with an ONNX model."""
        self.model_path = model_path
        self.verbose = verbose
        self.model = onnx.load(model_path)
        self.graph = self.model.graph
        self.modifications = []
        
    def log(self, message: str):
        """Log a message if verbose mode is enabled."""
        if self.verbose:
            print(f"[INFO] {message}")
    
    def fix_uint8_casts(self) -> int:
        """
        Remove or replace problematic uint8 Cast operations.
        
        Returns:
            Number of Cast operations fixed
        """
        self.log("Checking for problematic uint8 Cast operations...")
        fixed_count = 0
        nodes_to_remove = []
        nodes_to_add = []
        
        for i, node in enumerate(self.graph.node):
            if node.op_type == 'Cast':
                # Check the target type
                target_type = None
                for attr in node.attribute:
                    if attr.name == 'to':
                        target_type = attr.i
                        break
                
                if target_type == onnx.TensorProto.UINT8:
                    self.log(f"Found uint8 Cast at node {node.name or i}")
                    
                    # Replace with INT8 cast or remove if it's just for masking
                    # Check if this is used for attention mask (common pattern)
                    is_mask = 'mask' in node.name.lower() if node.name else False
                    
                    if is_mask:
                        # For masks, we can often just remove the cast
                        nodes_to_remove.append(i)
                        # Redirect connections
                        for next_node in self.graph.node:
                            for j, input_name in enumerate(next_node.input):
                                if input_name == node.output[0]:
                                    next_node.input[j] = node.input[0]
                        fixed_count += 1
                        self.modifications.append(f"Removed uint8 Cast for mask: {node.name or i}")
                    else:
                        # Replace with INT8
                        for attr in node.attribute:
                            if attr.name == 'to':
                                attr.i = onnx.TensorProto.INT8
                        fixed_count += 1
                        self.modifications.append(f"Changed uint8 Cast to int8: {node.name or i}")
        
        # Remove marked nodes
        for idx in sorted(nodes_to_remove, reverse=True):
            del self.graph.node[idx]
        
        return fixed_count
    
    def remove_redundant_identity(self) -> int:
        """
        Remove redundant Identity operations that may disrupt Myelin.
        
        Returns:
            Number of Identity operations removed
        """
        self.log("Removing redundant Identity operations...")
        removed_count = 0
        nodes_to_remove = []
        
        for i, node in enumerate(self.graph.node):
            if node.op_type == 'Identity':
                # Check if this Identity is actually needed
                # Identity is redundant if it's not a graph output and doesn't change anything
                is_output = any(node.output[0] == output.name for output in self.graph.output)
                
                if not is_output:
                    nodes_to_remove.append(i)
                    # Redirect all uses of this Identity's output to its input
                    for next_node in self.graph.node:
                        for j, input_name in enumerate(next_node.input):
                            if input_name == node.output[0]:
                                next_node.input[j] = node.input[0]
                    removed_count += 1
                    self.modifications.append(f"Removed redundant Identity: {node.name or i}")
        
        # Remove marked nodes
        for idx in sorted(nodes_to_remove, reverse=True):
            del self.graph.node[idx]
        
        return removed_count
    
    def optimize_reshape_transpose(self) -> int:
        """
        Optimize Reshape and Transpose sequences that may disrupt fusion.
        
        Returns:
            Number of optimizations performed
        """
        self.log("Optimizing Reshape/Transpose sequences...")
        optimized_count = 0
        
        # Build output to node mapping
        output_to_node = {}
        for node in self.graph.node:
            for output in node.output:
                output_to_node[output] = node
        
        # Look for Reshape -> Transpose -> Reshape patterns
        for i in range(len(self.graph.node) - 2):
            node1 = self.graph.node[i]
            node2 = self.graph.node[i + 1]
            node3 = self.graph.node[i + 2]
            
            if (node1.op_type == 'Reshape' and 
                node2.op_type == 'Transpose' and 
                node3.op_type == 'Reshape'):
                
                # Check if they're connected
                if (node1.output[0] in node2.input and 
                    node2.output[0] in node3.input):
                    
                    self.log(f"Found Reshape-Transpose-Reshape pattern at nodes {i}-{i+2}")
                    # This pattern can sometimes be simplified
                    # For now, just log it as it requires shape analysis
                    self.modifications.append(
                        f"Identified Reshape-Transpose-Reshape pattern at nodes {i}-{i+2} "
                        "(manual review recommended)"
                    )
                    optimized_count += 1
        
        return optimized_count
    
    def fix_myelin_issues(self) -> Dict[str, int]:
        """
        Apply all fixes for Myelin-related issues.
        
        Returns:
            Dictionary with counts of each fix type
        """
        self.log("Applying Myelin-related fixes...")
        
        fixes = {
            'uint8_casts': self.fix_uint8_casts(),
            'redundant_identity': self.remove_redundant_identity(),
            'reshape_transpose': self.optimize_reshape_transpose(),
        }
        
        return fixes
    
    def simplify_model(self) -> bool:
        """
        Apply ONNX shape inference and basic simplification.
        
        Returns:
            True if successful
        """
        self.log("Running shape inference...")
        try:
            self.model = onnx.shape_inference.infer_shapes(self.model)
            self.graph = self.model.graph
            self.modifications.append("Applied shape inference")
            return True
        except Exception as e:
            self.log(f"Shape inference failed: {e}")
            return False
    
    def remove_unused_nodes(self) -> int:
        """
        Remove nodes that don't contribute to any output.
        
        Returns:
            Number of nodes removed
        """
        self.log("Removing unused nodes...")
        
        # Build a set of all tensors that are actually used
        used_tensors = set()
        
        # Start with graph outputs
        for output in self.graph.output:
            used_tensors.add(output.name)
        
        # Work backwards to find all nodes that contribute to outputs
        changed = True
        while changed:
            changed = False
            for node in self.graph.node:
                # If any output of this node is used, mark all inputs as used
                if any(output in used_tensors for output in node.output):
                    for input_name in node.input:
                        if input_name and input_name not in used_tensors:
                            used_tensors.add(input_name)
                            changed = True
        
        # Remove nodes whose outputs are not used
        nodes_to_remove = []
        for i, node in enumerate(self.graph.node):
            if not any(output in used_tensors for output in node.output):
                nodes_to_remove.append(i)
                self.modifications.append(f"Removed unused node: {node.name or node.op_type}_{i}")
        
        # Remove marked nodes
        for idx in sorted(nodes_to_remove, reverse=True):
            del self.graph.node[idx]
        
        return len(nodes_to_remove)
    
    def add_layer_precision_hints(self, problematic_layers: List[str]) -> int:
        """
        Add metadata to suggest FP32 precision for problematic layers.
        This doesn't modify the graph but adds metadata that can be used
        by conversion tools.
        
        Args:
            problematic_layers: List of layer names that should use FP32
            
        Returns:
            Number of hints added
        """
        self.log("Adding precision hints...")
        
        # Add metadata to the model
        metadata = self.model.metadata_props.add()
        metadata.key = "trt_precision_hints"
        metadata.value = ",".join(problematic_layers)
        
        self.modifications.append(f"Added precision hints for {len(problematic_layers)} layers")
        return len(problematic_layers)
    
    def save(self, output_path: str):
        """Save the modified model."""
        self.log(f"Saving modified model to {output_path}...")
        
        # Validate the model before saving
        try:
            onnx.checker.check_model(self.model)
            onnx.save(self.model, output_path)
            self.log("Model saved successfully")
        except Exception as e:
            print(f"Error: Model validation failed: {e}")
            print("Saving anyway (use with caution)...")
            onnx.save(self.model, output_path)
    
    def print_summary(self):
        """Print a summary of modifications."""
        print("\n" + "=" * 80)
        print("MODIFICATION SUMMARY")
        print("=" * 80)
        
        if self.modifications:
            print(f"\nTotal modifications: {len(self.modifications)}")
            print("\nChanges made:")
            for i, mod in enumerate(self.modifications, 1):
                print(f"  {i}. {mod}")
        else:
            print("\nNo modifications were necessary.")
        
        print("\n" + "=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description='Modify ONNX models to fix TensorRT compatibility issues',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Fix Myelin-related issues
  python onnx_model_modifier.py model.onnx --output fixed.onnx --fix-myelin-issues
  
  # Remove unused nodes
  python onnx_model_modifier.py model.onnx --output cleaned.onnx --remove-unused
  
  # Apply all fixes
  python onnx_model_modifier.py model.onnx --output optimized.onnx --all
  
  # Verbose mode
  python onnx_model_modifier.py model.onnx --output fixed.onnx --all --verbose
        """
    )
    
    parser.add_argument('input', help='Input ONNX model file')
    parser.add_argument('--output', '-o', required=True, help='Output ONNX model file')
    parser.add_argument('--fix-myelin-issues', action='store_true',
                       help='Fix issues that disrupt Myelin optimization')
    parser.add_argument('--remove-unused', action='store_true',
                       help='Remove unused nodes')
    parser.add_argument('--simplify', action='store_true',
                       help='Apply shape inference and simplification')
    parser.add_argument('--all', action='store_true',
                       help='Apply all available fixes')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Enable verbose output')
    
    args = parser.parse_args()
    
    # Create modifier
    modifier = ONNXModelModifier(args.input, verbose=args.verbose)
    
    # Apply requested modifications
    if args.all:
        args.fix_myelin_issues = True
        args.remove_unused = True
        args.simplify = True
    
    if args.simplify:
        modifier.simplify_model()
    
    if args.fix_myelin_issues:
        fixes = modifier.fix_myelin_issues()
        print(f"\nMyelin fixes applied:")
        for fix_type, count in fixes.items():
            print(f"  {fix_type}: {count}")
    
    if args.remove_unused:
        removed = modifier.remove_unused_nodes()
        print(f"\nRemoved {removed} unused nodes")
    
    # Save the modified model
    modifier.save(args.output)
    
    # Print summary
    modifier.print_summary()
    
    print(f"\nModified model saved to: {args.output}")
    print("\nNext steps:")
    print("  1. Validate the model: polygraphy inspect model", args.output)
    print("  2. Test conversion: trtexec --onnx=" + args.output + " --verbose")
    print("  3. Compare outputs: polygraphy run", args.output, "--onnxrt --trt")


if __name__ == '__main__':
    main()
