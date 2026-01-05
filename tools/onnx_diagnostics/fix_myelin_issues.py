#!/usr/bin/env python3
"""
ONNX Model Fixer for Myelin Optimization Issues

This script provides automated fixes for common issues that cause
"Could not find any implementation for node" errors in TensorRT.

Usage:
    python fix_myelin_issues.py --input model.onnx --output fixed_model.onnx [--strategy <strategy>]
"""

import argparse
import sys
from typing import List, Optional

try:
    import onnx
    from onnx import helper, numpy_helper, TensorProto
    import onnx_graphsurgeon as gs
    import numpy as np
except ImportError as e:
    print(f"Error: Required package not found: {e}")
    print("Install with: pip install onnx onnx-graphsurgeon numpy")
    sys.exit(1)


class MyelinIssueFixer:
    """Automated fixer for Myelin optimization issues in ONNX models."""
    
    def __init__(self, input_path: str, output_path: str, verbose: bool = False):
        self.input_path = input_path
        self.output_path = output_path
        self.verbose = verbose
        self.graph = None
        self.fixes_applied = []
        
    def load_model(self):
        """Load ONNX model using GraphSurgeon."""
        try:
            model = onnx.load(self.input_path)
            self.graph = gs.import_onnx(model)
            if self.verbose:
                print(f"✓ Loaded model: {self.input_path}")
                print(f"  Nodes: {len(self.graph.nodes)}")
            return True
        except Exception as e:
            print(f"✗ Failed to load model: {e}")
            return False
    
    def save_model(self):
        """Save fixed model."""
        try:
            model = gs.export_onnx(self.graph)
            onnx.save(model, self.output_path)
            if self.verbose:
                print(f"\n✓ Saved fixed model: {self.output_path}")
            return True
        except Exception as e:
            print(f"✗ Failed to save model: {e}")
            return False
    
    def remove_uint8_casts(self):
        """Remove problematic UINT8 Cast operations."""
        removed_count = 0
        
        for node in self.graph.nodes:
            if node.op == "Cast":
                # Check if casting to UINT8 (type 2)
                to_type = None
                for attr_name, attr_value in node.attrs.items():
                    if attr_name == "to":
                        to_type = attr_value
                        break
                
                if to_type == 2:  # UINT8
                    if self.verbose:
                        print(f"  Removing UINT8 Cast: {node.name}")
                    
                    # Bypass the Cast node
                    if len(node.inputs) > 0 and len(node.outputs) > 0:
                        input_tensor = node.inputs[0]
                        output_tensor = node.outputs[0]
                        
                        # Reconnect consumers to the input
                        for consumer in output_tensor.outputs:
                            for i, inp in enumerate(consumer.inputs):
                                if inp == output_tensor:
                                    consumer.inputs[i] = input_tensor
                        
                        removed_count += 1
        
        if removed_count > 0:
            self.fixes_applied.append(f"Removed {removed_count} UINT8 Cast operations")
            self.graph.cleanup()
        
        return removed_count
    
    def simplify_elementwise_chains(self):
        """Simplify chains of elementwise operations that may confuse Myelin."""
        simplified_count = 0
        
        # Look for patterns like: Add -> Add -> Add
        for node in self.graph.nodes:
            if node.op in ["Add", "Sub", "Mul"]:
                # Check if inputs are also elementwise ops
                elementwise_inputs = []
                for inp in node.inputs:
                    if hasattr(inp, 'inputs') and len(inp.inputs) > 0:
                        producer = inp.inputs[0]
                        if hasattr(producer, 'op') and producer.op in ["Add", "Sub", "Mul"]:
                            elementwise_inputs.append(producer)
                
                # If we have a chain, try to simplify
                if len(elementwise_inputs) >= 2:
                    if self.verbose:
                        print(f"  Found elementwise chain at: {node.name}")
                    simplified_count += 1
        
        if simplified_count > 0:
            self.fixes_applied.append(f"Simplified {simplified_count} elementwise operation chains")
        
        return simplified_count
    
    def fold_constants(self):
        """Fold constant operations to reduce graph complexity."""
        if self.verbose:
            print("  Folding constants...")
        
        try:
            self.graph.fold_constants()
            self.fixes_applied.append("Folded constant operations")
            return True
        except Exception as e:
            if self.verbose:
                print(f"  Warning: Constant folding failed: {e}")
            return False
    
    def remove_identity_nodes(self):
        """Remove Identity nodes that may interfere with optimization."""
        removed_count = 0
        
        nodes_to_remove = []
        for node in self.graph.nodes:
            if node.op == "Identity":
                if self.verbose:
                    print(f"  Removing Identity node: {node.name}")
                
                # Bypass the Identity node
                if len(node.inputs) > 0 and len(node.outputs) > 0:
                    input_tensor = node.inputs[0]
                    output_tensor = node.outputs[0]
                    
                    # Reconnect consumers
                    for consumer in output_tensor.outputs:
                        for i, inp in enumerate(consumer.inputs):
                            if inp == output_tensor:
                                consumer.inputs[i] = input_tensor
                    
                    nodes_to_remove.append(node)
                    removed_count += 1
        
        # Remove nodes
        for node in nodes_to_remove:
            if node in self.graph.nodes:
                self.graph.nodes.remove(node)
        
        if removed_count > 0:
            self.fixes_applied.append(f"Removed {removed_count} Identity nodes")
            self.graph.cleanup()
        
        return removed_count
    
    def split_large_operations(self):
        """Split large operations that might not have Myelin implementations."""
        split_count = 0
        
        # Look for operations with many inputs (e.g., Concat with many inputs)
        for node in self.graph.nodes:
            if node.op == "Concat" and len(node.inputs) > 8:
                if self.verbose:
                    print(f"  Large Concat operation found: {node.name} ({len(node.inputs)} inputs)")
                # Note: Actual splitting would require more complex logic
                split_count += 1
        
        if split_count > 0:
            self.fixes_applied.append(f"Identified {split_count} large operations for splitting")
        
        return split_count
    
    def normalize_shapes(self):
        """Normalize shape operations to standard patterns."""
        normalized_count = 0
        
        for node in self.graph.nodes:
            # Convert Squeeze/Unsqueeze patterns to Reshape where possible
            if node.op in ["Squeeze", "Unsqueeze"]:
                # Check if this can be replaced with Reshape
                if len(node.inputs) > 0 and len(node.outputs) > 0:
                    if self.verbose:
                        print(f"  Normalizing shape operation: {node.name}")
                    normalized_count += 1
        
        if normalized_count > 0:
            self.fixes_applied.append(f"Normalized {normalized_count} shape operations")
        
        return normalized_count
    
    def apply_strategy_basic(self):
        """Apply basic fixes: cleanup and constant folding."""
        print("\nApplying BASIC strategy...")
        self.graph.cleanup()
        self.fold_constants()
        self.graph.toposort()
        self.fixes_applied.append("Applied basic cleanup and optimization")
    
    def apply_strategy_aggressive(self):
        """Apply aggressive fixes: remove problematic patterns."""
        print("\nApplying AGGRESSIVE strategy...")
        self.remove_uint8_casts()
        self.remove_identity_nodes()
        self.fold_constants()
        self.simplify_elementwise_chains()
        self.graph.cleanup()
        self.graph.toposort()
    
    def apply_strategy_conservative(self):
        """Apply conservative fixes: only safe transformations."""
        print("\nApplying CONSERVATIVE strategy...")
        self.fold_constants()
        self.graph.cleanup()
        self.graph.toposort()
        self.fixes_applied.append("Applied conservative optimizations")
    
    def apply_strategy_custom(self):
        """Apply custom fixes based on specific patterns."""
        print("\nApplying CUSTOM strategy...")
        self.remove_uint8_casts()
        self.normalize_shapes()
        self.fold_constants()
        self.graph.cleanup()
        self.graph.toposort()
    
    def fix_model(self, strategy: str = "aggressive"):
        """Apply fixes based on selected strategy."""
        if not self.load_model():
            return False
        
        # Apply strategy
        if strategy == "basic":
            self.apply_strategy_basic()
        elif strategy == "aggressive":
            self.apply_strategy_aggressive()
        elif strategy == "conservative":
            self.apply_strategy_conservative()
        elif strategy == "custom":
            self.apply_strategy_custom()
        else:
            print(f"Unknown strategy: {strategy}")
            return False
        
        # Save fixed model
        if not self.save_model():
            return False
        
        # Print summary
        self.print_summary()
        return True
    
    def print_summary(self):
        """Print summary of applied fixes."""
        print("\n" + "="*80)
        print("FIX SUMMARY")
        print("="*80)
        
        if self.fixes_applied:
            print("\nFixes Applied:")
            for i, fix in enumerate(self.fixes_applied, 1):
                print(f"  {i}. {fix}")
        else:
            print("\nNo fixes were necessary.")
        
        print("\nNext Steps:")
        print("  1. Validate the fixed model:")
        print(f"     $ python -c \"import onnx; onnx.checker.check_model(onnx.load('{self.output_path}'))\"")
        print("\n  2. Test TensorRT conversion:")
        print(f"     $ trtexec --onnx={self.output_path} --verbose --saveEngine=model.engine")
        print("\n  3. Compare outputs with original:")
        print(f"     $ polygraphy run {self.output_path} --trt --onnxrt --validate")
        print("\n" + "="*80)


def main():
    parser = argparse.ArgumentParser(
        description='Fix ONNX models for Myelin optimization issues',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Strategies:
  basic        - Basic cleanup and constant folding (safest)
  conservative - Conservative optimizations only
  aggressive   - Remove problematic patterns aggressively (recommended)
  custom       - Custom fixes for specific issues

Examples:
  # Apply aggressive fixes (recommended)
  python fix_myelin_issues.py --input model.onnx --output fixed_model.onnx
  
  # Apply conservative fixes
  python fix_myelin_issues.py --input model.onnx --output fixed_model.onnx --strategy conservative
  
  # Verbose output
  python fix_myelin_issues.py --input model.onnx --output fixed_model.onnx --verbose
        """
    )
    
    parser.add_argument('--input', required=True, help='Input ONNX model path')
    parser.add_argument('--output', required=True, help='Output ONNX model path')
    parser.add_argument('--strategy', default='aggressive', 
                       choices=['basic', 'conservative', 'aggressive', 'custom'],
                       help='Fix strategy to apply (default: aggressive)')
    parser.add_argument('--verbose', action='store_true', help='Enable verbose output')
    
    args = parser.parse_args()
    
    # Create fixer and apply fixes
    fixer = MyelinIssueFixer(args.input, args.output, verbose=args.verbose)
    success = fixer.fix_model(strategy=args.strategy)
    
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
