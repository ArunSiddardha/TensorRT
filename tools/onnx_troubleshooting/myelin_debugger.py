#!/usr/bin/env python3
"""
Myelin Debugger for TensorRT

This tool helps identify which operations or subgraphs are causing
Myelin optimization failures in TensorRT.

Usage:
    python myelin_debugger.py model.onnx --trt-log engine_build.log
"""

import argparse
import re
import sys
from typing import List, Dict, Set, Tuple, Any
from collections import defaultdict

try:
    import onnx
except ImportError:
    print("Error: onnx package not found. Install with: pip install onnx")
    sys.exit(1)


class MyelinDebugger:
    """Analyzes TensorRT logs and ONNX models to debug Myelin issues."""
    
    def __init__(self, model_path: str, verbose: bool = False):
        """Initialize the debugger."""
        self.model_path = model_path
        self.verbose = verbose
        self.model = onnx.load(model_path)
        self.graph = self.model.graph
        
        # Build node index
        self.nodes_by_name = {}
        self.nodes_by_output = {}
        for node in self.graph.node:
            if node.name:
                self.nodes_by_name[node.name] = node
            for output in node.output:
                self.nodes_by_output[output] = node
    
    def log(self, message: str):
        """Log a message if verbose mode is enabled."""
        if self.verbose:
            print(f"[DEBUG] {message}")
    
    def analyze_trt_log(self, log_path: str) -> Dict[str, Any]:
        """
        Analyze TensorRT build log to identify Myelin-related issues.
        
        Args:
            log_path: Path to TensorRT log file
            
        Returns:
            Dictionary containing analysis results
        """
        self.log(f"Analyzing TensorRT log: {log_path}")
        
        with open(log_path, 'r') as f:
            log_content = f.read()
        
        analysis = {
            'foreign_node_errors': [],
            'myelin_warnings': [],
            'layer_fusion_info': [],
            'failed_nodes': set(),
            'myelin_subgraphs': [],
        }
        
        # Pattern for ForeignNode errors
        foreign_node_pattern = r'Could not find any implementation for node \{ForeignNode\[(\d+)\.\.\.(\w+)_(\d+)\]\}'
        for match in re.finditer(foreign_node_pattern, log_content):
            node_id = match.group(1)
            op_type = match.group(2)
            node_num = match.group(3)
            
            analysis['foreign_node_errors'].append({
                'node_id': node_id,
                'op_type': op_type,
                'node_num': node_num,
                'full_match': match.group(0)
            })
            analysis['failed_nodes'].add(f"{op_type}_{node_num}")
        
        # Pattern for Myelin warnings
        myelin_warning_pattern = r'Myelin.*?warning.*?:.*?$'
        for match in re.finditer(myelin_warning_pattern, log_content, re.MULTILINE | re.IGNORECASE):
            analysis['myelin_warnings'].append(match.group(0))
        
        # Pattern for layer fusion information
        fusion_pattern = r'Fusing (\w+) with (\w+)'
        for match in re.finditer(fusion_pattern, log_content):
            analysis['layer_fusion_info'].append({
                'layer1': match.group(1),
                'layer2': match.group(2)
            })
        
        # Pattern for Myelin subgraph information
        myelin_subgraph_pattern = r'Myelin subgraph (\d+).*?(\d+) nodes'
        for match in re.finditer(myelin_subgraph_pattern, log_content):
            analysis['myelin_subgraphs'].append({
                'subgraph_id': match.group(1),
                'num_nodes': match.group(2)
            })
        
        return analysis
    
    def find_problematic_subgraph(self, failed_node_name: str) -> List[onnx.NodeProto]:
        """
        Find the subgraph around a failed node.
        
        Args:
            failed_node_name: Name or identifier of the failed node
            
        Returns:
            List of nodes in the problematic subgraph
        """
        self.log(f"Finding subgraph around node: {failed_node_name}")
        
        # Try to find the node
        target_node = None
        
        # Try exact name match
        if failed_node_name in self.nodes_by_name:
            target_node = self.nodes_by_name[failed_node_name]
        else:
            # Try to find by op_type and number
            parts = failed_node_name.split('_')
            if len(parts) >= 2:
                op_type = '_'.join(parts[:-1])
                try:
                    node_num = int(parts[-1])
                    # Find the nth node of this type
                    count = 0
                    for node in self.graph.node:
                        if node.op_type == op_type:
                            if count == node_num:
                                target_node = node
                                break
                            count += 1
                except ValueError:
                    pass
        
        if not target_node:
            self.log(f"Could not find node: {failed_node_name}")
            return []
        
        # Build subgraph (node + predecessors + successors)
        subgraph = [target_node]
        visited = set()
        visited.add(id(target_node))
        
        # Add predecessors (up to 2 levels)
        for _ in range(2):
            new_nodes = []
            for node in subgraph:
                for input_name in node.input:
                    if input_name in self.nodes_by_output:
                        pred_node = self.nodes_by_output[input_name]
                        if id(pred_node) not in visited:
                            new_nodes.append(pred_node)
                            visited.add(id(pred_node))
            subgraph.extend(new_nodes)
        
        # Add successors (up to 2 levels)
        target_outputs = set(target_node.output)
        for _ in range(2):
            new_nodes = []
            for node in self.graph.node:
                if id(node) not in visited:
                    if any(inp in target_outputs for inp in node.input):
                        new_nodes.append(node)
                        visited.add(id(node))
                        target_outputs.update(node.output)
            subgraph.extend(new_nodes)
        
        return subgraph
    
    def analyze_subgraph_compatibility(self, subgraph: List[onnx.NodeProto]) -> Dict[str, Any]:
        """
        Analyze a subgraph for Myelin compatibility issues.
        
        Args:
            subgraph: List of ONNX nodes
            
        Returns:
            Dictionary with compatibility analysis
        """
        analysis = {
            'total_nodes': len(subgraph),
            'op_types': defaultdict(int),
            'potential_issues': [],
            'fusion_blockers': [],
        }
        
        # Known Myelin-incompatible operations
        incompatible_ops = {
            'Loop', 'If', 'Scan',  # Control flow
            'NonMaxSuppression',  # Complex operations
            'SequenceConstruct', 'SequenceAt',  # Sequence operations
        }
        
        # Operations that can block fusion
        fusion_blockers = {
            'Identity', 'Dropout', 'Cast', 'Reshape', 'Transpose'
        }
        
        for node in subgraph:
            analysis['op_types'][node.op_type] += 1
            
            if node.op_type in incompatible_ops:
                analysis['potential_issues'].append({
                    'node': node.name or 'unnamed',
                    'op_type': node.op_type,
                    'reason': 'Known Myelin-incompatible operation'
                })
            
            if node.op_type in fusion_blockers:
                analysis['fusion_blockers'].append({
                    'node': node.name or 'unnamed',
                    'op_type': node.op_type,
                    'reason': 'May block layer fusion'
                })
            
            # Check for unusual attributes
            if node.op_type == 'Cast':
                for attr in node.attribute:
                    if attr.name == 'to' and attr.i == onnx.TensorProto.UINT8:
                        analysis['potential_issues'].append({
                            'node': node.name or 'unnamed',
                            'op_type': node.op_type,
                            'reason': 'UINT8 cast not supported by TensorRT'
                        })
        
        return analysis
    
    def generate_workaround_suggestions(self, analysis: Dict[str, Any]) -> List[str]:
        """
        Generate workaround suggestions based on analysis.
        
        Args:
            analysis: Analysis results from analyze_trt_log or analyze_subgraph_compatibility
            
        Returns:
            List of suggested workarounds
        """
        suggestions = []
        
        if 'foreign_node_errors' in analysis and analysis['foreign_node_errors']:
            suggestions.append(
                "FOREIGN NODE ERRORS DETECTED:\n"
                "  - Try disabling Myelin optimization with builder config flags\n"
                "  - Use polygraphy debug reduce to isolate the minimal failing subgraph\n"
                "  - Check if the failed operations have known TensorRT limitations"
            )
            
            # Specific suggestions based on op types
            op_types = set(err['op_type'] for err in analysis['foreign_node_errors'])
            
            if 'Add' in op_types or 'Mul' in op_types:
                suggestions.append(
                    "ARITHMETIC OPERATIONS FAILING:\n"
                    "  - Check for broadcast operations with unusual shapes\n"
                    "  - Verify input tensor dimensions are compatible\n"
                    "  - Try using explicit Reshape operations before arithmetic ops"
                )
            
            if 'Conv' in op_types:
                suggestions.append(
                    "CONVOLUTION OPERATIONS FAILING:\n"
                    "  - Verify kernel sizes and strides are supported\n"
                    "  - Check padding modes (TensorRT supports 'SAME' and 'VALID')\n"
                    "  - Ensure group convolution parameters are valid"
                )
        
        if 'potential_issues' in analysis and analysis['potential_issues']:
            suggestions.append(
                "POTENTIAL COMPATIBILITY ISSUES:\n"
                "  - Use onnx_model_modifier.py to fix known issues\n"
                "  - Consider replacing problematic operations with alternatives\n"
                "  - Check TensorRT operator support matrix"
            )
        
        if 'fusion_blockers' in analysis and analysis['fusion_blockers']:
            suggestions.append(
                "FUSION BLOCKERS DETECTED:\n"
                "  - Remove unnecessary Identity/Dropout operations\n"
                "  - Minimize Reshape/Transpose operations between compute layers\n"
                "  - Use onnx_model_modifier.py --fix-myelin-issues"
            )
        
        if not suggestions:
            suggestions.append(
                "No specific issues detected. General recommendations:\n"
                "  - Enable verbose logging: trtexec --onnx=model.onnx --verbose\n"
                "  - Try different precision modes (FP32, FP16)\n"
                "  - Update to the latest TensorRT version\n"
                "  - Check for model-specific issues in TensorRT release notes"
            )
        
        return suggestions
    
    def print_report(self, log_analysis: Dict[str, Any] = None):
        """Print a comprehensive debugging report."""
        print("\n" + "=" * 80)
        print("MYELIN DEBUGGER REPORT")
        print("=" * 80)
        print(f"\nModel: {self.model_path}")
        print(f"Total nodes: {len(self.graph.node)}")
        print(f"Opset version: {self.model.opset_import[0].version if self.model.opset_import else 'Unknown'}")
        
        if log_analysis:
            print("\n" + "-" * 80)
            print("TensorRT LOG ANALYSIS")
            print("-" * 80)
            
            if log_analysis['foreign_node_errors']:
                print(f"\nForeignNode Errors: {len(log_analysis['foreign_node_errors'])}")
                for err in log_analysis['foreign_node_errors'][:5]:  # Show first 5
                    print(f"  - {err['op_type']}_{err['node_num']} (ID: {err['node_id']})")
                if len(log_analysis['foreign_node_errors']) > 5:
                    print(f"  ... and {len(log_analysis['foreign_node_errors']) - 5} more")
            
            if log_analysis['myelin_warnings']:
                print(f"\nMyelin Warnings: {len(log_analysis['myelin_warnings'])}")
                for warning in log_analysis['myelin_warnings'][:3]:
                    print(f"  - {warning}")
            
            if log_analysis['myelin_subgraphs']:
                print(f"\nMyelin Subgraphs: {len(log_analysis['myelin_subgraphs'])}")
                for sg in log_analysis['myelin_subgraphs'][:5]:
                    print(f"  - Subgraph {sg['subgraph_id']}: {sg['num_nodes']} nodes")
            
            if log_analysis['layer_fusion_info']:
                print(f"\nLayer Fusions: {len(log_analysis['layer_fusion_info'])}")
            
            # Analyze failed nodes
            if log_analysis['failed_nodes']:
                print("\n" + "-" * 80)
                print("FAILED NODE ANALYSIS")
                print("-" * 80)
                
                for failed_node in list(log_analysis['failed_nodes'])[:3]:
                    print(f"\nAnalyzing: {failed_node}")
                    subgraph = self.find_problematic_subgraph(failed_node)
                    
                    if subgraph:
                        sg_analysis = self.analyze_subgraph_compatibility(subgraph)
                        print(f"  Subgraph size: {sg_analysis['total_nodes']} nodes")
                        print(f"  Operation types: {dict(sg_analysis['op_types'])}")
                        
                        if sg_analysis['potential_issues']:
                            print(f"  Potential issues: {len(sg_analysis['potential_issues'])}")
                            for issue in sg_analysis['potential_issues'][:3]:
                                print(f"    - {issue['node']}: {issue['reason']}")
                        
                        if sg_analysis['fusion_blockers']:
                            print(f"  Fusion blockers: {len(sg_analysis['fusion_blockers'])}")
            
            # Generate suggestions
            print("\n" + "-" * 80)
            print("WORKAROUND SUGGESTIONS")
            print("-" * 80)
            
            suggestions = self.generate_workaround_suggestions(log_analysis)
            for i, suggestion in enumerate(suggestions, 1):
                print(f"\n{i}. {suggestion}")
        
        print("\n" + "=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description='Debug Myelin-related issues in TensorRT',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze model and TensorRT log
  python myelin_debugger.py model.onnx --trt-log build.log
  
  # Analyze specific failed node
  python myelin_debugger.py model.onnx --analyze-node Add_1839
  
  # Verbose mode
  python myelin_debugger.py model.onnx --trt-log build.log --verbose
  
To generate a TensorRT log:
  trtexec --onnx=model.onnx --verbose > build.log 2>&1
        """
    )
    
    parser.add_argument('model', help='Path to ONNX model file')
    parser.add_argument('--trt-log', help='Path to TensorRT build log file')
    parser.add_argument('--analyze-node', help='Analyze specific node by name')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Enable verbose output')
    
    args = parser.parse_args()
    
    # Create debugger
    debugger = MyelinDebugger(args.model, verbose=args.verbose)
    
    # Analyze TensorRT log if provided
    log_analysis = None
    if args.trt_log:
        try:
            log_analysis = debugger.analyze_trt_log(args.trt_log)
        except FileNotFoundError:
            print(f"Error: Log file not found: {args.trt_log}")
            sys.exit(1)
    
    # Analyze specific node if requested
    if args.analyze_node:
        print(f"\nAnalyzing node: {args.analyze_node}")
        subgraph = debugger.find_problematic_subgraph(args.analyze_node)
        if subgraph:
            analysis = debugger.analyze_subgraph_compatibility(subgraph)
            print(f"Subgraph size: {analysis['total_nodes']} nodes")
            print(f"Operation types: {dict(analysis['op_types'])}")
            
            if analysis['potential_issues']:
                print("\nPotential issues:")
                for issue in analysis['potential_issues']:
                    print(f"  - {issue['node']} ({issue['op_type']}): {issue['reason']}")
            
            if analysis['fusion_blockers']:
                print("\nFusion blockers:")
                for blocker in analysis['fusion_blockers']:
                    print(f"  - {blocker['node']} ({blocker['op_type']}): {blocker['reason']}")
        else:
            print(f"Could not find node: {args.analyze_node}")
    
    # Print comprehensive report
    debugger.print_report(log_analysis)
    
    print("\nNext steps:")
    print("  1. Review the suggestions above")
    print("  2. Use onnx_model_modifier.py to apply fixes")
    print("  3. Use polygraphy debug reduce to isolate minimal failing case")
    print("  4. Report issue with reduced model if problem persists")


if __name__ == '__main__':
    main()
