#!/usr/bin/env python3
"""
ONNX Diagnostic Tool for TensorRT Conversion Issues

This tool analyzes ONNX models to identify potential issues that may cause
"Could not find any implementation for node" errors during TensorRT conversion.

Usage:
    python onnx_diagnostic_tool.py model.onnx --output report.json
"""

import argparse
import json
import sys
from collections import defaultdict
from typing import Dict, List, Any, Set

try:
    import onnx
    from onnx import numpy_helper
except ImportError:
    print("Error: onnx package not found. Install with: pip install onnx")
    sys.exit(1)


class ONNXDiagnosticTool:
    """Analyzes ONNX models for potential TensorRT conversion issues."""
    
    # Known problematic operation patterns
    PROBLEMATIC_OPS = {
        'Cast': 'May cause issues with uint8 or unusual type conversions',
        'Resize': 'Check coordinate_transformation_mode and mode parameters',
        'Upsample': 'Deprecated, consider using Resize instead',
        'NonMaxSuppression': 'Limited support, check parameters',
        'Loop': 'Control flow may have limited support',
        'If': 'Control flow may have limited support',
        'Scan': 'May not be fully supported',
        'SequenceConstruct': 'Sequence operations have limited support',
        'SequenceAt': 'Sequence operations have limited support',
        'SequenceEmpty': 'Sequence operations have limited support',
        'SequenceInsert': 'Sequence operations have limited support',
        'SequenceErase': 'Sequence operations have limited support',
        'SequenceLength': 'Sequence operations have limited support',
        'SplitToSequence': 'Sequence operations have limited support',
        'ConcatFromSequence': 'Sequence operations have limited support',
    }
    
    # Operations that may interfere with Myelin optimization
    MYELIN_DISRUPTIVE_OPS = {
        'Identity', 'Dropout', 'Cast', 'Reshape', 'Transpose', 'Squeeze', 'Unsqueeze'
    }
    
    def __init__(self, model_path: str):
        """Initialize the diagnostic tool with an ONNX model."""
        self.model_path = model_path
        try:
            self.model = onnx.load(model_path)
            onnx.checker.check_model(self.model)
        except Exception as e:
            print(f"Error loading model: {e}")
            sys.exit(1)
        
        self.graph = self.model.graph
        self.issues = []
        self.warnings = []
        self.info = []
        
    def analyze(self) -> Dict[str, Any]:
        """Run all diagnostic checks and return a report."""
        print(f"Analyzing model: {self.model_path}")
        print(f"IR Version: {self.model.ir_version}")
        print(f"Opset Version: {self.model.opset_import[0].version if self.model.opset_import else 'Unknown'}")
        print(f"Producer: {self.model.producer_name} {self.model.producer_version}")
        print()
        
        # Run all checks
        self._check_opset_version()
        self._check_node_types()
        self._check_data_types()
        self._check_dynamic_shapes()
        self._check_myelin_disruption()
        self._check_fusion_opportunities()
        self._check_custom_ops()
        self._analyze_graph_structure()
        
        # Generate report
        report = {
            'model_path': self.model_path,
            'model_info': {
                'ir_version': self.model.ir_version,
                'opset_version': self.model.opset_import[0].version if self.model.opset_import else None,
                'producer': f"{self.model.producer_name} {self.model.producer_version}",
                'num_nodes': len(self.graph.node),
                'num_inputs': len(self.graph.input),
                'num_outputs': len(self.graph.output),
            },
            'issues': self.issues,
            'warnings': self.warnings,
            'info': self.info,
            'recommendations': self._generate_recommendations()
        }
        
        return report
    
    def _check_opset_version(self):
        """Check if the ONNX opset version is supported."""
        if not self.model.opset_import:
            self.issues.append({
                'type': 'opset_version',
                'severity': 'high',
                'message': 'No opset version specified in model'
            })
            return
        
        opset_version = self.model.opset_import[0].version
        
        # TensorRT 8.6 supports ONNX opset up to version 17
        # TensorRT 10.x supports ONNX opset up to version 21
        if opset_version < 11:
            self.warnings.append({
                'type': 'opset_version',
                'severity': 'medium',
                'message': f'Opset version {opset_version} is quite old. Consider updating to opset 13 or higher.'
            })
        elif opset_version > 21:
            self.warnings.append({
                'type': 'opset_version',
                'severity': 'medium',
                'message': f'Opset version {opset_version} may not be fully supported. Check TensorRT compatibility.'
            })
        else:
            self.info.append({
                'type': 'opset_version',
                'message': f'Opset version {opset_version} is within supported range'
            })
    
    def _check_node_types(self):
        """Check for problematic node types."""
        node_type_counts = defaultdict(int)
        problematic_nodes = []
        
        for node in self.graph.node:
            node_type_counts[node.op_type] += 1
            
            if node.op_type in self.PROBLEMATIC_OPS:
                problematic_nodes.append({
                    'name': node.name or f"{node.op_type}_{node_type_counts[node.op_type]}",
                    'op_type': node.op_type,
                    'reason': self.PROBLEMATIC_OPS[node.op_type]
                })
        
        if problematic_nodes:
            self.warnings.append({
                'type': 'problematic_ops',
                'severity': 'medium',
                'message': f'Found {len(problematic_nodes)} potentially problematic operations',
                'details': problematic_nodes
            })
        
        # Log operation statistics
        self.info.append({
            'type': 'operation_statistics',
            'message': f'Model contains {len(node_type_counts)} unique operation types',
            'details': dict(sorted(node_type_counts.items(), key=lambda x: x[1], reverse=True))
        })
    
    def _check_data_types(self):
        """Check for unusual or unsupported data types."""
        data_types = set()
        unusual_types = []
        
        # Check inputs
        for input_tensor in self.graph.input:
            if input_tensor.type.HasField('tensor_type'):
                dtype = input_tensor.type.tensor_type.elem_type
                data_types.add(dtype)
                
                # Check for unusual types
                if dtype in [onnx.TensorProto.UINT8, onnx.TensorProto.INT8, 
                            onnx.TensorProto.UINT16, onnx.TensorProto.INT16,
                            onnx.TensorProto.UINT32, onnx.TensorProto.UINT64,
                            onnx.TensorProto.STRING, onnx.TensorProto.COMPLEX64,
                            onnx.TensorProto.COMPLEX128]:
                    unusual_types.append({
                        'tensor': input_tensor.name,
                        'type': onnx.TensorProto.DataType.Name(dtype),
                        'location': 'input'
                    })
        
        # Check for Cast operations with unusual target types
        for node in self.graph.node:
            if node.op_type == 'Cast':
                for attr in node.attribute:
                    if attr.name == 'to':
                        target_type = attr.i
                        if target_type in [onnx.TensorProto.UINT8, onnx.TensorProto.STRING]:
                            unusual_types.append({
                                'node': node.name or 'unnamed',
                                'type': onnx.TensorProto.DataType.Name(target_type),
                                'location': 'cast_operation'
                            })
        
        if unusual_types:
            self.warnings.append({
                'type': 'unusual_data_types',
                'severity': 'high',
                'message': 'Found unusual data types that may not be supported by TensorRT',
                'details': unusual_types
            })
    
    def _check_dynamic_shapes(self):
        """Check for dynamic shapes that might cause issues."""
        dynamic_inputs = []
        
        for input_tensor in self.graph.input:
            if input_tensor.type.HasField('tensor_type'):
                shape = input_tensor.type.tensor_type.shape
                has_dynamic = False
                dims = []
                
                for dim in shape.dim:
                    if dim.HasField('dim_param'):
                        has_dynamic = True
                        dims.append(dim.dim_param)
                    elif dim.HasField('dim_value'):
                        dims.append(str(dim.dim_value))
                    else:
                        has_dynamic = True
                        dims.append('?')
                
                if has_dynamic:
                    dynamic_inputs.append({
                        'name': input_tensor.name,
                        'shape': dims
                    })
        
        if dynamic_inputs:
            self.info.append({
                'type': 'dynamic_shapes',
                'message': f'Found {len(dynamic_inputs)} inputs with dynamic shapes',
                'details': dynamic_inputs,
                'recommendation': 'Consider using --override-input-shapes with polygraphy surgeon sanitize'
            })
    
    def _check_myelin_disruption(self):
        """Check for patterns that might disrupt Myelin optimization."""
        disruptive_sequences = []
        
        # Build a simple graph structure
        node_outputs = {}
        for node in self.graph.node:
            for output in node.output:
                node_outputs[output] = node
        
        # Look for disruptive operations between compute-intensive ops
        compute_ops = {'Conv', 'Gemm', 'MatMul', 'Add', 'Mul', 'Sub', 'Div'}
        
        for i, node in enumerate(self.graph.node):
            if node.op_type in self.MYELIN_DISRUPTIVE_OPS:
                # Check if this is between compute ops
                has_compute_input = False
                has_compute_output = False
                
                for input_name in node.input:
                    if input_name in node_outputs:
                        input_node = node_outputs[input_name]
                        if input_node.op_type in compute_ops:
                            has_compute_input = True
                            break
                
                for output_name in node.output:
                    # Check if any subsequent node using this output is a compute op
                    for next_node in self.graph.node[i+1:]:
                        if output_name in next_node.input and next_node.op_type in compute_ops:
                            has_compute_output = True
                            break
                
                if has_compute_input and has_compute_output:
                    disruptive_sequences.append({
                        'node': node.name or f"{node.op_type}_{i}",
                        'op_type': node.op_type,
                        'position': i
                    })
        
        if disruptive_sequences:
            self.warnings.append({
                'type': 'myelin_disruption',
                'severity': 'medium',
                'message': f'Found {len(disruptive_sequences)} operations that may disrupt Myelin optimization',
                'details': disruptive_sequences,
                'recommendation': 'These operations between compute nodes may prevent layer fusion'
            })
    
    def _check_fusion_opportunities(self):
        """Identify potential layer fusion opportunities."""
        fusion_patterns = []
        
        # Look for common fusion patterns
        for i in range(len(self.graph.node) - 1):
            node = self.graph.node[i]
            next_node = self.graph.node[i + 1]
            
            # Conv + BatchNorm + ReLU pattern
            if node.op_type == 'Conv' and next_node.op_type == 'BatchNormalization':
                fusion_patterns.append({
                    'pattern': 'Conv + BatchNorm',
                    'nodes': [node.name or f"Conv_{i}", next_node.name or f"BatchNorm_{i+1}"]
                })
            
            # MatMul + Add pattern (common in transformers)
            if node.op_type == 'MatMul' and next_node.op_type == 'Add':
                fusion_patterns.append({
                    'pattern': 'MatMul + Add',
                    'nodes': [node.name or f"MatMul_{i}", next_node.name or f"Add_{i+1}"]
                })
        
        if fusion_patterns:
            self.info.append({
                'type': 'fusion_opportunities',
                'message': f'Identified {len(fusion_patterns)} potential fusion patterns',
                'details': fusion_patterns[:10]  # Limit to first 10
            })
    
    def _check_custom_ops(self):
        """Check for custom operations or plugins."""
        custom_ops = []
        
        for node in self.graph.node:
            # Check if this is a custom op (domain is not empty or not 'ai.onnx')
            if node.domain and node.domain not in ['', 'ai.onnx', 'ai.onnx.ml']:
                custom_ops.append({
                    'name': node.name or 'unnamed',
                    'op_type': node.op_type,
                    'domain': node.domain
                })
        
        if custom_ops:
            self.warnings.append({
                'type': 'custom_operations',
                'severity': 'high',
                'message': f'Found {len(custom_ops)} custom operations that require TensorRT plugins',
                'details': custom_ops,
                'recommendation': 'Ensure corresponding TensorRT plugins are available'
            })
    
    def _analyze_graph_structure(self):
        """Analyze overall graph structure for potential issues."""
        # Count branches
        output_usage = defaultdict(int)
        for node in self.graph.node:
            for input_name in node.input:
                output_usage[input_name] += 1
        
        branches = sum(1 for count in output_usage.values() if count > 1)
        
        # Check graph depth (longest path)
        # This is a simplified check
        max_depth = 0
        node_depths = {}
        
        for node in self.graph.node:
            depth = 0
            for input_name in node.input:
                if input_name in node_depths:
                    depth = max(depth, node_depths[input_name] + 1)
            
            for output_name in node.output:
                node_depths[output_name] = depth
            
            max_depth = max(max_depth, depth)
        
        self.info.append({
            'type': 'graph_structure',
            'message': 'Graph structure analysis',
            'details': {
                'num_branches': branches,
                'estimated_depth': max_depth,
                'avg_inputs_per_node': sum(len(n.input) for n in self.graph.node) / len(self.graph.node),
                'avg_outputs_per_node': sum(len(n.output) for n in self.graph.node) / len(self.graph.node)
            }
        })
    
    def _generate_recommendations(self) -> List[str]:
        """Generate actionable recommendations based on findings."""
        recommendations = []
        
        # Check if there are high severity issues
        high_severity_issues = [i for i in self.issues + self.warnings if i.get('severity') == 'high']
        
        if high_severity_issues:
            recommendations.append(
                "HIGH PRIORITY: Address high severity issues first, especially unusual data types and custom operations"
            )
        
        # Check for Myelin disruption
        myelin_issues = [w for w in self.warnings if w.get('type') == 'myelin_disruption']
        if myelin_issues:
            recommendations.append(
                "Consider using the onnx_model_modifier.py tool to optimize operations that disrupt Myelin"
            )
            recommendations.append(
                "Try building with --verbose flag to see which layers are being fused by TensorRT"
            )
        
        # Check for dynamic shapes
        dynamic_shape_info = [i for i in self.info if i.get('type') == 'dynamic_shapes']
        if dynamic_shape_info:
            recommendations.append(
                "Use 'polygraphy surgeon sanitize --override-input-shapes' to freeze dynamic shapes before conversion"
            )
        
        # Check for problematic ops
        problematic_ops = [w for w in self.warnings if w.get('type') == 'problematic_ops']
        if problematic_ops:
            recommendations.append(
                "Review problematic operations and consider alternative implementations or ONNX simplification"
            )
        
        # General recommendations
        recommendations.append(
            "Use 'polygraphy debug reduce' to isolate the minimal failing subgraph if conversion fails"
        )
        recommendations.append(
            "Test conversion with different precision modes (FP32, FP16) to identify precision-related issues"
        )
        recommendations.append(
            "Enable verbose logging with trtexec --verbose to get detailed conversion information"
        )
        
        return recommendations
    
    def print_report(self, report: Dict[str, Any]):
        """Print a human-readable report."""
        print("=" * 80)
        print("ONNX DIAGNOSTIC REPORT")
        print("=" * 80)
        print()
        
        print("MODEL INFORMATION:")
        for key, value in report['model_info'].items():
            print(f"  {key}: {value}")
        print()
        
        if report['issues']:
            print("ISSUES:")
            for issue in report['issues']:
                print(f"  [{issue['severity'].upper()}] {issue['message']}")
                if 'details' in issue:
                    print(f"    Details: {issue['details']}")
            print()
        
        if report['warnings']:
            print("WARNINGS:")
            for warning in report['warnings']:
                print(f"  [{warning.get('severity', 'medium').upper()}] {warning['message']}")
                if 'details' in warning and len(warning['details']) <= 5:
                    for detail in warning['details']:
                        print(f"    - {detail}")
                elif 'details' in warning:
                    print(f"    ({len(warning['details'])} items - see JSON report for full details)")
            print()
        
        if report['recommendations']:
            print("RECOMMENDATIONS:")
            for i, rec in enumerate(report['recommendations'], 1):
                print(f"  {i}. {rec}")
            print()
        
        print("=" * 80)
        print(f"Summary: {len(report['issues'])} issues, {len(report['warnings'])} warnings")
        print("=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description='Diagnose ONNX models for TensorRT conversion issues',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic analysis
  python onnx_diagnostic_tool.py model.onnx
  
  # Save detailed report to JSON
  python onnx_diagnostic_tool.py model.onnx --output report.json
  
  # Quiet mode (only show issues and warnings)
  python onnx_diagnostic_tool.py model.onnx --quiet
        """
    )
    
    parser.add_argument('model', help='Path to ONNX model file')
    parser.add_argument('--output', '-o', help='Output JSON report file')
    parser.add_argument('--quiet', '-q', action='store_true', 
                       help='Only show issues and warnings')
    
    args = parser.parse_args()
    
    # Run diagnostic
    tool = ONNXDiagnosticTool(args.model)
    report = tool.analyze()
    
    # Print report
    if not args.quiet:
        tool.print_report(report)
    else:
        if report['issues']:
            print("ISSUES:")
            for issue in report['issues']:
                print(f"  [{issue['severity'].upper()}] {issue['message']}")
        if report['warnings']:
            print("WARNINGS:")
            for warning in report['warnings']:
                print(f"  [{warning.get('severity', 'medium').upper()}] {warning['message']}")
    
    # Save JSON report
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(report, f, indent=2)
        print(f"\nDetailed report saved to: {args.output}")
    
    # Exit with error code if there are high severity issues
    high_severity = any(i.get('severity') == 'high' for i in report['issues'] + report['warnings'])
    sys.exit(1 if high_severity else 0)


if __name__ == '__main__':
    main()
