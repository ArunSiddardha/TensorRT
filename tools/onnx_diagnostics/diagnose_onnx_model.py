#!/usr/bin/env python3
"""
ONNX Model Diagnostic Tool for TensorRT Conversion Issues

This tool analyzes ONNX models to identify potential issues that may cause
"Could not find any implementation for node" errors during TensorRT conversion.

Usage:
    python diagnose_onnx_model.py --model model.onnx [--output report.json] [--verbose]
"""

import argparse
import json
import sys
from collections import defaultdict
from typing import Dict, List, Set, Tuple

try:
    import onnx
    from onnx import helper, numpy_helper
except ImportError:
    print("Error: onnx package is required. Install with: pip install onnx")
    sys.exit(1)


class ONNXDiagnostics:
    """Diagnostic tool for ONNX models targeting TensorRT conversion."""
    
    # Operations known to have Myelin optimization issues in certain contexts
    MYELIN_PROBLEMATIC_OPS = {
        'Add', 'Sub', 'Mul', 'Div',  # Elementwise ops that may conflict with plugins
        'Cast',  # Type conversions, especially uint8
        'Reshape', 'Transpose', 'Squeeze', 'Unsqueeze',  # Shape operations
        'Concat', 'Split',  # Tensor manipulation
    }
    
    # Operations that may not be supported on all hardware
    HARDWARE_SPECIFIC_OPS = {
        'InstanceNormalization',
        'GroupNormalization',
        'LayerNormalization',
        'Einsum',
        'ScatterElements',
        'GatherElements',
    }
    
    # Unsupported or problematic Cast types
    PROBLEMATIC_CAST_TYPES = {
        2,   # UINT8
        3,   # INT8 (in some contexts)
        4,   # UINT16
        12,  # UINT32
        13,  # UINT64
    }
    
    def __init__(self, model_path: str, verbose: bool = False):
        """Initialize diagnostics with ONNX model."""
        self.model_path = model_path
        self.verbose = verbose
        self.model = None
        self.graph = None
        self.issues = []
        self.warnings = []
        self.info = {}
        
    def load_model(self) -> bool:
        """Load and validate ONNX model."""
        try:
            self.model = onnx.load(self.model_path)
            onnx.checker.check_model(self.model)
            self.graph = self.model.graph
            if self.verbose:
                print(f"✓ Successfully loaded model: {self.model_path}")
            return True
        except Exception as e:
            self.issues.append({
                'severity': 'ERROR',
                'category': 'Model Loading',
                'message': f'Failed to load or validate model: {str(e)}'
            })
            return False
    
    def analyze_model_info(self):
        """Extract basic model information."""
        self.info['model_path'] = self.model_path
        self.info['ir_version'] = self.model.ir_version
        self.info['opset_version'] = self.model.opset_import[0].version if self.model.opset_import else 'Unknown'
        self.info['producer_name'] = self.model.producer_name
        self.info['producer_version'] = self.model.producer_version
        self.info['num_nodes'] = len(self.graph.node)
        self.info['num_inputs'] = len(self.graph.input)
        self.info['num_outputs'] = len(self.graph.output)
        
        if self.verbose:
            print(f"\nModel Information:")
            print(f"  IR Version: {self.info['ir_version']}")
            print(f"  Opset Version: {self.info['opset_version']}")
            print(f"  Producer: {self.info['producer_name']} {self.info['producer_version']}")
            print(f"  Nodes: {self.info['num_nodes']}")
    
    def analyze_operations(self) -> Dict[str, int]:
        """Analyze operation types and their frequencies."""
        op_counts = defaultdict(int)
        
        for node in self.graph.node:
            op_counts[node.op_type] += 1
        
        self.info['operation_counts'] = dict(op_counts)
        
        if self.verbose:
            print(f"\nOperation Distribution:")
            for op_type, count in sorted(op_counts.items(), key=lambda x: x[1], reverse=True):
                print(f"  {op_type}: {count}")
        
        return op_counts
    
    def check_problematic_patterns(self):
        """Check for operation patterns known to cause issues."""
        node_map = {node.name: node for node in self.graph.node}
        
        for i, node in enumerate(self.graph.node):
            # Check for problematic Cast operations
            if node.op_type == 'Cast':
                for attr in node.attribute:
                    if attr.name == 'to' and attr.i in self.PROBLEMATIC_CAST_TYPES:
                        self.issues.append({
                            'severity': 'ERROR',
                            'category': 'Unsupported Cast',
                            'node_name': node.name,
                            'node_index': i,
                            'op_type': node.op_type,
                            'message': f'Cast to type {attr.i} (UINT8/INT8/UINT16/etc.) may not be supported by TensorRT',
                            'recommendation': 'Remove or replace this Cast operation'
                        })
            
            # Check for operations that may conflict with Myelin
            if node.op_type in self.MYELIN_PROBLEMATIC_OPS:
                # Check if this node is near custom plugins (heuristic: unusual op types)
                has_unusual_neighbors = False
                for input_name in node.input:
                    for other_node in self.graph.node:
                        if input_name in other_node.output:
                            if other_node.op_type not in {'Conv', 'Gemm', 'MatMul', 'Add', 'Mul', 
                                                          'Relu', 'Sigmoid', 'Tanh', 'BatchNormalization',
                                                          'MaxPool', 'AveragePool', 'Reshape', 'Transpose'}:
                                has_unusual_neighbors = True
                                break
                
                if has_unusual_neighbors:
                    self.warnings.append({
                        'severity': 'WARNING',
                        'category': 'Myelin Optimization',
                        'node_name': node.name,
                        'node_index': i,
                        'op_type': node.op_type,
                        'message': f'{node.op_type} operation near unusual operations may interrupt Myelin optimization',
                        'recommendation': 'Consider simplifying the operation pattern or using explicit plugins'
                    })
            
            # Check for hardware-specific operations
            if node.op_type in self.HARDWARE_SPECIFIC_OPS:
                self.warnings.append({
                    'severity': 'WARNING',
                    'category': 'Hardware Compatibility',
                    'node_name': node.name,
                    'node_index': i,
                    'op_type': node.op_type,
                    'message': f'{node.op_type} may not be supported on all hardware (e.g., Jetson devices)',
                    'recommendation': 'Test on target hardware or consider alternative implementations'
                })
    
    def check_opset_compatibility(self):
        """Check ONNX opset version compatibility."""
        opset_version = self.info.get('opset_version', 0)
        
        if opset_version < 11:
            self.warnings.append({
                'severity': 'WARNING',
                'category': 'Opset Version',
                'message': f'Opset version {opset_version} is old. TensorRT works best with opset 13+',
                'recommendation': 'Re-export model with newer opset version'
            })
        elif opset_version >= 13:
            if self.verbose:
                print(f"\n✓ Opset version {opset_version} is compatible with TensorRT")
    
    def check_dynamic_shapes(self):
        """Check for dynamic shapes that may cause issues."""
        has_dynamic = False
        
        for input_tensor in self.graph.input:
            if input_tensor.type.tensor_type.HasField('shape'):
                for dim in input_tensor.type.tensor_type.shape.dim:
                    if dim.HasField('dim_param') or (dim.HasField('dim_value') and dim.dim_value <= 0):
                        has_dynamic = True
                        break
        
        if has_dynamic:
            self.info['has_dynamic_shapes'] = True
            self.warnings.append({
                'severity': 'INFO',
                'category': 'Dynamic Shapes',
                'message': 'Model has dynamic input shapes',
                'recommendation': 'Ensure optimization profiles are properly configured in TensorRT'
            })
        else:
            self.info['has_dynamic_shapes'] = False
    
    def check_large_constants(self):
        """Check for large constant tensors that may affect optimization."""
        large_constants = []
        
        for initializer in self.graph.initializer:
            tensor = numpy_helper.to_array(initializer)
            size_mb = tensor.nbytes / (1024 * 1024)
            
            if size_mb > 10:  # Larger than 10MB
                large_constants.append({
                    'name': initializer.name,
                    'size_mb': round(size_mb, 2),
                    'shape': list(tensor.shape)
                })
        
        if large_constants:
            self.info['large_constants'] = large_constants
            self.warnings.append({
                'severity': 'INFO',
                'category': 'Large Constants',
                'message': f'Found {len(large_constants)} large constant tensors (>10MB)',
                'recommendation': 'Large constants may affect build time and memory usage'
            })
    
    def generate_recommendations(self):
        """Generate actionable recommendations based on findings."""
        recommendations = []
        
        if self.issues:
            recommendations.append({
                'priority': 'HIGH',
                'action': 'Fix Critical Issues',
                'details': 'Address all ERROR-level issues before attempting TensorRT conversion',
                'commands': [
                    'polygraphy surgeon sanitize model.onnx --fold-constants -o fixed_model.onnx',
                    'polygraphy inspect capability fixed_model.onnx --trt'
                ]
            })
        
        if any(w['category'] == 'Myelin Optimization' for w in self.warnings):
            recommendations.append({
                'priority': 'MEDIUM',
                'action': 'Simplify Model',
                'details': 'Use ONNX GraphSurgeon to simplify problematic operation patterns',
                'commands': [
                    'python -c "import onnx_graphsurgeon as gs; import onnx; '
                    'graph = gs.import_onnx(onnx.load(\'model.onnx\')); '
                    'graph.cleanup().toposort(); '
                    'onnx.save(gs.export_onnx(graph), \'simplified.onnx\')"'
                ]
            })
        
        if self.info.get('has_dynamic_shapes'):
            recommendations.append({
                'priority': 'MEDIUM',
                'action': 'Configure Optimization Profiles',
                'details': 'Set proper min/opt/max shapes for dynamic inputs',
                'commands': [
                    'trtexec --onnx=model.onnx --minShapes=input:1x3x224x224 '
                    '--optShapes=input:8x3x224x224 --maxShapes=input:32x3x224x224'
                ]
            })
        
        recommendations.append({
            'priority': 'LOW',
            'action': 'Test Conversion',
            'details': 'Attempt conversion with verbose logging to identify specific failures',
            'commands': [
                'trtexec --onnx=model.onnx --verbose --saveEngine=model.engine 2>&1 | tee build_log.txt',
                'polygraphy convert model.onnx --trt --save-engine model.engine --verbose'
            ]
        })
        
        return recommendations
    
    def run_diagnostics(self) -> Dict:
        """Run all diagnostic checks."""
        if not self.load_model():
            return self.generate_report()
        
        self.analyze_model_info()
        self.analyze_operations()
        self.check_opset_compatibility()
        self.check_problematic_patterns()
        self.check_dynamic_shapes()
        self.check_large_constants()
        
        return self.generate_report()
    
    def generate_report(self) -> Dict:
        """Generate comprehensive diagnostic report."""
        report = {
            'model_info': self.info,
            'issues': self.issues,
            'warnings': self.warnings,
            'recommendations': self.generate_recommendations(),
            'summary': {
                'total_issues': len(self.issues),
                'total_warnings': len(self.warnings),
                'critical_issues': len([i for i in self.issues if i['severity'] == 'ERROR']),
                'status': 'FAIL' if self.issues else ('WARNING' if self.warnings else 'PASS')
            }
        }
        
        return report
    
    def print_report(self, report: Dict):
        """Print human-readable diagnostic report."""
        print("\n" + "="*80)
        print("ONNX MODEL DIAGNOSTIC REPORT")
        print("="*80)
        
        # Summary
        summary = report['summary']
        status_symbol = "✗" if summary['status'] == 'FAIL' else ("⚠" if summary['status'] == 'WARNING' else "✓")
        print(f"\nStatus: {status_symbol} {summary['status']}")
        print(f"Critical Issues: {summary['critical_issues']}")
        print(f"Total Issues: {summary['total_issues']}")
        print(f"Warnings: {summary['total_warnings']}")
        
        # Issues
        if report['issues']:
            print("\n" + "-"*80)
            print("CRITICAL ISSUES")
            print("-"*80)
            for i, issue in enumerate(report['issues'], 1):
                print(f"\n{i}. [{issue['severity']}] {issue['category']}")
                if 'node_name' in issue:
                    print(f"   Node: {issue['node_name']} (index: {issue.get('node_index', 'N/A')})")
                    print(f"   Op Type: {issue.get('op_type', 'N/A')}")
                print(f"   Message: {issue['message']}")
                if 'recommendation' in issue:
                    print(f"   → {issue['recommendation']}")
        
        # Warnings
        if report['warnings']:
            print("\n" + "-"*80)
            print("WARNINGS")
            print("-"*80)
            for i, warning in enumerate(report['warnings'], 1):
                print(f"\n{i}. [{warning['severity']}] {warning['category']}")
                if 'node_name' in warning:
                    print(f"   Node: {warning['node_name']} (index: {warning.get('node_index', 'N/A')})")
                    print(f"   Op Type: {warning.get('op_type', 'N/A')}")
                print(f"   Message: {warning['message']}")
                if 'recommendation' in warning:
                    print(f"   → {warning['recommendation']}")
        
        # Recommendations
        if report['recommendations']:
            print("\n" + "-"*80)
            print("RECOMMENDED ACTIONS")
            print("-"*80)
            for i, rec in enumerate(report['recommendations'], 1):
                print(f"\n{i}. [{rec['priority']} PRIORITY] {rec['action']}")
                print(f"   {rec['details']}")
                if rec.get('commands'):
                    print(f"   Commands:")
                    for cmd in rec['commands']:
                        print(f"     $ {cmd}")
        
        print("\n" + "="*80)


def main():
    parser = argparse.ArgumentParser(
        description='Diagnose ONNX models for TensorRT conversion issues',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic diagnostics
  python diagnose_onnx_model.py --model model.onnx
  
  # Save report to JSON
  python diagnose_onnx_model.py --model model.onnx --output report.json
  
  # Verbose output
  python diagnose_onnx_model.py --model model.onnx --verbose
        """
    )
    
    parser.add_argument('--model', required=True, help='Path to ONNX model file')
    parser.add_argument('--output', help='Path to save JSON report (optional)')
    parser.add_argument('--verbose', action='store_true', help='Enable verbose output')
    
    args = parser.parse_args()
    
    # Run diagnostics
    diagnostics = ONNXDiagnostics(args.model, verbose=args.verbose)
    report = diagnostics.run_diagnostics()
    
    # Print report
    diagnostics.print_report(report)
    
    # Save to file if requested
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(report, f, indent=2)
        print(f"\n✓ Report saved to: {args.output}")
    
    # Exit with appropriate code
    sys.exit(0 if report['summary']['status'] == 'PASS' else 1)


if __name__ == '__main__':
    main()
