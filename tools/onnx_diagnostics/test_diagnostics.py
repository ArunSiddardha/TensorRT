#!/usr/bin/env python3
"""
Test suite for ONNX diagnostics tools

This script creates test ONNX models with known issues and verifies
that the diagnostic tool correctly identifies them.
"""

import os
import sys
import tempfile
import unittest

try:
    import onnx
    from onnx import helper, TensorProto
    import numpy as np
except ImportError:
    print("Error: onnx package required. Install with: pip install onnx numpy")
    sys.exit(1)

# Import the diagnostic tool
sys.path.insert(0, os.path.dirname(__file__))
from diagnose_onnx_model import ONNXDiagnostics


class TestONNXDiagnostics(unittest.TestCase):
    """Test cases for ONNX diagnostic tool."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
    
    def create_simple_model(self, filename):
        """Create a simple valid ONNX model."""
        # Create a simple Add model
        input1 = helper.make_tensor_value_info('input1', TensorProto.FLOAT, [1, 3, 224, 224])
        input2 = helper.make_tensor_value_info('input2', TensorProto.FLOAT, [1, 3, 224, 224])
        output = helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 3, 224, 224])
        
        add_node = helper.make_node('Add', ['input1', 'input2'], ['output'], name='Add_0')
        
        graph = helper.make_graph([add_node], 'test_graph', [input1, input2], [output])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        
        model_path = os.path.join(self.temp_dir, filename)
        onnx.save(model, model_path)
        return model_path
    
    def create_model_with_uint8_cast(self, filename):
        """Create a model with problematic UINT8 Cast."""
        input_tensor = helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 3, 224, 224])
        output_tensor = helper.make_tensor_value_info('output', TensorProto.UINT8, [1, 3, 224, 224])
        
        cast_node = helper.make_node(
            'Cast',
            ['input'],
            ['output'],
            name='Cast_UINT8',
            to=TensorProto.UINT8
        )
        
        graph = helper.make_graph([cast_node], 'test_graph', [input_tensor], [output_tensor])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        
        model_path = os.path.join(self.temp_dir, filename)
        onnx.save(model, model_path)
        return model_path
    
    def create_model_with_old_opset(self, filename):
        """Create a model with old opset version."""
        input_tensor = helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 3, 224, 224])
        output_tensor = helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 3, 224, 224])
        
        relu_node = helper.make_node('Relu', ['input'], ['output'], name='Relu_0')
        
        graph = helper.make_graph([relu_node], 'test_graph', [input_tensor], [output_tensor])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 9)])  # Old opset
        
        model_path = os.path.join(self.temp_dir, filename)
        onnx.save(model, model_path)
        return model_path
    
    def test_simple_model(self):
        """Test that a simple valid model passes diagnostics."""
        model_path = self.create_simple_model('simple_model.onnx')
        
        diagnostics = ONNXDiagnostics(model_path, verbose=False)
        report = diagnostics.run_diagnostics()
        
        # Should have no critical issues
        self.assertEqual(report['summary']['critical_issues'], 0)
        self.assertIn(report['summary']['status'], ['PASS', 'WARNING'])
    
    def test_uint8_cast_detection(self):
        """Test that UINT8 Cast operations are detected."""
        model_path = self.create_model_with_uint8_cast('uint8_cast_model.onnx')
        
        diagnostics = ONNXDiagnostics(model_path, verbose=False)
        report = diagnostics.run_diagnostics()
        
        # Should detect UINT8 Cast as an issue
        self.assertGreater(report['summary']['critical_issues'], 0)
        
        # Check that the issue is about Cast
        cast_issues = [i for i in report['issues'] if 'Cast' in i.get('op_type', '')]
        self.assertGreater(len(cast_issues), 0)
    
    def test_old_opset_warning(self):
        """Test that old opset versions generate warnings."""
        model_path = self.create_model_with_old_opset('old_opset_model.onnx')
        
        diagnostics = ONNXDiagnostics(model_path, verbose=False)
        report = diagnostics.run_diagnostics()
        
        # Should have warnings about opset
        opset_warnings = [w for w in report['warnings'] if 'Opset' in w.get('category', '')]
        self.assertGreater(len(opset_warnings), 0)
    
    def test_model_info_extraction(self):
        """Test that model information is correctly extracted."""
        model_path = self.create_simple_model('info_test_model.onnx')
        
        diagnostics = ONNXDiagnostics(model_path, verbose=False)
        report = diagnostics.run_diagnostics()
        
        # Check that model info is present
        self.assertIn('model_info', report)
        self.assertIn('opset_version', report['model_info'])
        self.assertIn('num_nodes', report['model_info'])
        
        # Verify values
        self.assertEqual(report['model_info']['opset_version'], 13)
        self.assertEqual(report['model_info']['num_nodes'], 1)
    
    def test_recommendations_generated(self):
        """Test that recommendations are generated."""
        model_path = self.create_model_with_uint8_cast('recommendations_test.onnx')
        
        diagnostics = ONNXDiagnostics(model_path, verbose=False)
        report = diagnostics.run_diagnostics()
        
        # Should have recommendations
        self.assertIn('recommendations', report)
        self.assertGreater(len(report['recommendations']), 0)
        
        # Recommendations should have required fields
        for rec in report['recommendations']:
            self.assertIn('priority', rec)
            self.assertIn('action', rec)
            self.assertIn('details', rec)


def run_tests():
    """Run all tests."""
    print("="*80)
    print("ONNX DIAGNOSTICS TOOL - TEST SUITE")
    print("="*80)
    
    # Create test suite
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(TestONNXDiagnostics)
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Print summary
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    print(f"Tests run: {result.testsRun}")
    print(f"Successes: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    
    return result.wasSuccessful()


if __name__ == '__main__':
    success = run_tests()
    sys.exit(0 if success else 1)
