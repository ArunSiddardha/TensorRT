#!/usr/bin/env python3
"""
Test script for ONNX troubleshooting tools.

This script creates a simple ONNX model with known issues and tests
that the diagnostic and fixing tools can identify and resolve them.
"""

import sys
import os
import tempfile

try:
    import onnx
    from onnx import helper, TensorProto
    import numpy as np
except ImportError:
    print("Error: onnx package required. Install with: pip install onnx")
    sys.exit(1)


def create_test_model_with_issues():
    """
    Create a simple ONNX model with known Myelin-related issues:
    1. A uint8 Cast operation
    2. Redundant Identity operations
    3. A Reshape-Transpose-Reshape sequence
    """
    
    # Create input
    input_tensor = helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 3, 224, 224])
    
    # Create output
    output_tensor = helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 1000])
    
    # Create nodes with issues
    nodes = []
    
    # Node 1: Conv (normal operation)
    conv_weight = helper.make_tensor(
        'conv_weight',
        TensorProto.FLOAT,
        [64, 3, 3, 3],
        np.random.randn(64, 3, 3, 3).astype(np.float32).tobytes(),
        raw=True
    )
    
    nodes.append(helper.make_node(
        'Conv',
        inputs=['input', 'conv_weight'],
        outputs=['conv_out'],
        kernel_shape=[3, 3],
        pads=[1, 1, 1, 1],
        name='conv1'
    ))
    
    # Node 2: Problematic uint8 Cast (Issue #1)
    nodes.append(helper.make_node(
        'Cast',
        inputs=['conv_out'],
        outputs=['cast_out'],
        to=TensorProto.UINT8,
        name='problematic_cast'
    ))
    
    # Node 3: Cast back to float
    nodes.append(helper.make_node(
        'Cast',
        inputs=['cast_out'],
        outputs=['cast_back'],
        to=TensorProto.FLOAT,
        name='cast_back'
    ))
    
    # Node 4: Redundant Identity (Issue #2)
    nodes.append(helper.make_node(
        'Identity',
        inputs=['cast_back'],
        outputs=['identity_out'],
        name='redundant_identity'
    ))
    
    # Node 5: Reshape (Issue #3 - part 1)
    reshape_shape = helper.make_tensor(
        'reshape_shape_1',
        TensorProto.INT64,
        [2],
        np.array([1, -1], dtype=np.int64).tobytes(),
        raw=True
    )
    
    nodes.append(helper.make_node(
        'Reshape',
        inputs=['identity_out', 'reshape_shape_1'],
        outputs=['reshape_out_1'],
        name='reshape_1'
    ))
    
    # Node 6: Transpose (Issue #3 - part 2)
    nodes.append(helper.make_node(
        'Transpose',
        inputs=['reshape_out_1'],
        outputs=['transpose_out'],
        perm=[1, 0],
        name='transpose_1'
    ))
    
    # Node 7: Reshape again (Issue #3 - part 3)
    reshape_shape_2 = helper.make_tensor(
        'reshape_shape_2',
        TensorProto.INT64,
        [2],
        np.array([1, 1000], dtype=np.int64).tobytes(),
        raw=True
    )
    
    nodes.append(helper.make_node(
        'Reshape',
        inputs=['transpose_out', 'reshape_shape_2'],
        outputs=['output'],
        name='reshape_2'
    ))
    
    # Create graph
    graph = helper.make_graph(
        nodes,
        'test_model_with_issues',
        [input_tensor],
        [output_tensor],
        [conv_weight, reshape_shape, reshape_shape_2]
    )
    
    # Create model
    model = helper.make_model(graph, producer_name='test_script')
    model.opset_import[0].version = 13
    
    return model


def test_diagnostic_tool(model_path):
    """Test the diagnostic tool."""
    print("\n" + "=" * 80)
    print("TEST 1: Diagnostic Tool")
    print("=" * 80)
    
    try:
        from onnx_diagnostic_tool import ONNXDiagnosticTool
        
        tool = ONNXDiagnosticTool(model_path)
        report = tool.analyze()
        
        # Check if issues were detected
        has_cast_warning = any(
            'Cast' in str(w.get('details', '')) or 'uint8' in str(w)
            for w in report['warnings']
        )
        
        has_identity_warning = any(
            'Identity' in str(w.get('details', ''))
            for w in report['warnings']
        )
        
        has_reshape_pattern = any(
            'Reshape' in str(w.get('details', ''))
            for w in report['warnings'] + report['info']
        )
        
        print(f"\n✓ Diagnostic tool ran successfully")
        print(f"  - Issues found: {len(report['issues'])}")
        print(f"  - Warnings found: {len(report['warnings'])}")
        print(f"  - Info items: {len(report['info'])}")
        print(f"  - Detected uint8 Cast: {has_cast_warning}")
        print(f"  - Detected Identity ops: {has_identity_warning}")
        print(f"  - Detected Reshape patterns: {has_reshape_pattern}")
        
        return True
        
    except Exception as e:
        print(f"\n✗ Diagnostic tool failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_model_modifier(input_path, output_path):
    """Test the model modifier tool."""
    print("\n" + "=" * 80)
    print("TEST 2: Model Modifier Tool")
    print("=" * 80)
    
    try:
        from onnx_model_modifier import ONNXModelModifier
        
        modifier = ONNXModelModifier(input_path, verbose=False)
        
        # Apply fixes
        fixes = modifier.fix_myelin_issues()
        modifier.remove_unused_nodes()
        modifier.save(output_path)
        
        print(f"\n✓ Model modifier ran successfully")
        print(f"  - uint8 casts fixed: {fixes['uint8_casts']}")
        print(f"  - Redundant identities removed: {fixes['redundant_identity']}")
        print(f"  - Reshape/Transpose patterns found: {fixes['reshape_transpose']}")
        
        # Verify the output model
        modified_model = onnx.load(output_path)
        
        # Count remaining problematic operations
        uint8_casts = sum(
            1 for node in modified_model.graph.node
            if node.op_type == 'Cast' and any(
                attr.name == 'to' and attr.i == TensorProto.UINT8
                for attr in node.attribute
            )
        )
        
        identities = sum(
            1 for node in modified_model.graph.node
            if node.op_type == 'Identity'
        )
        
        print(f"\n  Verification:")
        print(f"  - Remaining uint8 Casts: {uint8_casts} (should be 0)")
        print(f"  - Remaining Identities: {identities} (should be 0)")
        
        return uint8_casts == 0 and identities == 0
        
    except Exception as e:
        print(f"\n✗ Model modifier failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_myelin_debugger(model_path):
    """Test the Myelin debugger tool."""
    print("\n" + "=" * 80)
    print("TEST 3: Myelin Debugger Tool")
    print("=" * 80)
    
    try:
        from myelin_debugger import MyelinDebugger
        
        debugger = MyelinDebugger(model_path, verbose=False)
        
        # Test subgraph finding
        subgraph = debugger.find_problematic_subgraph('conv1')
        
        if subgraph:
            analysis = debugger.analyze_subgraph_compatibility(subgraph)
            
            print(f"\n✓ Myelin debugger ran successfully")
            print(f"  - Found subgraph with {analysis['total_nodes']} nodes")
            print(f"  - Operation types: {len(analysis['op_types'])}")
            print(f"  - Potential issues: {len(analysis['potential_issues'])}")
            print(f"  - Fusion blockers: {len(analysis['fusion_blockers'])}")
            
            return True
        else:
            print(f"\n✗ Could not find test node")
            return False
        
    except Exception as e:
        print(f"\n✗ Myelin debugger failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_example_script(input_path, output_path):
    """Test the example fix script."""
    print("\n" + "=" * 80)
    print("TEST 4: Example Fix Script")
    print("=" * 80)
    
    try:
        from example_fix_myelin_issue import fix_myelin_issues
        
        success = fix_myelin_issues(input_path, output_path, verbose=False)
        
        if success:
            print(f"\n✓ Example script ran successfully")
            
            # Verify the output
            model = onnx.load(output_path)
            print(f"  - Output model has {len(model.graph.node)} nodes")
            
            return True
        else:
            print(f"\n✗ Example script failed")
            return False
        
    except Exception as e:
        print(f"\n✗ Example script failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    print("=" * 80)
    print("ONNX TROUBLESHOOTING TOOLS - TEST SUITE")
    print("=" * 80)
    
    # Create temporary directory for test files
    with tempfile.TemporaryDirectory() as tmpdir:
        print(f"\nUsing temporary directory: {tmpdir}")
        
        # Create test model
        print("\nCreating test model with known issues...")
        model = create_test_model_with_issues()
        
        test_model_path = os.path.join(tmpdir, 'test_model.onnx')
        onnx.save(model, test_model_path)
        print(f"✓ Test model created: {test_model_path}")
        
        # Run tests
        results = []
        
        results.append(("Diagnostic Tool", test_diagnostic_tool(test_model_path)))
        
        fixed_model_path = os.path.join(tmpdir, 'fixed_model.onnx')
        results.append(("Model Modifier", test_model_modifier(test_model_path, fixed_model_path)))
        
        results.append(("Myelin Debugger", test_myelin_debugger(test_model_path)))
        
        example_output_path = os.path.join(tmpdir, 'example_output.onnx')
        results.append(("Example Script", test_example_script(test_model_path, example_output_path)))
        
        # Print summary
        print("\n" + "=" * 80)
        print("TEST SUMMARY")
        print("=" * 80)
        
        passed = sum(1 for _, result in results if result)
        total = len(results)
        
        for name, result in results:
            status = "✓ PASS" if result else "✗ FAIL"
            print(f"{status}: {name}")
        
        print(f"\nTotal: {passed}/{total} tests passed")
        print("=" * 80)
        
        return passed == total


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
