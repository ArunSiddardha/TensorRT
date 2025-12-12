#!/usr/bin/env python3
"""
Simple test script for GridSample 5D tensor ONNX export.
This script creates the ONNX model that was failing in Issue #4618.
"""

import torch
import torch.nn as nn
import sys

def test_5d_gridsample_export():
    """Test exporting 5D grid_sample to ONNX."""
    print("Testing 5D GridSample ONNX Export")
    print("-" * 50)
    
    # Create test data matching the issue
    print("\nCreating test tensors:")
    img = torch.ones((1, 1, 512, 32, 32), dtype=torch.float32)
    print(f"  Input shape: {img.shape} (N, C, D, H, W)")
    
    # Grid should be in range [-1, 1] and have shape (N, D_out, H_out, W_out, 3)
    grid = torch.zeros((1, 512, 32, 32, 3), dtype=torch.float32)
    print(f"  Grid shape: {grid.shape} (N, D_out, H_out, W_out, 3)")
    
    # Test PyTorch grid_sample
    print("\nTesting PyTorch grid_sample...")
    try:
        result = torch.nn.functional.grid_sample(img, grid, align_corners=False)
        print(f"  ✓ PyTorch output shape: {result.shape}")
    except Exception as e:
        print(f"  ✗ PyTorch grid_sample failed: {e}")
        return False
    
    # Export to ONNX
    print("\nExporting to ONNX (opset 20)...")
    onnx_path = "gridsample_5d_simple.onnx"
    
    class GridSampleModel(nn.Module):
        def forward(self, x, grid):
            return torch.nn.functional.grid_sample(x, grid, align_corners=False)
    
    model = GridSampleModel()
    model.eval()
    
    try:
        torch.onnx.export(
            model,
            (img, grid),
            onnx_path,
            export_params=True,
            opset_version=20,
            input_names=['input', 'grid'],
            output_names=['output']
        )
        print(f"  ✓ ONNX export successful: {onnx_path}")
    except Exception as e:
        print(f"  ✗ ONNX export failed: {e}")
        return False
    
    # Verify ONNX model
    print("\nVerifying ONNX model...")
    try:
        import onnx
        onnx_model = onnx.load(onnx_path)
        onnx.checker.check_model(onnx_model)
        print("  ✓ ONNX model is valid")
        
        # Print model info
        graph = onnx_model.graph
        print(f"\n  Model info:")
        print(f"    Inputs: {len(graph.input)}")
        for inp in graph.input:
            shape = [d.dim_value if d.dim_value > 0 else d.dim_param for d in inp.type.tensor_type.shape.dim]
            print(f"      - {inp.name}: {shape}")
        
        print(f"    Outputs: {len(graph.output)}")
        for out in graph.output:
            shape = [d.dim_value if d.dim_value > 0 else d.dim_param for d in out.type.tensor_type.shape.dim]
            print(f"      - {out.name}: {shape}")
        
        print(f"    Nodes: {len(graph.node)}")
        for node in graph.node:
            print(f"      - {node.op_type}")
        
    except ImportError:
        print("  ⚠ ONNX package not available for verification")
    except Exception as e:
        print(f"  ✗ ONNX verification failed: {e}")
        return False
    
    print("\n" + "=" * 50)
    print("✓ Test completed successfully!")
    print("=" * 50)
    print("\nNext step: Convert this ONNX model to TensorRT")
    print("The fix in onnxOpImporters.cpp should handle the 5D tensors")
    print("by reshaping them to 4D internally.")
    
    return True

if __name__ == "__main__":
    success = test_5d_gridsample_export()
    sys.exit(0 if success else 1)
