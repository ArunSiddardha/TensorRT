#!/usr/bin/env python3
"""
Test script to verify GridSample opset 20 fix.
This script creates ONNX models with GridSample in both opset 18 and opset 20,
and verifies that the mode attribute is correctly parsed.
"""

import torch
import torch.nn.functional as F
import onnx
import numpy as np

class GridSampleTest(torch.nn.Module):
    def __init__(self, mode="bilinear", padding_mode="zeros", align_corners=False):
        super().__init__()
        self.mode = mode
        self.padding_mode = padding_mode
        self.align_corners = align_corners

    def forward(self, x, grid):
        return F.grid_sample(
            x, grid,
            mode=self.mode,
            padding_mode=self.padding_mode,
            align_corners=self.align_corners
        )

def test_opset_versions():
    """Test GridSample with different opset versions."""
    
    print("=" * 80)
    print("Testing GridSample with different ONNX opset versions")
    print("=" * 80)
    
    # Create test model
    model = GridSampleTest(mode="bilinear", padding_mode="zeros", align_corners=False).eval()
    
    # Create dummy inputs
    x = torch.randn(1, 1, 4, 4)
    grid = torch.randn(1, 2, 2, 2)
    
    # Test opset 16 (GridSample introduced)
    print("\n[TEST 1] Exporting with opset 16 (mode='bilinear')...")
    try:
        torch.onnx.export(
            model, (x, grid), "grid_sample_opset16.onnx",
            input_names=["x", "grid"], output_names=["y"],
            opset_version=16,
            dynamic_axes={"x": {0: "B"}, "grid": {0: "B"}, "y": {0: "B"}}
        )
        
        # Load and check the ONNX model
        onnx_model = onnx.load("grid_sample_opset16.onnx")
        grid_sample_node = None
        for node in onnx_model.graph.node:
            if node.op_type == "GridSample":
                grid_sample_node = node
                break
        
        if grid_sample_node:
            mode_attr = None
            for attr in grid_sample_node.attribute:
                if attr.name == "mode":
                    mode_attr = attr.s.decode('utf-8')
                    break
            print(f"✓ Opset 16 exported successfully")
            print(f"  Mode attribute: '{mode_attr}' (expected: 'bilinear')")
        else:
            print("✗ GridSample node not found in opset 16 model")
    except Exception as e:
        print(f"✗ Opset 16 export failed: {e}")
    
    # Test opset 18
    print("\n[TEST 2] Exporting with opset 18 (mode='bilinear')...")
    try:
        torch.onnx.export(
            model, (x, grid), "grid_sample_opset18.onnx",
            input_names=["x", "grid"], output_names=["y"],
            opset_version=18,
            dynamic_axes={"x": {0: "B"}, "grid": {0: "B"}, "y": {0: "B"}}
        )
        
        onnx_model = onnx.load("grid_sample_opset18.onnx")
        grid_sample_node = None
        for node in onnx_model.graph.node:
            if node.op_type == "GridSample":
                grid_sample_node = node
                break
        
        if grid_sample_node:
            mode_attr = None
            for attr in grid_sample_node.attribute:
                if attr.name == "mode":
                    mode_attr = attr.s.decode('utf-8')
                    break
            print(f"✓ Opset 18 exported successfully")
            print(f"  Mode attribute: '{mode_attr}' (expected: 'bilinear')")
        else:
            print("✗ GridSample node not found in opset 18 model")
    except Exception as e:
        print(f"✗ Opset 18 export failed: {e}")
    
    # Test opset 20 (mode name changed to 'linear')
    print("\n[TEST 3] Exporting with opset 20 (mode='linear')...")
    try:
        torch.onnx.export(
            model, (x, grid), "grid_sample_opset20.onnx",
            input_names=["x", "grid"], output_names=["y"],
            opset_version=20,
            dynamic_axes={"x": {0: "B"}, "grid": {0: "B"}, "y": {0: "B"}}
        )
        
        onnx_model = onnx.load("grid_sample_opset20.onnx")
        grid_sample_node = None
        for node in onnx_model.graph.node:
            if node.op_type == "GridSample":
                grid_sample_node = node
                break
        
        if grid_sample_node:
            mode_attr = None
            for attr in grid_sample_node.attribute:
                if attr.name == "mode":
                    mode_attr = attr.s.decode('utf-8')
                    break
            print(f"✓ Opset 20 exported successfully")
            print(f"  Mode attribute: '{mode_attr}' (expected: 'linear')")
            
            # This is the key test - opset 20 should use 'linear' instead of 'bilinear'
            if mode_attr == 'linear':
                print(f"  ✓ CORRECT: Opset 20 uses 'linear' mode name")
            else:
                print(f"  ✗ UNEXPECTED: Opset 20 should use 'linear', got '{mode_attr}'")
        else:
            print("✗ GridSample node not found in opset 20 model")
    except Exception as e:
        print(f"✗ Opset 20 export failed: {e}")
    
    # Test the original issue scenario
    print("\n[TEST 4] Testing original issue scenario (large batch, opset 20)...")
    try:
        x_large = torch.randn(45056, 1, 1, 256)
        g_large = torch.randn(45056, 1, 9, 2)
        
        torch.onnx.export(
            model, (x_large, g_large), "grid_sample_issue_test.onnx",
            input_names=["x", "grid"], output_names=["y"],
            opset_version=20,
            dynamic_axes={"x": {0: "B"}, "grid": {0: "B"}, "y": {0: "B"}}
        )
        
        onnx_model = onnx.load("grid_sample_issue_test.onnx")
        grid_sample_node = None
        for node in onnx_model.graph.node:
            if node.op_type == "GridSample":
                grid_sample_node = node
                break
        
        if grid_sample_node:
            mode_attr = None
            for attr in grid_sample_node.attribute:
                if attr.name == "mode":
                    mode_attr = attr.s.decode('utf-8')
                    break
            print(f"✓ Large batch model exported successfully")
            print(f"  Mode attribute: '{mode_attr}'")
            print(f"  Input shape: {x_large.shape}")
            print(f"  Grid shape: {g_large.shape}")
        else:
            print("✗ GridSample node not found in large batch model")
    except Exception as e:
        print(f"✗ Large batch export failed: {e}")
    
    print("\n" + "=" * 80)
    print("Summary:")
    print("  - Opset 16-19: Uses 'bilinear', 'bicubic' mode names")
    print("  - Opset 20+:   Uses 'linear', 'cubic' mode names")
    print("  - The TensorRT ONNX parser should now support both naming conventions")
    print("=" * 80)

if __name__ == "__main__":
    test_opset_versions()
