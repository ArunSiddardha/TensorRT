#!/usr/bin/env python3
"""
Test script for GridSample 5D tensor support in TensorRT ONNX parser.
This script reproduces the issue from GitHub Issue #4618 and verifies the fix.
"""

import torch
import torch.nn as nn
import numpy as np
import onnx
import sys

def create_5d_gridsample_model():
    """
    Create a simple PyTorch model with 5D grid_sample operation.
    Input: (1, 1, 512, 32, 32) - (N, C, D, H, W)
    Grid: (1, 512, 32, 32, 3) - (N, D_out, H_out, W_out, 3)
    """
    class GridSample5DModel(nn.Module):
        def __init__(self):
            super(GridSample5DModel, self).__init__()
        
        def forward(self, img, grid):
            # PyTorch grid_sample expects grid in range [-1, 1]
            # For 5D: img (N, C, D, H, W), grid (N, D_out, H_out, W_out, 3)
            return torch.nn.functional.grid_sample(img, grid, align_corners=False)
    
    return GridSample5DModel()

def export_to_onnx(model, onnx_path):
    """Export the model to ONNX format."""
    # Create dummy inputs matching the issue description
    img = torch.ones((1, 1, 512, 32, 32), dtype=torch.float32)
    # Grid values should be in range [-1, 1] for grid_sample
    grid = torch.zeros((1, 512, 32, 32, 3), dtype=torch.float32)
    
    print(f"Input shape: {img.shape}")
    print(f"Grid shape: {grid.shape}")
    
    # Export to ONNX
    torch.onnx.export(
        model,
        (img, grid),
        onnx_path,
        export_params=True,
        opset_version=20,  # GridSample 5D support added in opset 20
        do_constant_folding=True,
        input_names=['input', 'grid'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'grid': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )
    
    print(f"✓ Model exported to {onnx_path}")
    
    # Verify ONNX model
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    print("✓ ONNX model is valid")
    
    return img, grid

def test_onnx_inference(onnx_path, img, grid):
    """Test ONNX model inference using ONNX Runtime."""
    try:
        import onnxruntime as ort
        
        session = ort.InferenceSession(onnx_path)
        
        # Run inference
        outputs = session.run(
            None,
            {
                'input': img.numpy(),
                'grid': grid.numpy()
            }
        )
        
        print(f"✓ ONNX Runtime inference successful")
        print(f"  Output shape: {outputs[0].shape}")
        return outputs[0]
    except Exception as e:
        print(f"⚠ ONNX Runtime inference failed: {e}")
        return None

def test_tensorrt_conversion(onnx_path):
    """
    Test TensorRT conversion of the ONNX model.
    This is where the original issue occurred.
    """
    try:
        import tensorrt as trt
        
        TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
        
        # Create builder
        builder = trt.Builder(TRT_LOGGER)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        parser = trt.OnnxParser(network, TRT_LOGGER)
        
        # Parse ONNX model
        print(f"\nAttempting TensorRT conversion of {onnx_path}...")
        with open(onnx_path, 'rb') as model_file:
            if not parser.parse(model_file.read()):
                print("✗ TensorRT ONNX parsing failed:")
                for i in range(parser.num_errors):
                    print(f"  Error {i}: {parser.get_error(i)}")
                return False
        
        print("✓ TensorRT ONNX parsing successful!")
        
        # Build engine
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1GB
        
        print("Building TensorRT engine...")
        serialized_engine = builder.build_serialized_network(network, config)
        
        if serialized_engine is None:
            print("✗ TensorRT engine build failed")
            return False
        
        print("✓ TensorRT engine built successfully!")
        print(f"  Engine size: {len(serialized_engine)} bytes")
        
        return True
        
    except ImportError:
        print("⚠ TensorRT Python package not available. Skipping TensorRT conversion test.")
        print("  Install with: pip install tensorrt")
        return None
    except Exception as e:
        print(f"✗ TensorRT conversion failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    print("=" * 70)
    print("GridSample 5D Tensor Support Test")
    print("Testing fix for GitHub Issue #4618")
    print("=" * 70)
    
    # Create model
    print("\n1. Creating PyTorch model with 5D GridSample...")
    model = create_5d_gridsample_model()
    model.eval()
    print("✓ Model created")
    
    # Export to ONNX
    print("\n2. Exporting to ONNX (opset 20)...")
    onnx_path = "gridsample_5d_test.onnx"
    img, grid = export_to_onnx(model, onnx_path)
    
    # Test ONNX inference
    print("\n3. Testing ONNX Runtime inference...")
    onnx_output = test_onnx_inference(onnx_path, img, grid)
    
    # Test TensorRT conversion (this is where the bug was)
    print("\n4. Testing TensorRT conversion...")
    result = test_tensorrt_conversion(onnx_path)
    
    # Summary
    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)
    if result is True:
        print("✓ All tests passed! GridSample 5D support is working.")
        return 0
    elif result is None:
        print("⚠ TensorRT not available - partial testing only")
        return 0
    else:
        print("✗ TensorRT conversion failed. The issue may not be fully resolved.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
