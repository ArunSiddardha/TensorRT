#!/usr/bin/env python3
"""
Test script for GridSample plugin in TensorRT 8.2.x

This script demonstrates how to:
1. Create a PyTorch model with grid_sample
2. Export to ONNX
3. Convert to TensorRT using the GridSample plugin
4. Verify the output matches PyTorch

Usage:
    python test_grid_sample.py
"""

import torch
import torch.nn.functional as F
import numpy as np
import tensorrt as trt
import ctypes
import os

# Load TensorRT plugins
try:
    ctypes.CDLL("libnvinfer_plugin.so")
    print("✓ Loaded libnvinfer_plugin.so")
except Exception as e:
    print(f"✗ Failed to load plugin library: {e}")
    print("  Make sure libnvinfer_plugin.so is in your LD_LIBRARY_PATH")
    exit(1)


class GridSampleModel(torch.nn.Module):
    """Simple model that uses grid_sample"""
    
    def __init__(self, mode='bilinear', padding_mode='zeros', align_corners=False):
        super().__init__()
        self.mode = mode
        self.padding_mode = padding_mode
        self.align_corners = align_corners
    
    def forward(self, input, grid):
        return F.grid_sample(input, grid, 
                           mode=self.mode,
                           padding_mode=self.padding_mode,
                           align_corners=self.align_corners)


def create_test_data(batch_size=1, channels=3, height=224, width=224, 
                     out_height=112, out_width=112):
    """Create test input and grid tensors"""
    
    # Create input tensor
    input_tensor = torch.randn(batch_size, channels, height, width)
    
    # Create grid tensor with normalized coordinates [-1, 1]
    # This creates an identity grid (no transformation)
    theta = torch.tensor([[[1, 0, 0], [0, 1, 0]]], dtype=torch.float32)
    theta = theta.repeat(batch_size, 1, 1)
    grid = F.affine_grid(theta, [batch_size, channels, out_height, out_width], 
                        align_corners=False)
    
    return input_tensor, grid


def export_to_onnx(model, input_tensor, grid_tensor, onnx_path):
    """Export PyTorch model to ONNX"""
    
    print(f"\n📦 Exporting to ONNX: {onnx_path}")
    
    torch.onnx.export(
        model,
        (input_tensor, grid_tensor),
        onnx_path,
        input_names=['input', 'grid'],
        output_names=['output'],
        opset_version=16,
        do_constant_folding=False,
        verbose=False
    )
    
    print(f"✓ ONNX export successful")
    return onnx_path


def build_tensorrt_engine(onnx_path, engine_path, fp16_mode=False):
    """Build TensorRT engine from ONNX model"""
    
    print(f"\n🔧 Building TensorRT engine...")
    
    # Create logger
    logger = trt.Logger(trt.Logger.WARNING)
    
    # Initialize plugins
    trt.init_libnvinfer_plugins(logger, "")
    print("✓ Initialized TensorRT plugins")
    
    # Create builder
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, logger)
    
    # Parse ONNX
    print(f"📖 Parsing ONNX model...")
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            print("✗ Failed to parse ONNX model:")
            for error in range(parser.num_errors):
                print(f"  Error {error}: {parser.get_error(error)}")
            return None
    
    print(f"✓ ONNX parsing successful")
    
    # Configure builder
    config = builder.create_builder_config()
    config.max_workspace_size = 1 << 30  # 1GB
    
    if fp16_mode:
        config.set_flag(trt.BuilderFlag.FP16)
        print("✓ FP16 mode enabled")
    
    # Build engine
    print("🏗️  Building engine (this may take a while)...")
    engine = builder.build_engine(network, config)
    
    if engine is None:
        print("✗ Failed to build engine")
        return None
    
    print("✓ Engine built successfully")
    
    # Serialize and save
    with open(engine_path, "wb") as f:
        f.write(engine.serialize())
    
    print(f"✓ Engine saved to: {engine_path}")
    
    return engine


def run_inference_pytorch(model, input_tensor, grid_tensor):
    """Run inference with PyTorch"""
    
    print("\n🔥 Running PyTorch inference...")
    
    with torch.no_grad():
        output = model(input_tensor, grid_tensor)
    
    print(f"✓ PyTorch output shape: {output.shape}")
    return output.numpy()


def run_inference_tensorrt(engine_path, input_tensor, grid_tensor):
    """Run inference with TensorRT"""
    
    print("\n⚡ Running TensorRT inference...")
    
    # Load engine
    logger = trt.Logger(trt.Logger.WARNING)
    trt.init_libnvinfer_plugins(logger, "")
    
    with open(engine_path, "rb") as f:
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(f.read())
    
    if engine is None:
        print("✗ Failed to load engine")
        return None
    
    # Create execution context
    context = engine.create_execution_context()
    
    # Prepare inputs/outputs
    input_np = input_tensor.numpy()
    grid_np = grid_tensor.numpy()
    
    # Allocate buffers
    import pycuda.driver as cuda
    import pycuda.autoinit
    
    # Get binding indices
    input_idx = engine.get_binding_index('input')
    grid_idx = engine.get_binding_index('grid')
    output_idx = engine.get_binding_index('output')
    
    # Allocate device memory
    d_input = cuda.mem_alloc(input_np.nbytes)
    d_grid = cuda.mem_alloc(grid_np.nbytes)
    
    # Get output shape
    output_shape = context.get_binding_shape(output_idx)
    output_np = np.empty(output_shape, dtype=np.float32)
    d_output = cuda.mem_alloc(output_np.nbytes)
    
    # Copy inputs to device
    cuda.memcpy_htod(d_input, input_np)
    cuda.memcpy_htod(d_grid, grid_np)
    
    # Run inference
    bindings = [int(d_input), int(d_grid), int(d_output)]
    context.execute_v2(bindings)
    
    # Copy output back
    cuda.memcpy_dtoh(output_np, d_output)
    
    print(f"✓ TensorRT output shape: {output_np.shape}")
    
    return output_np


def compare_outputs(pytorch_output, tensorrt_output, rtol=1e-3, atol=1e-5):
    """Compare PyTorch and TensorRT outputs"""
    
    print("\n📊 Comparing outputs...")
    
    # Calculate differences
    abs_diff = np.abs(pytorch_output - tensorrt_output)
    rel_diff = abs_diff / (np.abs(pytorch_output) + 1e-8)
    
    max_abs_diff = np.max(abs_diff)
    max_rel_diff = np.max(rel_diff)
    mean_abs_diff = np.mean(abs_diff)
    
    print(f"  Max absolute difference: {max_abs_diff:.6e}")
    print(f"  Max relative difference: {max_rel_diff:.6e}")
    print(f"  Mean absolute difference: {mean_abs_diff:.6e}")
    
    # Check if outputs match
    if np.allclose(pytorch_output, tensorrt_output, rtol=rtol, atol=atol):
        print("✓ Outputs match within tolerance!")
        return True
    else:
        print("✗ Outputs do NOT match!")
        return False


def main():
    """Main test function"""
    
    print("=" * 60)
    print("GridSample Plugin Test for TensorRT 8.2.x")
    print("=" * 60)
    
    # Configuration
    batch_size = 1
    channels = 3
    height = 224
    width = 224
    out_height = 112
    out_width = 112
    
    mode = 'bilinear'
    padding_mode = 'zeros'
    align_corners = False
    
    onnx_path = "grid_sample_test.onnx"
    engine_path = "grid_sample_test.trt"
    
    print(f"\n⚙️  Configuration:")
    print(f"  Input shape: [{batch_size}, {channels}, {height}, {width}]")
    print(f"  Output shape: [{batch_size}, {channels}, {out_height}, {out_width}]")
    print(f"  Interpolation mode: {mode}")
    print(f"  Padding mode: {padding_mode}")
    print(f"  Align corners: {align_corners}")
    
    # Create model and test data
    model = GridSampleModel(mode, padding_mode, align_corners)
    model.eval()
    
    input_tensor, grid_tensor = create_test_data(
        batch_size, channels, height, width, out_height, out_width
    )
    
    # Export to ONNX
    export_to_onnx(model, input_tensor, grid_tensor, onnx_path)
    
    # Build TensorRT engine
    engine = build_tensorrt_engine(onnx_path, engine_path, fp16_mode=False)
    
    if engine is None:
        print("\n✗ Test FAILED: Could not build TensorRT engine")
        return False
    
    # Run inference
    pytorch_output = run_inference_pytorch(model, input_tensor, grid_tensor)
    
    try:
        tensorrt_output = run_inference_tensorrt(engine_path, input_tensor, grid_tensor)
    except Exception as e:
        print(f"\n✗ TensorRT inference failed: {e}")
        print("  Note: This test requires pycuda. Install with: pip install pycuda")
        return False
    
    # Compare outputs
    match = compare_outputs(pytorch_output, tensorrt_output)
    
    # Cleanup
    if os.path.exists(onnx_path):
        os.remove(onnx_path)
    if os.path.exists(engine_path):
        os.remove(engine_path)
    
    print("\n" + "=" * 60)
    if match:
        print("✓ TEST PASSED: GridSample plugin works correctly!")
    else:
        print("✗ TEST FAILED: Output mismatch")
    print("=" * 60)
    
    return match


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
