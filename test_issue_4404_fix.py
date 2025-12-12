#!/usr/bin/env python3
"""
Test script for Issue #4404 fix: DINO ONNX vs TensorRT Engine Output Inconsistency

This script compares outputs between ONNX and TensorRT engines to verify
that the fix for FP16 precision issues in multiscale deformable attention
is working correctly.

Usage:
    python test_issue_4404_fix.py --onnx model.onnx --engine model.plan --input test_image.jpg

Requirements:
    pip install numpy onnxruntime opencv-python pillow
"""

import argparse
import numpy as np
import sys
from pathlib import Path

try:
    import onnxruntime as ort
except ImportError:
    print("ERROR: onnxruntime not installed. Run: pip install onnxruntime")
    sys.exit(1)

try:
    from PIL import Image
except ImportError:
    print("ERROR: Pillow not installed. Run: pip install Pillow")
    sys.exit(1)


def load_and_preprocess_image(image_path, target_size=(240, 240)):
    """Load and preprocess image for DINO model."""
    img = Image.open(image_path).convert('RGB')
    img = img.resize(target_size, Image.BILINEAR)
    
    # Convert to numpy array and normalize
    img_array = np.array(img).astype(np.float32)
    img_array = img_array / 255.0
    
    # Normalize with ImageNet stats
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img_array = (img_array - mean) / std
    
    # Transpose to CHW format and add batch dimension
    img_array = np.transpose(img_array, (2, 0, 1))
    img_array = np.expand_dims(img_array, axis=0)
    
    return img_array


def run_onnx_inference(onnx_path, input_data):
    """Run inference using ONNX Runtime."""
    print(f"\n{'='*60}")
    print("Running ONNX Inference")
    print(f"{'='*60}")
    
    session_options = ort.SessionOptions()
    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    session = ort.InferenceSession(onnx_path, session_options, providers=providers)
    
    # Get input name
    input_name = session.get_inputs()[0].name
    print(f"Input name: {input_name}")
    print(f"Input shape: {input_data.shape}")
    print(f"Input dtype: {input_data.dtype}")
    
    # Run inference
    outputs = session.run(None, {input_name: input_data})
    
    print(f"Number of outputs: {len(outputs)}")
    for i, output in enumerate(outputs):
        print(f"Output {i} shape: {output.shape}, dtype: {output.dtype}")
        print(f"Output {i} range: [{output.min():.6f}, {output.max():.6f}]")
        print(f"Output {i} mean: {output.mean():.6f}, std: {output.std():.6f}")
    
    return outputs


def run_trt_inference(engine_path, input_data):
    """Run inference using TensorRT engine."""
    print(f"\n{'='*60}")
    print("Running TensorRT Inference")
    print(f"{'='*60}")
    
    try:
        import tensorrt as trt
        import pycuda.driver as cuda
        import pycuda.autoinit
    except ImportError:
        print("ERROR: TensorRT or PyCUDA not installed")
        print("This test requires TensorRT Python bindings and PyCUDA")
        return None
    
    # Load engine
    with open(engine_path, 'rb') as f:
        engine_data = f.read()
    
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(engine_data)
    context = engine.create_execution_context()
    
    # Allocate buffers
    inputs = []
    outputs = []
    bindings = []
    stream = cuda.Stream()
    
    for i in range(engine.num_io_tensors):
        tensor_name = engine.get_tensor_name(i)
        dtype = trt.nptype(engine.get_tensor_dtype(tensor_name))
        shape = engine.get_tensor_shape(tensor_name)
        
        # Handle dynamic shapes
        if -1 in shape:
            shape = tuple(input_data.shape if engine.get_tensor_mode(tensor_name) == trt.TensorIOMode.INPUT else context.get_tensor_shape(tensor_name))
        
        size = trt.volume(shape)
        host_mem = cuda.pagelocked_empty(size, dtype)
        device_mem = cuda.mem_alloc(host_mem.nbytes)
        bindings.append(int(device_mem))
        
        if engine.get_tensor_mode(tensor_name) == trt.TensorIOMode.INPUT:
            inputs.append({'host': host_mem, 'device': device_mem, 'shape': shape})
            context.set_input_shape(tensor_name, shape)
        else:
            outputs.append({'host': host_mem, 'device': device_mem, 'shape': shape})
    
    # Copy input data to device
    np.copyto(inputs[0]['host'], input_data.ravel())
    cuda.memcpy_htod_async(inputs[0]['device'], inputs[0]['host'], stream)
    
    # Run inference
    context.execute_async_v3(stream_handle=stream.handle)
    
    # Copy outputs back to host
    output_arrays = []
    for i, output in enumerate(outputs):
        cuda.memcpy_dtoh_async(output['host'], output['device'], stream)
        stream.synchronize()
        output_array = output['host'].reshape(output['shape'])
        output_arrays.append(output_array)
        
        print(f"Output {i} shape: {output_array.shape}, dtype: {output_array.dtype}")
        print(f"Output {i} range: [{output_array.min():.6f}, {output_array.max():.6f}]")
        print(f"Output {i} mean: {output_array.mean():.6f}, std: {output_array.std():.6f}")
    
    return output_arrays


def compare_outputs(onnx_outputs, trt_outputs, tolerance=0.02):
    """Compare ONNX and TensorRT outputs."""
    print(f"\n{'='*60}")
    print("Comparing Outputs")
    print(f"{'='*60}")
    
    if trt_outputs is None:
        print("ERROR: TensorRT outputs not available. Skipping comparison.")
        return False
    
    if len(onnx_outputs) != len(trt_outputs):
        print(f"ERROR: Number of outputs mismatch: ONNX={len(onnx_outputs)}, TRT={len(trt_outputs)}")
        return False
    
    all_passed = True
    
    for i, (onnx_out, trt_out) in enumerate(zip(onnx_outputs, trt_outputs)):
        print(f"\nOutput {i}:")
        print(f"  ONNX shape: {onnx_out.shape}, TRT shape: {trt_out.shape}")
        
        if onnx_out.shape != trt_out.shape:
            print(f"  ERROR: Shape mismatch!")
            all_passed = False
            continue
        
        # Convert to same dtype for comparison
        onnx_out_f32 = onnx_out.astype(np.float32)
        trt_out_f32 = trt_out.astype(np.float32)
        
        # Calculate differences
        abs_diff = np.abs(onnx_out_f32 - trt_out_f32)
        rel_diff = abs_diff / (np.abs(onnx_out_f32) + 1e-8)
        
        max_abs_diff = abs_diff.max()
        mean_abs_diff = abs_diff.mean()
        max_rel_diff = rel_diff.max()
        mean_rel_diff = rel_diff.mean()
        
        print(f"  Absolute difference:")
        print(f"    Max:  {max_abs_diff:.6f}")
        print(f"    Mean: {mean_abs_diff:.6f}")
        print(f"  Relative difference:")
        print(f"    Max:  {max_rel_diff:.6f} ({max_rel_diff*100:.2f}%)")
        print(f"    Mean: {mean_rel_diff:.6f} ({mean_rel_diff*100:.2f}%)")
        
        # Check if within tolerance
        if max_rel_diff > tolerance:
            print(f"  ❌ FAILED: Max relative difference {max_rel_diff*100:.2f}% exceeds tolerance {tolerance*100:.2f}%")
            all_passed = False
        else:
            print(f"  ✅ PASSED: Within tolerance {tolerance*100:.2f}%")
    
    return all_passed


def main():
    parser = argparse.ArgumentParser(description='Test Issue #4404 fix for DINO ONNX vs TRT')
    parser.add_argument('--onnx', type=str, required=True, help='Path to ONNX model')
    parser.add_argument('--engine', type=str, help='Path to TensorRT engine (optional)')
    parser.add_argument('--input', type=str, help='Path to input image (optional, will use random data if not provided)')
    parser.add_argument('--batch-size', type=int, default=2, help='Batch size (default: 2)')
    parser.add_argument('--height', type=int, default=240, help='Input height (default: 240)')
    parser.add_argument('--width', type=int, default=240, help='Input width (default: 240)')
    parser.add_argument('--tolerance', type=float, default=0.02, help='Relative error tolerance (default: 0.02 = 2%%)')
    
    args = parser.parse_args()
    
    # Prepare input data
    if args.input:
        print(f"Loading image from: {args.input}")
        input_data = load_and_preprocess_image(args.input, (args.height, args.width))
        # Replicate to match batch size
        if args.batch_size > 1:
            input_data = np.repeat(input_data, args.batch_size, axis=0)
    else:
        print(f"Using random input data: batch_size={args.batch_size}, height={args.height}, width={args.width}")
        input_data = np.random.randn(args.batch_size, 3, args.height, args.width).astype(np.float32)
    
    # Run ONNX inference
    onnx_outputs = run_onnx_inference(args.onnx, input_data)
    
    # Run TensorRT inference if engine provided
    trt_outputs = None
    if args.engine:
        trt_outputs = run_trt_inference(args.engine, input_data)
    else:
        print("\nNOTE: No TensorRT engine provided. Skipping TRT inference and comparison.")
        print("To test TRT, provide --engine argument.")
        return
    
    # Compare outputs
    passed = compare_outputs(onnx_outputs, trt_outputs, args.tolerance)
    
    # Print summary
    print(f"\n{'='*60}")
    print("Test Summary")
    print(f"{'='*60}")
    if passed:
        print("✅ All tests PASSED!")
        print(f"   ONNX and TensorRT outputs match within {args.tolerance*100:.2f}% tolerance")
        print("   Issue #4404 fix is working correctly!")
        sys.exit(0)
    else:
        print("❌ Some tests FAILED!")
        print("   ONNX and TensorRT outputs differ significantly")
        print("   Please check the fix implementation or rebuild the engine")
        sys.exit(1)


if __name__ == '__main__':
    main()
