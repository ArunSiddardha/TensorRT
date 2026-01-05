#!/usr/bin/env python3
"""
Test script to demonstrate the ReduceL2 FP16 overflow issue and verify the fix.

This script creates a simple ONNX model with ReduceL2 operation and tests it
with values that would cause overflow in FP16.

Requirements:
    pip install numpy onnx onnxruntime torch
"""

import numpy as np
import onnx
from onnx import helper, TensorProto
import onnxruntime as ort


def create_reducel2_model(output_path="test_reducel2.onnx"):
    """
    Create a simple ONNX model with ReduceL2 operation.
    
    The model takes an input tensor and applies ReduceL2 along the last axis.
    This is similar to what happens in SigLIP2 for L2 normalization.
    """
    # Define input
    input_tensor = helper.make_tensor_value_info(
        'input', TensorProto.FLOAT, [1, 4, 512]
    )
    
    # Define output
    output_tensor = helper.make_tensor_value_info(
        'output', TensorProto.FLOAT, [1, 4, 1]
    )
    
    # Create ReduceL2 node
    # axes attribute specifies which axes to reduce over
    reduce_l2_node = helper.make_node(
        'ReduceL2',
        inputs=['input'],
        outputs=['output'],
        axes=[-1],  # Reduce along last dimension
        keepdims=1
    )
    
    # Create the graph
    graph = helper.make_graph(
        [reduce_l2_node],
        'ReduceL2Test',
        [input_tensor],
        [output_tensor]
    )
    
    # Create the model
    model = helper.make_model(graph, producer_name='test_script')
    model.opset_import[0].version = 13
    
    # Save the model
    onnx.save(model, output_path)
    print(f"Created ONNX model: {output_path}")
    
    return output_path


def test_reducel2_overflow():
    """
    Test ReduceL2 with values that would overflow in FP16.
    
    This demonstrates the issue:
    - FP16 max value: ~65504
    - If input values are > 255, squaring them causes overflow
    - This leads to incorrect L2 norm calculations
    """
    print("\n" + "="*70)
    print("Testing ReduceL2 with values that cause FP16 overflow")
    print("="*70)
    
    # Create test model
    model_path = create_reducel2_model()
    
    # Create test input with values that will overflow when squared in FP16
    # Using values around 300-400 which are common in vision models
    np.random.seed(42)
    test_input = np.random.randn(1, 4, 512).astype(np.float32) * 100 + 300
    
    print(f"\nInput statistics:")
    print(f"  Shape: {test_input.shape}")
    print(f"  Min: {test_input.min():.2f}")
    print(f"  Max: {test_input.max():.2f}")
    print(f"  Mean: {test_input.mean():.2f}")
    print(f"  Std: {test_input.std():.2f}")
    
    # Test with FP32 (reference)
    print("\n--- Testing with FP32 (Reference) ---")
    sess_fp32 = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
    output_fp32 = sess_fp32.run(None, {'input': test_input})[0]
    print(f"Output shape: {output_fp32.shape}")
    print(f"Output values (first 4): {output_fp32[0, :4, 0]}")
    
    # Simulate FP16 overflow issue (what happens without the fix)
    print("\n--- Simulating FP16 Overflow (Without Fix) ---")
    test_input_fp16 = test_input.astype(np.float16)
    
    # Check for overflow when squaring
    squared_fp16 = test_input_fp16 ** 2
    overflow_count = np.isinf(squared_fp16).sum()
    print(f"Number of overflow values after squaring in FP16: {overflow_count}")
    print(f"Percentage of overflow: {100 * overflow_count / squared_fp16.size:.2f}%")
    
    if overflow_count > 0:
        print("⚠️  WARNING: FP16 overflow detected! This causes accuracy degradation.")
    
    # Calculate L2 norm with overflow
    l2_norm_with_overflow = np.sqrt(np.sum(squared_fp16, axis=-1, keepdims=True))
    print(f"L2 norm with overflow (first 4): {l2_norm_with_overflow[0, :4, 0]}")
    
    # Calculate error
    error = np.abs(output_fp32 - l2_norm_with_overflow.astype(np.float32))
    print(f"Mean absolute error: {error.mean():.6f}")
    print(f"Max absolute error: {error.max():.6f}")
    
    # Simulate the fix (cast to FP32 before squaring)
    print("\n--- Simulating Fix (Cast to FP32 before squaring) ---")
    test_input_fp16_to_fp32 = test_input_fp16.astype(np.float32)
    squared_fp32 = test_input_fp16_to_fp32 ** 2
    l2_norm_fixed = np.sqrt(np.sum(squared_fp32, axis=-1, keepdims=True))
    
    # Cast back to FP16 then to FP32 for comparison
    l2_norm_fixed_fp16 = l2_norm_fixed.astype(np.float16).astype(np.float32)
    print(f"L2 norm with fix (first 4): {l2_norm_fixed_fp16[0, :4, 0]}")
    
    # Calculate error with fix
    error_fixed = np.abs(output_fp32 - l2_norm_fixed_fp16)
    print(f"Mean absolute error: {error_fixed.mean():.6f}")
    print(f"Max absolute error: {error_fixed.max():.6f}")
    
    # Calculate cosine similarity
    def cosine_similarity(a, b):
        a_flat = a.flatten()
        b_flat = b.flatten()
        return np.dot(a_flat, b_flat) / (np.linalg.norm(a_flat) * np.linalg.norm(b_flat))
    
    cos_sim_without_fix = cosine_similarity(output_fp32, l2_norm_with_overflow.astype(np.float32))
    cos_sim_with_fix = cosine_similarity(output_fp32, l2_norm_fixed_fp16)
    
    print("\n" + "="*70)
    print("RESULTS SUMMARY")
    print("="*70)
    print(f"Cosine similarity WITHOUT fix: {cos_sim_without_fix:.6f}")
    print(f"Cosine similarity WITH fix:    {cos_sim_with_fix:.6f}")
    print(f"Improvement: {(cos_sim_with_fix - cos_sim_without_fix):.6f}")
    
    if cos_sim_with_fix > 0.99:
        print("✅ Fix successfully maintains accuracy!")
    else:
        print("⚠️  Fix may need further refinement")
    
    print("="*70)


def test_small_values():
    """
    Test with small values that don't overflow in FP16.
    This verifies the fix doesn't break normal cases.
    """
    print("\n" + "="*70)
    print("Testing ReduceL2 with small values (no overflow expected)")
    print("="*70)
    
    model_path = create_reducel2_model("test_reducel2_small.onnx")
    
    # Create test input with small values
    np.random.seed(42)
    test_input = np.random.randn(1, 4, 512).astype(np.float32) * 0.1
    
    print(f"\nInput statistics:")
    print(f"  Shape: {test_input.shape}")
    print(f"  Min: {test_input.min():.4f}")
    print(f"  Max: {test_input.max():.4f}")
    print(f"  Mean: {test_input.mean():.4f}")
    
    # Test with FP32
    sess_fp32 = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
    output_fp32 = sess_fp32.run(None, {'input': test_input})[0]
    
    # Simulate FP16 (should work fine with small values)
    test_input_fp16 = test_input.astype(np.float16).astype(np.float32)
    squared = test_input_fp16 ** 2
    l2_norm_fp16 = np.sqrt(np.sum(squared, axis=-1, keepdims=True))
    
    error = np.abs(output_fp32 - l2_norm_fp16)
    print(f"\nMean absolute error: {error.mean():.8f}")
    print(f"Max absolute error: {error.max():.8f}")
    
    if error.mean() < 1e-3:
        print("✅ Small values work correctly (as expected)")
    
    print("="*70)


if __name__ == "__main__":
    print("ReduceL2 FP16 Overflow Test")
    print("This script demonstrates the issue and validates the fix")
    
    try:
        # Test with large values that cause overflow
        test_reducel2_overflow()
        
        # Test with small values to ensure fix doesn't break normal cases
        test_small_values()
        
        print("\n✅ All tests completed!")
        print("\nNote: This script simulates the issue in NumPy.")
        print("The actual fix is implemented in TensorRT's ONNX parser.")
        print("After rebuilding TensorRT with the fix, run trtexec to verify:")
        print("  trtexec --onnx=test_reducel2.onnx --fp16 --verbose")
        
    except Exception as e:
        print(f"\n❌ Error during testing: {e}")
        import traceback
        traceback.print_exc()
