#!/usr/bin/env python3
"""
Example script to create an ONNX model with RMSNormalization operator.
This can be used to test the TensorRT ONNX parser implementation.

Requirements:
    pip install onnx numpy
"""

import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper

def create_rmsnorm_model(batch_size=1, seq_len=128, hidden_size=768):
    """
    Create an ONNX model with RMSNormalization operator.
    
    Args:
        batch_size: Batch size
        seq_len: Sequence length
        hidden_size: Hidden dimension size
    
    Returns:
        ONNX ModelProto
    """
    
    # Input tensor: [batch_size, seq_len, hidden_size]
    X = helper.make_tensor_value_info(
        'X', TensorProto.FLOAT, [batch_size, seq_len, hidden_size]
    )
    
    # Scale tensor: [hidden_size]
    scale_data = np.ones(hidden_size, dtype=np.float32)
    scale = numpy_helper.from_array(scale_data, name='scale')
    
    # Output tensor: [batch_size, seq_len, hidden_size]
    Y = helper.make_tensor_value_info(
        'Y', TensorProto.FLOAT, [batch_size, seq_len, hidden_size]
    )
    
    # Create RMSNormalization node
    # Normalize over the last dimension (hidden_size)
    rmsnorm_node = helper.make_node(
        'RMSNormalization',
        inputs=['X', 'scale'],
        outputs=['Y'],
        axis=-1,  # Normalize over the last dimension
        epsilon=1e-5,
        stash_type=1  # Use FP32 for computation
    )
    
    # Create the graph
    graph = helper.make_graph(
        [rmsnorm_node],
        'RMSNorm_test',
        [X],
        [Y],
        [scale]
    )
    
    # Create the model with opset 23
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid('', 23)]
    )
    
    # Check the model
    onnx.checker.check_model(model)
    
    return model


def create_test_input(batch_size=1, seq_len=128, hidden_size=768):
    """Create test input data."""
    return np.random.randn(batch_size, seq_len, hidden_size).astype(np.float32)


def compute_rmsnorm_reference(x, scale, axis=-1, epsilon=1e-5):
    """
    Reference implementation of RMSNormalization for validation.
    
    Args:
        x: Input array
        scale: Scale array
        axis: Normalization axis
        epsilon: Small constant for numerical stability
    
    Returns:
        Normalized output
    """
    # Compute mean of squares
    mean_square = np.mean(x ** 2, axis=axis, keepdims=True)
    
    # Compute RMS
    rms = np.sqrt(mean_square + epsilon)
    
    # Normalize
    normalized = x / rms
    
    # Scale
    output = normalized * scale
    
    return output


if __name__ == '__main__':
    print("Creating ONNX model with RMSNormalization...")
    
    # Create model
    batch_size = 2
    seq_len = 128
    hidden_size = 768
    
    model = create_rmsnorm_model(batch_size, seq_len, hidden_size)
    
    # Save model
    output_path = 'rmsnorm_test.onnx'
    onnx.save(model, output_path)
    print(f"Model saved to {output_path}")
    
    # Create test input
    test_input = create_test_input(batch_size, seq_len, hidden_size)
    print(f"Test input shape: {test_input.shape}")
    
    # Compute reference output
    scale = np.ones(hidden_size, dtype=np.float32)
    reference_output = compute_rmsnorm_reference(test_input, scale)
    print(f"Reference output shape: {reference_output.shape}")
    print(f"Reference output mean: {reference_output.mean():.6f}")
    print(f"Reference output std: {reference_output.std():.6f}")
    
    print("\nTo test with TensorRT:")
    print("1. Build TensorRT OSS with the modified parser")
    print("2. Use trtexec to parse and run the model:")
    print(f"   trtexec --onnx={output_path} --verbose")
    print("\nTo test with ONNX Runtime:")
    print("   python -c \"import onnxruntime as ort; sess = ort.InferenceSession('rmsnorm_test.onnx'); print(sess.run(None, {'X': test_input}))[0].shape\"")
