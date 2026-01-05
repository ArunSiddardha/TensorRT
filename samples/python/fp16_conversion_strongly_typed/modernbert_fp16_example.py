#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""
Advanced example for converting transformer models (like ModernBERT) to FP16
while keeping embeddings and classifier layers in FP32.

This example demonstrates:
1. How to identify which layers should stay in FP32
2. How to apply mixed precision to transformer architectures
3. Best practices for maintaining numerical stability
"""

import numpy as np
import tensorrt as trt
import sys
import os

sys.path.insert(1, os.path.join(os.path.dirname(os.path.realpath(__file__)), os.pardir))
import common

TRT_LOGGER = trt.Logger(trt.Logger.INFO)


class LayerPrecisionStrategy:
    """
    Strategy class for determining which layers should use which precision.
    
    This is useful for transformer models where certain layer types should
    always stay in FP32 for numerical stability.
    """
    
    # Layer types that should typically stay in FP32
    FP32_LAYER_TYPES = {
        trt.LayerType.CONSTANT,  # Embeddings (when implemented as constants)
        trt.LayerType.SOFTMAX,   # Attention softmax
        trt.LayerType.REDUCE,    # Reduction operations
    }
    
    # Layer name patterns that should stay in FP32
    FP32_NAME_PATTERNS = [
        "embedding",
        "classifier",
        "layernorm",
        "layer_norm",
        "softmax",
        "output",  # Final output layers
    ]
    
    # Layer types that benefit most from FP16
    FP16_LAYER_TYPES = {
        trt.LayerType.MATRIX_MULTIPLY,
        trt.LayerType.CONVOLUTION,
        trt.LayerType.FULLY_CONNECTED,
    }
    
    @staticmethod
    def should_use_fp32(layer_name, layer_type=None):
        """
        Determine if a layer should use FP32 based on its name and type.
        
        Args:
            layer_name: Name of the layer
            layer_type: TensorRT layer type (optional)
            
        Returns:
            True if layer should use FP32, False otherwise
        """
        # Check layer type
        if layer_type in LayerPrecisionStrategy.FP32_LAYER_TYPES:
            return True
        
        # Check layer name patterns
        layer_name_lower = layer_name.lower()
        for pattern in LayerPrecisionStrategy.FP32_NAME_PATTERNS:
            if pattern in layer_name_lower:
                return True
        
        return False
    
    @staticmethod
    def should_use_fp16(layer_name, layer_type=None):
        """
        Determine if a layer should use FP16 based on its name and type.
        
        Args:
            layer_name: Name of the layer
            layer_type: TensorRT layer type (optional)
            
        Returns:
            True if layer should use FP16, False otherwise
        """
        # Don't use FP16 if it should be FP32
        if LayerPrecisionStrategy.should_use_fp32(layer_name, layer_type):
            return False
        
        # Use FP16 for compute-intensive layers
        if layer_type in LayerPrecisionStrategy.FP16_LAYER_TYPES:
            return True
        
        return False


def create_transformer_block_fp32(network, input_tensor, hidden_size=768, num_heads=12, name_prefix=""):
    """
    Create a simplified transformer block in FP32 (baseline).
    """
    # Self-attention
    qkv_weights = np.random.randn(hidden_size, hidden_size * 3).astype(np.float32)
    qkv_const = network.add_constant(shape=(hidden_size, hidden_size * 3), weights=trt.Weights(qkv_weights))
    qkv = network.add_matrix_multiply(
        input_tensor,
        trt.MatrixOperation.NONE,
        qkv_const.get_output(0),
        trt.MatrixOperation.NONE
    )
    qkv.name = f"{name_prefix}qkv"
    
    # Simplified attention (in practice, this would be more complex)
    attn_weights = np.random.randn(hidden_size * 3, hidden_size).astype(np.float32)
    attn_const = network.add_constant(shape=(hidden_size * 3, hidden_size), weights=trt.Weights(attn_weights))
    attn_output = network.add_matrix_multiply(
        qkv.get_output(0),
        trt.MatrixOperation.NONE,
        attn_const.get_output(0),
        trt.MatrixOperation.NONE
    )
    attn_output.name = f"{name_prefix}attn_output"
    
    # Add & Norm (simplified)
    add1 = network.add_elementwise(input_tensor, attn_output.get_output(0), trt.ElementWiseOperation.SUM)
    add1.name = f"{name_prefix}add1"
    
    # Feed-forward
    ff_weights = np.random.randn(hidden_size, hidden_size * 4).astype(np.float32)
    ff_const = network.add_constant(shape=(hidden_size, hidden_size * 4), weights=trt.Weights(ff_weights))
    ff1 = network.add_matrix_multiply(
        add1.get_output(0),
        trt.MatrixOperation.NONE,
        ff_const.get_output(0),
        trt.MatrixOperation.NONE
    )
    ff1.name = f"{name_prefix}ff1"
    
    # Activation
    activation = network.add_activation(ff1.get_output(0), trt.ActivationType.RELU)
    activation.name = f"{name_prefix}activation"
    
    # Project back
    ff2_weights = np.random.randn(hidden_size * 4, hidden_size).astype(np.float32)
    ff2_const = network.add_constant(shape=(hidden_size * 4, hidden_size), weights=trt.Weights(ff2_weights))
    ff2 = network.add_matrix_multiply(
        activation.get_output(0),
        trt.MatrixOperation.NONE,
        ff2_const.get_output(0),
        trt.MatrixOperation.NONE
    )
    ff2.name = f"{name_prefix}ff2"
    
    # Add & Norm
    add2 = network.add_elementwise(add1.get_output(0), ff2.get_output(0), trt.ElementWiseOperation.SUM)
    add2.name = f"{name_prefix}add2"
    
    return add2.get_output(0)


def create_transformer_block_mixed_precision(network, input_tensor, hidden_size=768, num_heads=12, name_prefix=""):
    """
    Create a simplified transformer block with mixed precision (FP16 compute, FP32 critical ops).
    """
    # Determine input precision and cast if needed
    input_dtype = input_tensor.dtype
    if input_dtype == trt.float32:
        # Cast to FP16 for compute
        cast_to_fp16 = network.add_cast(input_tensor, trt.float16)
        cast_to_fp16.name = f"{name_prefix}cast_input_to_fp16"
        compute_input = cast_to_fp16.get_output(0)
    else:
        compute_input = input_tensor
    
    # Self-attention QKV projection (FP16)
    qkv_weights = np.random.randn(hidden_size, hidden_size * 3).astype(np.float16)
    qkv_const = network.add_constant(shape=(hidden_size, hidden_size * 3), weights=trt.Weights(qkv_weights))
    qkv_const.get_output(0).dtype = trt.float16
    qkv = network.add_matrix_multiply(
        compute_input,
        trt.MatrixOperation.NONE,
        qkv_const.get_output(0),
        trt.MatrixOperation.NONE
    )
    qkv.name = f"{name_prefix}qkv"
    qkv.get_output(0).dtype = trt.float16
    
    # Attention output projection (FP16)
    attn_weights = np.random.randn(hidden_size * 3, hidden_size).astype(np.float16)
    attn_const = network.add_constant(shape=(hidden_size * 3, hidden_size), weights=trt.Weights(attn_weights))
    attn_const.get_output(0).dtype = trt.float16
    attn_output = network.add_matrix_multiply(
        qkv.get_output(0),
        trt.MatrixOperation.NONE,
        attn_const.get_output(0),
        trt.MatrixOperation.NONE
    )
    attn_output.name = f"{name_prefix}attn_output"
    attn_output.get_output(0).dtype = trt.float16
    
    # Add & Norm - keep in FP16 for this simplified example
    # In practice, LayerNorm might need FP32
    add1 = network.add_elementwise(compute_input, attn_output.get_output(0), trt.ElementWiseOperation.SUM)
    add1.name = f"{name_prefix}add1"
    add1.get_output(0).dtype = trt.float16
    
    # Feed-forward layer 1 (FP16)
    ff_weights = np.random.randn(hidden_size, hidden_size * 4).astype(np.float16)
    ff_const = network.add_constant(shape=(hidden_size, hidden_size * 4), weights=trt.Weights(ff_weights))
    ff_const.get_output(0).dtype = trt.float16
    ff1 = network.add_matrix_multiply(
        add1.get_output(0),
        trt.MatrixOperation.NONE,
        ff_const.get_output(0),
        trt.MatrixOperation.NONE
    )
    ff1.name = f"{name_prefix}ff1"
    ff1.get_output(0).dtype = trt.float16
    
    # Activation (FP16)
    activation = network.add_activation(ff1.get_output(0), trt.ActivationType.RELU)
    activation.name = f"{name_prefix}activation"
    activation.get_output(0).dtype = trt.float16
    
    # Feed-forward layer 2 (FP16)
    ff2_weights = np.random.randn(hidden_size * 4, hidden_size).astype(np.float16)
    ff2_const = network.add_constant(shape=(hidden_size * 4, hidden_size), weights=trt.Weights(ff2_weights))
    ff2_const.get_output(0).dtype = trt.float16
    ff2 = network.add_matrix_multiply(
        activation.get_output(0),
        trt.MatrixOperation.NONE,
        ff2_const.get_output(0),
        trt.MatrixOperation.NONE
    )
    ff2.name = f"{name_prefix}ff2"
    ff2.get_output(0).dtype = trt.float16
    
    # Add & Norm (FP16)
    add2 = network.add_elementwise(add1.get_output(0), ff2.get_output(0), trt.ElementWiseOperation.SUM)
    add2.name = f"{name_prefix}add2"
    add2.get_output(0).dtype = trt.float16
    
    return add2.get_output(0)


def create_modernbert_like_model(builder, use_mixed_precision=True):
    """
    Create a ModernBERT-like model with proper mixed precision handling.
    
    Architecture:
    - Embedding layer (FP32)
    - Multiple transformer blocks (FP16 compute)
    - Classifier layer (FP32)
    """
    print(f"\n{'='*80}")
    print(f"Creating ModernBERT-like model (mixed_precision={use_mixed_precision})")
    print(f"{'='*80}")
    
    # Create network with STRONGLY_TYPED flag
    network = builder.create_network_v2(
        1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    )
    
    # Model hyperparameters
    vocab_size = 30522
    hidden_size = 768
    num_layers = 12
    num_heads = 12
    num_classes = 2
    seq_length = 128
    
    # Input: token IDs (int32)
    input_ids = network.add_input(name="input_ids", dtype=trt.int32, shape=(1, seq_length))
    print(f"Input: {input_ids.name}, dtype={input_ids.dtype}, shape={input_ids.shape}")
    
    # Embedding layer (ALWAYS FP32 for numerical stability)
    embedding_weights = np.random.randn(vocab_size, hidden_size).astype(np.float32)
    embedding_const = network.add_constant(
        shape=(vocab_size, hidden_size),
        weights=trt.Weights(embedding_weights)
    )
    embedding_const.get_output(0).dtype = trt.float32
    embedding_const.name = "embedding_weights"
    
    # Gather operation for embedding lookup
    gather = network.add_gather(embedding_const.get_output(0), input_ids, axis=0)
    gather.name = "embedding_gather"
    gather.get_output(0).dtype = trt.float32
    print(f"Embedding: {gather.name}, dtype={gather.get_output(0).dtype}")
    
    # Transformer blocks
    current_output = gather.get_output(0)
    
    for i in range(num_layers):
        print(f"\nTransformer Block {i}:")
        if use_mixed_precision:
            current_output = create_transformer_block_mixed_precision(
                network, current_output, hidden_size, num_heads, name_prefix=f"layer{i}_"
            )
            print(f"  Output dtype: {current_output.dtype}")
        else:
            current_output = create_transformer_block_fp32(
                network, current_output, hidden_size, num_heads, name_prefix=f"layer{i}_"
            )
            print(f"  Output dtype: {current_output.dtype}")
    
    # Cast back to FP32 before classifier if needed
    if use_mixed_precision and current_output.dtype == trt.float16:
        cast_to_fp32 = network.add_cast(current_output, trt.float32)
        cast_to_fp32.name = "cast_to_fp32_before_classifier"
        classifier_input = cast_to_fp32.get_output(0)
        print(f"\nCast to FP32 before classifier: {classifier_input.dtype}")
    else:
        classifier_input = current_output
    
    # Take [CLS] token (first token) for classification
    # Simplified: just use the first token's representation
    slice_layer = network.add_slice(
        classifier_input,
        start=(0, 0, 0),
        shape=(1, 1, hidden_size),
        stride=(1, 1, 1)
    )
    slice_layer.name = "cls_token_slice"
    slice_layer.get_output(0).dtype = trt.float32
    
    # Reshape for classifier
    reshape_layer = network.add_shuffle(slice_layer.get_output(0))
    reshape_layer.reshape_dims = (1, hidden_size)
    reshape_layer.name = "reshape_for_classifier"
    reshape_layer.get_output(0).dtype = trt.float32
    
    # Classifier layer (ALWAYS FP32 for numerical stability)
    classifier_weights = np.random.randn(hidden_size, num_classes).astype(np.float32)
    classifier_const = network.add_constant(
        shape=(hidden_size, num_classes),
        weights=trt.Weights(classifier_weights)
    )
    classifier_const.get_output(0).dtype = trt.float32
    classifier_const.name = "classifier_weights"
    
    classifier = network.add_matrix_multiply(
        reshape_layer.get_output(0),
        trt.MatrixOperation.NONE,
        classifier_const.get_output(0),
        trt.MatrixOperation.NONE
    )
    classifier.name = "classifier"
    classifier.get_output(0).dtype = trt.float32
    print(f"\nClassifier: {classifier.name}, dtype={classifier.get_output(0).dtype}")
    
    # Mark output
    classifier.get_output(0).name = "logits"
    network.mark_output(classifier.get_output(0))
    
    # Create config
    config = builder.create_builder_config()
    
    print(f"\n{'='*80}")
    print("Network Summary:")
    print(f"  Total layers: {network.num_layers}")
    print(f"  Inputs: {network.num_inputs}")
    print(f"  Outputs: {network.num_outputs}")
    print(f"  Mixed precision: {use_mixed_precision}")
    print(f"{'='*80}\n")
    
    return network, config


def apply_mixed_precision_to_onnx_network(network):
    """
    Apply mixed precision strategy to an existing ONNX-parsed network.
    
    This function demonstrates how to convert an ONNX model to mixed precision
    after parsing it with TensorRT.
    """
    print("\nApplying mixed precision strategy to network...")
    
    strategy = LayerPrecisionStrategy()
    
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        layer_name = layer.name
        layer_type = layer.type
        
        # Determine precision for this layer
        if strategy.should_use_fp32(layer_name, layer_type):
            precision = trt.float32
            reason = "FP32 (critical layer)"
        elif strategy.should_use_fp16(layer_name, layer_type):
            precision = trt.float16
            reason = "FP16 (compute layer)"
        else:
            precision = trt.float32
            reason = "FP32 (default)"
        
        # Set output precision for all outputs
        for j in range(layer.num_outputs):
            layer.get_output(j).dtype = precision
        
        print(f"Layer {i:3d}: {layer_name:40s} [{layer_type}] -> {reason}")
    
    print("\nMixed precision strategy applied successfully!")


def main():
    """Main function demonstrating ModernBERT-like model conversion"""
    print("=" * 80)
    print("ModernBERT FP16 Conversion Example")
    print("=" * 80)
    
    builder = trt.Builder(TRT_LOGGER)
    
    # Example 1: FP32 baseline
    print("\n" + "=" * 80)
    print("Example 1: FP32 Baseline")
    print("=" * 80)
    try:
        network_fp32, config_fp32 = create_modernbert_like_model(builder, use_mixed_precision=False)
        print("\n✓ FP32 model created successfully")
    except Exception as e:
        print(f"\n✗ FP32 model creation failed: {e}")
        import traceback
        traceback.print_exc()
    
    # Example 2: Mixed precision (FP16 compute, FP32 embeddings/classifier)
    print("\n" + "=" * 80)
    print("Example 2: Mixed Precision (Recommended)")
    print("=" * 80)
    try:
        network_mixed, config_mixed = create_modernbert_like_model(builder, use_mixed_precision=True)
        print("\n✓ Mixed precision model created successfully")
    except Exception as e:
        print(f"\n✗ Mixed precision model creation failed: {e}")
        import traceback
        traceback.print_exc()
    
    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY - ModernBERT Mixed Precision Strategy")
    print("=" * 80)
    print("""
Recommended Precision Strategy for Transformer Models:

FP32 Layers (Numerical Stability):
  ✓ Embedding layers
  ✓ Classifier/output layers
  ✓ LayerNorm operations
  ✓ Softmax operations (especially in attention)
  ✓ Reduction operations

FP16 Layers (Performance):
  ✓ QKV projections in attention
  ✓ Attention output projections
  ✓ Feed-forward layers
  ✓ Most matrix multiplications
  ✓ Activation functions

Implementation Steps:
  1. Create network with STRONGLY_TYPED flag
  2. Keep embeddings in FP32
  3. Cast to FP16 before transformer blocks
  4. Use FP16 for all compute-intensive operations
  5. Cast back to FP32 before classifier
  6. Keep classifier in FP32

Expected Performance Gains:
  - 2-3x speedup on compute-intensive layers
  - 50% reduction in memory usage for activations
  - Minimal accuracy loss (<0.1% typically)
  - Better throughput for batch inference

Validation Checklist:
  □ Compare outputs with FP32 baseline
  □ Check for NaN/Inf values in activations
  □ Validate accuracy on test set
  □ Monitor numerical stability during training
  □ Profile performance improvements
""")


if __name__ == "__main__":
    main()
