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
Example demonstrating FP16 conversion with strongly typed networks in TensorRT 10.12+

This example shows the recommended approach for converting models to FP16 while keeping
specific layers (like embeddings and classifiers) in FP32 precision.

Key concepts:
1. Using NetworkDefinitionCreationFlag.kSTRONGLY_TYPED instead of BuilderFlag.FP16
2. Setting tensor dtypes explicitly to control precision
3. Keeping specific layers in FP32 while using FP16 for compute-intensive layers
"""

import numpy as np
import tensorrt as trt

# You can import items from the common.py file located in the parent directory
import sys
import os

sys.path.insert(1, os.path.join(os.path.dirname(os.path.realpath(__file__)), os.pardir))
import common

TRT_LOGGER = trt.Logger(trt.Logger.INFO)


def create_simple_network_legacy(builder, use_fp16=True):
    """
    Legacy approach using BuilderFlag.FP16 (deprecated in TensorRT 10.12)
    
    This approach is simpler but deprecated and will be removed in future versions.
    """
    print("\n=== Legacy Approach (Deprecated) ===")
    
    # Create network without strongly typed flag
    network = builder.create_network_v2(0)
    
    # Add input layer
    input_tensor = network.add_input(name="input", dtype=trt.float32, shape=(1, 128))
    
    # Embedding layer (simulated with matrix multiply) - stays in FP32
    embedding_weights = np.random.randn(128, 256).astype(np.float32)
    embedding_const = network.add_constant(
        shape=(128, 256),
        weights=trt.Weights(embedding_weights)
    )
    embedding = network.add_matrix_multiply(
        input_tensor,
        trt.MatrixOperation.NONE,
        embedding_const.get_output(0),
        trt.MatrixOperation.NONE
    )
    
    # Hidden layers - will use FP16 if flag is set
    hidden_weights = np.random.randn(256, 512).astype(np.float32)
    hidden_const = network.add_constant(
        shape=(256, 512),
        weights=trt.Weights(hidden_weights)
    )
    hidden = network.add_matrix_multiply(
        embedding.get_output(0),
        trt.MatrixOperation.NONE,
        hidden_const.get_output(0),
        trt.MatrixOperation.NONE
    )
    
    # Activation
    activation = network.add_activation(
        hidden.get_output(0),
        trt.ActivationType.RELU
    )
    
    # Classifier layer - stays in FP32
    classifier_weights = np.random.randn(512, 10).astype(np.float32)
    classifier_const = network.add_constant(
        shape=(512, 10),
        weights=trt.Weights(classifier_weights)
    )
    classifier = network.add_matrix_multiply(
        activation.get_output(0),
        trt.MatrixOperation.NONE,
        classifier_const.get_output(0),
        trt.MatrixOperation.NONE
    )
    
    # Mark output
    network.mark_output(classifier.get_output(0))
    
    # Create builder config
    config = builder.create_builder_config()
    
    if use_fp16:
        # This is the deprecated approach
        config.set_flag(trt.BuilderFlag.FP16)
        print("WARNING: BuilderFlag.FP16 is deprecated in TensorRT 10.12+")
        print("Please use strongly typed networks instead (see create_simple_network_strongly_typed)")
    
    return network, config


def create_simple_network_strongly_typed(builder, use_fp16=True):
    """
    Recommended approach using strongly typed networks (TensorRT 10.12+)
    
    This approach gives fine-grained control over tensor precision and is the
    recommended way to handle mixed precision in TensorRT 10.12 and later.
    """
    print("\n=== Strongly Typed Approach (Recommended) ===")
    
    # Create network with STRONGLY_TYPED flag
    network = builder.create_network_v2(
        1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    )
    
    # Add input layer - explicitly set to FP32
    input_tensor = network.add_input(name="input", dtype=trt.float32, shape=(1, 128))
    print(f"Input tensor dtype: {input_tensor.dtype}")
    
    # Embedding layer - keep in FP32 for numerical stability
    embedding_weights = np.random.randn(128, 256).astype(np.float32)
    embedding_const = network.add_constant(
        shape=(128, 256),
        weights=trt.Weights(embedding_weights)
    )
    embedding_const.get_output(0).dtype = trt.float32
    
    embedding = network.add_matrix_multiply(
        input_tensor,
        trt.MatrixOperation.NONE,
        embedding_const.get_output(0),
        trt.MatrixOperation.NONE
    )
    # Keep embedding output in FP32
    embedding.get_output(0).dtype = trt.float32
    print(f"Embedding output dtype: {embedding.get_output(0).dtype}")
    
    # Cast to FP16 for compute-intensive layers
    if use_fp16:
        cast_to_fp16 = network.add_cast(embedding.get_output(0), trt.float16)
        hidden_input = cast_to_fp16.get_output(0)
        print(f"Cast to FP16 for hidden layers: {hidden_input.dtype}")
    else:
        hidden_input = embedding.get_output(0)
    
    # Hidden layers - use FP16 for better performance
    hidden_weights = np.random.randn(256, 512).astype(np.float32 if not use_fp16 else np.float16)
    hidden_const = network.add_constant(
        shape=(256, 512),
        weights=trt.Weights(hidden_weights)
    )
    if use_fp16:
        hidden_const.get_output(0).dtype = trt.float16
    
    hidden = network.add_matrix_multiply(
        hidden_input,
        trt.MatrixOperation.NONE,
        hidden_const.get_output(0),
        trt.MatrixOperation.NONE
    )
    if use_fp16:
        hidden.get_output(0).dtype = trt.float16
    print(f"Hidden layer output dtype: {hidden.get_output(0).dtype}")
    
    # Activation
    activation = network.add_activation(
        hidden.get_output(0),
        trt.ActivationType.RELU
    )
    if use_fp16:
        activation.get_output(0).dtype = trt.float16
    
    # Cast back to FP32 for classifier
    if use_fp16:
        cast_to_fp32 = network.add_cast(activation.get_output(0), trt.float32)
        classifier_input = cast_to_fp32.get_output(0)
        print(f"Cast back to FP32 for classifier: {classifier_input.dtype}")
    else:
        classifier_input = activation.get_output(0)
    
    # Classifier layer - keep in FP32 for numerical stability
    classifier_weights = np.random.randn(512, 10).astype(np.float32)
    classifier_const = network.add_constant(
        shape=(512, 10),
        weights=trt.Weights(classifier_weights)
    )
    classifier_const.get_output(0).dtype = trt.float32
    
    classifier = network.add_matrix_multiply(
        classifier_input,
        trt.MatrixOperation.NONE,
        classifier_const.get_output(0),
        trt.MatrixOperation.NONE
    )
    classifier.get_output(0).dtype = trt.float32
    print(f"Classifier output dtype: {classifier.get_output(0).dtype}")
    
    # Mark output
    network.mark_output(classifier.get_output(0))
    
    # Create builder config (no need for BuilderFlag.FP16)
    config = builder.create_builder_config()
    
    return network, config


def build_engine(builder, network, config):
    """Build TensorRT engine from network and config"""
    print("\nBuilding engine...")
    serialized_engine = builder.build_serialized_network(network, config)
    if serialized_engine is None:
        print("ERROR: Failed to build engine")
        return None
    
    runtime = trt.Runtime(TRT_LOGGER)
    engine = runtime.deserialize_cuda_engine(serialized_engine)
    print("Engine built successfully!")
    return engine


def main():
    """Main function demonstrating both approaches"""
    print("=" * 80)
    print("FP16 Conversion Example - TensorRT 10.12+")
    print("=" * 80)
    
    builder = trt.Builder(TRT_LOGGER)
    
    # Example 1: Legacy approach (deprecated)
    print("\n" + "=" * 80)
    print("Example 1: Legacy Approach (Deprecated)")
    print("=" * 80)
    try:
        network_legacy, config_legacy = create_simple_network_legacy(builder, use_fp16=True)
        engine_legacy = build_engine(builder, network_legacy, config_legacy)
        if engine_legacy:
            print("\n✓ Legacy approach still works in TensorRT 10.13")
            print("  However, it is deprecated and should be migrated to strongly typed networks")
    except Exception as e:
        print(f"\n✗ Legacy approach failed: {e}")
    
    # Example 2: Strongly typed approach (recommended)
    print("\n" + "=" * 80)
    print("Example 2: Strongly Typed Approach (Recommended)")
    print("=" * 80)
    try:
        network_typed, config_typed = create_simple_network_strongly_typed(builder, use_fp16=True)
        engine_typed = build_engine(builder, network_typed, config_typed)
        if engine_typed:
            print("\n✓ Strongly typed approach successful!")
            print("  This is the recommended approach for TensorRT 10.12+")
    except Exception as e:
        print(f"\n✗ Strongly typed approach failed: {e}")
    
    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print("""
Key Takeaways:
1. BuilderFlag.FP16 is deprecated in TensorRT 10.12+ (but still works in 10.13)
2. Use NetworkDefinitionCreationFlag.STRONGLY_TYPED for new code
3. Set tensor.dtype explicitly to control precision per layer
4. Use cast layers to transition between FP32 and FP16
5. Keep embeddings and classifiers in FP32 for numerical stability
6. Use FP16 for compute-intensive layers (matmul, conv) for performance

Migration Steps:
1. Create network with STRONGLY_TYPED flag:
   network = builder.create_network_v2(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))

2. Set input tensor dtypes explicitly:
   input_tensor = network.add_input(name="input", dtype=trt.float32, shape=...)

3. Set output dtypes for each layer:
   layer.get_output(0).dtype = trt.float16  # or trt.float32

4. Use cast layers to transition between precisions:
   cast_layer = network.add_cast(tensor, trt.float16)

5. Remove BuilderFlag.FP16 from config
""")


if __name__ == "__main__":
    main()
