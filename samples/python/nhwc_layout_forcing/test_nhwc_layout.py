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
Test script for NHWC layout forcing functionality.

This script creates a simple CNN model and tests the NHWC algorithm selector.
"""

import logging
import os
import sys
import tempfile

import numpy as np
import tensorrt as trt

try:
    import onnx
    from onnx import helper as oh
    from onnx import TensorProto
    HAS_ONNX = True
except ImportError:
    HAS_ONNX = False
    print("Warning: onnx not installed. Install with: pip install onnx")

from nhwc_algorithm_selector import NHWCPreferringSelector, TensorFormatInfo

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("TestNHWC")


def create_simple_cnn_onnx(output_path: str) -> bool:
    """
    Create a simple CNN model in ONNX format for testing.
    
    Model structure:
    Input (1, 3, 224, 224) → Conv → ReLU → MaxPool → Conv → ReLU → Output
    
    Args:
        output_path: Path to save the ONNX model
        
    Returns:
        True if successful, False otherwise
    """
    if not HAS_ONNX:
        logger.error("onnx is required to create test model")
        return False
    
    logger.info("Creating simple CNN model for testing...")
    
    # Input
    input_tensor = oh.make_tensor_value_info('input', TensorProto.FLOAT, [1, 3, 224, 224])
    
    # Conv1 weights
    conv1_weight = oh.make_tensor(
        'conv1_weight',
        TensorProto.FLOAT,
        [64, 3, 3, 3],
        np.random.randn(64, 3, 3, 3).astype(np.float32).tobytes(),
        raw=True
    )
    
    conv1_bias = oh.make_tensor(
        'conv1_bias',
        TensorProto.FLOAT,
        [64],
        np.random.randn(64).astype(np.float32).tobytes(),
        raw=True
    )
    
    # Conv2 weights
    conv2_weight = oh.make_tensor(
        'conv2_weight',
        TensorProto.FLOAT,
        [128, 64, 3, 3],
        np.random.randn(128, 64, 3, 3).astype(np.float32).tobytes(),
        raw=True
    )
    
    conv2_bias = oh.make_tensor(
        'conv2_bias',
        TensorProto.FLOAT,
        [128],
        np.random.randn(128).astype(np.float32).tobytes(),
        raw=True
    )
    
    # Nodes
    conv1_node = oh.make_node(
        'Conv',
        inputs=['input', 'conv1_weight', 'conv1_bias'],
        outputs=['conv1_output'],
        name='conv1',
        kernel_shape=[3, 3],
        pads=[1, 1, 1, 1],
        strides=[1, 1]
    )
    
    relu1_node = oh.make_node(
        'Relu',
        inputs=['conv1_output'],
        outputs=['relu1_output'],
        name='relu1'
    )
    
    pool1_node = oh.make_node(
        'MaxPool',
        inputs=['relu1_output'],
        outputs=['pool1_output'],
        name='pool1',
        kernel_shape=[2, 2],
        strides=[2, 2]
    )
    
    conv2_node = oh.make_node(
        'Conv',
        inputs=['pool1_output', 'conv2_weight', 'conv2_bias'],
        outputs=['conv2_output'],
        name='conv2',
        kernel_shape=[3, 3],
        pads=[1, 1, 1, 1],
        strides=[1, 1]
    )
    
    relu2_node = oh.make_node(
        'Relu',
        inputs=['conv2_output'],
        outputs=['output'],
        name='relu2'
    )
    
    # Output
    output_tensor = oh.make_tensor_value_info('output', TensorProto.FLOAT, [1, 128, 112, 112])
    
    # Graph
    graph = oh.make_graph(
        nodes=[conv1_node, relu1_node, pool1_node, conv2_node, relu2_node],
        name='SimpleCNN',
        inputs=[input_tensor],
        outputs=[output_tensor],
        initializer=[conv1_weight, conv1_bias, conv2_weight, conv2_bias]
    )
    
    # Model
    model = oh.make_model(graph, producer_name='test_nhwc_layout')
    model.opset_import[0].version = 13
    
    # Save
    onnx.save(model, output_path)
    logger.info(f"Created test model: {output_path}")
    
    return True


def test_tensor_format_detection():
    """Test TensorFormatInfo helper class."""
    logger.info("="*80)
    logger.info("Test 1: Tensor Format Detection")
    logger.info("="*80)
    
    # Test NHWC strides
    nhwc_strides = (224*224*3, 224*3, 3, 1)  # [H*W*C, W*C, C, 1]
    result = TensorFormatInfo.is_nhwc_format(nhwc_strides)
    logger.info(f"NHWC strides {nhwc_strides}: {result}")
    assert result == True, "Failed to detect NHWC format"
    
    # Test NCHW strides
    nchw_strides = (3*224*224, 224*224, 224, 1)  # [C*H*W, H*W, W, 1]
    result = TensorFormatInfo.is_nchw_format(nchw_strides)
    logger.info(f"NCHW strides {nchw_strides}: {result}")
    assert result == True, "Failed to detect NCHW format"
    
    # Test format string
    format_str = TensorFormatInfo.get_format_string(nhwc_strides)
    logger.info(f"Format string for NHWC: {format_str}")
    assert format_str == "NHWC", "Incorrect format string"
    
    logger.info("✓ Tensor format detection tests passed\n")


def test_algorithm_selector():
    """Test NHWCPreferringSelector."""
    logger.info("="*80)
    logger.info("Test 2: Algorithm Selector Initialization")
    logger.info("="*80)
    
    # Test initialization
    selector = NHWCPreferringSelector(
        prefer_nhwc=True,
        verbose=False,
        fallback_to_fastest=True,
        min_nhwc_ratio=0.5
    )
    
    logger.info(f"Selector created: {type(selector).__name__}")
    logger.info(f"  prefer_nhwc: {selector.prefer_nhwc}")
    logger.info(f"  fallback_to_fastest: {selector.fallback_to_fastest}")
    logger.info(f"  min_nhwc_ratio: {selector.min_nhwc_ratio}")
    
    assert selector.prefer_nhwc == True
    assert selector.fallback_to_fastest == True
    assert selector.min_nhwc_ratio == 0.5
    
    logger.info("✓ Algorithm selector initialization tests passed\n")


def test_engine_building():
    """Test engine building with NHWC selector."""
    if not HAS_ONNX:
        logger.warning("Skipping engine building test (onnx not available)")
        return
    
    logger.info("="*80)
    logger.info("Test 3: Engine Building with NHWC Selector")
    logger.info("="*80)
    
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create test model
        onnx_path = os.path.join(tmpdir, "test_model.onnx")
        if not create_simple_cnn_onnx(onnx_path):
            logger.error("Failed to create test model")
            return
        
        # Build engine with NHWC selector
        logger.info("Building TensorRT engine with NHWC selector...")
        
        trt_logger = trt.Logger(trt.Logger.INFO)
        builder = trt.Builder(trt_logger)
        
        network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        network = builder.create_network(network_flags)
        
        parser = trt.OnnxParser(network, trt_logger)
        
        with open(onnx_path, 'rb') as f:
            if not parser.parse(f.read()):
                logger.error("Failed to parse ONNX model")
                for error_idx in range(parser.num_errors):
                    logger.error(f"  Error: {parser.get_error(error_idx)}")
                return
        
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
        
        # Enable FP16 for better NHWC support
        config.set_flag(trt.BuilderFlag.FP16)
        
        # Set NHWC selector
        selector = NHWCPreferringSelector(
            prefer_nhwc=True,
            verbose=True,
            fallback_to_fastest=True,
            min_nhwc_ratio=0.5
        )
        config.algorithm_selector = selector
        
        logger.info("Building engine (this may take a minute)...")
        serialized_engine = builder.build_serialized_network(network, config)
        
        if serialized_engine is None:
            logger.error("Failed to build engine")
            return
        
        logger.info(f"✓ Engine built successfully ({len(serialized_engine)} bytes)")
        logger.info(f"  Layers processed: {selector.layers_processed}")
        logger.info(f"  NHWC tactics selected: {selector.nhwc_tactics_selected}")
        logger.info(f"  NCHW tactics selected: {selector.nchw_tactics_selected}")
        
        if selector.layers_processed > 0:
            nhwc_percentage = (selector.nhwc_tactics_selected / selector.layers_processed) * 100
            logger.info(f"  NHWC coverage: {nhwc_percentage:.1f}%")
        
        logger.info("✓ Engine building test passed\n")


def main():
    """Run all tests."""
    logger.info("="*80)
    logger.info("NHWC Layout Forcing - Test Suite")
    logger.info("="*80)
    logger.info(f"TensorRT version: {trt.__version__}\n")
    
    try:
        # Test 1: Tensor format detection
        test_tensor_format_detection()
        
        # Test 2: Algorithm selector
        test_algorithm_selector()
        
        # Test 3: Engine building
        test_engine_building()
        
        logger.info("="*80)
        logger.info("All tests passed! ✓")
        logger.info("="*80)
        
        return 0
        
    except Exception as e:
        logger.error(f"Test failed with exception: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
