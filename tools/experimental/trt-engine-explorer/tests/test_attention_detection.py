#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
Test cases for attention fusion and quantization detection in Layer tooltips.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from trex.layer import Layer


def test_myelin_fusion_detection():
    """Test detection of Myelin-fused layers."""
    # Test with LayerType = Myelin
    raw_dict = {
        'Name': 'myelin_layer',
        'LayerType': 'Myelin',
        'ParameterType': 'Myelin',
        'Inputs': [],
        'Outputs': []
    }
    layer = Layer(raw_dict)
    info = layer._detect_attention_info()
    assert 'fusion_type' in info
    assert info['fusion_type'] == 'Myelin'
    print("✓ Myelin fusion detection test passed")


def test_kgen_fusion_detection():
    """Test detection of kgen-fused layers."""
    raw_dict = {
        'Name': 'kgen_layer',
        'LayerType': 'kgen',
        'ParameterType': 'kgen',
        'Inputs': [],
        'Outputs': []
    }
    layer = Layer(raw_dict)
    info = layer._detect_attention_info()
    assert 'fusion_type' in info
    assert info['fusion_type'] == 'Myelin'
    print("✓ kgen fusion detection test passed")


def test_flashattention_detection():
    """Test detection of FlashAttention implementation."""
    raw_dict = {
        'Name': 'attention_layer',
        'LayerType': 'MatrixMultiply',
        'ParameterType': 'MatrixMultiply',
        'TacticName': 'ampere_fmha_v2_fp16_256_64_kernel_sm80',
        'Inputs': [],
        'Outputs': []
    }
    layer = Layer(raw_dict)
    info = layer._detect_attention_info()
    assert 'attention_impl' in info
    assert info['attention_impl'] == 'FlashAttention'
    print("✓ FlashAttention detection test passed")


def test_fused_attention_detection():
    """Test detection of fused attention implementation."""
    raw_dict = {
        'Name': 'attention_layer',
        'LayerType': 'MatrixMultiply',
        'ParameterType': 'MatrixMultiply',
        'TacticName': 'sm80_fused_attention_kernel',
        'Inputs': [],
        'Outputs': []
    }
    layer = Layer(raw_dict)
    info = layer._detect_attention_info()
    assert 'attention_impl' in info
    assert info['attention_impl'] == 'Fused Attention'
    print("✓ Fused attention detection test passed")


def test_optimized_attention_detection():
    """Test detection of optimized attention (QKV) implementation."""
    raw_dict = {
        'Name': 'qkv_layer',
        'LayerType': 'MatrixMultiply',
        'ParameterType': 'MatrixMultiply',
        'TacticName': 'sm80_xmma_gemm_qkv_kernel',
        'Inputs': [],
        'Outputs': []
    }
    layer = Layer(raw_dict)
    info = layer._detect_attention_info()
    assert 'attention_impl' in info
    assert info['attention_impl'] == 'Attention (optimized)'
    print("✓ Optimized attention detection test passed")


def test_explicit_quantization_detection():
    """Test detection of explicit (QDQ) quantization."""
    raw_dict = {
        'Name': 'quantized_layer',
        'LayerType': 'Reformat',
        'ParameterType': 'Reformat',
        'Origin': 'QDQ',
        'Inputs': [{'Name': 'input', 'Dimensions': [1, 3, 224, 224], 'Format/Datatype': 'Int8'}],
        'Outputs': [{'Name': 'output', 'Dimensions': [1, 3, 224, 224], 'Format/Datatype': 'Int8'}]
    }
    layer = Layer(raw_dict)
    info = layer._detect_attention_info()
    assert 'quantization' in info
    assert info['quantization'] == 'Explicit (QDQ)'
    print("✓ Explicit quantization detection test passed")


def test_implicit_int8_quantization_detection():
    """Test detection of implicit INT8 quantization."""
    raw_dict = {
        'Name': 'int8_layer',
        'LayerType': 'Convolution',
        'ParameterType': 'Convolution',
        'Inputs': [{'Name': 'input', 'Dimensions': [1, 3, 224, 224], 'Format/Datatype': 'Int8'}],
        'Outputs': [{'Name': 'output', 'Dimensions': [1, 64, 112, 112], 'Format/Datatype': 'Int8'}]
    }
    layer = Layer(raw_dict)
    info = layer._detect_attention_info()
    assert 'quantization' in info
    assert 'Implicit' in info['quantization']
    assert 'INT8' in info['quantization']
    print("✓ Implicit INT8 quantization detection test passed")


def test_implicit_fp8_quantization_detection():
    """Test detection of implicit FP8 quantization."""
    raw_dict = {
        'Name': 'fp8_layer',
        'LayerType': 'MatrixMultiply',
        'ParameterType': 'MatrixMultiply',
        'Inputs': [{'Name': 'input', 'Dimensions': [1, 512], 'Format/Datatype': 'FP8'}],
        'Outputs': [{'Name': 'output', 'Dimensions': [1, 512], 'Format/Datatype': 'FP8'}]
    }
    layer = Layer(raw_dict)
    info = layer._detect_attention_info()
    assert 'quantization' in info
    assert 'Implicit' in info['quantization']
    assert 'FP8' in info['quantization']
    print("✓ Implicit FP8 quantization detection test passed")


def test_combined_detection():
    """Test detection of multiple features together."""
    raw_dict = {
        'Name': 'fused_attention_fp8',
        'LayerType': 'Myelin',
        'ParameterType': 'Myelin',
        'TacticName': 'hopper_flash_attention_fp8_kernel',
        'Origin': 'ONNX',
        'Inputs': [{'Name': 'input', 'Dimensions': [1, 8, 512, 64], 'Format/Datatype': 'FP8'}],
        'Outputs': [{'Name': 'output', 'Dimensions': [1, 8, 512, 64], 'Format/Datatype': 'FP8'}]
    }
    layer = Layer(raw_dict)
    info = layer._detect_attention_info()
    
    assert 'fusion_type' in info
    assert info['fusion_type'] == 'Myelin'
    
    assert 'attention_impl' in info
    assert info['attention_impl'] == 'FlashAttention'
    
    assert 'quantization' in info
    assert 'FP8' in info['quantization']
    
    print("✓ Combined detection test passed")


def test_tooltip_format():
    """Test that tooltip includes the attention info section."""
    raw_dict = {
        'Name': 'test_layer',
        'LayerType': 'Myelin',
        'ParameterType': 'Myelin',
        'TacticName': 'fmha_kernel',
        'Origin': 'QDQ',
        'Inputs': [],
        'Outputs': []
    }
    layer = Layer(raw_dict)
    tooltip = layer.tooltip()
    
    assert '=== ATTENTION/FUSION INFO ===' in tooltip
    assert 'Fusion: Myelin' in tooltip
    assert 'Implementation: FlashAttention' in tooltip
    assert 'Quantization: Explicit (QDQ)' in tooltip
    assert '=============================' in tooltip
    
    print("✓ Tooltip format test passed")


def test_no_special_info():
    """Test that regular layers don't show the special info section."""
    raw_dict = {
        'Name': 'regular_conv',
        'LayerType': 'Convolution',
        'ParameterType': 'Convolution',
        'Inputs': [{'Name': 'input', 'Dimensions': [1, 3, 224, 224], 'Format/Datatype': 'Float'}],
        'Outputs': [{'Name': 'output', 'Dimensions': [1, 64, 112, 112], 'Format/Datatype': 'Float'}]
    }
    layer = Layer(raw_dict)
    tooltip = layer.tooltip()
    
    assert '=== ATTENTION/FUSION INFO ===' not in tooltip
    
    print("✓ No special info test passed")


if __name__ == '__main__':
    print("Running attention detection tests...\n")
    
    test_myelin_fusion_detection()
    test_kgen_fusion_detection()
    test_flashattention_detection()
    test_fused_attention_detection()
    test_optimized_attention_detection()
    test_explicit_quantization_detection()
    test_implicit_int8_quantization_detection()
    test_implicit_fp8_quantization_detection()
    test_combined_detection()
    test_tooltip_format()
    test_no_special_info()
    
    print("\n✅ All tests passed!")
