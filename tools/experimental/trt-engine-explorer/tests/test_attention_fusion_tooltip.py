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
Test enhanced tooltip functionality for attention fusion and quantization information.
"""

import sys
import os

# Add parent directory to path to import trex
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from trex.layer import Layer
from trex.activations import Activation


def create_test_layer(layer_dict):
    """Helper function to create a Layer object from a dictionary."""
    return Layer(layer_dict)


def test_myelin_fused_attention_tooltip():
    """Test tooltip for Myelin-fused attention layer with FlashAttention."""
    layer_dict = {
        'Name': 'bert/encoder/layer_0/attention/self/fused_qkv',
        'LayerType': 'Myelin',
        'ParameterType': 'Attention',
        'Origin': 'Myelin',
        'TacticName': 'ampere_fp16_s16816gemm_flash_attention_fp16_128x128',
        'Inputs': [
            {
                'Name': 'input_tensor',
                'Dimensions': [1, 128, 768],
                'Format/Datatype': 'FP16 NCHW'
            }
        ],
        'Outputs': [
            {
                'Name': 'output_tensor',
                'Dimensions': [1, 128, 768],
                'Format/Datatype': 'FP16 NCHW'
            }
        ]
    }
    
    layer = create_test_layer(layer_dict)
    tooltip = layer.tooltip()
    
    # Verify tooltip contains expected information
    assert '=== MYELIN FUSED ATTENTION ===' in tooltip, "Missing Myelin fused attention header"
    assert 'TacticName:' in tooltip, "Missing TacticName"
    assert 'Fusion Type: FlashAttention' in tooltip, "Missing FlashAttention fusion type"
    assert 'Origin:Myelin' in tooltip, "Missing Origin information"
    
    print("✓ Test passed: Myelin fused attention tooltip")


def test_fused_mha_tooltip():
    """Test tooltip for Fused Multi-Head Attention."""
    layer_dict = {
        'Name': 'gpt/transformer/h.0/attn/c_attn',
        'LayerType': 'Myelin',
        'ParameterType': 'Attention',
        'Origin': 'Myelin',
        'TacticName': 'sm80_xmma_fprop_fmha_f16_f16_f16_f16_f16_256x128',
        'Inputs': [
            {
                'Name': 'input_tensor',
                'Dimensions': [1, 512, 1024],
                'Format/Datatype': 'FP16 NCHW'
            }
        ],
        'Outputs': [
            {
                'Name': 'output_tensor',
                'Dimensions': [1, 512, 1024],
                'Format/Datatype': 'FP16 NCHW'
            }
        ]
    }
    
    layer = create_test_layer(layer_dict)
    tooltip = layer.tooltip()
    
    # Verify tooltip contains expected information
    assert '=== MYELIN FUSED ATTENTION ===' in tooltip, "Missing Myelin fused attention header"
    assert 'Fusion Type: Fused Multi-Head Attention' in tooltip, "Missing FMHA fusion type"
    
    print("✓ Test passed: Fused MHA tooltip")


def test_quantized_attention_tooltip():
    """Test tooltip for quantized attention layer."""
    layer_dict = {
        'Name': 'bert/encoder/layer_0/attention/self/quantized',
        'LayerType': 'Myelin',
        'ParameterType': 'Attention',
        'Origin': 'Myelin',
        'TacticName': 'ampere_int8_s16816gemm_int8_128x128',
        'Metadata': 'quantization_scale=0.5',
        'Inputs': [
            {
                'Name': 'input_tensor',
                'Dimensions': [1, 128, 768],
                'Format/Datatype': 'Int8 NCHW'
            }
        ],
        'Outputs': [
            {
                'Name': 'output_tensor',
                'Dimensions': [1, 128, 768],
                'Format/Datatype': 'Int8 NCHW'
            }
        ]
    }
    
    layer = create_test_layer(layer_dict)
    tooltip = layer.tooltip()
    
    # Verify tooltip contains expected information
    assert '=== MYELIN FUSED ATTENTION ===' in tooltip, "Missing Myelin fused attention header"
    assert 'Quantization:' in tooltip, "Missing quantization information"
    assert 'INT8' in tooltip, "Missing INT8 precision information"
    
    print("✓ Test passed: Quantized attention tooltip")


def test_explicit_quantization_layer():
    """Test tooltip for explicit quantization layer."""
    layer_dict = {
        'Name': 'quantize_layer_1',
        'LayerType': 'Quantize',
        'ParameterType': 'Quantize',
        'Origin': 'TensorRT',
        'Inputs': [
            {
                'Name': 'input_tensor',
                'Dimensions': [1, 128, 768],
                'Format/Datatype': 'FP16 NCHW'
            }
        ],
        'Outputs': [
            {
                'Name': 'output_tensor',
                'Dimensions': [1, 128, 768],
                'Format/Datatype': 'Int8 NCHW'
            }
        ]
    }
    
    layer = create_test_layer(layer_dict)
    tooltip = layer.tooltip()
    
    # Verify tooltip contains expected information
    assert 'Quantization:' in tooltip, "Missing quantization information"
    assert 'Explicit quantization layer' in tooltip, "Missing explicit quantization indicator"
    
    print("✓ Test passed: Explicit quantization layer tooltip")


def test_non_attention_myelin_layer():
    """Test tooltip for non-attention Myelin layer."""
    layer_dict = {
        'Name': 'bert/encoder/layer_0/ffn/dense',
        'LayerType': 'Myelin',
        'ParameterType': 'FullyConnected',
        'Origin': 'Myelin',
        'TacticName': 'ampere_fp16_s16816gemm_fp16_256x128',
        'Inputs': [
            {
                'Name': 'input_tensor',
                'Dimensions': [1, 128, 768],
                'Format/Datatype': 'FP16 NCHW'
            }
        ],
        'Outputs': [
            {
                'Name': 'output_tensor',
                'Dimensions': [1, 128, 3072],
                'Format/Datatype': 'FP16 NCHW'
            }
        ]
    }
    
    layer = create_test_layer(layer_dict)
    tooltip = layer.tooltip()
    
    # Verify tooltip contains expected information
    assert '=== MYELIN FUSED LAYER ===' in tooltip, "Missing Myelin fused layer header"
    assert '=== MYELIN FUSED ATTENTION ===' not in tooltip, "Should not have attention header"
    
    print("✓ Test passed: Non-attention Myelin layer tooltip")


def test_standard_attention_layer():
    """Test tooltip for standard (non-Myelin) attention layer."""
    layer_dict = {
        'Name': 'attention_layer',
        'LayerType': 'Attention',
        'ParameterType': 'Attention',
        'Origin': 'TensorRT',
        'TacticValue': '12345',
        'Inputs': [
            {
                'Name': 'input_tensor',
                'Dimensions': [1, 128, 768],
                'Format/Datatype': 'FP16 NCHW'
            }
        ],
        'Outputs': [
            {
                'Name': 'output_tensor',
                'Dimensions': [1, 128, 768],
                'Format/Datatype': 'FP16 NCHW'
            }
        ]
    }
    
    layer = create_test_layer(layer_dict)
    tooltip = layer.tooltip()
    
    # Verify tooltip contains expected information
    assert '=== ATTENTION LAYER ===' in tooltip, "Missing attention layer header"
    assert '=== MYELIN FUSED ATTENTION ===' not in tooltip, "Should not have Myelin header"
    
    print("✓ Test passed: Standard attention layer tooltip")


def test_fp8_quantization():
    """Test tooltip for FP8 quantized layer."""
    layer_dict = {
        'Name': 'fp8_layer',
        'LayerType': 'Myelin',
        'ParameterType': 'MatrixMultiply',
        'Origin': 'Myelin',
        'TacticName': 'hopper_fp8_gemm',
        'Inputs': [
            {
                'Name': 'input_tensor',
                'Dimensions': [1, 128, 768],
                'Format/Datatype': 'FP8 NCHW'
            }
        ],
        'Outputs': [
            {
                'Name': 'output_tensor',
                'Dimensions': [1, 128, 768],
                'Format/Datatype': 'FP8 NCHW'
            }
        ]
    }
    
    layer = create_test_layer(layer_dict)
    tooltip = layer.tooltip()
    
    # Verify tooltip contains expected information
    assert 'Quantization:' in tooltip, "Missing quantization information"
    assert 'FP8' in tooltip, "Missing FP8 precision information"
    
    print("✓ Test passed: FP8 quantization tooltip")


def run_all_tests():
    """Run all tooltip tests."""
    print("\n" + "="*60)
    print("Running Attention Fusion and Quantization Tooltip Tests")
    print("="*60 + "\n")
    
    tests = [
        test_myelin_fused_attention_tooltip,
        test_fused_mha_tooltip,
        test_quantized_attention_tooltip,
        test_explicit_quantization_layer,
        test_non_attention_myelin_layer,
        test_standard_attention_layer,
        test_fp8_quantization,
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            test()
            passed += 1
        except AssertionError as e:
            print(f"✗ Test failed: {test.__name__}")
            print(f"  Error: {e}")
            failed += 1
        except Exception as e:
            print(f"✗ Test error: {test.__name__}")
            print(f"  Error: {e}")
            failed += 1
    
    print("\n" + "="*60)
    print(f"Test Results: {passed} passed, {failed} failed")
    print("="*60 + "\n")
    
    return failed == 0


if __name__ == '__main__':
    success = run_all_tests()
    sys.exit(0 if success else 1)
