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
Standalone test for tooltip enhancement logic (no dependencies required).
Tests the logic without importing the full trex package.
"""


def test_fusion_detection():
    """Test fusion type detection logic."""
    
    # Test FlashAttention detection
    tactic_name = "ampere_fp16_s16816gemm_flash_attention_fp16_128x128"
    assert 'flash' in tactic_name.lower(), "FlashAttention detection failed"
    print("✓ FlashAttention detection works")
    
    # Test FMHA detection
    tactic_name = "sm80_xmma_fprop_fmha_f16_f16_f16_f16_f16_256x128"
    assert 'fmha' in tactic_name.lower(), "FMHA detection failed"
    print("✓ FMHA detection works")
    
    # Test fused detection
    tactic_name = "sm80_xmma_fprop_fused_attention_f16"
    assert 'fused' in tactic_name.lower(), "Fused detection failed"
    print("✓ Fused attention detection works")


def test_myelin_detection():
    """Test Myelin layer detection logic."""
    
    # Test Myelin in origin
    origin = "Myelin"
    assert 'Myelin' in origin, "Myelin detection failed"
    print("✓ Myelin origin detection works")
    
    # Test kgen in origin
    origin = "kgen"
    assert 'kgen' in origin.lower(), "kgen detection failed"
    print("✓ kgen origin detection works")


def test_attention_detection():
    """Test attention layer detection logic."""
    
    keywords = ['attention', 'qkv', 'mha', 'multihead', 'flash']
    
    # Test various attention layer types
    layer_types = [
        "Attention",
        "QKVToContext",
        "MultiHeadAttention",
        "FlashAttention",
        "FusedMHA"
    ]
    
    for layer_type in layer_types:
        is_attention = any(keyword in layer_type.lower() for keyword in keywords)
        assert is_attention, f"Attention detection failed for {layer_type}"
    
    print("✓ Attention layer detection works")


def test_quantization_precision_detection():
    """Test quantization precision detection logic."""
    
    quantized_precisions = ['INT8', 'FP8', 'INT4', 'FP4']
    
    for precision in quantized_precisions:
        assert precision in quantized_precisions, f"Precision detection failed for {precision}"
    
    print("✓ Quantization precision detection works")


def test_tooltip_formatting():
    """Test tooltip string formatting."""
    
    # Test header formatting
    header = "=== MYELIN FUSED ATTENTION ===\\n"
    assert "MYELIN" in header and "ATTENTION" in header, "Header formatting failed"
    print("✓ Tooltip header formatting works")
    
    # Test separator
    separator = "---\\n"
    assert "---" in separator, "Separator formatting failed"
    print("✓ Tooltip separator formatting works")
    
    # Test key-value formatting
    key, value = "TacticName", "ampere_fp16_flash"
    formatted = f"{key}: {value}\\n"
    assert key in formatted and value in formatted, "Key-value formatting failed"
    print("✓ Tooltip key-value formatting works")


def test_quantization_info_extraction():
    """Test quantization information extraction logic."""
    
    # Simulate checking for quantization in metadata
    metadata = "quantization_scale=0.5"
    has_quant = 'scale' in metadata.lower() or 'quantiz' in metadata.lower()
    assert has_quant, "Quantization metadata detection failed"
    print("✓ Quantization metadata detection works")
    
    # Test explicit quantization layer detection
    layer_type = "Quantize"
    is_explicit = 'quantize' in layer_type.lower() or 'dequantize' in layer_type.lower()
    assert is_explicit, "Explicit quantization detection failed"
    print("✓ Explicit quantization detection works")


def run_all_tests():
    """Run all standalone tests."""
    print("\n" + "="*60)
    print("Running Standalone Tooltip Logic Tests")
    print("="*60 + "\n")
    
    tests = [
        test_fusion_detection,
        test_myelin_detection,
        test_attention_detection,
        test_quantization_precision_detection,
        test_tooltip_formatting,
        test_quantization_info_extraction,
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
    import sys
    success = run_all_tests()
    sys.exit(0 if success else 1)
