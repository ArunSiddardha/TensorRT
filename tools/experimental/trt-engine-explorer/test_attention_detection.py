#!/usr/bin/env python3
"""
Test script for attention fusion and quantization detection in trex tooltips.

This script tests the enhanced Layer.tooltip() functionality that detects:
- Myelin fusion
- FlashAttention implementations
- Quantization modes (explicit and implicit)
"""

import sys
sys.path.insert(0, '.')

from trex.layer import Layer


def test_myelin_fusion_detection():
    """Test detection of Myelin-fused layers."""
    print("Testing Myelin fusion detection...")
    
    # Test case 1: LayerType is Myelin
    raw_dict = {
        'Name': 'myelin_layer_1',
        'LayerType': 'Myelin',
        'ParameterType': 'Convolution',
        'Inputs': [],
        'Outputs': []
    }
    layer = Layer(raw_dict)
    info = layer._detect_attention_info()
    assert 'fusion_type' in info, "Failed to detect Myelin fusion from LayerType"
    assert info['fusion_type'] == 'Myelin', f"Expected 'Myelin', got {info['fusion_type']}"
    print("✓ Myelin LayerType detection works")
    
    # Test case 2: LayerType is kgen
    raw_dict['LayerType'] = 'kgen'
    layer = Layer(raw_dict)
    info = layer._detect_attention_info()
    assert 'fusion_type' in info, "Failed to detect kgen fusion"
    print("✓ kgen LayerType detection works")
    
    # Test case 3: ParameterType is Myelin
    raw_dict = {
        'Name': 'myelin_layer_2',
        'LayerType': 'Convolution',
        'ParameterType': 'Myelin',
        'Inputs': [],
        'Outputs': []
    }
    layer = Layer(raw_dict)
    info = layer._detect_attention_info()
    assert 'fusion_type' in info, "Failed to detect Myelin fusion from ParameterType"
    print("✓ Myelin ParameterType detection works")


def test_flashattention_detection():
    """Test detection of FlashAttention implementations."""
    print("\nTesting FlashAttention detection...")
    
    # Test case 1: FlashAttention in tactic name
    raw_dict = {
        'Name': 'attention_layer',
        'LayerType': 'Convolution',
        'ParameterType': 'Convolution',
        'TacticName': 'ampere_flash_attention_fp16_kernel',
        'Inputs': [],
        'Outputs': []
    }
    layer = Layer(raw_dict)
    info = layer._detect_attention_info()
    assert 'attention_impl' in info, "Failed to detect FlashAttention"
    assert info['attention_impl'] == 'FlashAttention', f"Expected 'FlashAttention', got {info['attention_impl']}"
    print("✓ FlashAttention detection works")
    
    # Test case 2: FMHA (Fused Multi-Head Attention)
    raw_dict['TacticName'] = 'ampere_fmha_v2_fp16_256_64_kernel_sm80'
    layer = Layer(raw_dict)
    info = layer._detect_attention_info()
    assert 'attention_impl' in info, "Failed to detect FMHA"
    assert info['attention_impl'] == 'FlashAttention', "FMHA should be detected as FlashAttention"
    print("✓ FMHA detection works")
    
    # Test case 3: Fused attention
    raw_dict['TacticName'] = 'fused_multihead_attention_kernel'
    layer = Layer(raw_dict)
    info = layer._detect_attention_info()
    assert 'attention_impl' in info, "Failed to detect fused attention"
    assert info['attention_impl'] == 'Fused Attention', f"Expected 'Fused Attention', got {info['attention_impl']}"
    print("✓ Fused attention detection works")
    
    # Test case 4: Generic attention optimization
    raw_dict['TacticName'] = 'qkv_to_context_plugin'
    layer = Layer(raw_dict)
    info = layer._detect_attention_info()
    assert 'attention_impl' in info, "Failed to detect QKV attention"
    assert info['attention_impl'] == 'Attention (optimized)', f"Expected 'Attention (optimized)', got {info['attention_impl']}"
    print("✓ Generic attention detection works")


def test_quantization_detection():
    """Test detection of quantization modes."""
    print("\nTesting quantization detection...")
    
    # Test case 1: Explicit QDQ quantization
    raw_dict = {
        'Name': 'quantized_layer',
        'LayerType': 'Convolution',
        'ParameterType': 'Convolution',
        'Origin': 'QDQ',
        'Inputs': [],
        'Outputs': []
    }
    layer = Layer(raw_dict)
    info = layer._detect_attention_info()
    assert 'quantization' in info, "Failed to detect QDQ quantization"
    assert info['quantization'] == 'Explicit (QDQ)', f"Expected 'Explicit (QDQ)', got {info['quantization']}"
    print("✓ Explicit QDQ quantization detection works")
    
    # Test case 2: Implicit INT8 quantization
    raw_dict = {
        'Name': 'int8_layer',
        'LayerType': 'Convolution',
        'ParameterType': 'Convolution',
        'Inputs': [{'Name': 'input', 'Dimensions': [1, 3, 224, 224], 'Format/Datatype': 'Int8 NCHW'}],
        'Outputs': [{'Name': 'output', 'Dimensions': [1, 64, 112, 112], 'Format/Datatype': 'Int8 NCHW'}]
    }
    layer = Layer(raw_dict)
    info = layer._detect_attention_info()
    assert 'quantization' in info, "Failed to detect implicit INT8 quantization"
    assert 'INT8' in info['quantization'], f"Expected INT8 in quantization info, got {info['quantization']}"
    print("✓ Implicit INT8 quantization detection works")
    
    # Test case 3: Implicit FP8 quantization
    raw_dict['Inputs'] = [{'Name': 'input', 'Dimensions': [1, 3, 224, 224], 'Format/Datatype': 'FP8 NCHW'}]
    raw_dict['Outputs'] = [{'Name': 'output', 'Dimensions': [1, 64, 112, 112], 'Format/Datatype': 'FP8 NCHW'}]
    layer = Layer(raw_dict)
    info = layer._detect_attention_info()
    assert 'quantization' in info, "Failed to detect implicit FP8 quantization"
    assert 'FP8' in info['quantization'], f"Expected FP8 in quantization info, got {info['quantization']}"
    print("✓ Implicit FP8 quantization detection works")


def test_combined_detection():
    """Test detection of multiple features together."""
    print("\nTesting combined feature detection...")
    
    raw_dict = {
        'Name': 'fused_attention_layer',
        'LayerType': 'Myelin',
        'ParameterType': 'Myelin',
        'TacticName': 'ampere_fmha_v2_fp16_256_64_kernel_sm80',
        'Origin': 'ONNX',
        'Inputs': [{'Name': 'input', 'Dimensions': [1, 12, 512, 64], 'Format/Datatype': 'FP8 NCHW'}],
        'Outputs': [{'Name': 'output', 'Dimensions': [1, 12, 512, 64], 'Format/Datatype': 'FP8 NCHW'}]
    }
    layer = Layer(raw_dict)
    info = layer._detect_attention_info()
    
    assert 'fusion_type' in info, "Failed to detect Myelin fusion in combined test"
    assert 'attention_impl' in info, "Failed to detect FlashAttention in combined test"
    assert 'quantization' in info, "Failed to detect quantization in combined test"
    
    print("✓ Combined detection works")
    print(f"  - Fusion: {info['fusion_type']}")
    print(f"  - Implementation: {info['attention_impl']}")
    print(f"  - Quantization: {info['quantization']}")


def test_tooltip_formatting():
    """Test that tooltip output is properly formatted."""
    print("\nTesting tooltip formatting...")
    
    raw_dict = {
        'Name': 'test_layer',
        'LayerType': 'Myelin',
        'ParameterType': 'Myelin',
        'TacticName': 'ampere_flash_attention_fp16_kernel',
        'Origin': 'QDQ',
        'Inputs': [],
        'Outputs': []
    }
    layer = Layer(raw_dict)
    tooltip = layer.tooltip()
    
    assert '=== ATTENTION/FUSION INFO ===' in tooltip, "Tooltip missing header"
    assert 'Fusion: Myelin' in tooltip, "Tooltip missing fusion info"
    assert 'Implementation: FlashAttention' in tooltip, "Tooltip missing implementation info"
    assert 'Quantization: Explicit (QDQ)' in tooltip, "Tooltip missing quantization info"
    assert '=============================' in tooltip, "Tooltip missing separator"
    
    print("✓ Tooltip formatting is correct")
    print("\nSample tooltip output:")
    print("-" * 50)
    print(tooltip.replace('\\n', '\n'))
    print("-" * 50)


def test_no_false_positives():
    """Test that regular layers don't trigger false detections."""
    print("\nTesting for false positives...")
    
    raw_dict = {
        'Name': 'regular_conv',
        'LayerType': 'Convolution',
        'ParameterType': 'Convolution',
        'TacticName': 'sm80_xmma_fprop_implicit_gemm_f16f16',
        'Inputs': [{'Name': 'input', 'Dimensions': [1, 3, 224, 224], 'Format/Datatype': 'FP16 NCHW'}],
        'Outputs': [{'Name': 'output', 'Dimensions': [1, 64, 112, 112], 'Format/Datatype': 'FP16 NCHW'}]
    }
    layer = Layer(raw_dict)
    info = layer._detect_attention_info()
    
    assert 'fusion_type' not in info, "False positive: detected fusion where none exists"
    assert 'attention_impl' not in info, "False positive: detected attention where none exists"
    assert 'quantization' not in info, "False positive: detected quantization where none exists"
    
    tooltip = layer.tooltip()
    assert '=== ATTENTION/FUSION INFO ===' not in tooltip, "Tooltip should not have attention section for regular layers"
    
    print("✓ No false positives detected")


def main():
    """Run all tests."""
    print("=" * 60)
    print("Testing Attention Fusion and Quantization Detection")
    print("=" * 60)
    
    try:
        test_myelin_fusion_detection()
        test_flashattention_detection()
        test_quantization_detection()
        test_combined_detection()
        test_tooltip_formatting()
        test_no_false_positives()
        
        print("\n" + "=" * 60)
        print("✓ All tests passed!")
        print("=" * 60)
        return 0
    except AssertionError as e:
        print(f"\n✗ Test failed: {e}")
        return 1
    except Exception as e:
        print(f"\n✗ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
