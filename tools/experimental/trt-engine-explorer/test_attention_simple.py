#!/usr/bin/env python3
"""
Simplified test for attention detection that doesn't require pandas or other dependencies.
Tests the core _detect_attention_info() logic directly.
"""

import sys


# Minimal Layer class implementation for testing
class SimpleLayer:
    def __init__(self, raw_dict):
        self.raw_dict = raw_dict
        self.name = raw_dict.get('Name', 'unknown')
        self.type = raw_dict.get('ParameterType', raw_dict.get('LayerType', 'unknown'))
        self.metadata = raw_dict.get('Metadata', None)
        
        # Determine precision from inputs
        self.precision = None
        inputs = raw_dict.get('Inputs', [])
        if inputs and len(inputs) > 0:
            format_str = inputs[0].get('Format/Datatype', '')
            if 'Int8' in format_str or 'INT8' in format_str:
                self.precision = 'INT8'
            elif 'FP8' in format_str:
                self.precision = 'FP8'
            elif 'FP16' in format_str or 'Half' in format_str:
                self.precision = 'FP16'
            elif 'FP32' in format_str or 'Float' in format_str:
                self.precision = 'FP32'
            elif 'Int4' in format_str or 'INT4' in format_str:
                self.precision = 'INT4'
            elif 'FP4' in format_str:
                self.precision = 'FP4'
    
    def _detect_attention_info(self):
        """Detect and extract attention-related information from layer metadata."""
        info = {}
        
        # Check if this is a Myelin or kgen fused layer
        layer_type = self.raw_dict.get('LayerType', '')
        param_type = self.raw_dict.get('ParameterType', '')
        
        if layer_type == 'Myelin' or param_type == 'Myelin' or layer_type == 'kgen':
            info['fusion_type'] = 'Myelin'
        
        # Check TacticName for FlashAttention or fused attention implementations
        tactic_name = self.raw_dict.get('TacticName', '')
        if tactic_name:
            tactic_lower = tactic_name.lower()
            if 'flash' in tactic_lower or 'fmha' in tactic_lower:
                info['attention_impl'] = 'FlashAttention'
            elif 'fused' in tactic_lower and 'attention' in tactic_lower:
                info['attention_impl'] = 'Fused Attention'
            elif 'attention' in tactic_lower or 'mha' in tactic_lower or 'qkv' in tactic_lower:
                info['attention_impl'] = 'Attention (optimized)'
        
        # Check for quantization information
        origin = self.raw_dict.get('Origin', '')
        if origin == 'QDQ':
            info['quantization'] = 'Explicit (QDQ)'
        
        # Check if layer uses INT8 or FP8 precision (implicit quantization)
        if self.precision in ['INT8', 'FP8', 'INT4', 'FP4']:
            if 'quantization' not in info:
                info['quantization'] = f'Implicit ({self.precision})'
        
        # Check metadata for additional quantization info
        if self.metadata:
            metadata_str = str(self.metadata).lower()
            if 'quantiz' in metadata_str or 'int8' in metadata_str or 'fp8' in metadata_str:
                if 'quantization' not in info:
                    info['quantization'] = 'Enabled (see metadata)'
        
        return info


def test_myelin_fusion():
    print("Test 1: Myelin fusion detection")
    layer = SimpleLayer({
        'Name': 'myelin_layer',
        'LayerType': 'Myelin',
        'Inputs': [],
        'Outputs': []
    })
    info = layer._detect_attention_info()
    assert 'fusion_type' in info and info['fusion_type'] == 'Myelin'
    print("  ✓ Myelin fusion detected correctly")


def test_flashattention():
    print("\nTest 2: FlashAttention detection")
    layer = SimpleLayer({
        'Name': 'attention_layer',
        'LayerType': 'Convolution',
        'TacticName': 'ampere_flash_attention_fp16_kernel',
        'Inputs': [],
        'Outputs': []
    })
    info = layer._detect_attention_info()
    assert 'attention_impl' in info and info['attention_impl'] == 'FlashAttention'
    print("  ✓ FlashAttention detected correctly")


def test_fmha():
    print("\nTest 3: FMHA detection")
    layer = SimpleLayer({
        'Name': 'fmha_layer',
        'LayerType': 'Convolution',
        'TacticName': 'ampere_fmha_v2_fp16_256_64_kernel_sm80',
        'Inputs': [],
        'Outputs': []
    })
    info = layer._detect_attention_info()
    assert 'attention_impl' in info and info['attention_impl'] == 'FlashAttention'
    print("  ✓ FMHA detected as FlashAttention")


def test_explicit_quantization():
    print("\nTest 4: Explicit QDQ quantization")
    layer = SimpleLayer({
        'Name': 'qdq_layer',
        'LayerType': 'Convolution',
        'Origin': 'QDQ',
        'Inputs': [],
        'Outputs': []
    })
    info = layer._detect_attention_info()
    assert 'quantization' in info and info['quantization'] == 'Explicit (QDQ)'
    print("  ✓ Explicit QDQ quantization detected")


def test_implicit_int8():
    print("\nTest 5: Implicit INT8 quantization")
    layer = SimpleLayer({
        'Name': 'int8_layer',
        'LayerType': 'Convolution',
        'Inputs': [{'Name': 'input', 'Format/Datatype': 'Int8 NCHW'}],
        'Outputs': []
    })
    info = layer._detect_attention_info()
    assert 'quantization' in info and 'INT8' in info['quantization']
    print("  ✓ Implicit INT8 quantization detected")


def test_implicit_fp8():
    print("\nTest 6: Implicit FP8 quantization")
    layer = SimpleLayer({
        'Name': 'fp8_layer',
        'LayerType': 'Convolution',
        'Inputs': [{'Name': 'input', 'Format/Datatype': 'FP8 NCHW'}],
        'Outputs': []
    })
    info = layer._detect_attention_info()
    assert 'quantization' in info and 'FP8' in info['quantization']
    print("  ✓ Implicit FP8 quantization detected")


def test_combined():
    print("\nTest 7: Combined detection (Myelin + FlashAttention + FP8)")
    layer = SimpleLayer({
        'Name': 'fused_layer',
        'LayerType': 'Myelin',
        'TacticName': 'ampere_fmha_v2_fp16_256_64_kernel_sm80',
        'Inputs': [{'Name': 'input', 'Format/Datatype': 'FP8 NCHW'}],
        'Outputs': []
    })
    info = layer._detect_attention_info()
    assert 'fusion_type' in info
    assert 'attention_impl' in info
    assert 'quantization' in info
    print(f"  ✓ All features detected:")
    print(f"    - Fusion: {info['fusion_type']}")
    print(f"    - Implementation: {info['attention_impl']}")
    print(f"    - Quantization: {info['quantization']}")


def test_no_false_positives():
    print("\nTest 8: No false positives for regular layers")
    layer = SimpleLayer({
        'Name': 'regular_conv',
        'LayerType': 'Convolution',
        'TacticName': 'sm80_xmma_fprop_implicit_gemm_f16f16',
        'Inputs': [{'Name': 'input', 'Format/Datatype': 'FP16 NCHW'}],
        'Outputs': []
    })
    info = layer._detect_attention_info()
    assert 'fusion_type' not in info
    assert 'attention_impl' not in info
    assert 'quantization' not in info
    print("  ✓ No false positives for regular layers")


def main():
    print("=" * 60)
    print("Testing Attention Fusion and Quantization Detection")
    print("=" * 60)
    
    try:
        test_myelin_fusion()
        test_flashattention()
        test_fmha()
        test_explicit_quantization()
        test_implicit_int8()
        test_implicit_fp8()
        test_combined()
        test_no_false_positives()
        
        print("\n" + "=" * 60)
        print("✓ All tests passed!")
        print("=" * 60)
        return 0
    except AssertionError as e:
        print(f"\n✗ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    except Exception as e:
        print(f"\n✗ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
