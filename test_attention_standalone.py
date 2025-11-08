#!/usr/bin/env python3
"""
Standalone test to verify the attention detection logic.
This doesn't require any dependencies.
"""


def detect_attention_info(raw_dict, precision):
    """Detect and extract attention-related information from layer metadata."""
    info = {}
    
    # Check if this is a Myelin or kgen fused layer
    layer_type = raw_dict.get('LayerType', '')
    param_type = raw_dict.get('ParameterType', '')
    
    if layer_type == 'Myelin' or param_type == 'Myelin' or layer_type == 'kgen':
        info['fusion_type'] = 'Myelin'
    
    # Check TacticName for FlashAttention or fused attention implementations
    tactic_name = raw_dict.get('TacticName', '')
    if tactic_name:
        tactic_lower = tactic_name.lower()
        if 'flash' in tactic_lower or 'fmha' in tactic_lower:
            info['attention_impl'] = 'FlashAttention'
        elif 'fused' in tactic_lower and 'attention' in tactic_lower:
            info['attention_impl'] = 'Fused Attention'
        elif 'attention' in tactic_lower or 'mha' in tactic_lower or 'qkv' in tactic_lower:
            info['attention_impl'] = 'Attention (optimized)'
    
    # Check for quantization information
    origin = raw_dict.get('Origin', '')
    if origin == 'QDQ':
        info['quantization'] = 'Explicit (QDQ)'
    
    # Check if layer uses INT8 or FP8 precision (implicit quantization)
    if precision in ['INT8', 'FP8', 'INT4', 'FP4']:
        if 'quantization' not in info:
            info['quantization'] = f'Implicit ({precision})'
    
    # Check metadata for additional quantization info
    metadata = raw_dict.get('Metadata', None)
    if metadata:
        metadata_str = str(metadata).lower()
        if 'quantiz' in metadata_str or 'int8' in metadata_str or 'fp8' in metadata_str:
            if 'quantization' not in info:
                info['quantization'] = 'Enabled (see metadata)'
    
    return info


def test_myelin_fusion():
    raw_dict = {'LayerType': 'Myelin', 'ParameterType': 'Myelin'}
    info = detect_attention_info(raw_dict, None)
    assert 'fusion_type' in info and info['fusion_type'] == 'Myelin'
    print("✓ Myelin fusion detection")


def test_kgen_fusion():
    raw_dict = {'LayerType': 'kgen'}
    info = detect_attention_info(raw_dict, None)
    assert 'fusion_type' in info and info['fusion_type'] == 'Myelin'
    print("✓ kgen fusion detection")


def test_flashattention():
    raw_dict = {'TacticName': 'ampere_fmha_v2_fp16_256_64_kernel_sm80'}
    info = detect_attention_info(raw_dict, None)
    assert 'attention_impl' in info and info['attention_impl'] == 'FlashAttention'
    print("✓ FlashAttention detection")


def test_fused_attention():
    raw_dict = {'TacticName': 'sm80_fused_attention_kernel'}
    info = detect_attention_info(raw_dict, None)
    assert 'attention_impl' in info and info['attention_impl'] == 'Fused Attention'
    print("✓ Fused attention detection")


def test_qkv_attention():
    raw_dict = {'TacticName': 'sm80_xmma_gemm_qkv_kernel'}
    info = detect_attention_info(raw_dict, None)
    assert 'attention_impl' in info and info['attention_impl'] == 'Attention (optimized)'
    print("✓ QKV attention detection")


def test_explicit_quantization():
    raw_dict = {'Origin': 'QDQ'}
    info = detect_attention_info(raw_dict, None)
    assert 'quantization' in info and info['quantization'] == 'Explicit (QDQ)'
    print("✓ Explicit (QDQ) quantization detection")


def test_implicit_int8():
    raw_dict = {}
    info = detect_attention_info(raw_dict, 'INT8')
    assert 'quantization' in info and 'Implicit' in info['quantization'] and 'INT8' in info['quantization']
    print("✓ Implicit INT8 quantization detection")


def test_implicit_fp8():
    raw_dict = {}
    info = detect_attention_info(raw_dict, 'FP8')
    assert 'quantization' in info and 'Implicit' in info['quantization'] and 'FP8' in info['quantization']
    print("✓ Implicit FP8 quantization detection")


def test_combined():
    raw_dict = {
        'LayerType': 'Myelin',
        'TacticName': 'hopper_flash_attention_fp8_kernel',
        'Origin': 'ONNX'
    }
    info = detect_attention_info(raw_dict, 'FP8')
    
    assert 'fusion_type' in info and info['fusion_type'] == 'Myelin'
    assert 'attention_impl' in info and info['attention_impl'] == 'FlashAttention'
    assert 'quantization' in info and 'FP8' in info['quantization']
    print("✓ Combined detection (Myelin + FlashAttention + FP8)")


def test_no_detection():
    raw_dict = {'LayerType': 'Convolution'}
    info = detect_attention_info(raw_dict, 'FP32')
    assert len(info) == 0
    print("✓ No false positives for regular layers")


if __name__ == '__main__':
    print("Testing attention detection logic...\n")
    
    test_myelin_fusion()
    test_kgen_fusion()
    test_flashattention()
    test_fused_attention()
    test_qkv_attention()
    test_explicit_quantization()
    test_implicit_int8()
    test_implicit_fp8()
    test_combined()
    test_no_detection()
    
    print("\n✅ All tests passed!")
    print("\nThis logic has been implemented in:")
    print("  tools/experimental/trt-engine-explorer/trex/layer.py")
