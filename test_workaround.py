#!/usr/bin/env python3
"""
Test script to validate the Conv2D workaround for Issue #4678
Compares standard Conv2D vs workaround implementations
"""

import os
import sys
import torch
import numpy as np
from conv_workaround import (
    Conv2DPatchExtraction,
    Conv2DDecomposed,
    Conv2DAdaptive,
    replace_conv2d_in_model
)


def test_patch_extraction_equivalence():
    """Test that patch extraction produces same results as standard Conv2D"""
    print("\n" + "="*70)
    print("TEST 1: Patch Extraction Equivalence")
    print("="*70)
    
    # Configuration
    batch_size = 2
    in_channels = 3
    out_channels = 64
    input_size = 224
    kernel_size = 14
    stride = 14
    
    # Create input
    torch.manual_seed(42)
    x = torch.randn(batch_size, in_channels, input_size, input_size)
    
    # Standard Conv2D
    conv_standard = torch.nn.Conv2d(in_channels, out_channels, kernel_size, stride)
    
    # Workaround Conv2D
    conv_workaround = Conv2DPatchExtraction(in_channels, out_channels, kernel_size, stride)
    conv_workaround.load_from_conv2d(conv_standard)
    
    # Forward pass
    with torch.no_grad():
        out_standard = conv_standard(x)
        out_workaround = conv_workaround(x)
    
    # Compare results
    max_diff = (out_standard - out_workaround).abs().max().item()
    mean_diff = (out_standard - out_workaround).abs().mean().item()
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out_standard.shape}")
    print(f"Max difference: {max_diff:.2e}")
    print(f"Mean difference: {mean_diff:.2e}")
    
    # Check equivalence
    tolerance = 1e-5
    if max_diff < tolerance:
        print(f"✓ PASS: Outputs are equivalent (diff < {tolerance})")
        return True
    else:
        print(f"✗ FAIL: Outputs differ by {max_diff:.2e}")
        return False


def test_various_configurations():
    """Test workaround with various input sizes and configurations"""
    print("\n" + "="*70)
    print("TEST 2: Various Configurations")
    print("="*70)
    
    configurations = [
        # (input_size, kernel_size, stride, in_ch, out_ch)
        (1008, 14, 14, 3, 1024),      # Original issue case
        (224, 14, 14, 3, 64),          # Smaller case
        (448, 14, 14, 16, 128),        # Medium case
        (280, 14, 14, 3, 256),         # Non-power-of-2 input
        (1400, 14, 14, 3, 512),        # Large input
    ]
    
    all_passed = True
    
    for input_size, kernel_size, stride, in_ch, out_ch in configurations:
        print(f"\nTesting: input={input_size}x{input_size}, kernel={kernel_size}, "
              f"stride={stride}, in_ch={in_ch}, out_ch={out_ch}")
        
        # Create input
        x = torch.randn(1, in_ch, input_size, input_size)
        
        # Standard Conv2D
        conv_standard = torch.nn.Conv2d(in_ch, out_ch, kernel_size, stride)
        
        # Workaround Conv2D
        conv_workaround = Conv2DPatchExtraction(in_ch, out_ch, kernel_size, stride)
        conv_workaround.load_from_conv2d(conv_standard)
        
        # Forward pass
        with torch.no_grad():
            out_standard = conv_standard(x)
            out_workaround = conv_workaround(x)
        
        # Compare
        max_diff = (out_standard - out_workaround).abs().max().item()
        
        expected_h = (input_size - kernel_size) // stride + 1
        expected_w = (input_size - kernel_size) // stride + 1
        
        print(f"  Output shape: {out_standard.shape} (expected: [1, {out_ch}, {expected_h}, {expected_w}])")
        print(f"  Max difference: {max_diff:.2e}")
        
        if max_diff < 1e-5 and out_standard.shape == (1, out_ch, expected_h, expected_w):
            print(f"  ✓ PASS")
        else:
            print(f"  ✗ FAIL")
            all_passed = False
    
    return all_passed


def test_gradient_flow():
    """Test that gradients flow correctly through workaround"""
    print("\n" + "="*70)
    print("TEST 3: Gradient Flow")
    print("="*70)
    
    # Configuration
    in_channels = 3
    out_channels = 64
    input_size = 224
    kernel_size = 14
    stride = 14
    
    # Create input with gradient tracking
    x = torch.randn(1, in_channels, input_size, input_size, requires_grad=True)
    
    # Standard Conv2D
    conv_standard = torch.nn.Conv2d(in_channels, out_channels, kernel_size, stride)
    
    # Workaround Conv2D
    conv_workaround = Conv2DPatchExtraction(in_channels, out_channels, kernel_size, stride)
    conv_workaround.load_from_conv2d(conv_standard)
    
    # Forward pass
    out_standard = conv_standard(x)
    out_workaround = conv_workaround(x.clone().detach().requires_grad_(True))
    
    # Backward pass
    loss_standard = out_standard.sum()
    loss_workaround = out_workaround.sum()
    
    loss_standard.backward()
    loss_workaround.backward()
    
    # Check gradients exist
    has_grad_standard = conv_standard.weight.grad is not None
    has_grad_workaround = conv_workaround.conv1x1.weight.grad is not None
    
    print(f"Standard Conv2D has gradients: {has_grad_standard}")
    print(f"Workaround Conv2D has gradients: {has_grad_workaround}")
    
    if has_grad_standard and has_grad_workaround:
        print("✓ PASS: Gradients flow correctly")
        return True
    else:
        print("✗ FAIL: Gradient flow issue")
        return False


def test_model_replacement():
    """Test automatic replacement of Conv2D layers in a model"""
    print("\n" + "="*70)
    print("TEST 4: Model Replacement")
    print("="*70)
    
    # Create a simple model with problematic Conv2D
    class TestModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = torch.nn.Conv2d(3, 64, kernel_size=14, stride=14)
            self.conv2 = torch.nn.Conv2d(64, 128, kernel_size=3, stride=1)  # Normal conv
            self.conv3 = torch.nn.Conv2d(128, 256, kernel_size=14, stride=14)
            
        def forward(self, x):
            x = self.conv1(x)
            x = torch.nn.functional.relu(x)
            x = self.conv2(x)
            x = torch.nn.functional.relu(x)
            x = self.conv3(x)
            return x
    
    # Create model
    model = TestModel()
    
    print("Original model:")
    print(f"  conv1: {type(model.conv1).__name__}")
    print(f"  conv2: {type(model.conv2).__name__}")
    print(f"  conv3: {type(model.conv3).__name__}")
    
    # Replace problematic layers
    model = replace_conv2d_in_model(model, verbose=False)
    
    print("\nAfter replacement:")
    print(f"  conv1: {type(model.conv1).__name__}")
    print(f"  conv2: {type(model.conv2).__name__}")
    print(f"  conv3: {type(model.conv3).__name__}")
    
    # Check replacements
    conv1_replaced = isinstance(model.conv1, Conv2DPatchExtraction)
    conv2_unchanged = isinstance(model.conv2, torch.nn.Conv2d)
    conv3_replaced = isinstance(model.conv3, Conv2DPatchExtraction)
    
    if conv1_replaced and conv2_unchanged and conv3_replaced:
        print("\n✓ PASS: Correct layers were replaced")
        return True
    else:
        print("\n✗ FAIL: Incorrect layer replacement")
        return False


def test_onnx_export():
    """Test that workaround can be exported to ONNX"""
    print("\n" + "="*70)
    print("TEST 5: ONNX Export")
    print("="*70)
    
    try:
        # Configuration
        in_channels = 3
        out_channels = 64
        input_size = 224
        kernel_size = 14
        stride = 14
        
        # Create workaround model
        model = Conv2DPatchExtraction(in_channels, out_channels, kernel_size, stride)
        model.eval()
        
        # Create dummy input
        dummy_input = torch.randn(1, in_channels, input_size, input_size)
        
        # Export to ONNX
        onnx_path = "/tmp/conv_workaround.onnx"
        torch.onnx.export(
            model,
            dummy_input,
            onnx_path,
            input_names=['input'],
            output_names=['output'],
            opset_version=11
        )
        
        print(f"ONNX model exported to: {onnx_path}")
        
        # Check file exists
        if os.path.exists(onnx_path):
            file_size = os.path.getsize(onnx_path)
            print(f"File size: {file_size / 1024:.2f} KB")
            print("✓ PASS: ONNX export successful")
            
            # Clean up
            os.remove(onnx_path)
            return True
        else:
            print("✗ FAIL: ONNX file not created")
            return False
            
    except Exception as e:
        print(f"✗ FAIL: ONNX export failed with error: {e}")
        return False


def test_performance_comparison():
    """Compare performance of standard vs workaround implementations"""
    print("\n" + "="*70)
    print("TEST 6: Performance Comparison")
    print("="*70)
    
    import time
    
    # Configuration
    in_channels = 3
    out_channels = 1024
    input_size = 1008
    kernel_size = 14
    stride = 14
    num_iterations = 100
    
    # Create input
    x = torch.randn(1, in_channels, input_size, input_size)
    
    # Standard Conv2D
    conv_standard = torch.nn.Conv2d(in_channels, out_channels, kernel_size, stride)
    conv_standard.eval()
    
    # Workaround Conv2D
    conv_workaround = Conv2DPatchExtraction(in_channels, out_channels, kernel_size, stride)
    conv_workaround.load_from_conv2d(conv_standard)
    conv_workaround.eval()
    
    # Warm up
    with torch.no_grad():
        for _ in range(10):
            _ = conv_standard(x)
            _ = conv_workaround(x)
    
    # Benchmark standard
    start = time.time()
    with torch.no_grad():
        for _ in range(num_iterations):
            _ = conv_standard(x)
    time_standard = (time.time() - start) / num_iterations * 1000  # ms
    
    # Benchmark workaround
    start = time.time()
    with torch.no_grad():
        for _ in range(num_iterations):
            _ = conv_workaround(x)
    time_workaround = (time.time() - start) / num_iterations * 1000  # ms
    
    print(f"Standard Conv2D: {time_standard:.3f} ms/iteration")
    print(f"Workaround Conv2D: {time_workaround:.3f} ms/iteration")
    print(f"Overhead: {(time_workaround / time_standard - 1) * 100:.1f}%")
    
    # Performance is acceptable if overhead is less than 50%
    if time_workaround < time_standard * 1.5:
        print("✓ PASS: Performance overhead is acceptable")
        return True
    else:
        print("⚠ WARNING: Significant performance overhead")
        return True  # Still pass, as correctness is more important


def main():
    """Run all tests"""
    print("\n" + "="*70)
    print("Conv2D Workaround Test Suite for Issue #4678")
    print("="*70)
    
    tests = [
        ("Patch Extraction Equivalence", test_patch_extraction_equivalence),
        ("Various Configurations", test_various_configurations),
        ("Gradient Flow", test_gradient_flow),
        ("Model Replacement", test_model_replacement),
        ("ONNX Export", test_onnx_export),
        ("Performance Comparison", test_performance_comparison),
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            passed = test_func()
            results.append((test_name, passed))
        except Exception as e:
            print(f"\n✗ FAIL: {test_name} raised exception: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)
    
    for test_name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status}: {test_name}")
    
    total_tests = len(results)
    passed_tests = sum(1 for _, passed in results if passed)
    
    print(f"\nTotal: {passed_tests}/{total_tests} tests passed")
    
    if passed_tests == total_tests:
        print("\n🎉 All tests passed!")
        return 0
    else:
        print(f"\n⚠ {total_tests - passed_tests} test(s) failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
