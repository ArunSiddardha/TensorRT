#!/usr/bin/env python3
"""
Comprehensive test for Conv2D when stride == kernel_size
Tests various combinations to identify the pattern of the bug
"""

import torch
import numpy as np
import sys

def test_conv_stride_equal_kernel(kernel_size, input_size, num_channels=3, num_filters=64):
    """
    Test Conv2D with stride == kernel_size
    
    Args:
        kernel_size: tuple (kH, kW)
        input_size: tuple (H, W)
        num_channels: number of input channels
        num_filters: number of output filters
    """
    print(f"\n{'='*80}")
    print(f"Testing: kernel_size={kernel_size}, stride={kernel_size}, input_size={input_size}")
    print(f"         channels={num_channels}, filters={num_filters}")
    print(f"{'='*80}")
    
    # Calculate expected output size
    kH, kW = kernel_size
    H, W = input_size
    expected_H = (H - kH) // kH + 1
    expected_W = (W - kW) // kW + 1
    print(f"Expected output size: ({expected_H}, {expected_W})")
    
    # Create model
    model = torch.nn.Conv2d(
        num_channels, num_filters, 
        kernel_size=kernel_size, 
        stride=kernel_size,
        padding=0,
        bias=True
    ).eval()
    
    # Create input
    input_tensor = torch.randn(1, num_channels, H, W)
    
    # Run PyTorch inference
    with torch.no_grad():
        pytorch_output = model(input_tensor)
    
    print(f"PyTorch output shape: {pytorch_output.shape}")
    print(f"PyTorch output stats: min={pytorch_output.min():.4f}, max={pytorch_output.max():.4f}, mean={pytorch_output.mean():.4f}")
    
    # Export to ONNX
    onnx_path = f"test_conv_k{kH}x{kW}_s{kH}x{kW}.onnx"
    torch.onnx.export(
        model, input_tensor, onnx_path,
        input_names=['input'],
        output_names=['output'],
        opset_version=11
    )
    print(f"Exported to {onnx_path}")
    
    # Try to run with ONNX Runtime
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        onnx_output = sess.run(['output'], {'input': input_tensor.numpy()})[0]
        onnx_output_tensor = torch.from_numpy(onnx_output)
        
        print(f"ONNX Runtime output shape: {onnx_output_tensor.shape}")
        print(f"ONNX Runtime output stats: min={onnx_output_tensor.min():.4f}, max={onnx_output_tensor.max():.4f}, mean={onnx_output_tensor.mean():.4f}")
        
        # Compare
        diff = (pytorch_output - onnx_output_tensor).abs()
        max_diff = diff.max().item()
        mean_diff = diff.mean().item()
        
        print(f"\nDifference: max={max_diff:.6f}, mean={mean_diff:.6f}")
        
        if max_diff < 1e-5:
            print("✓ PASS: PyTorch and ONNX Runtime match")
            return True
        else:
            print("✗ FAIL: PyTorch and ONNX Runtime differ")
            return False
            
    except ImportError:
        print("ONNX Runtime not available, skipping comparison")
        return None
    except Exception as e:
        print(f"Error during ONNX Runtime inference: {e}")
        return False

def main():
    """Run comprehensive tests"""
    print("="*80)
    print("Comprehensive Conv2D Test: stride == kernel_size")
    print("="*80)
    
    test_cases = [
        # (kernel_size, input_size)
        ((14, 14), (1008, 1008)),  # Original issue
        ((14, 14), (280, 280)),     # Smaller input
        ((14, 14), (140, 140)),     # Even smaller
        ((7, 7), (224, 224)),       # Common case
        ((8, 8), (256, 256)),       # Power of 2
        ((16, 16), (512, 512)),     # Larger kernel
        ((3, 3), (96, 96)),         # Small kernel
        ((4, 4), (128, 128)),       # Small kernel, power of 2
    ]
    
    results = []
    for kernel_size, input_size in test_cases:
        result = test_conv_stride_equal_kernel(kernel_size, input_size)
        results.append((kernel_size, input_size, result))
    
    # Summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    
    for kernel_size, input_size, result in results:
        status = "✓ PASS" if result else ("✗ FAIL" if result is False else "⊘ SKIP")
        print(f"{status}: kernel={kernel_size}, input={input_size}")
    
    # Check if any failed
    failed = [r for r in results if r[2] is False]
    if failed:
        print(f"\n{len(failed)} test(s) failed")
        return 1
    else:
        print("\nAll tests passed or skipped")
        return 0

if __name__ == "__main__":
    sys.exit(main())
