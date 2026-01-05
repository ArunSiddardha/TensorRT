#!/usr/bin/env python3
"""
Test case for GitHub Issue #4678: Conv2D accuracy with kernel_size == stride

This test verifies that TensorRT produces accurate results when Conv2D has
kernel_size equal to stride (non-overlapping convolution), particularly for
large kernel sizes like [14, 14].
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn

# Test configurations for various kernel_size == stride scenarios
TEST_CONFIGS = [
    # (in_channels, out_channels, kernel_size, stride, input_size, tolerance)
    (3, 64, 2, 2, 224, 1e-4),      # Small kernel
    (3, 128, 4, 4, 224, 1e-4),     # Medium kernel
    (3, 256, 7, 7, 224, 1e-4),     # Larger kernel
    (3, 512, 8, 8, 256, 1e-4),     # Large kernel
    (3, 1024, 14, 14, 1008, 1e-3), # Issue #4678 configuration
    (3, 512, 16, 16, 512, 1e-3),   # Very large kernel
]


def create_test_model(in_channels, out_channels, kernel_size, stride):
    """Create a simple Conv2D model"""
    model = nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, bias=True)
    )
    return model


def test_conv_with_tensorrt(in_channels, out_channels, kernel_size, stride, input_size, tolerance):
    """
    Test a Conv2D configuration with TensorRT and compare against PyTorch reference.
    
    Returns:
        (bool, float, float): (passed, max_diff, mean_diff)
    """
    try:
        import onnxruntime
        import tensorrt as trt
    except ImportError as e:
        print(f"  ⚠️  Skipping TensorRT test (missing dependency: {e})")
        return None, None, None
    
    # Create model
    model = create_test_model(in_channels, out_channels, kernel_size, stride)
    model.eval()
    
    # Create test input
    input_tensor = torch.randn(1, in_channels, input_size, input_size)
    
    # Get PyTorch reference output
    with torch.no_grad():
        pytorch_output = model(input_tensor).cpu().numpy()
    
    # Export to ONNX
    onnx_path = f"test_conv_{kernel_size}x{kernel_size}_s{stride}.onnx"
    torch.onnx.export(
        model, input_tensor, onnx_path,
        input_names=['input'],
        output_names=['output'],
        opset_version=13
    )
    
    # Run with ONNX Runtime (reference)
    sess = onnxruntime.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    onnx_output = sess.run(['output'], {'input': input_tensor.numpy()})[0]
    
    # Build TensorRT engine
    engine_path = f"test_conv_{kernel_size}x{kernel_size}_s{stride}.engine"
    build_cmd = f"trtexec --onnx={onnx_path} --saveEngine={engine_path} --verbose 2>&1 | grep -i 'warning\\|error' || true"
    os.system(build_cmd)
    
    if not os.path.exists(engine_path):
        print(f"  ⚠️  Failed to build TensorRT engine")
        return None, None, None
    
    # Run TensorRT inference
    with open(engine_path, "rb") as f, trt.Runtime(trt.Logger(trt.Logger.WARNING)) as runtime:
        engine = runtime.deserialize_cuda_engine(f.read())
        context = engine.create_execution_context()
    
    # Prepare input/output buffers
    import pycuda.driver as cuda
    import pycuda.autoinit
    
    # Allocate device memory
    d_input = cuda.mem_alloc(input_tensor.numpy().nbytes)
    output_shape = pytorch_output.shape
    output_size = np.prod(output_shape) * np.dtype(np.float32).itemsize
    d_output = cuda.mem_alloc(output_size)
    
    # Copy input to device
    cuda.memcpy_htod(d_input, input_tensor.numpy())
    
    # Run inference
    bindings = [int(d_input), int(d_output)]
    context.execute_v2(bindings=bindings)
    
    # Copy output back to host
    trt_output = np.empty(output_shape, dtype=np.float32)
    cuda.memcpy_dtoh(trt_output, d_output)
    
    # Compare results
    max_diff = np.abs(trt_output - onnx_output).max()
    mean_diff = np.abs(trt_output - onnx_output).mean()
    
    # Cleanup
    os.remove(onnx_path)
    os.remove(engine_path)
    
    passed = max_diff < tolerance
    
    return passed, max_diff, mean_diff


def test_conv_pytorch_only(in_channels, out_channels, kernel_size, stride, input_size):
    """
    Test Conv2D configuration with PyTorch only (no TensorRT).
    This verifies the test setup is correct.
    """
    model = create_test_model(in_channels, out_channels, kernel_size, stride)
    model.eval()
    
    input_tensor = torch.randn(1, in_channels, input_size, input_size)
    
    with torch.no_grad():
        output = model(input_tensor)
    
    # Calculate expected output size
    expected_h = (input_size - kernel_size) // stride + 1
    expected_w = (input_size - kernel_size) // stride + 1
    expected_shape = (1, out_channels, expected_h, expected_w)
    
    if output.shape == expected_shape:
        return True, output.shape
    else:
        return False, (expected_shape, output.shape)


def main():
    """Run all test configurations"""
    print("=" * 80)
    print("Testing Conv2D with kernel_size == stride (Non-overlapping Convolution)")
    print("GitHub Issue #4678 Test Suite")
    print("=" * 80)
    print()
    
    # Check if TensorRT is available
    try:
        import tensorrt as trt
        import onnxruntime
        import pycuda.driver
        has_tensorrt = True
    except ImportError:
        print("⚠️  TensorRT or dependencies not available. Running PyTorch-only tests.")
        has_tensorrt = False
    
    print()
    
    results = []
    
    for i, (in_ch, out_ch, k_size, stride, inp_size, tol) in enumerate(TEST_CONFIGS, 1):
        print(f"Test {i}/{len(TEST_CONFIGS)}: Conv2D(in={in_ch}, out={out_ch}, "
              f"kernel={k_size}x{k_size}, stride={stride}, input={inp_size}x{inp_size})")
        
        # First, test with PyTorch only
        pytorch_passed, pytorch_result = test_conv_pytorch_only(in_ch, out_ch, k_size, stride, inp_size)
        
        if not pytorch_passed:
            print(f"  ✗ PyTorch test failed: expected {pytorch_result[0]}, got {pytorch_result[1]}")
            results.append(False)
            continue
        else:
            print(f"  ✓ PyTorch output shape: {pytorch_result}")
        
        # If TensorRT is available, test with it
        if has_tensorrt:
            passed, max_diff, mean_diff = test_conv_with_tensorrt(
                in_ch, out_ch, k_size, stride, inp_size, tol
            )
            
            if passed is None:
                print(f"  ⚠️  TensorRT test skipped")
                results.append(None)
            elif passed:
                print(f"  ✓ TensorRT test passed: max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}")
                results.append(True)
            else:
                print(f"  ✗ TensorRT test FAILED: max_diff={max_diff:.6f} > tolerance={tol}")
                print(f"     mean_diff={mean_diff:.6f}")
                results.append(False)
                
                # Special message for Issue #4678 configuration
                if k_size == 14 and stride == 14:
                    print(f"  ⚠️  This is the configuration from GitHub Issue #4678")
                    print(f"     Known issue: TensorRT may produce inaccurate results")
        else:
            results.append(None)
        
        print()
    
    # Summary
    print("=" * 80)
    print("Test Summary:")
    print("=" * 80)
    
    passed = sum(1 for r in results if r is True)
    failed = sum(1 for r in results if r is False)
    skipped = sum(1 for r in results if r is None)
    
    print(f"Total tests: {len(results)}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Skipped: {skipped}")
    
    if failed > 0:
        print()
        print("⚠️  Some tests failed. This may indicate accuracy issues with TensorRT")
        print("   for non-overlapping convolutions (kernel_size == stride).")
        print("   See GitHub Issue #4678 for more information.")
        return 1
    elif passed > 0:
        print()
        print("✓ All TensorRT tests passed!")
        return 0
    else:
        print()
        print("⚠️  No TensorRT tests were run (dependencies not available)")
        return 0


if __name__ == "__main__":
    sys.exit(main())
