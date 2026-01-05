#!/usr/bin/env python3
"""
Quick Test Script for LSTM Performance Fix - Issue #4490

This script provides a quick way to reproduce the issue and verify the fix.
It creates a minimal example that demonstrates the performance problem.
"""

import torch
import torch.nn as nn
import time
import sys

# Model configuration from issue #4490
INPUT_SIZE = 293
HIDDEN_SIZE = 128
NUM_LAYERS = 2
BIDIRECTIONAL = True
BATCH_SIZE = 32
SEQ_LENGTH = 60


def test_pytorch_lstm():
    """Test PyTorch LSTM performance."""
    print("=" * 80)
    print("Testing PyTorch LSTM (Baseline)")
    print("=" * 80)
    
    # Check CUDA availability
    if not torch.cuda.is_available():
        print("✗ CUDA not available. This test requires a GPU.")
        return None
    
    print(f"✓ Using GPU: {torch.cuda.get_device_name(0)}")
    
    # Create model
    model = nn.LSTM(
        INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS,
        bidirectional=BIDIRECTIONAL,
        batch_first=True,
        dropout=0.0
    ).cuda().eval()
    
    # Create input
    x = torch.randn(BATCH_SIZE, SEQ_LENGTH, INPUT_SIZE).cuda()
    
    # Warmup
    print("Warming up...")
    with torch.no_grad():
        for _ in range(100):
            output, (h, c) = model(x)
    
    # Benchmark
    print("Benchmarking (1000 iterations)...")
    torch.cuda.synchronize()
    start = time.time()
    
    with torch.no_grad():
        for _ in range(1000):
            output, (h, c) = model(x)
    
    torch.cuda.synchronize()
    end = time.time()
    
    avg_time_ms = (end - start) / 1000 * 1000
    
    print(f"\n✓ PyTorch LSTM Performance: {avg_time_ms:.3f} ms per batch")
    print(f"  Expected: ~0.5 ms (from issue #4490)")
    
    if avg_time_ms > 1.0:
        print(f"  ⚠ Warning: Performance is slower than expected")
    
    return avg_time_ms


def test_onnx_export():
    """Test ONNX export and check if LSTM is decomposed."""
    print("\n" + "=" * 80)
    print("Testing ONNX Export")
    print("=" * 80)
    
    try:
        import onnx
        
        # Create model
        model = nn.LSTM(
            INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS,
            bidirectional=BIDIRECTIONAL,
            batch_first=True,
            dropout=0.0
        ).eval()
        
        # Export to ONNX
        dummy_input = torch.randn(BATCH_SIZE, SEQ_LENGTH, INPUT_SIZE)
        onnx_path = "test_lstm.onnx"
        
        print("Exporting to ONNX...")
        torch.onnx.export(
            model,
            dummy_input,
            onnx_path,
            opset_version=14,
            input_names=["input"],
            output_names=["output", "h_out", "c_out"],
            dynamic_axes={
                "input": {0: "batch", 1: "time"},
                "output": {0: "batch", 1: "time"},
                "h_out": {1: "batch"},
                "c_out": {1: "batch"}
            }
        )
        
        # Check if LSTM is decomposed
        onnx_model = onnx.load(onnx_path)
        op_types = [node.op_type for node in onnx_model.graph.node]
        
        has_lstm = 'LSTM' in op_types
        
        print(f"\n✓ ONNX export completed")
        print(f"  Operators in model: {set(op_types)}")
        
        if has_lstm:
            print(f"  ✓ Model contains LSTM operator (good!)")
            print(f"    TensorRT should use fused kernels")
            return True
        else:
            print(f"  ✗ Model is DECOMPOSED (bad!)")
            print(f"    This is the root cause of issue #4490")
            print(f"    TensorRT will use many small kernels instead of fused LSTM")
            return False
            
    except ImportError:
        print("✗ ONNX not installed. Install with: pip install onnx")
        return None
    except Exception as e:
        print(f"✗ ONNX export failed: {e}")
        return None


def print_recommendations(pytorch_time, is_decomposed):
    """Print recommendations based on test results."""
    print("\n" + "=" * 80)
    print("RECOMMENDATIONS")
    print("=" * 80)
    
    if is_decomposed is None:
        print("\n⚠ Could not verify ONNX export")
        print("\nNext steps:")
        print("1. Install ONNX: pip install onnx")
        print("2. Run this test again")
        return
    
    if is_decomposed:
        print("\n⚠ ISSUE CONFIRMED: LSTM is decomposed in ONNX export")
        print("\nThis will cause TensorRT to be ~2x slower than PyTorch!")
        print("\nSolutions (in order of recommendation):")
        print("\n1. Use Native TensorRT Implementation (BEST)")
        print("   - Run: python native_tensorrt_lstm.py")
        print("   - Expected speedup: 2-3x faster than decomposed")
        print("   - Most reliable and performant")
        
        print("\n2. Use Improved ONNX Export")
        print("   - Run: python improved_onnx_export.py")
        print("   - Forces native ONNX LSTM operator")
        print("   - Expected speedup: 1.5-2x faster than decomposed")
        
        print("\n3. Upgrade PyTorch")
        print("   - Newer PyTorch versions may export LSTM better")
        print("   - Try PyTorch 2.1 or later")
        
    else:
        print("\n✓ GOOD NEWS: LSTM is NOT decomposed")
        print("\nYour ONNX export should work well with TensorRT.")
        print("\nFor even better performance:")
        print("1. Try native TensorRT implementation: python native_tensorrt_lstm.py")
        print("2. Enable FP16 precision in TensorRT")
        print("3. Profile with nsys to verify fused kernels are used")
    
    print("\n" + "=" * 80)


def main():
    """Main test function."""
    print("\n" + "=" * 80)
    print("LSTM Performance Quick Test - Issue #4490")
    print("=" * 80)
    print("\nThis script will:")
    print("1. Benchmark PyTorch LSTM (baseline)")
    print("2. Export to ONNX and check if LSTM is decomposed")
    print("3. Provide recommendations")
    print("\n" + "=" * 80)
    
    # Test PyTorch
    pytorch_time = test_pytorch_lstm()
    
    if pytorch_time is None:
        print("\n✗ PyTorch test failed. Cannot continue.")
        sys.exit(1)
    
    # Test ONNX export
    is_decomposed = test_onnx_export()
    
    # Print recommendations
    print_recommendations(pytorch_time, is_decomposed)
    
    print("\n✓ Quick test complete!")
    print("\nFor full benchmarks, run: python benchmark_lstm.py")


if __name__ == "__main__":
    main()
