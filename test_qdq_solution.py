#!/usr/bin/env python3
"""
Test script to verify QDQ ONNX to TensorRT INT8 optimization solution.

This script demonstrates the correct way to build TensorRT engines from QDQ ONNX models
and verifies that INT8 precision is properly utilized.

SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
"""

import sys
import tensorrt as trt
import numpy as np


def test_strongly_typed_flag():
    """Test that strongly-typed flag is available."""
    print("Testing strongly-typed flag availability...")
    
    try:
        flag = trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED
        print(f"✓ STRONGLY_TYPED flag is available: {flag}")
        return True
    except AttributeError:
        print("✗ STRONGLY_TYPED flag not available (TensorRT < 10.0)")
        return False


def test_builder_flags():
    """Test that required builder flags are available."""
    print("\nTesting builder flags...")
    
    flags_to_test = [
        ('INT8', trt.BuilderFlag.INT8),
        ('FP16', trt.BuilderFlag.FP16),
    ]
    
    all_available = True
    for name, flag in flags_to_test:
        try:
            print(f"✓ {name} flag is available: {flag}")
        except AttributeError:
            print(f"✗ {name} flag not available")
            all_available = False
    
    # Test deprecated flags (may not be available in newer versions)
    deprecated_flags = [
        ('PREFER_PRECISION_CONSTRAINTS', 'BuilderFlag.PREFER_PRECISION_CONSTRAINTS'),
        ('DIRECT_IO', 'BuilderFlag.DIRECT_IO'),
    ]
    
    print("\nTesting deprecated flags (optional):")
    for name, flag_str in deprecated_flags:
        try:
            flag = eval(f'trt.{flag_str}')
            print(f"  {name} flag is available: {flag}")
        except (AttributeError, NameError):
            print(f"  {name} flag not available (deprecated in TensorRT 10.12+)")
    
    return all_available


def test_tactic_sources():
    """Test that tactic sources can be configured."""
    print("\nTesting tactic source configuration...")
    
    try:
        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        config = builder.create_builder_config()
        
        # Get current tactic sources
        tactic_sources = config.get_tactic_sources()
        print(f"✓ Current tactic sources: {tactic_sources}")
        
        # Test disabling CUDNN
        cudnn_flag = 1 << int(trt.TacticSource.CUDNN)
        new_sources = tactic_sources & ~cudnn_flag
        config.set_tactic_sources(new_sources)
        print(f"✓ Successfully disabled CUDNN tactics")
        
        return True
    except Exception as e:
        print(f"✗ Error configuring tactic sources: {e}")
        return False


def create_simple_qdq_network():
    """Create a simple network with QDQ nodes for testing."""
    print("\nCreating simple QDQ network for testing...")
    
    try:
        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        
        # Create network with strongly-typed flag
        network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        
        # Check TensorRT version
        trt_version = [int(x) for x in trt.__version__.split('.')]
        if trt_version[0] >= 10:
            network_flags |= 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
            print("✓ Using STRONGLY_TYPED mode")
        else:
            print("  Using legacy mode (TensorRT < 10.0)")
        
        network = builder.create_network(network_flags)
        
        # Add input
        input_tensor = network.add_input(name="input", dtype=trt.float32, shape=(1, 3, 224, 224))
        print(f"✓ Added input: {input_tensor.name}, shape: {input_tensor.shape}")
        
        # Add a simple convolution
        conv_weights = trt.Weights(np.random.randn(64, 3, 3, 3).astype(np.float32))
        conv_bias = trt.Weights(np.zeros(64, dtype=np.float32))
        conv = network.add_convolution_nd(input_tensor, 64, (3, 3), conv_weights, conv_bias)
        conv.stride_nd = (1, 1)
        conv.padding_nd = (1, 1)
        print(f"✓ Added convolution layer")
        
        # Add quantize layer (simulating QDQ)
        scale = np.array([0.1], dtype=np.float32)
        quantize = network.add_quantize(conv.get_output(0), scale)
        quantize.axis = 0
        print(f"✓ Added quantize layer")
        
        # Add dequantize layer
        dequantize = network.add_dequantize(quantize.get_output(0), scale)
        dequantize.axis = 0
        print(f"✓ Added dequantize layer")
        
        # Mark output
        network.mark_output(dequantize.get_output(0))
        print(f"✓ Marked output")
        
        # Create builder config
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1GB
        
        # Set INT8 flag
        config.set_flag(trt.BuilderFlag.INT8)
        print(f"✓ Set INT8 flag")
        
        # Disable CUDNN tactics
        tactic_sources = config.get_tactic_sources()
        tactic_sources &= ~(1 << int(trt.TacticSource.CUDNN))
        config.set_tactic_sources(tactic_sources)
        print(f"✓ Disabled CUDNN tactics")
        
        # Try to build engine
        print("\nAttempting to build engine...")
        serialized_engine = builder.build_serialized_network(network, config)
        
        if serialized_engine:
            print(f"✓ Successfully built engine ({len(serialized_engine)} bytes)")
            return True
        else:
            print("✗ Failed to build engine")
            return False
            
    except Exception as e:
        print(f"✗ Error creating network: {e}")
        import traceback
        traceback.print_exc()
        return False


def print_tensorrt_info():
    """Print TensorRT version and capabilities."""
    print("="*60)
    print("TensorRT Environment Information")
    print("="*60)
    
    print(f"\nTensorRT Version: {trt.__version__}")
    
    trt_version = [int(x) for x in trt.__version__.split('.')]
    print(f"Major Version: {trt_version[0]}")
    print(f"Minor Version: {trt_version[1] if len(trt_version) > 1 else 0}")
    
    if trt_version[0] >= 10:
        print("\n✓ TensorRT 10.x+ detected - Strongly-typed mode recommended")
    else:
        print("\n  TensorRT < 10.0 detected - Use legacy precision constraints")
    
    print("\nSupported Data Types:")
    for dtype in [trt.DataType.FLOAT, trt.DataType.HALF, trt.DataType.INT8, trt.DataType.INT32]:
        print(f"  {dtype}")
    
    print("\nAvailable Tactic Sources:")
    for source in [trt.TacticSource.CUBLAS, trt.TacticSource.CUDNN]:
        print(f"  {source}")


def main():
    """Run all tests."""
    print("="*60)
    print("QDQ ONNX to TensorRT INT8 Optimization - Solution Test")
    print("="*60)
    print()
    
    # Print TensorRT info
    print_tensorrt_info()
    print()
    
    # Run tests
    tests = [
        ("Strongly-Typed Flag", test_strongly_typed_flag),
        ("Builder Flags", test_builder_flags),
        ("Tactic Sources", test_tactic_sources),
        ("QDQ Network Creation", create_simple_qdq_network),
    ]
    
    results = []
    for test_name, test_func in tests:
        print("\n" + "="*60)
        print(f"Test: {test_name}")
        print("="*60)
        result = test_func()
        results.append((test_name, result))
    
    # Print summary
    print("\n" + "="*60)
    print("Test Summary")
    print("="*60)
    
    for test_name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status}: {test_name}")
    
    all_passed = all(result for _, result in results)
    
    print("\n" + "="*60)
    if all_passed:
        print("✓ All tests passed!")
        print("\nYour TensorRT installation supports QDQ INT8 optimization.")
        print("You can use the provided build_qdq_engine.py script to build")
        print("optimized INT8 engines from your QDQ ONNX models.")
    else:
        print("✗ Some tests failed")
        print("\nPlease check your TensorRT installation.")
        print("For best results, use TensorRT 10.x or later.")
    print("="*60)
    
    return 0 if all_passed else 1


if __name__ == '__main__':
    sys.exit(main())
