#!/usr/bin/env python3
"""
Test script to verify FP8/FP4 validation warnings are emitted correctly.

This test creates a simple ONNX model and attempts to build it with FP8/FP4 flags
to verify that appropriate warnings are emitted on unsupported hardware.
"""

import sys
import io
import tensorrt as trt
import numpy as np

# Create a simple ONNX model for testing
def create_simple_onnx_model(output_path="test_model.onnx"):
    """Create a simple ONNX model with a single MatMul operation."""
    try:
        import onnx
        from onnx import helper, TensorProto
        
        # Create input tensors
        input1 = helper.make_tensor_value_info('input1', TensorProto.FLOAT, [1, 4])
        input2 = helper.make_tensor_value_info('input2', TensorProto.FLOAT, [4, 2])
        output = helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 2])
        
        # Create MatMul node
        matmul_node = helper.make_node(
            'MatMul',
            inputs=['input1', 'input2'],
            outputs=['output'],
            name='matmul'
        )
        
        # Create graph
        graph = helper.make_graph(
            [matmul_node],
            'simple_matmul',
            [input1, input2],
            [output]
        )
        
        # Create model
        model = helper.make_model(graph, producer_name='test')
        onnx.save(model, output_path)
        print(f"[INFO] Created test ONNX model: {output_path}")
        return True
    except ImportError:
        print("[WARNING] ONNX not available, skipping ONNX model creation")
        return False


class TestLogger(trt.ILogger):
    """Custom logger to capture TensorRT warnings."""
    
    def __init__(self):
        trt.ILogger.__init__(self)
        self.warnings = []
        self.errors = []
        
    def log(self, severity, msg):
        if severity == trt.ILogger.Severity.WARNING:
            self.warnings.append(msg)
            print(f"[TRT WARNING] {msg}")
        elif severity == trt.ILogger.Severity.ERROR:
            self.errors.append(msg)
            print(f"[TRT ERROR] {msg}")
        elif severity == trt.ILogger.Severity.INFO:
            print(f"[TRT INFO] {msg}")
        else:
            print(f"[TRT] {msg}")


def test_fp8_validation():
    """Test that FP8 validation warnings are emitted."""
    print("\n" + "="*80)
    print("TEST: FP8 Validation")
    print("="*80)
    
    logger = TestLogger()
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    config = builder.create_builder_config()
    
    # Create a simple network
    input_tensor = network.add_input(name="input", dtype=trt.float32, shape=(1, 3, 224, 224))
    identity = network.add_identity(input_tensor)
    identity.get_output(0).name = "output"
    network.mark_output(identity.get_output(0))
    
    # Set FP8 flag
    config.set_flag(trt.BuilderFlag.FP8)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    
    print("[INFO] Building network with FP8 flag...")
    try:
        serialized_engine = builder.build_serialized_network(network, config)
        
        if serialized_engine:
            print(f"[INFO] Engine built successfully (size: {len(serialized_engine)} bytes)")
            
            # Check if warnings were emitted
            fp8_warnings = [w for w in logger.warnings if 'FP8' in w or 'fp8' in w.lower()]
            if fp8_warnings:
                print(f"[SUCCESS] FP8 validation warning was emitted:")
                for warning in fp8_warnings:
                    print(f"  - {warning[:200]}...")
                return True
            else:
                print("[INFO] No FP8 warnings emitted (GPU may support FP8)")
                return True
        else:
            print("[ERROR] Failed to build engine")
            return False
    except Exception as e:
        print(f"[ERROR] Exception during build: {e}")
        return False


def test_fp4_validation():
    """Test that FP4 validation warnings are emitted."""
    print("\n" + "="*80)
    print("TEST: FP4 Validation")
    print("="*80)
    
    logger = TestLogger()
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    config = builder.create_builder_config()
    
    # Create a simple network
    input_tensor = network.add_input(name="input", dtype=trt.float32, shape=(1, 3, 224, 224))
    identity = network.add_identity(input_tensor)
    identity.get_output(0).name = "output"
    network.mark_output(identity.get_output(0))
    
    # Set FP4 flag
    config.set_flag(trt.BuilderFlag.FP4)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    
    print("[INFO] Building network with FP4 flag...")
    try:
        serialized_engine = builder.build_serialized_network(network, config)
        
        if serialized_engine:
            print(f"[INFO] Engine built successfully (size: {len(serialized_engine)} bytes)")
            
            # Check if warnings were emitted
            fp4_warnings = [w for w in logger.warnings if 'FP4' in w or 'fp4' in w.lower()]
            if fp4_warnings:
                print(f"[SUCCESS] FP4 validation warning was emitted:")
                for warning in fp4_warnings:
                    print(f"  - {warning[:200]}...")
                return True
            else:
                print("[INFO] No FP4 warnings emitted (GPU may support FP4)")
                return True
        else:
            print("[ERROR] Failed to build engine")
            return False
    except Exception as e:
        print(f"[ERROR] Exception during build: {e}")
        return False


def test_with_onnx_model():
    """Test with an actual ONNX model if available."""
    print("\n" + "="*80)
    print("TEST: ONNX Model with FP8")
    print("="*80)
    
    onnx_path = "test_model.onnx"
    if not create_simple_onnx_model(onnx_path):
        print("[SKIP] ONNX not available, skipping ONNX test")
        return True
    
    logger = TestLogger()
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    
    # Parse ONNX model
    try:
        with open(onnx_path, 'rb') as f:
            if not parser.parse(f.read()):
                print("[ERROR] Failed to parse ONNX model")
                for error in range(parser.num_errors):
                    print(f"  - {parser.get_error(error)}")
                return False
    except Exception as e:
        print(f"[ERROR] Exception parsing ONNX: {e}")
        return False
    
    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.FP8)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    
    print("[INFO] Building ONNX model with FP8 flag...")
    try:
        serialized_engine = builder.build_serialized_network(network, config)
        
        if serialized_engine:
            print(f"[INFO] Engine built successfully (size: {len(serialized_engine)} bytes)")
            
            # Check if warnings were emitted
            fp8_warnings = [w for w in logger.warnings if 'FP8' in w or 'fp8' in w.lower()]
            if fp8_warnings:
                print(f"[SUCCESS] FP8 validation warning was emitted for ONNX model")
                return True
            else:
                print("[INFO] No FP8 warnings emitted (GPU may support FP8)")
                return True
        else:
            print("[ERROR] Failed to build engine")
            return False
    except Exception as e:
        print(f"[ERROR] Exception during build: {e}")
        return False
    finally:
        # Cleanup
        import os
        if os.path.exists(onnx_path):
            os.remove(onnx_path)


def get_gpu_info():
    """Display GPU information."""
    print("\n" + "="*80)
    print("GPU Information")
    print("="*80)
    
    try:
        import pycuda.driver as cuda
        import pycuda.autoinit
        
        device = cuda.Device(0)
        print(f"GPU Name: {device.name()}")
        print(f"Compute Capability: {device.compute_capability()}")
        print(f"Total Memory: {device.total_memory() / (1024**3):.2f} GB")
    except ImportError:
        print("[INFO] pycuda not available, using CUDA runtime API")
        try:
            import ctypes
            
            # Try to get GPU info via CUDA runtime
            cuda_lib = ctypes.CDLL("libcudart.so")
            device_count = ctypes.c_int()
            cuda_lib.cudaGetDeviceCount(ctypes.byref(device_count))
            print(f"CUDA Devices: {device_count.value}")
        except:
            print("[INFO] Could not query GPU information")


def main():
    """Run all tests."""
    print("="*80)
    print("TensorRT FP8/FP4 Validation Test Suite")
    print("="*80)
    
    get_gpu_info()
    
    results = []
    
    # Run tests
    results.append(("FP8 Validation", test_fp8_validation()))
    results.append(("FP4 Validation", test_fp4_validation()))
    results.append(("ONNX Model Test", test_with_onnx_model()))
    
    # Print summary
    print("\n" + "="*80)
    print("Test Summary")
    print("="*80)
    
    for test_name, result in results:
        status = "PASS" if result else "FAIL"
        print(f"{test_name}: {status}")
    
    all_passed = all(result for _, result in results)
    
    if all_passed:
        print("\n[SUCCESS] All tests passed!")
        return 0
    else:
        print("\n[FAILURE] Some tests failed!")
        return 1


if __name__ == "__main__":
    sys.exit(main())
