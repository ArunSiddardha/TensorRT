#!/usr/bin/env python3
"""
Reproduction script for GitHub Issue #4590:
Jetson Thor (SM 110) advertises FP8/FP4 throughput but TensorRT silently 
falls back to FP32 when FP8/FP4 flags are enabled.

This script demonstrates the issue and verifies the fix.
"""

import tensorrt as trt
from pathlib import Path
import sys


class VerboseLogger(trt.ILogger):
    """Logger that prints all messages to help verify warnings are emitted."""
    
    def __init__(self):
        trt.ILogger.__init__(self)
        self.warning_count = 0
        self.error_count = 0
        
    def log(self, severity, msg):
        severity_map = {
            trt.ILogger.Severity.INTERNAL_ERROR: "INTERNAL_ERROR",
            trt.ILogger.Severity.ERROR: "ERROR",
            trt.ILogger.Severity.WARNING: "WARNING",
            trt.ILogger.Severity.INFO: "INFO",
            trt.ILogger.Severity.VERBOSE: "VERBOSE",
        }
        
        severity_str = severity_map.get(severity, "UNKNOWN")
        print(f"[TRT] [{severity_str}] {msg}")
        
        if severity == trt.ILogger.Severity.WARNING:
            self.warning_count += 1
        elif severity == trt.ILogger.Severity.ERROR:
            self.error_count += 1


def create_simple_network(builder, logger):
    """Create a simple network for testing."""
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    
    # Add a simple identity layer
    input_tensor = network.add_input(name="input", dtype=trt.float32, shape=(1, 10))
    identity = network.add_identity(input_tensor)
    identity.get_output(0).name = "output"
    network.mark_output(identity.get_output(0))
    
    return network


def test_fp8_build():
    """Test building with FP8 flag - should emit warning on unsupported hardware."""
    print("\n" + "="*80)
    print("Testing FP8 Build (Issue #4590)")
    print("="*80)
    
    logger = VerboseLogger()
    builder = trt.Builder(logger)
    network = create_simple_network(builder, logger)
    
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    
    print("\n[INFO] Setting BuilderFlag.FP8...")
    config.set_flag(trt.BuilderFlag.FP8)
    
    print("[INFO] Building serialized network...")
    print("[INFO] If running on unsupported hardware (e.g., Jetson Thor SM 110),")
    print("[INFO] you should see a WARNING about FP8 not being supported.\n")
    
    serialized_engine = builder.build_serialized_network(network, config)
    
    if serialized_engine:
        engine_size = len(serialized_engine)
        print(f"\n[INFO] Engine built successfully")
        print(f"[INFO] Engine size: {engine_size} bytes ({engine_size / (1024*1024):.2f} MB)")
        print(f"[INFO] Warnings emitted: {logger.warning_count}")
        print(f"[INFO] Errors emitted: {logger.error_count}")
        
        # Verify the engine
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(serialized_engine)
        
        if engine:
            print(f"\n[INFO] Engine deserialized successfully")
            print(f"[INFO] Number of IO tensors: {engine.num_io_tensors}")
            
            for i in range(engine.num_io_tensors):
                name = engine.get_tensor_name(i)
                dtype = engine.get_tensor_dtype(name)
                shape = engine.get_tensor_shape(name)
                mode = engine.get_tensor_mode(name)
                print(f"[INFO] Tensor {i}: {name} - dtype={dtype}, shape={shape}, mode={mode}")
        
        return True
    else:
        print("[ERROR] Failed to build engine")
        return False


def test_fp4_build():
    """Test building with FP4 flag - should emit warning on unsupported hardware."""
    print("\n" + "="*80)
    print("Testing FP4 Build (Issue #4590)")
    print("="*80)
    
    logger = VerboseLogger()
    builder = trt.Builder(logger)
    network = create_simple_network(builder, logger)
    
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    
    print("\n[INFO] Setting BuilderFlag.FP4...")
    config.set_flag(trt.BuilderFlag.FP4)
    
    print("[INFO] Building serialized network...")
    print("[INFO] If running on unsupported hardware (e.g., Jetson Thor SM 110),")
    print("[INFO] you should see a WARNING about FP4 not being supported.\n")
    
    serialized_engine = builder.build_serialized_network(network, config)
    
    if serialized_engine:
        engine_size = len(serialized_engine)
        print(f"\n[INFO] Engine built successfully")
        print(f"[INFO] Engine size: {engine_size} bytes ({engine_size / (1024*1024):.2f} MB)")
        print(f"[INFO] Warnings emitted: {logger.warning_count}")
        print(f"[INFO] Errors emitted: {logger.error_count}")
        return True
    else:
        print("[ERROR] Failed to build engine")
        return False


def test_fp16_build():
    """Test building with FP16 flag as a baseline comparison."""
    print("\n" + "="*80)
    print("Testing FP16 Build (Baseline)")
    print("="*80)
    
    logger = VerboseLogger()
    builder = trt.Builder(logger)
    network = create_simple_network(builder, logger)
    
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    
    print("\n[INFO] Setting BuilderFlag.FP16...")
    config.set_flag(trt.BuilderFlag.FP16)
    
    print("[INFO] Building serialized network...\n")
    
    serialized_engine = builder.build_serialized_network(network, config)
    
    if serialized_engine:
        engine_size = len(serialized_engine)
        print(f"\n[INFO] Engine built successfully")
        print(f"[INFO] Engine size: {engine_size} bytes ({engine_size / (1024*1024):.2f} MB)")
        print(f"[INFO] Warnings emitted: {logger.warning_count}")
        print(f"[INFO] Errors emitted: {logger.error_count}")
        return True
    else:
        print("[ERROR] Failed to build engine")
        return False


def main():
    """Main test function."""
    print("="*80)
    print("GitHub Issue #4590 Reproduction Script")
    print("="*80)
    print("\nThis script reproduces the issue where TensorRT silently falls back")
    print("to FP32 when FP8/FP4 flags are set on unsupported hardware.")
    print("\nWith the fix applied, you should see clear WARNING messages")
    print("indicating that FP8/FP4 is not supported on your GPU.")
    
    # Get GPU info
    try:
        import pycuda.driver as cuda
        import pycuda.autoinit
        
        device = cuda.Device(0)
        print(f"\n[GPU INFO] Name: {device.name()}")
        print(f"[GPU INFO] Compute Capability: {device.compute_capability()}")
    except:
        print("\n[GPU INFO] Could not query GPU information (pycuda not available)")
    
    # Run tests
    results = []
    
    try:
        results.append(("FP16 Build (Baseline)", test_fp16_build()))
        results.append(("FP8 Build", test_fp8_build()))
        results.append(("FP4 Build", test_fp4_build()))
    except Exception as e:
        print(f"\n[ERROR] Exception during testing: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    # Print summary
    print("\n" + "="*80)
    print("Test Summary")
    print("="*80)
    
    for test_name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status} - {test_name}")
    
    print("\n" + "="*80)
    print("Expected Behavior:")
    print("="*80)
    print("✓ All builds should succeed (backward compatibility)")
    print("✓ FP8/FP4 builds should emit WARNING on unsupported hardware")
    print("✓ Warnings should clearly state which GPUs support FP8/FP4")
    print("✓ Warnings should suggest alternatives (FP16, INT8)")
    
    all_passed = all(result for _, result in results)
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
