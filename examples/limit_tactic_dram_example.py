#!/usr/bin/env python3
"""
Example: Building TensorRT Engine with Limited GPU Memory (Python API)

This script demonstrates how to use the TACTIC_DRAM memory pool limit
to control GPU memory usage during engine building using the Python API.

This is particularly useful for:
1. Windows + WSL environments where OS reserves VRAM
2. Multi-process scenarios where GPU is shared
3. Systems with limited GPU memory
"""

import tensorrt as trt
import numpy as np

# Create logger
logger = trt.Logger(trt.Logger.INFO)

def build_engine_with_memory_limit(onnx_file_path, engine_file_path, max_tactic_dram_gb=8):
    """
    Build a TensorRT engine with a specified TACTIC_DRAM memory limit.
    
    Args:
        onnx_file_path: Path to the ONNX model
        engine_file_path: Path to save the TensorRT engine
        max_tactic_dram_gb: Maximum GPU memory (in GB) for the optimizer during build
    """
    
    # Create builder
    builder = trt.Builder(logger)
    
    # Create network with explicit batch flag
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    
    # Parse ONNX model
    parser = trt.OnnxParser(network, logger)
    
    print(f"Loading ONNX model from {onnx_file_path}")
    with open(onnx_file_path, 'rb') as model:
        if not parser.parse(model.read()):
            print('ERROR: Failed to parse the ONNX file.')
            for error in range(parser.num_errors):
                print(parser.get_error(error))
            return None
    
    # Create builder config
    config = builder.create_builder_config()
    
    # Set TACTIC_DRAM memory limit (convert GB to bytes)
    tactic_dram_bytes = max_tactic_dram_gb * (1 << 30)  # GB to bytes
    config.set_memory_pool_limit(trt.MemoryPoolType.TACTIC_DRAM, tactic_dram_bytes)
    print(f"Set TACTIC_DRAM limit to {max_tactic_dram_gb} GB ({tactic_dram_bytes} bytes)")
    
    # Optional: Set workspace memory limit (for intermediate buffers during inference)
    workspace_bytes = 4 * (1 << 30)  # 4 GB
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_bytes)
    print(f"Set WORKSPACE limit to 4 GB ({workspace_bytes} bytes)")
    
    # Enable FP16 mode if supported
    if builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
        print("FP16 mode enabled")
    
    # Build engine
    print("Building TensorRT engine... This may take a while.")
    serialized_engine = builder.build_serialized_network(network, config)
    
    if serialized_engine is None:
        print("ERROR: Failed to build engine")
        return None
    
    # Save engine to file
    print(f"Saving engine to {engine_file_path}")
    with open(engine_file_path, 'wb') as f:
        f.write(serialized_engine)
    
    print("Engine built successfully!")
    return serialized_engine


def example_1_basic_usage():
    """Example 1: Basic usage with 8GB TACTIC_DRAM limit"""
    print("\n" + "="*80)
    print("Example 1: Basic usage with 8GB TACTIC_DRAM limit")
    print("="*80)
    
    build_engine_with_memory_limit(
        onnx_file_path="model.onnx",
        engine_file_path="engine_8gb.trt",
        max_tactic_dram_gb=8
    )


def example_2_conservative_limit():
    """Example 2: Conservative limit for Windows + WSL (12GB GPU)"""
    print("\n" + "="*80)
    print("Example 2: Conservative limit for Windows + WSL (12GB GPU)")
    print("="*80)
    
    # Reserve 2GB for OS/display, use 10GB for TensorRT
    build_engine_with_memory_limit(
        onnx_file_path="model.onnx",
        engine_file_path="engine_10gb.trt",
        max_tactic_dram_gb=10
    )


def example_3_multiple_memory_pools():
    """Example 3: Setting multiple memory pool limits"""
    print("\n" + "="*80)
    print("Example 3: Setting multiple memory pool limits")
    print("="*80)
    
    builder = trt.Builder(logger)
    config = builder.create_builder_config()
    
    # Set TACTIC_DRAM limit (optimizer memory during build)
    config.set_memory_pool_limit(trt.MemoryPoolType.TACTIC_DRAM, 8 * (1 << 30))  # 8 GB
    print("Set TACTIC_DRAM limit to 8 GB")
    
    # Set WORKSPACE limit (intermediate buffers during inference)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 * (1 << 30))  # 4 GB
    print("Set WORKSPACE limit to 4 GB")
    
    # Set TACTIC_SHARED_MEMORY limit (shared memory for CUDA kernels)
    config.set_memory_pool_limit(trt.MemoryPoolType.TACTIC_SHARED_MEMORY, 48 * 1024)  # 48 KB
    print("Set TACTIC_SHARED_MEMORY limit to 48 KB")
    
    print("\nAll memory pool limits configured!")


def example_4_query_memory_limits():
    """Example 4: Query current memory pool limits"""
    print("\n" + "="*80)
    print("Example 4: Query current memory pool limits")
    print("="*80)
    
    builder = trt.Builder(logger)
    config = builder.create_builder_config()
    
    # Set a custom limit
    config.set_memory_pool_limit(trt.MemoryPoolType.TACTIC_DRAM, 8 * (1 << 30))
    
    # Query the limit
    tactic_dram_limit = config.get_memory_pool_limit(trt.MemoryPoolType.TACTIC_DRAM)
    workspace_limit = config.get_memory_pool_limit(trt.MemoryPoolType.WORKSPACE)
    
    print(f"TACTIC_DRAM limit: {tactic_dram_limit / (1 << 30):.2f} GB")
    print(f"WORKSPACE limit: {workspace_limit / (1 << 30):.2f} GB")


def example_5_adaptive_memory_limit():
    """Example 5: Adaptive memory limit based on available GPU memory"""
    print("\n" + "="*80)
    print("Example 5: Adaptive memory limit based on available GPU memory")
    print("="*80)
    
    try:
        import pycuda.driver as cuda
        import pycuda.autoinit
        
        # Get GPU memory info
        free_memory, total_memory = cuda.mem_get_info()
        
        print(f"Total GPU memory: {total_memory / (1 << 30):.2f} GB")
        print(f"Free GPU memory: {free_memory / (1 << 30):.2f} GB")
        
        # Use 80% of free memory for TACTIC_DRAM
        tactic_dram_limit = int(free_memory * 0.8)
        
        builder = trt.Builder(logger)
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.TACTIC_DRAM, tactic_dram_limit)
        
        print(f"Set TACTIC_DRAM limit to {tactic_dram_limit / (1 << 30):.2f} GB (80% of free memory)")
        
    except ImportError:
        print("pycuda not installed. Install with: pip install pycuda")
    except Exception as e:
        print(f"Error querying GPU memory: {e}")


if __name__ == "__main__":
    print("TensorRT TACTIC_DRAM Memory Limit Examples")
    print("=" * 80)
    
    # Run examples (commented out to avoid actual execution without models)
    # Uncomment the examples you want to run
    
    # example_1_basic_usage()
    # example_2_conservative_limit()
    example_3_multiple_memory_pools()
    example_4_query_memory_limits()
    example_5_adaptive_memory_limit()
    
    print("\n" + "="*80)
    print("All examples completed!")
    print("="*80)
