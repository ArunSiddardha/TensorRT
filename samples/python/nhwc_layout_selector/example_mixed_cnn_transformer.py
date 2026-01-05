#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""
Example: NHWC Optimization for Mixed CNN-Transformer Architecture

This example demonstrates the complete workflow for optimizing a mixed
CNN-Transformer model (like the one described in GitHub Issue #4677) using
NHWC layout on Blackwell GPUs.

Architecture: RGB Input → Backbone (CNN) → BiFPN (CNN) → Transformer → 3D Deconv

The script shows:
1. How to build an NHWC-optimized engine
2. How to verify the optimization
3. How to benchmark performance improvements
"""

import tensorrt as trt
import numpy as np
import time
from typing import Tuple, Dict
import argparse

try:
    import pycuda.driver as cuda
    import pycuda.autoinit
    PYCUDA_AVAILABLE = True
except ImportError:
    PYCUDA_AVAILABLE = False
    print("Warning: pycuda not available. Inference benchmarking will be skipped.")

from nhwc_algorithm_selector import NHWCAlgorithmSelector, NHWCConvolutionSelector


def check_blackwell_gpu() -> Tuple[bool, str]:
    """
    Check if running on Blackwell GPU (SM 100/120).
    
    Returns:
        Tuple of (is_blackwell, gpu_name)
    """
    if not PYCUDA_AVAILABLE:
        return False, "Unknown (pycuda not available)"
    
    try:
        device = cuda.Device(0)
        compute_capability = device.compute_capability()
        name = device.name()
        
        is_blackwell = compute_capability[0] >= 10  # SM 100+
        
        return is_blackwell, name
    except Exception as e:
        return False, f"Error: {e}"


def build_baseline_engine(onnx_path: str, 
                         engine_path: str,
                         fp16: bool = True,
                         verbose: bool = False) -> trt.ICudaEngine:
    """
    Build baseline engine without NHWC optimization.
    
    Args:
        onnx_path: Path to ONNX model
        engine_path: Path to save engine
        fp16: Enable FP16 precision
        verbose: Enable verbose logging
        
    Returns:
        Built engine
    """
    print("\n" + "="*80)
    print("Building BASELINE Engine (Default Layout Selection)")
    print("="*80)
    
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, logger)
    
    # Parse ONNX
    print(f"Parsing ONNX model: {onnx_path}")
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print(f"  Error: {parser.get_error(i)}")
            raise RuntimeError("ONNX parsing failed")
    
    # Configure builder (standard settings)
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    
    # Build engine
    print("Building engine...")
    start_time = time.time()
    serialized_engine = builder.build_serialized_network(network, config)
    build_time = time.time() - start_time
    
    if serialized_engine is None:
        raise RuntimeError("Failed to build baseline engine")
    
    # Save engine
    with open(engine_path, "wb") as f:
        f.write(serialized_engine)
    
    print(f"✓ Baseline engine built in {build_time:.2f}s")
    print(f"  Saved to: {engine_path}")
    
    # Deserialize for return
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(serialized_engine)
    
    return engine


def build_nhwc_engine(onnx_path: str,
                     engine_path: str,
                     fp16: bool = True,
                     verbose: bool = False,
                     conv_only: bool = False) -> trt.ICudaEngine:
    """
    Build NHWC-optimized engine.
    
    Args:
        onnx_path: Path to ONNX model
        engine_path: Path to save engine
        fp16: Enable FP16 precision
        verbose: Enable verbose logging
        conv_only: Apply NHWC only to convolutions
        
    Returns:
        Built engine
    """
    print("\n" + "="*80)
    print("Building NHWC-OPTIMIZED Engine")
    print("="*80)
    
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, logger)
    
    # Parse ONNX
    print(f"Parsing ONNX model: {onnx_path}")
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print(f"  Error: {parser.get_error(i)}")
            raise RuntimeError("ONNX parsing failed")
    
    # Configure builder with NHWC selector
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    
    # Set NHWC algorithm selector
    if conv_only:
        selector = NHWCConvolutionSelector(verbose=verbose, strict=False)
        print("Using NHWCConvolutionSelector (convolutions only)")
    else:
        selector = NHWCAlgorithmSelector(verbose=verbose, strict=False)
        print("Using NHWCAlgorithmSelector (all layers)")
    
    config.algorithm_selector = selector
    
    # Set allowed formats
    print("Setting allowed formats on tensors...")
    for i in range(network.num_inputs):
        inp = network.get_input(i)
        inp.allowed_formats = (1 << int(trt.TensorFormat.HWC)) | \
                             (1 << int(trt.TensorFormat.LINEAR))
    
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        for j in range(layer.num_outputs):
            output = layer.get_output(j)
            output.allowed_formats = (1 << int(trt.TensorFormat.HWC)) | \
                                    (1 << int(trt.TensorFormat.LINEAR))
    
    # Build engine
    print("Building engine...")
    start_time = time.time()
    serialized_engine = builder.build_serialized_network(network, config)
    build_time = time.time() - start_time
    
    if serialized_engine is None:
        raise RuntimeError("Failed to build NHWC engine")
    
    # Save engine
    with open(engine_path, "wb") as f:
        f.write(serialized_engine)
    
    print(f"✓ NHWC engine built in {build_time:.2f}s")
    print(f"  Saved to: {engine_path}")
    
    # Deserialize for return
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(serialized_engine)
    
    return engine


def analyze_engine(engine: trt.ICudaEngine, name: str = "Engine") -> Dict:
    """
    Analyze engine and extract statistics.
    
    Args:
        engine: TensorRT engine to analyze
        name: Name for display
        
    Returns:
        Dictionary of statistics
    """
    print(f"\n{'='*80}")
    print(f"Analyzing {name}")
    print(f"{'='*80}")
    
    stats = {
        "num_io_tensors": engine.num_io_tensors,
        "num_layers": engine.num_layers,
        "device_memory": engine.device_memory_size / (1024 * 1024),  # MB
    }
    
    print(f"I/O Tensors: {stats['num_io_tensors']}")
    print(f"Layers: {stats['num_layers']}")
    print(f"Device Memory: {stats['device_memory']:.2f} MB")
    
    # Analyze tensor formats
    print("\nTensor Formats:")
    for i in range(engine.num_io_tensors):
        name_str = engine.get_tensor_name(i)
        shape = engine.get_tensor_shape(name_str)
        dtype = engine.get_tensor_dtype(name_str)
        mode = engine.get_tensor_mode(name_str)
        
        print(f"  {name_str}:")
        print(f"    Shape: {shape}")
        print(f"    Dtype: {dtype}")
        print(f"    Mode: {mode}")
    
    return stats


def benchmark_engine(engine: trt.ICudaEngine,
                    input_data: Dict[str, np.ndarray],
                    num_iterations: int = 100,
                    warmup_iterations: int = 10) -> Dict:
    """
    Benchmark engine inference performance.
    
    Args:
        engine: TensorRT engine
        input_data: Dictionary of input tensors
        num_iterations: Number of benchmark iterations
        warmup_iterations: Number of warmup iterations
        
    Returns:
        Dictionary of benchmark results
    """
    if not PYCUDA_AVAILABLE:
        print("Skipping benchmark (pycuda not available)")
        return {}
    
    print(f"\nBenchmarking engine...")
    print(f"  Warmup iterations: {warmup_iterations}")
    print(f"  Benchmark iterations: {num_iterations}")
    
    # Create execution context
    context = engine.create_execution_context()
    
    # Allocate device memory
    bindings = []
    outputs = {}
    
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        shape = engine.get_tensor_shape(name)
        dtype = engine.get_tensor_dtype(name)
        
        # Convert TRT dtype to numpy dtype
        if dtype == trt.float32:
            np_dtype = np.float32
        elif dtype == trt.float16:
            np_dtype = np.float16
        elif dtype == trt.int8:
            np_dtype = np.int8
        elif dtype == trt.int32:
            np_dtype = np.int32
        else:
            np_dtype = np.float32
        
        # Allocate memory
        size = trt.volume(shape)
        device_mem = cuda.mem_alloc(size * np_dtype().itemsize)
        bindings.append(int(device_mem))
        
        # Copy input data if this is an input tensor
        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            if name in input_data:
                cuda.memcpy_htod(device_mem, input_data[name])
            else:
                # Use dummy data
                dummy_data = np.random.randn(*shape).astype(np_dtype)
                cuda.memcpy_htod(device_mem, dummy_data)
        else:
            outputs[name] = (device_mem, np.empty(shape, dtype=np_dtype))
    
    # Warmup
    for _ in range(warmup_iterations):
        context.execute_v2(bindings)
    
    cuda.Context.synchronize()
    
    # Benchmark
    start_time = time.time()
    for _ in range(num_iterations):
        context.execute_v2(bindings)
    cuda.Context.synchronize()
    end_time = time.time()
    
    # Calculate statistics
    total_time = (end_time - start_time) * 1000  # ms
    avg_time = total_time / num_iterations
    throughput = 1000.0 / avg_time  # FPS
    
    results = {
        "avg_latency_ms": avg_time,
        "throughput_fps": throughput,
        "total_time_ms": total_time,
        "num_iterations": num_iterations
    }
    
    print(f"\nBenchmark Results:")
    print(f"  Average Latency: {avg_time:.4f} ms")
    print(f"  Throughput: {throughput:.2f} FPS")
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Example: NHWC optimization for mixed CNN-Transformer models"
    )
    parser.add_argument("onnx_model", help="Path to ONNX model")
    parser.add_argument("--baseline-engine", default="baseline.engine",
                       help="Path for baseline engine")
    parser.add_argument("--nhwc-engine", default="nhwc_optimized.engine",
                       help="Path for NHWC-optimized engine")
    parser.add_argument("--fp16", action="store_true",
                       help="Enable FP16 precision")
    parser.add_argument("--verbose", "-v", action="store_true",
                       help="Enable verbose logging")
    parser.add_argument("--conv-only", action="store_true",
                       help="Apply NHWC only to convolutions")
    parser.add_argument("--skip-baseline", action="store_true",
                       help="Skip baseline engine build")
    parser.add_argument("--benchmark", action="store_true",
                       help="Run performance benchmark")
    parser.add_argument("--iterations", type=int, default=100,
                       help="Number of benchmark iterations")
    
    args = parser.parse_args()
    
    # Check GPU
    is_blackwell, gpu_name = check_blackwell_gpu()
    print(f"\n{'='*80}")
    print(f"GPU Information")
    print(f"{'='*80}")
    print(f"GPU: {gpu_name}")
    print(f"Blackwell Architecture: {'Yes (SM 100+)' if is_blackwell else 'No'}")
    if is_blackwell:
        print("✓ NHWC optimizations are highly recommended for this GPU")
    else:
        print("⚠ NHWC optimizations may still provide benefits, but are optimized for Blackwell")
    
    try:
        # Build baseline engine
        if not args.skip_baseline:
            baseline_engine = build_baseline_engine(
                args.onnx_model,
                args.baseline_engine,
                fp16=args.fp16,
                verbose=args.verbose
            )
            baseline_stats = analyze_engine(baseline_engine, "Baseline Engine")
        
        # Build NHWC-optimized engine
        nhwc_engine = build_nhwc_engine(
            args.onnx_model,
            args.nhwc_engine,
            fp16=args.fp16,
            verbose=args.verbose,
            conv_only=args.conv_only
        )
        nhwc_stats = analyze_engine(nhwc_engine, "NHWC-Optimized Engine")
        
        # Benchmark if requested
        if args.benchmark and PYCUDA_AVAILABLE:
            print(f"\n{'='*80}")
            print("Performance Benchmark")
            print(f"{'='*80}")
            
            # Create dummy input data
            input_data = {}
            for i in range(nhwc_engine.num_io_tensors):
                name = nhwc_engine.get_tensor_name(i)
                if nhwc_engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                    shape = nhwc_engine.get_tensor_shape(name)
                    dtype = nhwc_engine.get_tensor_dtype(name)
                    
                    if dtype == trt.float32:
                        np_dtype = np.float32
                    elif dtype == trt.float16:
                        np_dtype = np.float16
                    else:
                        np_dtype = np.float32
                    
                    input_data[name] = np.random.randn(*shape).astype(np_dtype)
            
            if not args.skip_baseline:
                print("\nBaseline Engine:")
                baseline_results = benchmark_engine(
                    baseline_engine, input_data, args.iterations
                )
            
            print("\nNHWC-Optimized Engine:")
            nhwc_results = benchmark_engine(
                nhwc_engine, input_data, args.iterations
            )
            
            # Compare results
            if not args.skip_baseline and baseline_results and nhwc_results:
                print(f"\n{'='*80}")
                print("Performance Comparison")
                print(f"{'='*80}")
                
                speedup = baseline_results["avg_latency_ms"] / nhwc_results["avg_latency_ms"]
                latency_reduction = baseline_results["avg_latency_ms"] - nhwc_results["avg_latency_ms"]
                
                print(f"Baseline Latency: {baseline_results['avg_latency_ms']:.4f} ms")
                print(f"NHWC Latency: {nhwc_results['avg_latency_ms']:.4f} ms")
                print(f"Speedup: {speedup:.2f}x")
                print(f"Latency Reduction: {latency_reduction:.4f} ms ({100*(1-1/speedup):.1f}%)")
                
                if speedup > 1.1:
                    print("\n✓ Significant performance improvement with NHWC optimization!")
                elif speedup > 1.0:
                    print("\n✓ Modest performance improvement with NHWC optimization")
                else:
                    print("\n⚠ NHWC optimization did not improve performance")
                    print("  Consider using --conv-only or checking model architecture")
        
        print(f"\n{'='*80}")
        print("Summary")
        print(f"{'='*80}")
        print("✓ Successfully built NHWC-optimized engine")
        print(f"  Baseline engine: {args.baseline_engine}")
        print(f"  NHWC engine: {args.nhwc_engine}")
        print("\nNext steps:")
        print("  1. Verify optimization with trt-engine-explorer")
        print("  2. Profile with Nsight Systems")
        print("  3. Integrate into production pipeline")
        print(f"{'='*80}\n")
        
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        exit(1)


if __name__ == "__main__":
    main()
