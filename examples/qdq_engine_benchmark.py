#!/usr/bin/env python3
"""
QDQ TensorRT Engine Benchmark and Verification Tool

This script benchmarks TensorRT engines and verifies INT8 kernel usage.

Usage:
    python qdq_engine_benchmark.py --engine model_int8.engine
    python qdq_engine_benchmark.py --engine model_int8.engine --compare model_fp16.engine

SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
"""

import argparse
import json
import os
import sys
import time
import numpy as np
import tensorrt as trt

try:
    import pycuda.driver as cuda
    import pycuda.autoinit
    PYCUDA_AVAILABLE = True
except ImportError:
    PYCUDA_AVAILABLE = False
    print("WARNING: pycuda not available. Benchmarking will be disabled.")
    print("Install with: pip install pycuda")


def inspect_engine(engine_file_path, verbose=False):
    """
    Inspect the engine to verify INT8 layers are present.
    
    Args:
        engine_file_path: Path to TensorRT engine file
        verbose: Print detailed layer information
        
    Returns:
        dict: Statistics about the engine
    """
    print("\n" + "="*80)
    print(f"Inspecting Engine: {engine_file_path}")
    print("="*80)
    
    logger = trt.Logger(trt.Logger.WARNING)
    
    try:
        with open(engine_file_path, 'rb') as f:
            runtime = trt.Runtime(logger)
            engine = runtime.deserialize_cuda_engine(f.read())
    except Exception as e:
        print(f"ERROR: Failed to load engine: {e}")
        return None
    
    if engine is None:
        print("ERROR: Failed to deserialize engine")
        return None
    
    # Get basic engine info
    print(f"\nEngine Information:")
    print(f"  Number of IO tensors: {engine.num_io_tensors}")
    
    # Get input/output info
    inputs = []
    outputs = []
    
    for i in range(engine.num_io_tensors):
        tensor_name = engine.get_tensor_name(i)
        tensor_mode = engine.get_tensor_mode(tensor_name)
        tensor_dtype = engine.get_tensor_dtype(tensor_name)
        tensor_shape = engine.get_tensor_shape(tensor_name)
        
        if tensor_mode == trt.TensorIOMode.INPUT:
            inputs.append({
                'name': tensor_name,
                'dtype': tensor_dtype,
                'shape': tensor_shape
            })
        else:
            outputs.append({
                'name': tensor_name,
                'dtype': tensor_dtype,
                'shape': tensor_shape
            })
    
    print(f"\n  Inputs ({len(inputs)}):")
    for inp in inputs:
        print(f"    - {inp['name']}: {inp['dtype']} {inp['shape']}")
    
    print(f"\n  Outputs ({len(outputs)}):")
    for out in outputs:
        print(f"    - {out['name']}: {out['dtype']} {out['shape']}")
    
    # Inspect layers
    print(f"\nInspecting layers...")
    inspector = engine.create_engine_inspector()
    
    # Get layer information in JSON format
    try:
        layer_info_json = inspector.get_engine_information(trt.LayerInformationFormat.JSON)
        layer_info = json.loads(layer_info_json)
        
        # Count precision types
        precision_counts = {}
        int8_layers = []
        
        # The JSON structure varies by TensorRT version
        # Try to extract layer information
        if 'Layers' in layer_info:
            layers = layer_info['Layers']
            for layer in layers:
                if 'Precision' in layer:
                    precision = layer['Precision']
                    precision_counts[precision] = precision_counts.get(precision, 0) + 1
                    
                    if 'INT8' in precision or 'Int8' in precision:
                        int8_layers.append(layer.get('Name', 'Unknown'))
        
        print(f"\nPrecision Statistics:")
        if precision_counts:
            for precision, count in sorted(precision_counts.items()):
                print(f"  {precision}: {count} layers")
        else:
            print("  (Unable to extract precision statistics from this TensorRT version)")
        
        if int8_layers:
            print(f"\n✓ Found {len(int8_layers)} INT8 layers")
            if verbose:
                print("\nINT8 Layers:")
                for layer_name in int8_layers[:10]:  # Show first 10
                    print(f"  - {layer_name}")
                if len(int8_layers) > 10:
                    print(f"  ... and {len(int8_layers) - 10} more")
        else:
            print("\n⚠ WARNING: No INT8 layers detected!")
            print("  This engine may not be using INT8 precision.")
            print("  Possible reasons:")
            print("    1. Model was not built with strongly-typed mode")
            print("    2. QDQ nodes were not present in ONNX model")
            print("    3. TensorRT fused away QDQ nodes without using INT8")
        
        if verbose:
            print("\nFull Layer Information (first 2000 chars):")
            print(layer_info_json[:2000])
            if len(layer_info_json) > 2000:
                print("...")
        
        stats = {
            'num_inputs': len(inputs),
            'num_outputs': len(outputs),
            'precision_counts': precision_counts,
            'int8_layer_count': len(int8_layers),
            'has_int8': len(int8_layers) > 0
        }
        
        return stats
        
    except Exception as e:
        print(f"WARNING: Failed to parse layer information: {e}")
        return {
            'num_inputs': len(inputs),
            'num_outputs': len(outputs),
            'precision_counts': {},
            'int8_layer_count': 0,
            'has_int8': False
        }


def benchmark_engine(engine_file_path, num_iterations=100, warmup_iterations=10):
    """
    Benchmark the engine to measure actual inference time.
    
    Args:
        engine_file_path: Path to TensorRT engine file
        num_iterations: Number of iterations for benchmarking
        warmup_iterations: Number of warmup iterations
        
    Returns:
        dict: Benchmark results
    """
    if not PYCUDA_AVAILABLE:
        print("ERROR: pycuda is required for benchmarking")
        return None
    
    print("\n" + "="*80)
    print(f"Benchmarking Engine: {engine_file_path}")
    print("="*80)
    
    logger = trt.Logger(trt.Logger.WARNING)
    
    try:
        with open(engine_file_path, 'rb') as f:
            runtime = trt.Runtime(logger)
            engine = runtime.deserialize_cuda_engine(f.read())
    except Exception as e:
        print(f"ERROR: Failed to load engine: {e}")
        return None
    
    if engine is None:
        print("ERROR: Failed to deserialize engine")
        return None
    
    context = engine.create_execution_context()
    
    # Allocate buffers
    print("\nAllocating buffers...")
    inputs = []
    outputs = []
    bindings = []
    stream = cuda.Stream()
    
    for i in range(engine.num_io_tensors):
        tensor_name = engine.get_tensor_name(i)
        dtype = trt.nptype(engine.get_tensor_dtype(tensor_name))
        shape = engine.get_tensor_shape(tensor_name)
        
        # Handle dynamic shapes - use default shape
        if -1 in shape:
            # Replace -1 with 1 for simplicity
            shape = tuple(1 if x == -1 else x for x in shape)
            context.set_input_shape(tensor_name, shape)
            print(f"  Set dynamic shape for '{tensor_name}': {shape}")
        
        size = trt.volume(shape)
        
        # Allocate host and device memory
        host_mem = cuda.pagelocked_empty(size, dtype)
        device_mem = cuda.mem_alloc(host_mem.nbytes)
        
        # Fill with random data for inputs
        if engine.get_tensor_mode(tensor_name) == trt.TensorIOMode.INPUT:
            np.copyto(host_mem, np.random.randn(size).astype(dtype))
            cuda.memcpy_htod_async(device_mem, host_mem, stream)
            inputs.append({'host': host_mem, 'device': device_mem, 'name': tensor_name})
        else:
            outputs.append({'host': host_mem, 'device': device_mem, 'name': tensor_name})
        
        # Set tensor address
        context.set_tensor_address(tensor_name, int(device_mem))
    
    print(f"  Allocated {len(inputs)} input buffers")
    print(f"  Allocated {len(outputs)} output buffers")
    
    # Warmup
    print(f"\nWarming up ({warmup_iterations} iterations)...")
    for _ in range(warmup_iterations):
        context.execute_async_v3(stream_handle=stream.handle)
    stream.synchronize()
    
    # Benchmark
    print(f"Benchmarking ({num_iterations} iterations)...")
    
    times = []
    for _ in range(num_iterations):
        start = time.perf_counter()
        context.execute_async_v3(stream_handle=stream.handle)
        stream.synchronize()
        end = time.perf_counter()
        times.append((end - start) * 1000)  # Convert to ms
    
    # Calculate statistics
    times = np.array(times)
    avg_time = np.mean(times)
    std_time = np.std(times)
    min_time = np.min(times)
    max_time = np.max(times)
    p50_time = np.percentile(times, 50)
    p95_time = np.percentile(times, 95)
    p99_time = np.percentile(times, 99)
    
    print("\n" + "="*80)
    print("Benchmark Results")
    print("="*80)
    print(f"  Average latency: {avg_time:.3f} ms")
    print(f"  Std deviation:   {std_time:.3f} ms")
    print(f"  Min latency:     {min_time:.3f} ms")
    print(f"  Max latency:     {max_time:.3f} ms")
    print(f"  P50 latency:     {p50_time:.3f} ms")
    print(f"  P95 latency:     {p95_time:.3f} ms")
    print(f"  P99 latency:     {p99_time:.3f} ms")
    print(f"  Throughput:      {1000/avg_time:.2f} FPS")
    print("="*80)
    
    return {
        'avg_time_ms': avg_time,
        'std_time_ms': std_time,
        'min_time_ms': min_time,
        'max_time_ms': max_time,
        'p50_time_ms': p50_time,
        'p95_time_ms': p95_time,
        'p99_time_ms': p99_time,
        'throughput_fps': 1000/avg_time
    }


def compare_engines(engine1_path, engine2_path, num_iterations=100):
    """
    Compare performance of two engines.
    
    Args:
        engine1_path: Path to first engine
        engine2_path: Path to second engine
        num_iterations: Number of iterations for benchmarking
    """
    print("\n" + "="*80)
    print("Comparing Engines")
    print("="*80)
    
    # Benchmark first engine
    print(f"\nEngine 1: {engine1_path}")
    results1 = benchmark_engine(engine1_path, num_iterations)
    
    # Benchmark second engine
    print(f"\nEngine 2: {engine2_path}")
    results2 = benchmark_engine(engine2_path, num_iterations)
    
    if results1 is None or results2 is None:
        print("ERROR: Failed to benchmark one or both engines")
        return
    
    # Compare results
    print("\n" + "="*80)
    print("Comparison Summary")
    print("="*80)
    
    speedup = results2['avg_time_ms'] / results1['avg_time_ms']
    
    print(f"\nEngine 1 (baseline): {os.path.basename(engine1_path)}")
    print(f"  Average latency: {results1['avg_time_ms']:.3f} ms")
    print(f"  Throughput:      {results1['throughput_fps']:.2f} FPS")
    
    print(f"\nEngine 2: {os.path.basename(engine2_path)}")
    print(f"  Average latency: {results2['avg_time_ms']:.3f} ms")
    print(f"  Throughput:      {results2['throughput_fps']:.2f} FPS")
    
    print(f"\nSpeedup: {speedup:.2f}x")
    
    if speedup > 1.0:
        print(f"✓ Engine 1 is {speedup:.2f}x faster than Engine 2")
    elif speedup < 1.0:
        print(f"⚠ Engine 2 is {1/speedup:.2f}x faster than Engine 1")
    else:
        print("⚠ Engines have similar performance")
    
    # Get file sizes
    size1 = os.path.getsize(engine1_path) / (1024 ** 2)
    size2 = os.path.getsize(engine2_path) / (1024 ** 2)
    
    print(f"\nFile Sizes:")
    print(f"  Engine 1: {size1:.2f} MB")
    print(f"  Engine 2: {size2:.2f} MB")
    print(f"  Size ratio: {size2/size1:.2f}x")
    
    print("="*80)


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark and verify TensorRT engines",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Inspect and benchmark an engine
  python qdq_engine_benchmark.py --engine model_int8.engine
  
  # Compare two engines
  python qdq_engine_benchmark.py --engine model_int8.engine --compare model_fp16.engine
  
  # Inspect only (no benchmark)
  python qdq_engine_benchmark.py --engine model_int8.engine --inspect-only
  
  # Verbose inspection
  python qdq_engine_benchmark.py --engine model_int8.engine --verbose
        """
    )
    
    parser.add_argument(
        "--engine",
        type=str,
        required=True,
        help="Path to TensorRT engine file"
    )
    
    parser.add_argument(
        "--compare",
        type=str,
        help="Path to second engine for comparison"
    )
    
    parser.add_argument(
        "--iterations",
        type=int,
        default=100,
        help="Number of benchmark iterations (default: 100)"
    )
    
    parser.add_argument(
        "--warmup",
        type=int,
        default=10,
        help="Number of warmup iterations (default: 10)"
    )
    
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="Only inspect engine, skip benchmarking"
    )
    
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose output"
    )
    
    args = parser.parse_args()
    
    # Check if engine file exists
    if not os.path.exists(args.engine):
        print(f"ERROR: Engine file not found: {args.engine}")
        return 1
    
    if args.compare and not os.path.exists(args.compare):
        print(f"ERROR: Comparison engine file not found: {args.compare}")
        return 1
    
    # Inspect engine
    stats = inspect_engine(args.engine, verbose=args.verbose)
    
    if stats is None:
        return 1
    
    # Check if INT8 is being used
    if not stats['has_int8']:
        print("\n" + "!"*80)
        print("WARNING: Engine does not appear to be using INT8!")
        print("!"*80)
        print("\nPossible solutions:")
        print("1. Rebuild engine with strongly-typed mode (TensorRT 10.x+)")
        print("2. Verify QDQ nodes are present in ONNX model")
        print("3. Use precision constraints flags (TensorRT 8.x/9.x)")
        print("\nSee ISSUE_4554_ANALYSIS_AND_SOLUTION.md for detailed instructions.")
        print("!"*80)
    
    # Benchmark if requested
    if not args.inspect_only:
        if args.compare:
            compare_engines(args.engine, args.compare, args.iterations)
        else:
            benchmark_engine(args.engine, args.iterations, args.warmup)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
