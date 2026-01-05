#!/usr/bin/env python3
"""
TensorRT Engine Benchmark Script

This script benchmarks TensorRT engines to verify performance improvements
from INT8 quantization.

Usage:
    python benchmark_engine.py --engine model.engine --input-shape 1,3,640,640
    python benchmark_engine.py --engine model.engine --input-shape 1,3,640,640 --iterations 1000

SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
"""

import argparse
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
    print("Warning: pycuda not available. Install with: pip install pycuda")


class TRTInference:
    """TensorRT inference wrapper."""
    
    def __init__(self, engine_path, verbose=False):
        """
        Initialize TensorRT inference.
        
        Args:
            engine_path: Path to TensorRT engine file
            verbose: Enable verbose logging
        """
        self.logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
        
        # Load engine
        print(f"Loading engine from: {engine_path}")
        with open(engine_path, 'rb') as f:
            runtime = trt.Runtime(self.logger)
            self.engine = runtime.deserialize_cuda_engine(f.read())
        
        if self.engine is None:
            raise RuntimeError("Failed to load engine")
        
        self.context = self.engine.create_execution_context()
        
        # Get binding information
        self.bindings = []
        self.inputs = []
        self.outputs = []
        self.allocations = []
        
        for i in range(self.engine.num_bindings):
            is_input = self.engine.binding_is_input(i)
            name = self.engine.get_binding_name(i)
            dtype = self.engine.get_binding_dtype(i)
            shape = self.engine.get_binding_shape(i)
            
            if is_input:
                self.inputs.append({'index': i, 'name': name, 'dtype': dtype, 'shape': shape})
            else:
                self.outputs.append({'index': i, 'name': name, 'dtype': dtype, 'shape': shape})
        
        print(f"Engine loaded successfully")
        print(f"  Inputs: {len(self.inputs)}")
        print(f"  Outputs: {len(self.outputs)}")
    
    def allocate_buffers(self, input_shapes=None):
        """
        Allocate GPU buffers for inference.
        
        Args:
            input_shapes: Dictionary of {input_name: shape} for dynamic shapes
        """
        if not PYCUDA_AVAILABLE:
            raise RuntimeError("pycuda is required for buffer allocation")
        
        self.allocations = []
        self.bindings = [0] * self.engine.num_bindings
        
        # Allocate input buffers
        for inp in self.inputs:
            shape = inp['shape']
            
            # Handle dynamic shapes
            if input_shapes and inp['name'] in input_shapes:
                shape = input_shapes[inp['name']]
                self.context.set_binding_shape(inp['index'], shape)
            
            # Convert shape to list (handle -1 for dynamic dims)
            shape_list = list(shape)
            if -1 in shape_list:
                raise RuntimeError(f"Dynamic shape not resolved for input {inp['name']}: {shape}")
            
            size = np.prod(shape_list)
            dtype = trt.nptype(inp['dtype'])
            
            # Allocate host and device memory
            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)
            
            self.allocations.append({
                'host': host_mem,
                'device': device_mem,
                'shape': shape_list,
                'dtype': dtype,
                'is_input': True
            })
            
            self.bindings[inp['index']] = int(device_mem)
        
        # Allocate output buffers
        for out in self.outputs:
            shape = self.context.get_binding_shape(out['index'])
            shape_list = list(shape)
            
            if -1 in shape_list:
                raise RuntimeError(f"Dynamic shape not resolved for output {out['name']}: {shape}")
            
            size = np.prod(shape_list)
            dtype = trt.nptype(out['dtype'])
            
            # Allocate host and device memory
            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)
            
            self.allocations.append({
                'host': host_mem,
                'device': device_mem,
                'shape': shape_list,
                'dtype': dtype,
                'is_input': False
            })
            
            self.bindings[out['index']] = int(device_mem)
        
        print("Buffers allocated successfully")
    
    def infer(self, input_data):
        """
        Run inference.
        
        Args:
            input_data: Dictionary of {input_name: numpy_array} or single numpy array
            
        Returns:
            Dictionary of {output_name: numpy_array} or single numpy array
        """
        if not PYCUDA_AVAILABLE:
            raise RuntimeError("pycuda is required for inference")
        
        # Copy input data to device
        if isinstance(input_data, dict):
            for i, inp in enumerate(self.inputs):
                if inp['name'] in input_data:
                    data = input_data[inp['name']].ravel()
                    self.allocations[i]['host'][:] = data
                    cuda.memcpy_htod(self.allocations[i]['device'], self.allocations[i]['host'])
        else:
            # Single input
            data = input_data.ravel()
            self.allocations[0]['host'][:] = data
            cuda.memcpy_htod(self.allocations[0]['device'], self.allocations[0]['host'])
        
        # Run inference
        self.context.execute_v2(bindings=self.bindings)
        
        # Copy output data from device
        outputs = {}
        output_idx = len(self.inputs)
        
        for i, out in enumerate(self.outputs):
            cuda.memcpy_dtoh(self.allocations[output_idx + i]['host'], 
                           self.allocations[output_idx + i]['device'])
            
            output_data = self.allocations[output_idx + i]['host'].reshape(
                self.allocations[output_idx + i]['shape']
            )
            outputs[out['name']] = output_data
        
        if len(outputs) == 1:
            return list(outputs.values())[0]
        return outputs


def benchmark(engine_path, input_shape, num_iterations=100, warmup_iterations=10, 
             batch_sizes=None, verbose=False):
    """
    Benchmark TensorRT engine.
    
    Args:
        engine_path: Path to TensorRT engine
        input_shape: Input shape as tuple (e.g., (1, 3, 640, 640))
        num_iterations: Number of iterations for benchmarking
        warmup_iterations: Number of warmup iterations
        batch_sizes: List of batch sizes to test (for dynamic batch)
        verbose: Enable verbose logging
    """
    print("\n" + "="*60)
    print(f"Benchmarking: {os.path.basename(engine_path)}")
    print("="*60 + "\n")
    
    if not PYCUDA_AVAILABLE:
        print("ERROR: pycuda is required for benchmarking")
        print("Install with: pip install pycuda")
        return None
    
    # Initialize inference
    trt_infer = TRTInference(engine_path, verbose=verbose)
    
    # Prepare input shapes
    if batch_sizes:
        shapes_to_test = []
        for bs in batch_sizes:
            shape = list(input_shape)
            shape[0] = bs
            shapes_to_test.append(tuple(shape))
    else:
        shapes_to_test = [input_shape]
    
    results = []
    
    for test_shape in shapes_to_test:
        print(f"\nTesting with input shape: {test_shape}")
        
        # Allocate buffers
        input_shapes = {trt_infer.inputs[0]['name']: test_shape}
        trt_infer.allocate_buffers(input_shapes)
        
        # Create random input data
        input_data = np.random.randn(*test_shape).astype(np.float32)
        
        # Warmup
        print(f"Warming up ({warmup_iterations} iterations)...")
        for _ in range(warmup_iterations):
            _ = trt_infer.infer(input_data)
        
        # Synchronize
        cuda.Context.synchronize()
        
        # Benchmark
        print(f"Benchmarking ({num_iterations} iterations)...")
        latencies = []
        
        for _ in range(num_iterations):
            start = time.time()
            _ = trt_infer.infer(input_data)
            cuda.Context.synchronize()
            end = time.time()
            latencies.append((end - start) * 1000)  # Convert to ms
        
        # Calculate statistics
        latencies = np.array(latencies)
        avg_latency = np.mean(latencies)
        std_latency = np.std(latencies)
        min_latency = np.min(latencies)
        max_latency = np.max(latencies)
        p50_latency = np.percentile(latencies, 50)
        p95_latency = np.percentile(latencies, 95)
        p99_latency = np.percentile(latencies, 99)
        
        throughput = 1000.0 / avg_latency  # FPS
        batch_size = test_shape[0]
        samples_per_sec = throughput * batch_size
        
        # Print results
        print("\n" + "-"*60)
        print("Results:")
        print("-"*60)
        print(f"  Batch Size:        {batch_size}")
        print(f"  Average Latency:   {avg_latency:.2f} ms")
        print(f"  Std Dev:           {std_latency:.2f} ms")
        print(f"  Min Latency:       {min_latency:.2f} ms")
        print(f"  Max Latency:       {max_latency:.2f} ms")
        print(f"  P50 Latency:       {p50_latency:.2f} ms")
        print(f"  P95 Latency:       {p95_latency:.2f} ms")
        print(f"  P99 Latency:       {p99_latency:.2f} ms")
        print(f"  Throughput:        {throughput:.2f} FPS")
        print(f"  Samples/sec:       {samples_per_sec:.2f}")
        print("-"*60)
        
        results.append({
            'shape': test_shape,
            'batch_size': batch_size,
            'avg_latency': avg_latency,
            'std_latency': std_latency,
            'min_latency': min_latency,
            'max_latency': max_latency,
            'p50_latency': p50_latency,
            'p95_latency': p95_latency,
            'p99_latency': p99_latency,
            'throughput': throughput,
            'samples_per_sec': samples_per_sec
        })
    
    return results


def compare_engines(engine_paths, input_shape, num_iterations=100):
    """
    Compare performance of multiple engines.
    
    Args:
        engine_paths: List of engine paths to compare
        input_shape: Input shape as tuple
        num_iterations: Number of iterations for benchmarking
    """
    print("\n" + "="*60)
    print("Comparing Engines")
    print("="*60 + "\n")
    
    all_results = {}
    
    for engine_path in engine_paths:
        if not os.path.exists(engine_path):
            print(f"WARNING: Engine not found: {engine_path}")
            continue
        
        results = benchmark(engine_path, input_shape, num_iterations)
        if results:
            all_results[engine_path] = results[0]
    
    if len(all_results) < 2:
        print("Need at least 2 engines to compare")
        return
    
    # Print comparison table
    print("\n" + "="*60)
    print("Comparison Summary")
    print("="*60 + "\n")
    
    print(f"{'Engine':<30} {'Latency (ms)':<15} {'Throughput (FPS)':<20} {'Speedup':<10}")
    print("-"*80)
    
    baseline_latency = None
    baseline_name = None
    
    for engine_path, result in all_results.items():
        engine_name = os.path.basename(engine_path)
        latency = result['avg_latency']
        throughput = result['throughput']
        
        if baseline_latency is None:
            baseline_latency = latency
            baseline_name = engine_name
            speedup_str = "1.00x (baseline)"
        else:
            speedup = baseline_latency / latency
            speedup_str = f"{speedup:.2f}x"
        
        print(f"{engine_name:<30} {latency:<15.2f} {throughput:<20.2f} {speedup_str:<10}")
    
    print("-"*80)
    print(f"\nBaseline: {baseline_name}")


def main():
    parser = argparse.ArgumentParser(
        description='Benchmark TensorRT engines',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Benchmark single engine
  python benchmark_engine.py --engine model.engine --input-shape 1,3,640,640
  
  # Benchmark with more iterations
  python benchmark_engine.py --engine model.engine --input-shape 1,3,640,640 --iterations 1000
  
  # Compare multiple engines
  python benchmark_engine.py --compare model_fp16.engine model_int8.engine --input-shape 1,3,640,640
  
  # Test multiple batch sizes
  python benchmark_engine.py --engine model.engine --input-shape 1,3,640,640 --batch-sizes 1,2,4,8
        """
    )
    
    parser.add_argument('--engine', type=str, help='Path to TensorRT engine')
    parser.add_argument('--compare', nargs='+', help='Compare multiple engines')
    parser.add_argument('--input-shape', type=str, required=True,
                       help='Input shape (e.g., 1,3,640,640)')
    parser.add_argument('--iterations', type=int, default=100,
                       help='Number of benchmark iterations (default: 100)')
    parser.add_argument('--warmup', type=int, default=10,
                       help='Number of warmup iterations (default: 10)')
    parser.add_argument('--batch-sizes', type=str, default=None,
                       help='Comma-separated batch sizes to test (e.g., 1,2,4,8)')
    parser.add_argument('--verbose', action='store_true',
                       help='Enable verbose logging')
    
    args = parser.parse_args()
    
    # Parse input shape
    input_shape = tuple(map(int, args.input_shape.split(',')))
    
    # Parse batch sizes
    batch_sizes = None
    if args.batch_sizes:
        batch_sizes = list(map(int, args.batch_sizes.split(',')))
    
    # Run benchmark or comparison
    if args.compare:
        compare_engines(args.compare, input_shape, args.iterations)
    elif args.engine:
        if not os.path.exists(args.engine):
            print(f"ERROR: Engine not found: {args.engine}")
            sys.exit(1)
        
        benchmark(args.engine, input_shape, args.iterations, args.warmup, 
                 batch_sizes, args.verbose)
    else:
        print("ERROR: Must specify --engine or --compare")
        parser.print_help()
        sys.exit(1)


if __name__ == '__main__':
    main()
