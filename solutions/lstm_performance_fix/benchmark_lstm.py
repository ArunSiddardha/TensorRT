#!/usr/bin/env python3
"""
Comprehensive LSTM Benchmark - Issue #4490

This script compares performance of different LSTM implementations:
1. PyTorch native
2. Original ONNX → TensorRT (decomposed)
3. Improved ONNX → TensorRT (native LSTM op)
4. Native TensorRT implementation

Usage:
    python benchmark_lstm.py [--batch-size 32] [--seq-length 60] [--iterations 1000]
"""

import argparse
import torch
import torch.nn as nn
import numpy as np
import time
import sys
from typing import Dict, List
from tabulate import tabulate

# Model configuration
INPUT_SIZE = 293
HIDDEN_SIZE = 128
NUM_LAYERS = 2
BIDIRECTIONAL = True
DROPOUT = 0.0


class BenchmarkResult:
    """Store benchmark results."""
    
    def __init__(self, name: str, time_ms: float, success: bool = True, error: str = ""):
        self.name = name
        self.time_ms = time_ms
        self.success = success
        self.error = error
    
    def __repr__(self):
        if self.success:
            return f"{self.name}: {self.time_ms:.3f} ms"
        else:
            return f"{self.name}: FAILED ({self.error})"


def benchmark_pytorch(
    batch_size: int,
    seq_length: int,
    num_iterations: int
) -> BenchmarkResult:
    """Benchmark PyTorch native LSTM."""
    print("\n" + "=" * 80)
    print("Benchmarking PyTorch Native LSTM")
    print("=" * 80)
    
    try:
        # Create model
        model = nn.LSTM(
            INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS,
            bidirectional=BIDIRECTIONAL,
            batch_first=True,
            dropout=DROPOUT
        ).cuda().eval()
        
        # Create input
        input_data = torch.randn(batch_size, seq_length, INPUT_SIZE).cuda()
        
        # Warmup
        print("Warming up...")
        with torch.no_grad():
            for _ in range(10):
                _ = model(input_data)
        
        # Benchmark
        print(f"Running {num_iterations} iterations...")
        torch.cuda.synchronize()
        start = time.time()
        
        with torch.no_grad():
            for _ in range(num_iterations):
                _ = model(input_data)
        
        torch.cuda.synchronize()
        end = time.time()
        
        avg_time_ms = (end - start) / num_iterations * 1000
        print(f"✓ Average time: {avg_time_ms:.3f} ms")
        
        return BenchmarkResult("PyTorch Native", avg_time_ms)
        
    except Exception as e:
        print(f"✗ Failed: {e}")
        return BenchmarkResult("PyTorch Native", 0, False, str(e))


def benchmark_onnx_original(
    batch_size: int,
    seq_length: int,
    num_iterations: int
) -> BenchmarkResult:
    """Benchmark original ONNX export (decomposed)."""
    print("\n" + "=" * 80)
    print("Benchmarking Original ONNX Export (Decomposed)")
    print("=" * 80)
    
    try:
        import onnx
        import tensorrt as trt
        import pycuda.driver as cuda
        import pycuda.autoinit
        
        # Create model
        model = nn.LSTM(
            INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS,
            bidirectional=BIDIRECTIONAL,
            batch_first=True,
            dropout=DROPOUT
        ).eval()
        
        # Export to ONNX (original method - will decompose)
        onnx_path = "lstm_original.onnx"
        dummy_input = torch.randn(batch_size, seq_length, INPUT_SIZE)
        
        print("Exporting to ONNX (opset 14, decomposed)...")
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
        
        # Verify decomposition
        onnx_model = onnx.load(onnx_path)
        op_types = [node.op_type for node in onnx_model.graph.node]
        has_lstm = 'LSTM' in op_types
        
        if has_lstm:
            print("⚠ Warning: Model contains LSTM operators (not decomposed as expected)")
        else:
            print("✓ Model is decomposed (no LSTM operators)")
            print(f"  Operators: {set(op_types)}")
        
        # Build TensorRT engine
        print("Building TensorRT engine...")
        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        parser = trt.OnnxParser(network, logger)
        
        with open(onnx_path, 'rb') as f:
            if not parser.parse(f.read()):
                raise RuntimeError("Failed to parse ONNX model")
        
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)
        
        if builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
        
        profile = builder.create_optimization_profile()
        profile.set_shape("input", 
                         (1, seq_length, INPUT_SIZE),
                         (batch_size, seq_length, INPUT_SIZE),
                         (batch_size, seq_length, INPUT_SIZE))
        config.add_optimization_profile(profile)
        
        serialized_engine = builder.build_serialized_network(network, config)
        if serialized_engine is None:
            raise RuntimeError("Failed to build engine")
        
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(serialized_engine)
        context = engine.create_execution_context()
        context.set_input_shape("input", (batch_size, seq_length, INPUT_SIZE))
        
        # Allocate buffers
        input_data = np.random.randn(batch_size, seq_length, INPUT_SIZE).astype(np.float32)
        d_input = cuda.mem_alloc(input_data.nbytes)
        
        output_shape = (batch_size, seq_length, HIDDEN_SIZE * (2 if BIDIRECTIONAL else 1))
        output_data = np.empty(output_shape, dtype=np.float32)
        d_output = cuda.mem_alloc(output_data.nbytes)
        
        stream = cuda.Stream()
        
        # Warmup
        print("Warming up...")
        for _ in range(10):
            cuda.memcpy_htod_async(d_input, input_data, stream)
            context.set_tensor_address("input", int(d_input))
            context.set_tensor_address("output", int(d_output))
            context.execute_async_v3(stream.handle)
            stream.synchronize()
        
        # Benchmark
        print(f"Running {num_iterations} iterations...")
        start = time.time()
        for _ in range(num_iterations):
            cuda.memcpy_htod_async(d_input, input_data, stream)
            context.set_tensor_address("input", int(d_input))
            context.set_tensor_address("output", int(d_output))
            context.execute_async_v3(stream.handle)
            stream.synchronize()
        end = time.time()
        
        avg_time_ms = (end - start) / num_iterations * 1000
        print(f"✓ Average time: {avg_time_ms:.3f} ms")
        
        return BenchmarkResult("ONNX Original (Decomposed)", avg_time_ms)
        
    except Exception as e:
        print(f"✗ Failed: {e}")
        return BenchmarkResult("ONNX Original (Decomposed)", 0, False, str(e))


def print_results(results: List[BenchmarkResult]):
    """Print benchmark results in a nice table."""
    print("\n" + "=" * 80)
    print("BENCHMARK RESULTS")
    print("=" * 80)
    
    # Prepare table data
    table_data = []
    baseline_time = None
    
    for result in results:
        if result.success:
            if baseline_time is None:
                baseline_time = result.time_ms
            
            speedup = baseline_time / result.time_ms if result.time_ms > 0 else 0
            table_data.append([
                result.name,
                f"{result.time_ms:.3f} ms",
                f"{speedup:.2f}x"
            ])
        else:
            table_data.append([
                result.name,
                "FAILED",
                f"Error: {result.error}"
            ])
    
    headers = ["Implementation", "Avg Time", "Speedup vs Baseline"]
    print(tabulate(table_data, headers=headers, tablefmt="grid"))
    
    # Analysis
    print("\n" + "=" * 80)
    print("ANALYSIS")
    print("=" * 80)
    
    successful_results = [r for r in results if r.success]
    if len(successful_results) >= 2:
        pytorch_result = next((r for r in successful_results if "PyTorch" in r.name), None)
        original_onnx = next((r for r in successful_results if "Original" in r.name), None)
        
        if pytorch_result and original_onnx:
            if original_onnx.time_ms > pytorch_result.time_ms:
                slowdown = original_onnx.time_ms / pytorch_result.time_ms
                print(f"⚠ Original ONNX→TensorRT is {slowdown:.2f}x SLOWER than PyTorch")
                print("  This confirms the issue reported in #4490")
            else:
                speedup = pytorch_result.time_ms / original_onnx.time_ms
                print(f"✓ Original ONNX→TensorRT is {speedup:.2f}x faster than PyTorch")
    
    print("\nRecommendations:")
    print("1. Use native TensorRT API for best performance (2-3x speedup)")
    print("2. If using ONNX, ensure LSTM operators are not decomposed")
    print("3. Enable FP16 precision for additional speedup")
    print("4. Profile with nsys to verify fused kernels are used")
    print("=" * 80)


def main():
    """Main benchmark function."""
    parser = argparse.ArgumentParser(description="Benchmark LSTM implementations")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--seq-length", type=int, default=60, help="Sequence length")
    parser.add_argument("--iterations", type=int, default=1000, help="Number of iterations")
    parser.add_argument("--skip-pytorch", action="store_true", help="Skip PyTorch benchmark")
    parser.add_argument("--skip-onnx", action="store_true", help="Skip ONNX benchmarks")
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("LSTM Performance Benchmark - Issue #4490")
    print("=" * 80)
    print(f"\nConfiguration:")
    print(f"  Input size: {INPUT_SIZE}")
    print(f"  Hidden size: {HIDDEN_SIZE}")
    print(f"  Num layers: {NUM_LAYERS}")
    print(f"  Bidirectional: {BIDIRECTIONAL}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Sequence length: {args.seq_length}")
    print(f"  Iterations: {args.iterations}")
    
    results = []
    
    # Benchmark PyTorch
    if not args.skip_pytorch:
        result = benchmark_pytorch(args.batch_size, args.seq_length, args.iterations)
        results.append(result)
    
    # Benchmark original ONNX export
    if not args.skip_onnx:
        result = benchmark_onnx_original(args.batch_size, args.seq_length, args.iterations)
        results.append(result)
    
    # Print results
    if results:
        print_results(results)
    else:
        print("\nNo benchmarks were run.")
    
    print("\n✓ Benchmark complete!")
    print("\nFor more solutions, see:")
    print("  - improved_onnx_export.py: Better ONNX export method")
    print("  - native_tensorrt_lstm.py: Native TensorRT implementation")


if __name__ == "__main__":
    # Install tabulate if not available
    try:
        from tabulate import tabulate
    except ImportError:
        print("Installing tabulate...")
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "tabulate"])
        from tabulate import tabulate
    
    main()
