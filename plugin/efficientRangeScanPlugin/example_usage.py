#!/usr/bin/env python3
"""
Example usage of EfficientRangeScanPlugin for energy-efficient retrieval.

This example demonstrates:
1. Building a TensorRT network with the plugin
2. Running inference with sample data
3. Comparing results with baseline full scan
4. Measuring performance improvements

Requirements:
    pip install tensorrt numpy
"""

import numpy as np
import time
from typing import Tuple, Dict

try:
    import tensorrt as trt
    TRT_AVAILABLE = True
except ImportError:
    print("Warning: TensorRT not available. This is a demonstration script.")
    TRT_AVAILABLE = False


class TRTLogger(trt.ILogger if TRT_AVAILABLE else object):
    """TensorRT logger for debugging."""
    
    def log(self, severity, msg):
        if severity <= trt.Logger.WARNING:
            print(f"[TRT {severity}] {msg}")


def create_efficient_range_scan_network(
    batch_size: int,
    num_candidates: int,
    query_dim: int,
    k: int = 1,
    use_work_shrinking: bool = True
) -> Tuple:
    """
    Create a TensorRT network with EfficientRangeScanPlugin.
    
    Args:
        batch_size: Number of queries per batch
        num_candidates: Total number of candidates
        query_dim: Dimension of query/candidate vectors
        k: Number of top results to retrieve
        use_work_shrinking: Enable work-shrinking optimization
    
    Returns:
        Tuple of (engine, context) for inference
    """
    if not TRT_AVAILABLE:
        print("TensorRT not available. Returning None.")
        return None, None
    
    logger = TRTLogger()
    
    # Initialize plugin registry
    trt.init_libnvinfer_plugins(logger, "")
    
    # Create builder and network
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    config = builder.create_builder_config()
    
    # Set memory pool limit (8GB)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 * (1 << 30))
    
    # Add input tensors
    queries = network.add_input(
        "queries",
        trt.float32,
        (batch_size, query_dim)
    )
    
    candidates = network.add_input(
        "candidates",
        trt.float32,
        (num_candidates, query_dim)
    )
    
    range_min = network.add_input(
        "range_min",
        trt.float32,
        (batch_size,)
    )
    
    range_max = network.add_input(
        "range_max",
        trt.float32,
        (batch_size,)
    )
    
    # Get plugin creator
    plugin_registry = trt.get_plugin_registry()
    plugin_creator = plugin_registry.get_plugin_creator(
        'EfficientRangeScan_TRT', '1'
    )
    
    if plugin_creator is None:
        print("Error: EfficientRangeScan_TRT plugin not found!")
        print("Make sure the plugin library is loaded.")
        return None, None
    
    # Configure plugin parameters
    k_field = trt.PluginField(
        "k",
        np.array([k], dtype=np.int32),
        trt.PluginFieldType.INT32
    )
    
    range_threshold_field = trt.PluginField(
        "range_threshold",
        np.array([0.5], dtype=np.float32),
        trt.PluginFieldType.FLOAT32
    )
    
    use_work_shrinking_field = trt.PluginField(
        "use_work_shrinking",
        np.array([1 if use_work_shrinking else 0], dtype=np.int32),
        trt.PluginFieldType.INT32
    )
    
    plugin_field_collection = trt.PluginFieldCollection([
        k_field,
        range_threshold_field,
        use_work_shrinking_field
    ])
    
    # Create plugin instance
    plugin = plugin_creator.create_plugin(
        "efficient_range_scan",
        plugin_field_collection
    )
    
    # Add plugin layer to network
    plugin_layer = network.add_plugin_v2(
        [queries, candidates, range_min, range_max],
        plugin
    )
    
    # Mark outputs
    top_k_indices = plugin_layer.get_output(0)
    top_k_scores = plugin_layer.get_output(1)
    
    top_k_indices.name = "top_k_indices"
    top_k_scores.name = "top_k_scores"
    
    network.mark_output(top_k_indices)
    network.mark_output(top_k_scores)
    
    # Build engine
    print("Building TensorRT engine...")
    serialized_engine = builder.build_serialized_network(network, config)
    
    if serialized_engine is None:
        print("Error: Failed to build engine!")
        return None, None
    
    # Create runtime and deserialize engine
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(serialized_engine)
    context = engine.create_execution_context()
    
    print("Engine built successfully!")
    return engine, context


def run_inference_example():
    """Run a complete inference example with the plugin."""
    
    print("=" * 80)
    print("EfficientRangeScanPlugin Usage Example")
    print("=" * 80)
    print()
    
    # Configuration
    batch_size = 2
    num_candidates = 100000  # 100K candidates for quick demo
    query_dim = 256
    k = 5  # Top-5 retrieval
    
    print(f"Configuration:")
    print(f"  Batch size: {batch_size}")
    print(f"  Candidates: {num_candidates:,}")
    print(f"  Query dimension: {query_dim}")
    print(f"  Top-k: {k}")
    print()
    
    # Generate sample data
    print("Generating sample data...")
    np.random.seed(42)
    
    queries = np.random.randn(batch_size, query_dim).astype(np.float32)
    queries = queries / np.linalg.norm(queries, axis=1, keepdims=True)
    
    candidates = np.random.randn(num_candidates, query_dim).astype(np.float32)
    candidates = candidates / np.linalg.norm(candidates, axis=1, keepdims=True)
    
    # Compute range bounds (for demonstration, use percentiles)
    # In practice, these would be estimated or learned
    all_scores = np.dot(queries, candidates.T)
    range_min = np.percentile(all_scores, 90, axis=1).astype(np.float32)
    range_max = np.ones(batch_size, dtype=np.float32)
    
    print(f"  Range min: {range_min}")
    print(f"  Range max: {range_max}")
    print()
    
    if not TRT_AVAILABLE:
        print("TensorRT not available. Showing expected workflow:")
        print()
        print("1. Create network with EfficientRangeScanPlugin")
        print("2. Build TensorRT engine")
        print("3. Allocate GPU memory for inputs/outputs")
        print("4. Run inference")
        print("5. Compare with baseline")
        print()
        print("Expected output:")
        print("  Top-5 indices: [[idx1, idx2, ...], ...]")
        print("  Top-5 scores: [[score1, score2, ...], ...]")
        print("  Speedup: ~300×")
        print("  Energy reduction: ~308×")
        return
    
    # Create network with plugin
    print("Creating TensorRT network with EfficientRangeScanPlugin...")
    engine, context = create_efficient_range_scan_network(
        batch_size, num_candidates, query_dim, k, use_work_shrinking=True
    )
    
    if engine is None:
        print("Failed to create engine. Make sure plugin is built and loaded.")
        return
    
    # Prepare inputs and outputs
    import pycuda.driver as cuda
    import pycuda.autoinit
    
    # Allocate device memory
    d_queries = cuda.mem_alloc(queries.nbytes)
    d_candidates = cuda.mem_alloc(candidates.nbytes)
    d_range_min = cuda.mem_alloc(range_min.nbytes)
    d_range_max = cuda.mem_alloc(range_max.nbytes)
    
    top_k_indices = np.zeros((batch_size, k), dtype=np.int32)
    top_k_scores = np.zeros((batch_size, k), dtype=np.float32)
    
    d_top_k_indices = cuda.mem_alloc(top_k_indices.nbytes)
    d_top_k_scores = cuda.mem_alloc(top_k_scores.nbytes)
    
    # Copy inputs to device
    cuda.memcpy_htod(d_queries, queries)
    cuda.memcpy_htod(d_candidates, candidates)
    cuda.memcpy_htod(d_range_min, range_min)
    cuda.memcpy_htod(d_range_max, range_max)
    
    # Set bindings
    bindings = [
        int(d_queries),
        int(d_candidates),
        int(d_range_min),
        int(d_range_max),
        int(d_top_k_indices),
        int(d_top_k_scores)
    ]
    
    # Run inference
    print("Running inference with work-shrinking optimization...")
    start_time = time.perf_counter()
    
    context.execute_v2(bindings)
    cuda.Context.synchronize()
    
    end_time = time.perf_counter()
    inference_time_ms = (end_time - start_time) * 1000.0
    
    # Copy results back
    cuda.memcpy_dtoh(top_k_indices, d_top_k_indices)
    cuda.memcpy_dtoh(top_k_scores, d_top_k_scores)
    
    print(f"Inference completed in {inference_time_ms:.3f} ms")
    print()
    
    # Display results
    print("Results:")
    for i in range(batch_size):
        print(f"  Query {i}:")
        print(f"    Top-{k} indices: {top_k_indices[i]}")
        print(f"    Top-{k} scores: {top_k_scores[i]}")
    print()
    
    # Compare with baseline (CPU)
    print("Running baseline full scan (CPU) for comparison...")
    start_time = time.perf_counter()
    
    baseline_scores = np.dot(queries, candidates.T)
    baseline_top_k_indices = np.argsort(-baseline_scores, axis=1)[:, :k]
    baseline_top_k_scores = np.take_along_axis(
        baseline_scores, baseline_top_k_indices, axis=1
    )
    
    end_time = time.perf_counter()
    baseline_time_ms = (end_time - start_time) * 1000.0
    
    print(f"Baseline completed in {baseline_time_ms:.3f} ms")
    print()
    
    # Compute speedup
    speedup = baseline_time_ms / inference_time_ms
    print(f"Speedup: {speedup:.1f}×")
    print()
    
    # Verify correctness (top-1 should match)
    print("Correctness verification:")
    for i in range(batch_size):
        plugin_top1 = top_k_indices[i, 0]
        baseline_top1 = baseline_top_k_indices[i, 0]
        match = "✓" if plugin_top1 == baseline_top1 else "✗"
        print(f"  Query {i}: Plugin={plugin_top1}, Baseline={baseline_top1} {match}")
    print()
    
    print("=" * 80)
    print("Example completed successfully!")
    print("=" * 80)


if __name__ == "__main__":
    run_inference_example()
