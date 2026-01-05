#!/usr/bin/env python3
"""
Improved ONNX Export for LSTM - Issue #4490 Fix

This script demonstrates how to properly export PyTorch LSTM to ONNX
to ensure TensorRT can use fused LSTM kernels.

Key improvements:
1. Force export of native ONNX LSTM operator
2. Use appropriate opset version
3. Proper dynamic axis configuration
4. Verification of exported model
"""

import torch
import torch.nn as nn
import tensorrt as trt
import onnx
import onnxruntime as ort
import numpy as np
import time
from typing import Tuple

# Model configuration (matching the issue)
INPUT_SIZE = 293
HIDDEN_SIZE = 128
NUM_LAYERS = 2
BIDIRECTIONAL = True
BATCH_SIZE = 32
SEQ_LENGTH = 60
DROPOUT = 0.0


class LSTMWrapper(nn.Module):
    """
    Wrapper around nn.LSTM to ensure proper ONNX export.
    
    This wrapper helps PyTorch's ONNX exporter recognize the LSTM
    and export it as a native ONNX LSTM operator instead of decomposing it.
    """
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int,
        bidirectional: bool = False,
        batch_first: bool = True,
        dropout: float = 0.0
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            bidirectional=bidirectional,
            batch_first=batch_first,
            dropout=dropout
        )
        self.num_directions = 2 if bidirectional else 1
        self.num_layers = num_layers
        self.hidden_size = hidden_size
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Forward pass that's ONNX-export friendly.
        
        Args:
            x: Input tensor [batch, seq_len, input_size]
            
        Returns:
            output: [batch, seq_len, num_directions * hidden_size]
            (h_n, c_n): Final hidden and cell states
        """
        # LSTM forward pass
        output, (h_n, c_n) = self.lstm(x)
        return output, (h_n, c_n)


def export_lstm_to_onnx_improved(
    model: nn.Module,
    onnx_path: str,
    batch_size: int = 32,
    seq_length: int = 60,
    input_size: int = 293,
    opset_version: int = 17  # Use newer opset for better LSTM support
) -> bool:
    """
    Export PyTorch LSTM to ONNX with improved settings.
    
    Args:
        model: PyTorch LSTM model
        onnx_path: Path to save ONNX model
        batch_size: Batch size for dummy input
        seq_length: Sequence length
        input_size: Input feature size
        opset_version: ONNX opset version (17 recommended for LSTM)
        
    Returns:
        True if export successful
    """
    print(f"Exporting LSTM to ONNX (opset {opset_version})...")
    
    # Create dummy input
    dummy_input = torch.randn(batch_size, seq_length, input_size)
    
    # Export with improved settings
    try:
        torch.onnx.export(
            model,
            dummy_input,
            onnx_path,
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output', 'h_n', 'c_n'],
            dynamic_axes={
                'input': {0: 'batch', 1: 'seq_len'},
                'output': {0: 'batch', 1: 'seq_len'},
                'h_n': {1: 'batch'},
                'c_n': {1: 'batch'}
            },
            # Key: Use ONNX operator export type to get native LSTM op
            operator_export_type=torch.onnx.OperatorExportTypes.ONNX,
            verbose=False
        )
        print(f"✓ Model exported to {onnx_path}")
        return True
    except Exception as e:
        print(f"✗ Export failed: {e}")
        return False


def verify_onnx_model(onnx_path: str) -> bool:
    """
    Verify the exported ONNX model contains LSTM operators.
    
    Args:
        onnx_path: Path to ONNX model
        
    Returns:
        True if model contains LSTM operators
    """
    print("\nVerifying ONNX model...")
    
    try:
        model = onnx.load(onnx_path)
        onnx.checker.check_model(model)
        print("✓ ONNX model is valid")
        
        # Check for LSTM operators
        op_types = [node.op_type for node in model.graph.node]
        print(f"\nOperators in model: {set(op_types)}")
        
        has_lstm = 'LSTM' in op_types
        if has_lstm:
            lstm_count = op_types.count('LSTM')
            print(f"✓ Found {lstm_count} LSTM operator(s)")
            return True
        else:
            print("✗ No LSTM operators found - model is decomposed!")
            print("  This means TensorRT will not use fused LSTM kernels.")
            return False
            
    except Exception as e:
        print(f"✗ Verification failed: {e}")
        return False


def build_tensorrt_engine(
    onnx_path: str,
    engine_path: str,
    fp16_mode: bool = True,
    workspace_size: int = 8
) -> bool:
    """
    Build TensorRT engine from ONNX model.
    
    Args:
        onnx_path: Path to ONNX model
        engine_path: Path to save TensorRT engine
        fp16_mode: Enable FP16 precision
        workspace_size: Workspace size in GB
        
    Returns:
        True if build successful
    """
    print(f"\nBuilding TensorRT engine from {onnx_path}...")
    
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    
    # Parse ONNX model
    with open(onnx_path, 'rb') as f:
        if not parser.parse(f.read()):
            print("✗ Failed to parse ONNX model")
            for error in range(parser.num_errors):
                print(f"  Error {error}: {parser.get_error(error)}")
            return False
    
    print("✓ ONNX model parsed successfully")
    
    # Configure builder
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_size << 30)
    
    if fp16_mode and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
        print("✓ FP16 mode enabled")
    
    # Set optimization profile for dynamic shapes
    profile = builder.create_optimization_profile()
    
    # Input shape: [batch, seq_len, input_size]
    min_shape = (1, SEQ_LENGTH, INPUT_SIZE)
    opt_shape = (BATCH_SIZE, SEQ_LENGTH, INPUT_SIZE)
    max_shape = (BATCH_SIZE, SEQ_LENGTH, INPUT_SIZE)
    
    profile.set_shape("input", min_shape, opt_shape, max_shape)
    config.add_optimization_profile(profile)
    
    # Build engine
    print("Building engine... This may take a few minutes.")
    serialized_engine = builder.build_serialized_network(network, config)
    
    if serialized_engine is None:
        print("✗ Failed to build engine")
        return False
    
    # Save engine
    with open(engine_path, 'wb') as f:
        f.write(serialized_engine)
    
    print(f"✓ Engine saved to {engine_path}")
    return True


def benchmark_onnx_runtime(onnx_path: str, num_iterations: int = 1000) -> float:
    """Benchmark ONNX Runtime inference."""
    print("\nBenchmarking ONNX Runtime...")
    
    # Create session
    session = ort.InferenceSession(onnx_path, providers=['CUDAExecutionProvider'])
    
    # Create input
    input_data = np.random.randn(BATCH_SIZE, SEQ_LENGTH, INPUT_SIZE).astype(np.float32)
    
    # Warmup
    for _ in range(10):
        session.run(None, {'input': input_data})
    
    # Benchmark
    start = time.time()
    for _ in range(num_iterations):
        session.run(None, {'input': input_data})
    end = time.time()
    
    avg_time_ms = (end - start) / num_iterations * 1000
    print(f"ONNX Runtime: {avg_time_ms:.3f} ms per batch")
    return avg_time_ms


def benchmark_tensorrt(engine_path: str, num_iterations: int = 1000) -> float:
    """Benchmark TensorRT inference."""
    print("\nBenchmarking TensorRT...")
    
    import pycuda.driver as cuda
    import pycuda.autoinit
    
    # Load engine
    logger = trt.Logger(trt.Logger.WARNING)
    with open(engine_path, 'rb') as f:
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(f.read())
    
    context = engine.create_execution_context()
    
    # Set input shape
    context.set_input_shape("input", (BATCH_SIZE, SEQ_LENGTH, INPUT_SIZE))
    
    # Allocate buffers
    input_data = np.random.randn(BATCH_SIZE, SEQ_LENGTH, INPUT_SIZE).astype(np.float32)
    d_input = cuda.mem_alloc(input_data.nbytes)
    
    output_shape = (BATCH_SIZE, SEQ_LENGTH, HIDDEN_SIZE * (2 if BIDIRECTIONAL else 1))
    output_data = np.empty(output_shape, dtype=np.float32)
    d_output = cuda.mem_alloc(output_data.nbytes)
    
    stream = cuda.Stream()
    
    # Warmup
    for _ in range(10):
        cuda.memcpy_htod_async(d_input, input_data, stream)
        context.set_tensor_address("input", int(d_input))
        context.set_tensor_address("output", int(d_output))
        context.execute_async_v3(stream.handle)
        cuda.memcpy_dtoh_async(output_data, d_output, stream)
        stream.synchronize()
    
    # Benchmark
    start = time.time()
    for _ in range(num_iterations):
        cuda.memcpy_htod_async(d_input, input_data, stream)
        context.set_tensor_address("input", int(d_input))
        context.set_tensor_address("output", int(d_output))
        context.execute_async_v3(stream.handle)
        cuda.memcpy_dtoh_async(output_data, d_output, stream)
        stream.synchronize()
    end = time.time()
    
    avg_time_ms = (end - start) / num_iterations * 1000
    print(f"TensorRT: {avg_time_ms:.3f} ms per batch")
    return avg_time_ms


def main():
    """Main function to demonstrate improved ONNX export."""
    print("=" * 80)
    print("Improved ONNX Export for LSTM - Issue #4490 Fix")
    print("=" * 80)
    
    # Create PyTorch model
    print("\n1. Creating PyTorch LSTM model...")
    model = LSTMWrapper(
        INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS,
        BIDIRECTIONAL, batch_first=True, dropout=DROPOUT
    ).eval()
    
    print(f"   Input size: {INPUT_SIZE}")
    print(f"   Hidden size: {HIDDEN_SIZE}")
    print(f"   Num layers: {NUM_LAYERS}")
    print(f"   Bidirectional: {BIDIRECTIONAL}")
    
    # Export to ONNX (improved method)
    onnx_path_improved = "lstm_improved.onnx"
    if not export_lstm_to_onnx_improved(model, onnx_path_improved):
        return
    
    # Verify ONNX model
    if not verify_onnx_model(onnx_path_improved):
        print("\n⚠ Warning: Model does not contain LSTM operators!")
        print("   TensorRT will decompose the operations and performance will be poor.")
        print("   Try using a newer PyTorch version or different export settings.")
    
    # Build TensorRT engine
    engine_path = "lstm_improved.engine"
    if not build_tensorrt_engine(onnx_path_improved, engine_path):
        return
    
    # Benchmark PyTorch
    print("\n" + "=" * 80)
    print("BENCHMARKING")
    print("=" * 80)
    
    print("\n2. Benchmarking PyTorch...")
    model_cuda = model.cuda()
    input_torch = torch.randn(BATCH_SIZE, SEQ_LENGTH, INPUT_SIZE).cuda()
    
    # Warmup
    with torch.no_grad():
        for _ in range(10):
            _ = model_cuda(input_torch)
    
    # Benchmark
    torch.cuda.synchronize()
    start = time.time()
    with torch.no_grad():
        for _ in range(1000):
            _ = model_cuda(input_torch)
    torch.cuda.synchronize()
    end = time.time()
    pytorch_time = (end - start) / 1000 * 1000
    print(f"PyTorch: {pytorch_time:.3f} ms per batch")
    
    # Benchmark ONNX Runtime
    onnx_time = benchmark_onnx_runtime(onnx_path_improved)
    
    # Benchmark TensorRT
    trt_time = benchmark_tensorrt(engine_path)
    
    # Results
    print("\n" + "=" * 80)
    print("RESULTS")
    print("=" * 80)
    print(f"PyTorch:      {pytorch_time:.3f} ms")
    print(f"ONNX Runtime: {onnx_time:.3f} ms")
    print(f"TensorRT:     {trt_time:.3f} ms")
    print(f"\nTensorRT speedup vs PyTorch: {pytorch_time / trt_time:.2f}x")
    print("=" * 80)
    
    print("\n✓ Done! Check the results above.")
    print("\nIf TensorRT is still slow:")
    print("  1. Verify ONNX model contains LSTM operators (see verification output)")
    print("  2. Try the native TensorRT implementation (native_tensorrt_lstm.py)")
    print("  3. Profile with nsys to check if fused kernels are used")


if __name__ == "__main__":
    main()
