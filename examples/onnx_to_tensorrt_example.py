#!/usr/bin/env python3
"""
SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Example: Converting ONNX Model to TensorRT Engine
This script demonstrates how to convert an ONNX model to a TensorRT engine
and run inference on GPUs with SM 7.5 or higher compute capability.
"""

import tensorrt as trt
import numpy as np
import sys
import os

# ONNX is optional for this example
try:
    import onnx
    from onnx import helper, TensorProto
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False
    print("Warning: ONNX not installed. Will skip model creation.")

# PyCUDA is optional for GPU info
try:
    import pycuda.driver as cuda
    import pycuda.autoinit
    PYCUDA_AVAILABLE = True
except ImportError:
    PYCUDA_AVAILABLE = False
    print("Warning: PyCUDA not installed. Will skip GPU info.")


class TensorRTConverter:
    """Helper class for converting ONNX models to TensorRT engines."""
    
    def __init__(self, verbose=True):
        """Initialize the converter with a TensorRT logger."""
        self.logger = trt.Logger(trt.Logger.INFO if verbose else trt.Logger.WARNING)
        self.verbose = verbose
    
    def check_gpu_capability(self):
        """Check if GPU meets SM 7.5+ requirement."""
        if not PYCUDA_AVAILABLE:
            print("PyCUDA not available. Skipping GPU check.")
            return True
        
        try:
            device = cuda.Device(0)
            compute_capability = device.compute_capability()
            sm_version = compute_capability[0] * 10 + compute_capability[1]
            
            print(f"\nGPU Information:")
            print(f"  Name: {device.name()}")
            print(f"  Compute Capability: SM {compute_capability[0]}.{compute_capability[1]}")
            print(f"  Total Memory: {device.total_memory() / 1024**3:.2f} GB")
            
            if sm_version >= 75:
                print(f"  ✓ Meets SM 7.5+ requirement\n")
                return True
            else:
                print(f"  ✗ Does not meet SM 7.5+ requirement\n")
                return False
        except Exception as e:
            print(f"Error checking GPU: {e}")
            return False
    
    def create_simple_onnx_model(self, model_path="simple_model.onnx"):
        """Create a simple ONNX model for demonstration."""
        if not ONNX_AVAILABLE:
            print("ONNX not available. Cannot create model.")
            return None
        
        print(f"Creating simple ONNX model: {model_path}")
        
        # Create a simple model: output = (input1 + input2) * 2
        input1 = helper.make_tensor_value_info('input1', TensorProto.FLOAT, [1, 3, 224, 224])
        input2 = helper.make_tensor_value_info('input2', TensorProto.FLOAT, [1, 3, 224, 224])
        output = helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 3, 224, 224])
        
        # Create constant for multiplication
        const_tensor = helper.make_tensor(
            name='const_mul',
            data_type=TensorProto.FLOAT,
            dims=[1],
            vals=[2.0]
        )
        
        # Create nodes
        add_node = helper.make_node('Add', ['input1', 'input2'], ['add_output'])
        mul_node = helper.make_node('Mul', ['add_output', 'const_mul'], ['output'])
        
        # Create graph
        graph = helper.make_graph(
            [add_node, mul_node],
            'simple_model',
            [input1, input2],
            [output],
            [const_tensor]
        )
        
        # Create model
        model = helper.make_model(graph, producer_name='tensorrt_example')
        model.opset_import[0].version = 13
        
        # Save model
        onnx.save(model, model_path)
        print(f"✓ Created ONNX model: {model_path}\n")
        
        return model_path
    
    def build_engine_from_onnx(self, onnx_model_path, engine_path=None, 
                                fp16=False, int8=False, workspace_size=1):
        """
        Build a TensorRT engine from an ONNX model.
        
        Args:
            onnx_model_path: Path to the ONNX model file
            engine_path: Path to save the TensorRT engine (optional)
            fp16: Enable FP16 precision mode
            int8: Enable INT8 precision mode (requires calibration)
            workspace_size: Maximum workspace size in GB
        
        Returns:
            Serialized engine bytes
        """
        if not os.path.exists(onnx_model_path):
            print(f"Error: ONNX model not found: {onnx_model_path}")
            return None
        
        print(f"Building TensorRT engine from: {onnx_model_path}")
        print(f"  FP16 mode: {fp16}")
        print(f"  INT8 mode: {int8}")
        print(f"  Workspace size: {workspace_size} GB")
        
        # Create builder
        builder = trt.Builder(self.logger)
        
        # Create network with explicit batch
        network = builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        )
        
        # Create ONNX parser
        parser = trt.OnnxParser(network, self.logger)
        
        # Parse ONNX model
        print("\nParsing ONNX model...")
        with open(onnx_model_path, 'rb') as model_file:
            if not parser.parse(model_file.read()):
                print('ERROR: Failed to parse the ONNX file.')
                for error_idx in range(parser.num_errors):
                    print(parser.get_error(error_idx))
                return None
        
        print(f"✓ Successfully parsed ONNX model")
        print(f"  Network layers: {network.num_layers}")
        print(f"  Network inputs: {network.num_inputs}")
        print(f"  Network outputs: {network.num_outputs}")
        
        # Print input/output info
        print("\nNetwork Inputs:")
        for i in range(network.num_inputs):
            input_tensor = network.get_input(i)
            print(f"  {i}: {input_tensor.name} - Shape: {input_tensor.shape} - Dtype: {input_tensor.dtype}")
        
        print("\nNetwork Outputs:")
        for i in range(network.num_outputs):
            output_tensor = network.get_output(i)
            print(f"  {i}: {output_tensor.name} - Shape: {output_tensor.shape} - Dtype: {output_tensor.dtype}")
        
        # Create builder config
        config = builder.create_builder_config()
        
        # Set memory pool limit
        config.set_memory_pool_limit(
            trt.MemoryPoolType.WORKSPACE, 
            workspace_size * (1 << 30)  # Convert GB to bytes
        )
        
        # Enable FP16 if requested and supported
        if fp16:
            if builder.platform_has_fast_fp16:
                config.set_flag(trt.BuilderFlag.FP16)
                print("\n✓ FP16 mode enabled")
            else:
                print("\n⚠ FP16 not supported on this platform")
        
        # Enable INT8 if requested
        if int8:
            if builder.platform_has_fast_int8:
                config.set_flag(trt.BuilderFlag.INT8)
                print("✓ INT8 mode enabled (requires calibration)")
            else:
                print("⚠ INT8 not supported on this platform")
        
        # Build engine
        print("\nBuilding TensorRT engine (this may take a while)...")
        serialized_engine = builder.build_serialized_network(network, config)
        
        if serialized_engine is None:
            print("ERROR: Failed to build engine")
            return None
        
        print("✓ Successfully built TensorRT engine")
        
        # Save engine if path provided
        if engine_path:
            print(f"\nSaving engine to: {engine_path}")
            with open(engine_path, 'wb') as f:
                f.write(serialized_engine)
            print(f"✓ Engine saved ({len(serialized_engine) / 1024 / 1024:.2f} MB)")
        
        return serialized_engine
    
    def run_inference(self, engine_bytes, input_data_dict):
        """
        Run inference using a TensorRT engine.
        
        Args:
            engine_bytes: Serialized engine bytes
            input_data_dict: Dictionary mapping input names to numpy arrays
        
        Returns:
            Dictionary mapping output names to numpy arrays
        """
        print("\nRunning inference...")
        
        # Deserialize engine
        runtime = trt.Runtime(self.logger)
        engine = runtime.deserialize_cuda_engine(engine_bytes)
        
        if engine is None:
            print("ERROR: Failed to deserialize engine")
            return None
        
        # Create execution context
        context = engine.create_execution_context()
        
        print(f"Engine info:")
        print(f"  Number of bindings: {engine.num_bindings}")
        print(f"  Number of optimization profiles: {engine.num_optimization_profiles}")
        
        # Note: For actual inference, you would need to:
        # 1. Allocate GPU memory for inputs/outputs
        # 2. Copy input data to GPU
        # 3. Execute inference
        # 4. Copy output data from GPU
        # This requires PyCUDA or similar CUDA Python bindings
        
        print("\n⚠ Note: Full inference execution requires PyCUDA or CUDA Python bindings")
        print("This example demonstrates the engine building process.")
        
        return None


def main():
    """Main function demonstrating ONNX to TensorRT conversion."""
    print("=" * 70)
    print("TensorRT ONNX Conversion Example")
    print("For GPUs with SM 7.5 or higher compute capability")
    print("=" * 70)
    
    # Initialize converter
    converter = TensorRTConverter(verbose=True)
    
    # Check GPU capability
    if not converter.check_gpu_capability():
        print("Warning: GPU may not meet requirements. Continuing anyway...")
    
    # Check TensorRT version
    print(f"TensorRT version: {trt.__version__}\n")
    
    # Create a simple ONNX model for demonstration
    onnx_model_path = "simple_model.onnx"
    
    if ONNX_AVAILABLE:
        converter.create_simple_onnx_model(onnx_model_path)
    else:
        print("ONNX not available. Please provide an ONNX model file.")
        print("Usage: python onnx_to_tensorrt_example.py <path_to_onnx_model>")
        if len(sys.argv) > 1:
            onnx_model_path = sys.argv[1]
        else:
            return
    
    # Build TensorRT engine
    engine_path = "simple_model.trt"
    
    # Build with FP32 (default)
    print("\n" + "=" * 70)
    print("Building FP32 Engine")
    print("=" * 70)
    engine_fp32 = converter.build_engine_from_onnx(
        onnx_model_path,
        engine_path=engine_path,
        fp16=False,
        workspace_size=1
    )
    
    if engine_fp32:
        print(f"\n✓ FP32 engine built successfully!")
    
    # Build with FP16 for better performance on SM 7.5+ GPUs
    print("\n" + "=" * 70)
    print("Building FP16 Engine (Optimized for SM 7.5+)")
    print("=" * 70)
    engine_fp16 = converter.build_engine_from_onnx(
        onnx_model_path,
        engine_path="simple_model_fp16.trt",
        fp16=True,
        workspace_size=1
    )
    
    if engine_fp16:
        print(f"\n✓ FP16 engine built successfully!")
    
    # Summary
    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    print(f"✓ ONNX model: {onnx_model_path}")
    print(f"✓ TensorRT FP32 engine: {engine_path}")
    print(f"✓ TensorRT FP16 engine: simple_model_fp16.trt")
    print("\nNext steps:")
    print("1. Use trtexec for benchmarking: trtexec --loadEngine=simple_model.trt")
    print("2. Integrate the engine into your application")
    print("3. For production, use FP16 or INT8 for better performance")
    print("\nFor more examples, check: samples/python/")
    print("=" * 70)


if __name__ == "__main__":
    main()
