#!/usr/bin/env python3
"""
Example script demonstrating how to use the GridSample plugin with ONNX models.

This script shows:
1. How to modify an ONNX model to use the GridSample plugin
2. How to convert the modified ONNX model to TensorRT
3. How to run inference with the TensorRT engine

Requirements:
    pip install onnx onnx-graphsurgeon numpy tensorrt
"""

import onnx
import onnx_graphsurgeon as gs
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit

def modify_onnx_for_gridsample_plugin(input_onnx_path, output_onnx_path):
    """
    Modify an ONNX model to ensure GridSample operators use the correct attributes.
    
    Args:
        input_onnx_path: Path to input ONNX model
        output_onnx_path: Path to save modified ONNX model
    """
    print(f"Loading ONNX model from {input_onnx_path}")
    graph = gs.import_onnx(onnx.load(input_onnx_path))
    
    modified = False
    for node in graph.nodes:
        if node.op == "GridSample":
            print(f"Found GridSample node: {node.name}")
            
            # Get ONNX attributes
            mode = node.attrs.get("mode", "bilinear")
            padding_mode = node.attrs.get("padding_mode", "zeros")
            align_corners = node.attrs.get("align_corners", 0)
            
            # Map to plugin attributes
            mode_map = {"nearest": 0, "bilinear": 1, "bicubic": 2}
            padding_map = {"zeros": 0, "border": 1, "reflection": 2}
            
            interpolation_mode = mode_map.get(mode, 1)
            padding_mode_int = padding_map.get(padding_mode, 0)
            align_corners_int = int(align_corners)
            
            print(f"  Mode: {mode} -> {interpolation_mode}")
            print(f"  Padding: {padding_mode} -> {padding_mode_int}")
            print(f"  Align corners: {align_corners} -> {align_corners_int}")
            
            # Update attributes for plugin
            node.attrs["interpolation_mode"] = interpolation_mode
            node.attrs["padding_mode"] = padding_mode_int
            node.attrs["align_corners"] = align_corners_int
            
            modified = True
    
    if modified:
        print(f"Saving modified ONNX model to {output_onnx_path}")
        onnx.save(gs.export_onnx(graph), output_onnx_path)
    else:
        print("No GridSample nodes found in the model")
    
    return modified

def build_tensorrt_engine(onnx_path, engine_path, plugin_path=None, fp16=False):
    """
    Build a TensorRT engine from an ONNX model.
    
    Args:
        onnx_path: Path to ONNX model
        engine_path: Path to save TensorRT engine
        plugin_path: Path to plugin library (optional)
        fp16: Enable FP16 mode
    """
    print(f"Building TensorRT engine from {onnx_path}")
    
    # Create logger
    logger = trt.Logger(trt.Logger.WARNING)
    
    # Load plugin library if provided
    if plugin_path:
        print(f"Loading plugin library: {plugin_path}")
        trt.init_libnvinfer_plugins(logger, "")
        # Optionally load custom plugin library
        # ctypes.CDLL(plugin_path)
    else:
        trt.init_libnvinfer_plugins(logger, "")
    
    # Create builder
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    
    # Parse ONNX model
    print("Parsing ONNX model...")
    with open(onnx_path, 'rb') as f:
        if not parser.parse(f.read()):
            print("Failed to parse ONNX model")
            for error in range(parser.num_errors):
                print(parser.get_error(error))
            return False
    
    # Configure builder
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1GB
    
    if fp16:
        print("Enabling FP16 mode")
        config.set_flag(trt.BuilderFlag.FP16)
    
    # Build engine
    print("Building TensorRT engine (this may take a while)...")
    serialized_engine = builder.build_serialized_network(network, config)
    
    if serialized_engine is None:
        print("Failed to build engine")
        return False
    
    # Save engine
    print(f"Saving engine to {engine_path}")
    with open(engine_path, 'wb') as f:
        f.write(serialized_engine)
    
    print("Engine built successfully!")
    return True

def run_inference(engine_path, input_data, grid_data):
    """
    Run inference with a TensorRT engine.
    
    Args:
        engine_path: Path to TensorRT engine
        input_data: Input tensor (numpy array)
        grid_data: Grid tensor (numpy array)
    
    Returns:
        Output tensor (numpy array)
    """
    print(f"Loading engine from {engine_path}")
    
    # Load engine
    logger = trt.Logger(trt.Logger.WARNING)
    trt.init_libnvinfer_plugins(logger, "")
    
    with open(engine_path, 'rb') as f:
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(f.read())
    
    # Create execution context
    context = engine.create_execution_context()
    
    # Allocate buffers
    input_shape = input_data.shape
    grid_shape = grid_data.shape
    output_shape = (input_shape[0], input_shape[1], grid_shape[1], grid_shape[2])
    
    print(f"Input shape: {input_shape}")
    print(f"Grid shape: {grid_shape}")
    print(f"Output shape: {output_shape}")
    
    # Allocate device memory
    d_input = cuda.mem_alloc(input_data.nbytes)
    d_grid = cuda.mem_alloc(grid_data.nbytes)
    d_output = cuda.mem_alloc(np.prod(output_shape) * input_data.itemsize)
    
    # Copy input data to device
    cuda.memcpy_htod(d_input, input_data)
    cuda.memcpy_htod(d_grid, grid_data)
    
    # Set input shapes
    context.set_input_shape("input", input_shape)
    context.set_input_shape("grid", grid_shape)
    
    # Run inference
    print("Running inference...")
    bindings = [int(d_input), int(d_grid), int(d_output)]
    context.execute_v2(bindings)
    
    # Copy output back to host
    output_data = np.empty(output_shape, dtype=input_data.dtype)
    cuda.memcpy_dtoh(output_data, d_output)
    
    print("Inference complete!")
    return output_data

def create_sample_gridsample_model(output_path):
    """
    Create a simple ONNX model with GridSample for testing.
    
    Args:
        output_path: Path to save the ONNX model
    """
    print(f"Creating sample GridSample model at {output_path}")
    
    # Create a simple model with GridSample
    graph = gs.Graph()
    
    # Input: [1, 3, 224, 224]
    input_tensor = gs.Variable(name="input", dtype=np.float32, shape=(1, 3, 224, 224))
    # Grid: [1, 112, 112, 2]
    grid_tensor = gs.Variable(name="grid", dtype=np.float32, shape=(1, 112, 112, 2))
    # Output: [1, 3, 112, 112]
    output_tensor = gs.Variable(name="output", dtype=np.float32, shape=(1, 3, 112, 112))
    
    # Create GridSample node
    attrs = {
        "mode": "bilinear",
        "padding_mode": "zeros",
        "align_corners": 0
    }
    
    node = gs.Node(
        op="GridSample",
        name="gridsample_node",
        inputs=[input_tensor, grid_tensor],
        outputs=[output_tensor],
        attrs=attrs
    )
    
    graph.nodes.append(node)
    graph.inputs = [input_tensor, grid_tensor]
    graph.outputs = [output_tensor]
    
    # Export to ONNX
    onnx_model = gs.export_onnx(graph)
    onnx.save(onnx_model, output_path)
    print(f"Sample model saved to {output_path}")

def main():
    """Main function demonstrating the complete workflow."""
    
    print("=" * 80)
    print("GridSample Plugin Example")
    print("=" * 80)
    
    # Step 1: Create a sample model (or use your own)
    sample_model_path = "gridsample_sample.onnx"
    create_sample_gridsample_model(sample_model_path)
    
    # Step 2: Modify the model for plugin (if needed)
    modified_model_path = "gridsample_modified.onnx"
    modify_onnx_for_gridsample_plugin(sample_model_path, modified_model_path)
    
    # Step 3: Build TensorRT engine
    engine_path = "gridsample_engine.trt"
    plugin_path = None  # Set to your plugin library path if needed
    
    success = build_tensorrt_engine(
        modified_model_path,
        engine_path,
        plugin_path=plugin_path,
        fp16=False
    )
    
    if not success:
        print("Failed to build engine")
        return
    
    # Step 4: Run inference (example)
    print("\n" + "=" * 80)
    print("Running sample inference")
    print("=" * 80)
    
    # Create sample input data
    input_data = np.random.randn(1, 3, 224, 224).astype(np.float32)
    
    # Create sample grid (normalized coordinates in [-1, 1])
    grid_data = np.random.uniform(-1, 1, (1, 112, 112, 2)).astype(np.float32)
    
    try:
        output_data = run_inference(engine_path, input_data, grid_data)
        print(f"Output shape: {output_data.shape}")
        print(f"Output range: [{output_data.min():.4f}, {output_data.max():.4f}]")
    except Exception as e:
        print(f"Inference failed: {e}")
        print("Note: This example requires a GPU and proper CUDA/TensorRT setup")
    
    print("\n" + "=" * 80)
    print("Example complete!")
    print("=" * 80)

if __name__ == "__main__":
    main()
