"""
Improved TensorRT Engine Builder for Dynamic Shape TTS Model

This script demonstrates best practices for building TensorRT engines with dynamic shapes:
1. Proper optimization profile configuration
2. Appropriate memory pool limits
3. Clear error handling and validation
"""

import tensorrt as trt
import numpy as np


def build_engine(onnx_file_path, min_shape, opt_shape, max_shape, engine_path="sample.engine"):
    """
    Build TensorRT engine from ONNX model with dynamic shape support
    
    Args:
        onnx_file_path: Path to ONNX model file
        min_shape: Dictionary of minimum input shapes
        opt_shape: Dictionary of optimal input shapes
        max_shape: Dictionary of maximum input shapes
        engine_path: Output path for serialized engine
        
    Returns:
        Serialized engine bytes
    """
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    
    # Create network with explicit batch flag
    EXPLICIT_BATCH = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(EXPLICIT_BATCH)
    parser = trt.OnnxParser(network, logger)
    
    # Parse ONNX model
    print(f"Parsing ONNX model: {onnx_file_path}")
    success = parser.parse_from_file(onnx_file_path)
    
    if not success:
        print("Failed to parse ONNX model. Errors:")
        for idx in range(parser.num_errors):
            print(f"  Error {idx}: {parser.get_error(idx)}")
        return None
    
    print("ONNX model parsed successfully")
    
    # Print network information
    print("\nNetwork Inputs:")
    for i in range(network.num_inputs):
        input_tensor = network.get_input(i)
        print(f"  {input_tensor.name}: {input_tensor.shape}")
    
    print("\nNetwork Outputs:")
    for i in range(network.num_outputs):
        output_tensor = network.get_output(i)
        print(f"  {output_tensor.name}: {output_tensor.shape}")
    
    # Create builder configuration
    config = builder.create_builder_config()
    
    # Set memory pool limit (increased from 1 MiB to 1 GiB for better performance)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1 GiB
    
    # Create optimization profile for dynamic shapes
    profile = builder.create_optimization_profile()
    
    # Set shape ranges for each input
    print("\nConfiguring optimization profile:")
    for input_name in min_shape.keys():
        min_s = min_shape[input_name]
        opt_s = opt_shape[input_name]
        max_s = max_shape[input_name]
        
        profile.set_shape(input_name, min_s, opt_s, max_s)
        print(f"  {input_name}:")
        print(f"    Min: {min_s}")
        print(f"    Opt: {opt_s}")
        print(f"    Max: {max_s}")
    
    # Add profile to configuration
    config.add_optimization_profile(profile)
    
    # Set default device type
    config.default_device_type = trt.DeviceType.GPU
    
    # Enable FP16 mode for better performance (if supported)
    if builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
        print("\nFP16 mode enabled")
    
    # Build serialized network
    print("\nBuilding TensorRT engine... (this may take a few minutes)")
    serialized_engine = builder.build_serialized_network(network, config)
    
    if serialized_engine is None:
        print("Failed to build engine")
        return None
    
    # Save engine to file
    print(f"Saving engine to: {engine_path}")
    with open(engine_path, "wb") as f:
        f.write(serialized_engine)
    
    print(f"Engine built successfully! Size: {len(serialized_engine) / (1024*1024):.2f} MB")
    
    return serialized_engine


def validate_engine(engine_path):
    """
    Validate the built engine by loading it and printing information
    
    Args:
        engine_path: Path to serialized engine file
    """
    print(f"\n{'='*60}")
    print("Validating Engine")
    print('='*60)
    
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    
    with open(engine_path, "rb") as f:
        serialized_engine = f.read()
    
    engine = runtime.deserialize_cuda_engine(serialized_engine)
    
    if engine is None:
        print("Failed to deserialize engine")
        return False
    
    print(f"\nEngine Information:")
    print(f"  Number of optimization profiles: {engine.num_optimization_profiles}")
    print(f"  Number of I/O tensors: {engine.num_io_tensors}")
    
    print("\nTensor Details:")
    for i in range(engine.num_io_tensors):
        tensor_name = engine.get_tensor_name(i)
        tensor_shape = engine.get_tensor_shape(tensor_name)
        tensor_dtype = engine.get_tensor_dtype(tensor_name)
        tensor_mode = engine.get_tensor_mode(tensor_name)
        
        mode_str = "INPUT" if tensor_mode == trt.TensorIOMode.INPUT else "OUTPUT"
        print(f"  [{mode_str}] {tensor_name}")
        print(f"    Shape: {tensor_shape}")
        print(f"    Dtype: {tensor_dtype}")
        
        # Print profile shapes for inputs
        if tensor_mode == trt.TensorIOMode.INPUT:
            for profile_idx in range(engine.num_optimization_profiles):
                profile_shape = engine.get_tensor_profile_shape(tensor_name, profile_idx)
                print(f"    Profile {profile_idx}: min={profile_shape[0]}, opt={profile_shape[1]}, max={profile_shape[2]}")
    
    print("\nEngine validation successful!")
    return True


def main():
    """
    Main execution function
    """
    onnx_file_path = "new_decoder.onnx"
    
    # Define shapes for TTS model with HiFi-GAN vocoder
    hidden_dim, style_dim = 512, 128
    min_time_dim, opt_time_dim, max_time_dim = 28, 56, 1106
    
    # Define shape ranges
    min_shape = {
        'asr': (1, hidden_dim, min_time_dim),
        'f0': (1, min_time_dim * 2),
        'n': (1, min_time_dim * 2),
        'ref': (1, style_dim)
    }
    
    opt_shape = {
        'asr': (1, hidden_dim, opt_time_dim),
        'f0': (1, opt_time_dim * 2),
        'n': (1, opt_time_dim * 2),
        'ref': (1, style_dim)
    }
    
    max_shape = {
        'asr': (1, hidden_dim, max_time_dim),
        'f0': (1, max_time_dim * 2),
        'n': (1, max_time_dim * 2),
        'ref': (1, style_dim)
    }
    
    # Build engine
    engine = build_engine(onnx_file_path, min_shape, opt_shape, max_shape)
    
    if engine is None:
        print("Failed to build engine")
        return
    
    # Validate engine
    validate_engine("sample.engine")


if __name__ == "__main__":
    main()
