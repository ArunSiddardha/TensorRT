#!/usr/bin/env python3
"""
Example of forcing NHWC layout for mixed CNN-Transformer networks on Blackwell GPUs

This example demonstrates how to:
1. Set allowed formats to NHWC on network inputs/outputs
2. Implement IAlgorithmSelector to prefer NHWC tactics
3. Build an engine optimized for Blackwell GPUs
"""

import tensorrt as trt
import numpy as np

# Logger for TensorRT
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

class NHWCAlgorithmSelector(trt.IAlgorithmSelector):
    """Custom Algorithm Selector to prefer NHWC tactics"""
    
    def select_algorithms(self, context, choices):
        """
        Select algorithms that use NHWC format
        
        Args:
            context: IAlgorithmContext
            choices: List of IAlgorithm
            
        Returns:
            List of selected algorithm indices
        """
        nhwc_indices = []
        other_indices = []
        
        for i, algo in enumerate(choices):
            uses_nhwc = False
            
            # Check if algorithm uses NHWC format
            for j in range(context.num_inputs):
                io_info = algo.get_algorithm_io_info(j)
                strides = io_info.strides
                
                # For NHWC, the last dimension (channels) should have stride 1
                if len(strides) >= 3 and strides[-1] == 1:
                    uses_nhwc = True
                    break
            
            if uses_nhwc:
                nhwc_indices.append(i)
            else:
                other_indices.append(i)
        
        # Prefer NHWC tactics first, then others
        return nhwc_indices + other_indices
    
    def report_algorithms(self, contexts, choices):
        """Optional: Report selected algorithms"""
        print(f"Selected {len(choices)} algorithms")

def build_engine_with_nhwc(onnx_path, engine_path):
    """
    Build TensorRT engine with forced NHWC layout
    
    Args:
        onnx_path: Path to ONNX model
        engine_path: Path to save TensorRT engine
        
    Returns:
        True if successful, False otherwise
    """
    # Create builder
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    config = builder.create_builder_config()
    
    # Parse ONNX model
    parser = trt.OnnxParser(network, TRT_LOGGER)
    
    with open(onnx_path, 'rb') as model:
        if not parser.parse(model.read()):
            print('ERROR: Failed to parse ONNX model')
            for error in range(parser.num_errors):
                print(parser.get_error(error))
            return False
    
    print(f"Parsed ONNX model: {onnx_path}")
    
    # Force NHWC format on all network inputs
    print(f"Setting NHWC format on {network.num_inputs} inputs")
    for i in range(network.num_inputs):
        input_tensor = network.get_input(i)
        # Set allowed formats to kHWC (NHWC for 4D tensors)
        input_tensor.allowed_formats = 1 << int(trt.TensorFormat.HWC)
        print(f"  Input {i}: {input_tensor.name} -> NHWC")
    
    # Force NHWC format on all network outputs
    print(f"Setting NHWC format on {network.num_outputs} outputs")
    for i in range(network.num_outputs):
        output_tensor = network.get_output(i)
        output_tensor.allowed_formats = 1 << int(trt.TensorFormat.HWC)
        print(f"  Output {i}: {output_tensor.name} -> NHWC")
    
    # Create and set algorithm selector
    algorithm_selector = NHWCAlgorithmSelector()
    config.algorithm_selector = algorithm_selector
    print("Algorithm selector set to prefer NHWC tactics")
    
    # Enable FP16 for Blackwell GPUs
    config.set_flag(trt.BuilderFlag.FP16)
    print("FP16 mode enabled")
    
    # Optionally enable TF32
    config.set_flag(trt.BuilderFlag.TF32)
    print("TF32 mode enabled")
    
    # Build engine
    print("Building engine...")
    serialized_engine = builder.build_serialized_network(network, config)
    
    if serialized_engine is None:
        print("ERROR: Failed to build engine")
        return False
    
    # Save engine to file
    with open(engine_path, 'wb') as f:
        f.write(serialized_engine)
    
    print(f"Engine saved to {engine_path}")
    
    # Verify formats
    runtime = trt.Runtime(TRT_LOGGER)
    engine = runtime.deserialize_cuda_engine(serialized_engine)
    
    print("\nVerifying tensor formats:")
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        tensor_format = engine.get_tensor_format(name)
        
        format_str = {
            trt.TensorFormat.LINEAR: "LINEAR (NCHW)",
            trt.TensorFormat.HWC: "HWC (NHWC)",
            trt.TensorFormat.CHW4: "CHW4",
        }.get(tensor_format, f"Other ({int(tensor_format)})")
        
        print(f"  {name}: {format_str}")
    
    return True

def main():
    import sys
    
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <onnx_model_path> <output_engine_path>")
        sys.exit(1)
    
    onnx_path = sys.argv[1]
    engine_path = sys.argv[2]
    
    print("Building TensorRT engine with forced NHWC layout")
    print(f"Input ONNX: {onnx_path}")
    print(f"Output Engine: {engine_path}")
    print()
    
    if not build_engine_with_nhwc(onnx_path, engine_path):
        print("Failed to build engine")
        sys.exit(1)
    
    print("\nSuccess! Engine built with NHWC layout")

if __name__ == "__main__":
    main()
