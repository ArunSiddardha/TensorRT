"""
Example script for constraining specific layers to FP32 precision.

This script can be used with the --trt-network-postprocess-script option
to constrain problematic layers to FP32 when running in FP16 mode.

Usage:
    polygraphy run model.onnx --trt --fp16 \
        --trt-network-postprocess-script layer_precisions.py \
        --precision-constraints obey
"""

import tensorrt as trt


def load_network(builder, network):
    """
    Constrain specific layers to FP32 precision.
    
    Args:
        builder: TensorRT builder
        network: TensorRT network
        
    Returns:
        Modified network with precision constraints
    """
    print("[Layer Precision Script] Applying precision constraints...")
    
    # List of layer names to constrain to FP32
    # Replace these with actual problematic layer names from your model
    fp32_layers = [
        "problematic_layer_1",
        "problematic_layer_2",
        # Add more layer names as needed
    ]
    
    # Layer types that commonly have FP16 issues
    sensitive_layer_types = [
        trt.LayerType.UNARY,      # Exp, Log, etc.
        trt.LayerType.SOFTMAX,    # Softmax operations
        trt.LayerType.REDUCE,     # Reduction operations
    ]
    
    constrained_count = 0
    
    for layer in network:
        should_constrain = False
        
        # Check if layer name is in the list
        if layer.name in fp32_layers:
            should_constrain = True
            print(f"  Constraining layer by name: {layer.name}")
        
        # Check if layer type is sensitive
        elif layer.type in sensitive_layer_types:
            # Additional checks for specific operations
            if layer.type == trt.LayerType.UNARY:
                # Constrain exponential operations
                if hasattr(layer, 'op') and layer.op in [
                    trt.UnaryOperation.EXP,
                    trt.UnaryOperation.LOG,
                    trt.UnaryOperation.SQRT,
                ]:
                    should_constrain = True
                    print(f"  Constraining {layer.type} layer: {layer.name} (op: {layer.op})")
            
            elif layer.type == trt.LayerType.ELEMENTWISE:
                # Constrain division operations
                if hasattr(layer, 'op') and layer.op == trt.ElementWiseOperation.DIV:
                    should_constrain = True
                    print(f"  Constraining division layer: {layer.name}")
        
        # Apply constraints
        if should_constrain:
            layer.precision = trt.DataType.FLOAT
            # Constrain all outputs to FP32
            for i in range(layer.num_outputs):
                layer.set_output_type(i, trt.DataType.FLOAT)
            constrained_count += 1
    
    print(f"[Layer Precision Script] Constrained {constrained_count} layers to FP32")
    return network


# Alternative approach: Constrain by pattern matching
def load_network_pattern_based(builder, network):
    """
    Constrain layers based on name patterns.
    
    Useful when you know certain types of layers by naming convention.
    """
    print("[Layer Precision Script] Applying pattern-based precision constraints...")
    
    # Patterns to match in layer names
    patterns = [
        "exp",      # Exponential operations
        "softmax",  # Softmax layers
        "div",      # Division operations
        "norm",     # Normalization layers
        "reduce",   # Reduction operations
    ]
    
    constrained_count = 0
    
    for layer in network:
        layer_name_lower = layer.name.lower()
        
        # Check if any pattern matches
        for pattern in patterns:
            if pattern in layer_name_lower:
                print(f"  Constraining layer (pattern '{pattern}'): {layer.name}")
                layer.precision = trt.DataType.FLOAT
                for i in range(layer.num_outputs):
                    layer.set_output_type(i, trt.DataType.FLOAT)
                constrained_count += 1
                break  # Only count once per layer
    
    print(f"[Layer Precision Script] Constrained {constrained_count} layers to FP32")
    return network


# Alternative approach: Constrain by layer index range
def load_network_range_based(builder, network):
    """
    Constrain a range of layers to FP32.
    
    Useful when you've identified a problematic region in the network.
    """
    print("[Layer Precision Script] Applying range-based precision constraints...")
    
    # Constrain layers in this index range (0-based)
    start_idx = 10
    end_idx = 20
    
    constrained_count = 0
    
    for idx in range(network.num_layers):
        if start_idx <= idx <= end_idx:
            layer = network.get_layer(idx)
            print(f"  Constraining layer {idx}: {layer.name}")
            layer.precision = trt.DataType.FLOAT
            for i in range(layer.num_outputs):
                layer.set_output_type(i, trt.DataType.FLOAT)
            constrained_count += 1
    
    print(f"[Layer Precision Script] Constrained {constrained_count} layers to FP32")
    return network


# You can uncomment one of these to use a different strategy:
# load_network = load_network_pattern_based
# load_network = load_network_range_based
