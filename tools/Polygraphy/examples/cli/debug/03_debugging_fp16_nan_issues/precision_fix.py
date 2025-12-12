#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""
Example script for setting layer-specific precision constraints to fix FP16 NaN issues.

This script can be used with Polygraphy's --trt-network-postprocess-script option
to force specific layers to run in FP32 precision while keeping the rest in FP16.

Usage:
    polygraphy run model.onnx --trt --fp16 \
        --precision-constraints obey \
        --trt-network-postprocess-script precision_fix.py \
        --data-loader-script loader.py \
        --validate --fail-fast
"""

import tensorrt as trt


def postprocess(network):
    """
    Post-process the TensorRT network to set precision constraints.
    
    This function is called by Polygraphy after the network is parsed.
    It sets specific layers to run in FP32 precision to avoid NaN issues.
    
    Args:
        network: trt.INetworkDefinition - The TensorRT network
        
    Returns:
        network: The modified network
    """
    # List of layer names that should run in FP32
    # Replace these with actual layer names from your model
    fp32_layers = [
        # Example layer names - replace with actual problematic layers
        # "Conv_0",
        # "Gemm_5",
        # "Mul_10",
    ]
    
    # Alternative: Set precision by layer type
    # Uncomment to force all layers of certain types to FP32
    fp32_layer_types = [
        # trt.LayerType.UNARY,  # For exp, sqrt, etc.
        # trt.LayerType.ELEMENTWISE,  # For div, mul, etc.
    ]
    
    print(f"\n[Precision Fix] Processing {network.num_layers} layers...")
    
    layers_modified = 0
    
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        
        # Check if layer should be set to FP32 by name
        should_set_fp32 = layer.name in fp32_layers
        
        # Check if layer should be set to FP32 by type
        if layer.type in fp32_layer_types:
            should_set_fp32 = True
        
        if should_set_fp32:
            # Set layer precision to FP32
            layer.precision = trt.float32
            
            # Set all output tensors to FP32
            for j in range(layer.num_outputs):
                output_tensor = layer.get_output(j)
                if output_tensor:
                    layer.set_output_type(j, trt.float32)
            
            print(f"[Precision Fix] Set layer '{layer.name}' (type: {layer.type}) to FP32")
            layers_modified += 1
    
    print(f"[Precision Fix] Modified {layers_modified} layer(s) to run in FP32\n")
    
    return network


# Example: More sophisticated precision fixing based on layer patterns
def postprocess_advanced(network):
    """
    Advanced post-processing with pattern-based precision fixing.
    
    This version demonstrates more sophisticated logic for determining
    which layers should run in FP32.
    """
    print(f"\n[Advanced Precision Fix] Processing {network.num_layers} layers...")
    
    layers_modified = 0
    
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        should_set_fp32 = False
        
        # Pattern 1: Layers with "exp" or "pow" in the name (often problematic in FP16)
        if any(keyword in layer.name.lower() for keyword in ["exp", "pow", "sqrt"]):
            should_set_fp32 = True
            print(f"[Pattern Match] Layer '{layer.name}' matches exponential pattern")
        
        # Pattern 2: Unary layers (exp, sqrt, log, etc.)
        if layer.type == trt.LayerType.UNARY:
            unary_op = layer.get_output(0)
            should_set_fp32 = True
            print(f"[Type Match] Layer '{layer.name}' is UNARY type")
        
        # Pattern 3: Layers near the output (last 10% of layers)
        if i >= int(network.num_layers * 0.9):
            should_set_fp32 = True
            print(f"[Position Match] Layer '{layer.name}' is near output")
        
        # Pattern 4: Layers with very large or very small constant weights
        if layer.type == trt.LayerType.CONSTANT:
            # This is a simplified check - in practice you'd inspect the actual weights
            should_set_fp32 = True
            print(f"[Type Match] Layer '{layer.name}' is CONSTANT type")
        
        if should_set_fp32:
            layer.precision = trt.float32
            for j in range(layer.num_outputs):
                output_tensor = layer.get_output(j)
                if output_tensor:
                    layer.set_output_type(j, trt.float32)
            layers_modified += 1
    
    print(f"[Advanced Precision Fix] Modified {layers_modified} layer(s) to run in FP32\n")
    
    return network


# Example: Selective precision based on layer depth
def postprocess_by_depth(network, start_layer=0, end_layer=None):
    """
    Set precision for a range of layers (useful for bisecting the problem).
    
    Args:
        network: The TensorRT network
        start_layer: First layer index to set to FP32
        end_layer: Last layer index to set to FP32 (None = all remaining)
    """
    if end_layer is None:
        end_layer = network.num_layers
    
    print(f"\n[Depth-based Precision Fix] Setting layers {start_layer} to {end_layer} to FP32...")
    
    for i in range(start_layer, min(end_layer, network.num_layers)):
        layer = network.get_layer(i)
        layer.precision = trt.float32
        for j in range(layer.num_outputs):
            output_tensor = layer.get_output(j)
            if output_tensor:
                layer.set_output_type(j, trt.float32)
    
    print(f"[Depth-based Precision Fix] Modified {end_layer - start_layer} layer(s)\n")
    
    return network


if __name__ == "__main__":
    print("This script is meant to be used with Polygraphy's --trt-network-postprocess-script option")
    print("\nExample usage:")
    print("  polygraphy run model.onnx --trt --fp16 \\")
    print("      --precision-constraints obey \\")
    print("      --trt-network-postprocess-script precision_fix.py \\")
    print("      --data-loader-script loader.py \\")
    print("      --validate --fail-fast")
