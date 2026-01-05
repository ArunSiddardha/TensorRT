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
TensorRT network postprocessing script to apply AMP-based precision constraints.

This script can be used with Polygraphy's --trt-network-postprocess-script option
to apply precision constraints based on PyTorch AMP training information.

Usage:
    polygraphy run model.onnx --trt --fp16 --precision-constraints obey \\
        --trt-network-postprocess-script apply_amp_constraints.py \\
        --trt-npps-args amp_map:amp_precision_map.json
"""

import json
import tensorrt as trt
from typing import Dict, List, Set, Optional


# Default set of operations that are numerically sensitive and should typically be FP32
DEFAULT_FP32_OPS = {
    "Softmax",
    "LogSoftmax", 
    "LayerNormalization",
    "InstanceNormalization",
    "Exp",
    "Log",
    "Sqrt",
    "Reciprocal",
    "Pow",
}

# Additional operations that may need FP32 depending on the model
POTENTIALLY_SENSITIVE_OPS = {
    "Sigmoid",
    "Tanh",
    "ReduceSum",
    "ReduceMean",
    "ReduceMax",
    "ReduceMin",
    "BatchNormalization",
    "GroupNormalization",
}


def load_amp_precision_map(filepath: str) -> Dict:
    """
    Load AMP precision map from JSON file.
    
    Args:
        filepath: Path to the JSON file created by extract_amp_precision.py
        
    Returns:
        Dictionary containing FP32 and FP16 operation lists
    """
    with open(filepath, "r") as f:
        return json.load(f)


def load_fp32_layers_list(filepath: str) -> List[str]:
    """
    Load list of layer names that should be FP32 from JSON file.
    
    Args:
        filepath: Path to JSON file containing layer names
        
    Returns:
        List of layer names
    """
    with open(filepath, "r") as f:
        data = json.load(f)
        if isinstance(data, list):
            return data
        elif isinstance(data, dict) and "fp32_layers" in data:
            return data["fp32_layers"]
        else:
            raise ValueError(f"Invalid format in {filepath}. Expected list or dict with 'fp32_layers' key.")


def get_layer_op_type(layer: trt.ILayer) -> str:
    """
    Get the operation type name for a TensorRT layer.
    
    Args:
        layer: TensorRT layer
        
    Returns:
        Operation type as string
    """
    # Map TensorRT layer types to operation names
    layer_type_map = {
        trt.LayerType.SOFTMAX: "Softmax",
        trt.LayerType.NORMALIZATION: "LayerNormalization",
        trt.LayerType.UNARY: "Unary",
        trt.LayerType.ELEMENTWISE: "ElementWise",
        trt.LayerType.REDUCE: "Reduce",
        trt.LayerType.ACTIVATION: "Activation",
    }
    
    return layer_type_map.get(layer.type, str(layer.type))


def should_be_fp32(
    layer: trt.ILayer,
    fp32_op_types: Set[str],
    fp32_layer_names: Set[str],
    use_defaults: bool = True
) -> bool:
    """
    Determine if a layer should be constrained to FP32.
    
    Args:
        layer: TensorRT layer to check
        fp32_op_types: Set of operation types that should be FP32
        fp32_layer_names: Set of specific layer names that should be FP32
        use_defaults: Whether to use default FP32 operation types
        
    Returns:
        True if layer should be FP32, False otherwise
    """
    # Check if layer name is explicitly listed
    if layer.name in fp32_layer_names:
        return True
    
    # Check operation type
    op_type = get_layer_op_type(layer)
    if op_type in fp32_op_types:
        return True
    
    # Check default sensitive operations
    if use_defaults:
        # Check for Softmax
        if layer.type == trt.LayerType.SOFTMAX:
            return True
        
        # Check for LayerNorm (Normalization layer)
        if layer.type == trt.LayerType.NORMALIZATION:
            return True
        
        # Check for specific unary operations
        if layer.type == trt.LayerType.UNARY:
            unary_op = layer.op
            sensitive_unary_ops = [
                trt.UnaryOperation.EXP,
                trt.UnaryOperation.LOG,
                trt.UnaryOperation.SQRT,
                trt.UnaryOperation.RECIP,
            ]
            if unary_op in sensitive_unary_ops:
                return True
        
        # Check for Pow operations (ElementWise)
        if layer.type == trt.LayerType.ELEMENTWISE:
            if layer.op == trt.ElementWiseOperation.POW:
                return True
    
    return False


def postprocess(
    network: trt.INetworkDefinition,
    amp_map: Optional[str] = None,
    fp32_layers: Optional[str] = None,
    use_defaults: bool = True,
    verbose: bool = True
) -> trt.INetworkDefinition:
    """
    Apply precision constraints to TensorRT network based on AMP information.
    
    This function is called by Polygraphy when using --trt-network-postprocess-script.
    
    Args:
        network: TensorRT network definition to modify
        amp_map: Path to AMP precision map JSON file (optional)
        fp32_layers: Path to JSON file with FP32 layer names (optional)
        use_defaults: Whether to use default FP32 operation types (default: True)
        verbose: Whether to print detailed information (default: True)
        
    Returns:
        Modified network
    """
    fp32_op_types = set()
    fp32_layer_names = set()
    
    # Load AMP precision map if provided
    if amp_map:
        try:
            amp_data = load_amp_precision_map(amp_map)
            # Extract ONNX operation types that were FP32 during AMP training
            if "fp32_operations" in amp_data:
                fp32_op_types.update(amp_data["fp32_operations"])
            if verbose:
                print(f"Loaded AMP precision map from {amp_map}")
                print(f"  FP32 operation types: {len(fp32_op_types)}")
        except Exception as e:
            print(f"Warning: Could not load AMP map from {amp_map}: {e}")
    
    # Load explicit FP32 layer list if provided
    if fp32_layers:
        try:
            fp32_layer_names.update(load_fp32_layers_list(fp32_layers))
            if verbose:
                print(f"Loaded FP32 layer list from {fp32_layers}")
                print(f"  FP32 layer names: {len(fp32_layer_names)}")
        except Exception as e:
            print(f"Warning: Could not load FP32 layers from {fp32_layers}: {e}")
    
    # Add default sensitive operations if requested
    if use_defaults:
        fp32_op_types.update(DEFAULT_FP32_OPS)
        if verbose:
            print(f"Using default FP32 operation types: {DEFAULT_FP32_OPS}")
    
    # Apply precision constraints
    fp32_count = 0
    constrained_layers = []
    
    for layer in network:
        if should_be_fp32(layer, fp32_op_types, fp32_layer_names, use_defaults):
            # Set layer computation precision to FP32
            layer.precision = trt.float32
            
            # Also set output type to FP32 to prevent intermediate values from being stored as FP16
            for i in range(layer.num_outputs):
                layer.set_output_type(i, trt.float32)
            
            fp32_count += 1
            constrained_layers.append(layer.name)
            
            if verbose:
                print(f"  Constraining layer '{layer.name}' (type: {layer.type}) to FP32")
    
    if verbose:
        print(f"\nTotal layers constrained to FP32: {fp32_count} / {network.num_layers}")
        print(f"Constrained layers: {constrained_layers[:10]}{'...' if len(constrained_layers) > 10 else ''}")
    
    return network


# Alternative entry point with different parameter names for flexibility
def apply_constraints(
    network: trt.INetworkDefinition,
    amp_precision_map: Optional[str] = None,
    fp32_layer_list: Optional[str] = None,
    include_defaults: bool = True,
    verbose: bool = True
) -> trt.INetworkDefinition:
    """
    Alternative entry point with different parameter names.
    
    Args:
        network: TensorRT network definition to modify
        amp_precision_map: Path to AMP precision map JSON file
        fp32_layer_list: Path to JSON file with FP32 layer names
        include_defaults: Whether to use default FP32 operation types
        verbose: Whether to print detailed information
        
    Returns:
        Modified network
    """
    return postprocess(
        network,
        amp_map=amp_precision_map,
        fp32_layers=fp32_layer_list,
        use_defaults=include_defaults,
        verbose=verbose
    )


if __name__ == "__main__":
    print("This script is designed to be used with Polygraphy's --trt-network-postprocess-script option.")
    print("\nExample usage:")
    print("  polygraphy run model.onnx --trt --fp16 --precision-constraints obey \\")
    print("      --trt-network-postprocess-script apply_amp_constraints.py \\")
    print("      --trt-npps-args amp_map:amp_precision_map.json")
    print("\nOr with explicit layer list:")
    print("  polygraphy run model.onnx --trt --fp16 --precision-constraints obey \\")
    print("      --trt-network-postprocess-script apply_amp_constraints.py \\")
    print("      --trt-npps-args fp32_layers:fp32_layers.json")
    print("\nOr with both:")
    print("  polygraphy run model.onnx --trt --fp16 --precision-constraints obey \\")
    print("      --trt-network-postprocess-script apply_amp_constraints.py \\")
    print("      --trt-npps-args amp_map:amp_map.json,fp32_layers:fp32_layers.json")
