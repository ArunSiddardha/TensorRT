#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
Validate NHWC Layout in TensorRT Engines

This script analyzes TensorRT engines to verify NHWC layout optimization
and identify any remaining reformat operations.

Usage:
    python validate_nhwc.py --engine engine.trt
    python validate_nhwc.py --layer-info layers.json
"""

import argparse
import json
import tensorrt as trt
from typing import Dict, List, Tuple


class TRTLogger(trt.ILogger):
    """Custom TensorRT logger."""
    
    def log(self, severity, msg):
        if severity <= trt.Logger.WARNING:
            print(f"[TRT] {msg}")


def analyze_engine(engine_path: str) -> Dict:
    """
    Analyze TensorRT engine for layout information.
    
    Args:
        engine_path: Path to TensorRT engine
        
    Returns:
        Dictionary with analysis results
    """
    logger = TRTLogger()
    
    # Load engine
    with open(engine_path, "rb") as f:
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(f.read())
    
    if not engine:
        raise RuntimeError("Failed to load engine")
    
    # Create inspector
    inspector = engine.create_engine_inspector()
    
    # Get layer information
    layer_info_json = inspector.get_engine_information(trt.LayerInformationFormat.JSON)
    layer_info = json.loads(layer_info_json)
    
    # Analyze layers
    results = {
        "total_layers": 0,
        "reformat_layers": [],
        "conv_layers": [],
        "transformer_layers": [],
        "other_layers": [],
        "nhwc_count": 0,
        "nchw_count": 0,
        "unknown_count": 0
    }
    
    # Parse layers
    if "Layers" in layer_info:
        layers = layer_info["Layers"]
        results["total_layers"] = len(layers)
        
        for layer in layers:
            layer_type = layer.get("LayerType", "Unknown")
            layer_name = layer.get("Name", "Unknown")
            
            # Categorize layer
            if "Reformat" in layer_type:
                results["reformat_layers"].append({
                    "name": layer_name,
                    "type": layer_type,
                    "details": layer
                })
            elif "Convolution" in layer_type or "Conv" in layer_type:
                results["conv_layers"].append({
                    "name": layer_name,
                    "type": layer_type
                })
            elif "Attention" in layer_type or "MatMul" in layer_type:
                results["transformer_layers"].append({
                    "name": layer_name,
                    "type": layer_type
                })
            else:
                results["other_layers"].append({
                    "name": layer_name,
                    "type": layer_type
                })
            
            # Check for format information
            layer_str = str(layer)
            if "NHWC" in layer_str or "HWC" in layer_str:
                results["nhwc_count"] += 1
            elif "NCHW" in layer_str or "CHW" in layer_str:
                results["nchw_count"] += 1
            else:
                results["unknown_count"] += 1
    
    return results


def print_analysis_report(results: Dict) -> None:
    """
    Print formatted analysis report.
    
    Args:
        results: Analysis results dictionary
    """
    print("\n" + "=" * 80)
    print("TensorRT Engine NHWC Layout Analysis")
    print("=" * 80)
    
    print(f"\nTotal Layers: {results['total_layers']}")
    print(f"  Convolution layers: {len(results['conv_layers'])}")
    print(f"  Transformer layers: {len(results['transformer_layers'])}")
    print(f"  Other layers: {len(results['other_layers'])}")
    
    print(f"\nLayout Statistics:")
    print(f"  NHWC format layers: {results['nhwc_count']}")
    print(f"  NCHW format layers: {results['nchw_count']}")
    print(f"  Unknown format layers: {results['unknown_count']}")
    
    # Reformat analysis
    reformat_count = len(results['reformat_layers'])
    print(f"\nReformat Layers: {reformat_count}")
    
    if reformat_count == 0:
        print("  ✓ SUCCESS: No reformat layers detected!")
        print("  Your model is fully optimized for NHWC layout.")
    elif reformat_count <= 2:
        print("  ⚠ GOOD: Minimal reformat layers detected.")
        print("  Performance impact should be negligible.")
    elif reformat_count <= 5:
        print("  ⚠ MODERATE: Some reformat layers detected.")
        print("  Consider additional optimization.")
    else:
        print("  ✗ POOR: Many reformat layers detected.")
        print("  NHWC optimization may not be effective.")
    
    # List reformat layers
    if reformat_count > 0:
        print("\n  Reformat Layer Details:")
        for i, layer in enumerate(results['reformat_layers'], 1):
            print(f"    {i}. {layer['name']} ({layer['type']})")
    
    # Performance estimate
    print(f"\nPerformance Estimate:")
    if reformat_count == 0:
        overhead = 0.0
    else:
        overhead = reformat_count * 0.5  # Rough estimate: 0.5% per reformat
    
    print(f"  Estimated reformat overhead: ~{overhead:.1f}%")
    
    if overhead < 2.0:
        print("  ✓ Excellent optimization")
    elif overhead < 5.0:
        print("  ✓ Good optimization")
    elif overhead < 10.0:
        print("  ⚠ Moderate optimization")
    else:
        print("  ✗ Poor optimization")
    
    print("\n" + "=" * 80)
    
    # Recommendations
    if reformat_count > 0:
        print("\nRecommendations:")
        print("  1. Try using all optimization methods together:")
        print("     python complete_nhwc_pipeline.py --onnx model.onnx --method all")
        print("  2. Use strict algorithm selector mode")
        print("  3. Check if specific layers don't support NHWC")
        print("  4. Consider using FP8 precision on Blackwell")
        print("=" * 80)
    
    print()


def analyze_layer_info_json(json_path: str) -> Dict:
    """
    Analyze layer information from JSON file (e.g., from trtexec).
    
    Args:
        json_path: Path to layer info JSON file
        
    Returns:
        Analysis results dictionary
    """
    with open(json_path, "r") as f:
        layer_info = json.load(f)
    
    results = {
        "total_layers": 0,
        "reformat_layers": [],
        "conv_layers": [],
        "transformer_layers": [],
        "other_layers": [],
        "nhwc_count": 0,
        "nchw_count": 0,
        "unknown_count": 0
    }
    
    # Parse based on structure
    if isinstance(layer_info, list):
        layers = layer_info
    elif isinstance(layer_info, dict) and "layers" in layer_info:
        layers = layer_info["layers"]
    else:
        raise ValueError("Unknown JSON format")
    
    results["total_layers"] = len(layers)
    
    for layer in layers:
        layer_type = layer.get("type", layer.get("LayerType", "Unknown"))
        layer_name = layer.get("name", layer.get("Name", "Unknown"))
        
        # Categorize
        if "Reformat" in layer_type:
            results["reformat_layers"].append({
                "name": layer_name,
                "type": layer_type,
                "details": layer
            })
        elif "Conv" in layer_type:
            results["conv_layers"].append({
                "name": layer_name,
                "type": layer_type
            })
        elif "Attention" in layer_type or "MatMul" in layer_type:
            results["transformer_layers"].append({
                "name": layer_name,
                "type": layer_type
            })
        else:
            results["other_layers"].append({
                "name": layer_name,
                "type": layer_type
            })
        
        # Check format
        layer_str = str(layer)
        if "NHWC" in layer_str or "HWC" in layer_str:
            results["nhwc_count"] += 1
        elif "NCHW" in layer_str or "CHW" in layer_str:
            results["nchw_count"] += 1
        else:
            results["unknown_count"] += 1
    
    return results


def main():
    """Command-line interface."""
    parser = argparse.ArgumentParser(
        description="Validate NHWC layout optimization in TensorRT engines"
    )
    
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--engine",
        help="Path to TensorRT engine file"
    )
    group.add_argument(
        "--layer-info",
        help="Path to layer info JSON file (from trtexec)"
    )
    
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose output"
    )
    
    args = parser.parse_args()
    
    try:
        if args.engine:
            print(f"Analyzing engine: {args.engine}")
            results = analyze_engine(args.engine)
        else:
            print(f"Analyzing layer info: {args.layer_info}")
            results = analyze_layer_info_json(args.layer_info)
        
        print_analysis_report(results)
        
        # Exit code based on results
        reformat_count = len(results['reformat_layers'])
        if reformat_count == 0:
            return 0  # Perfect
        elif reformat_count <= 2:
            return 0  # Good enough
        else:
            return 1  # Needs improvement
        
    except Exception as e:
        print(f"\n✗ Error: {e}")
        return 1


if __name__ == "__main__":
    exit(main())
