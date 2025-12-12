#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
Build TensorRT engine with safe FP16 conversion using precision configuration.

This script builds a TensorRT engine from an ONNX model while applying
layer-specific precision constraints to avoid numerical overflow.
"""

import argparse
import json
import sys
import os
from typing import Dict, Optional

try:
    import tensorrt as trt
except ImportError:
    print("Error: tensorrt package is required. Install with: pip install tensorrt")
    sys.exit(1)


class TRTLogger(trt.ILogger):
    """Custom TensorRT logger."""
    
    def __init__(self, verbose=False):
        trt.ILogger.__init__(self)
        self.verbose = verbose
    
    def log(self, severity, msg):
        if self.verbose or severity <= trt.ILogger.WARNING:
            print(f"[TRT {severity}] {msg}")


class SafeFP16EngineBuilder:
    """Builds TensorRT engine with safe FP16 precision configuration."""
    
    def __init__(
        self,
        model_path: str,
        precision_config_path: str,
        output_path: str,
        workspace_mb: int = 4096,
        verbose: bool = False
    ):
        """
        Initialize the engine builder.
        
        Args:
            model_path: Path to ONNX model
            precision_config_path: Path to precision configuration JSON
            output_path: Output path for TensorRT engine
            workspace_mb: Workspace size in MB
            verbose: Enable verbose logging
        """
        self.model_path = model_path
        self.precision_config_path = precision_config_path
        self.output_path = output_path
        self.workspace_mb = workspace_mb
        self.verbose = verbose
        
        self.logger = TRTLogger(verbose=verbose)
        self.precision_config = None
        self.builder = None
        self.network = None
        self.config = None
        self.parser = None
        
    def load_precision_config(self):
        """Load precision configuration from JSON file."""
        if self.verbose:
            print(f"Loading precision configuration from: {self.precision_config_path}")
        
        try:
            with open(self.precision_config_path, 'r') as f:
                self.precision_config = json.load(f)
            
            if self.verbose:
                print(f"Configuration loaded:")
                print(f"  AMP mode: {self.precision_config.get('amp_mode', 'unknown')}")
                print(f"  FP32 layers: {self.precision_config['statistics']['fp32_layers']}")
                print(f"  FP16 layers: {self.precision_config['statistics']['fp16_layers']}")
                
        except Exception as e:
            print(f"Error loading precision configuration: {e}")
            sys.exit(1)
    
    def create_network(self):
        """Create TensorRT network from ONNX model."""
        if self.verbose:
            print(f"\nCreating TensorRT network from ONNX model: {self.model_path}")
        
        # Create builder
        self.builder = trt.Builder(self.logger)
        
        # Create network with explicit batch
        network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        self.network = self.builder.create_network(network_flags)
        
        # Create ONNX parser
        self.parser = trt.OnnxParser(self.network, self.logger)
        
        # Parse ONNX model
        if self.verbose:
            print("Parsing ONNX model...")
        
        with open(self.model_path, 'rb') as model_file:
            if not self.parser.parse(model_file.read()):
                print("ERROR: Failed to parse ONNX model")
                for error_idx in range(self.parser.num_errors):
                    print(f"  Error {error_idx}: {self.parser.get_error(error_idx)}")
                sys.exit(1)
        
        if self.verbose:
            print(f"✓ Network created successfully")
            print(f"  Number of layers: {self.network.num_layers}")
            print(f"  Number of inputs: {self.network.num_inputs}")
            print(f"  Number of outputs: {self.network.num_outputs}")
    
    def apply_precision_constraints(self):
        """Apply precision constraints to network layers."""
        if self.verbose:
            print("\nApplying precision constraints...")
        
        layer_precisions = self.precision_config.get("layer_precisions", {})
        operator_type_rules = self.precision_config.get("operator_type_rules", {})
        
        fp32_count = 0
        fp16_count = 0
        skipped_count = 0
        
        # Iterate through all layers in the network
        for layer_idx in range(self.network.num_layers):
            layer = self.network.get_layer(layer_idx)
            layer_name = layer.name
            layer_type = str(layer.type).split('.')[-1]  # Get layer type name
            
            # Determine precision for this layer
            precision = None
            reason = ""
            
            # First, check if there's a specific rule for this layer name
            if layer_name in layer_precisions:
                precision_info = layer_precisions[layer_name]
                precision = precision_info["precision"]
                reason = precision_info.get("reason", "Specified in config")
            
            # If no specific rule, check operator type rules
            elif layer_type in operator_type_rules:
                precision_info = operator_type_rules[layer_type]
                precision = precision_info["precision"]
                reason = precision_info.get("reason", f"Rule for {layer_type}")
            
            # Apply precision if determined
            if precision == "fp32":
                # Check if layer supports precision setting
                if self._can_set_precision(layer):
                    layer.precision = trt.float32
                    
                    # Also set output types to FP32 to ensure intermediate tensors stay in FP32
                    for output_idx in range(layer.num_outputs):
                        output_tensor = layer.get_output(output_idx)
                        if output_tensor.is_execution_tensor:
                            layer.set_output_type(output_idx, trt.float32)
                    
                    fp32_count += 1
                    
                    if self.verbose:
                        print(f"  Layer {layer_idx}: '{layer_name}' ({layer_type}) -> FP32")
                        print(f"    Reason: {reason}")
                else:
                    skipped_count += 1
                    if self.verbose:
                        print(f"  Layer {layer_idx}: '{layer_name}' ({layer_type}) -> SKIPPED (doesn't support precision)")
            else:
                fp16_count += 1
        
        print(f"\nPrecision constraints applied:")
        print(f"  FP32 layers: {fp32_count}")
        print(f"  FP16 layers: {fp16_count}")
        print(f"  Skipped layers: {skipped_count}")
    
    def _can_set_precision(self, layer) -> bool:
        """
        Check if a layer supports precision setting.
        
        Some layer types (CONSTANT, SHAPE, etc.) don't support precision setting.
        """
        # Layer types that don't support precision
        unsupported_types = [
            trt.LayerType.CONSTANT,
            trt.LayerType.SHAPE,
            trt.LayerType.CONCATENATION,
        ]
        
        if layer.type in unsupported_types:
            return False
        
        # Check if layer has shape tensor inputs (these don't support precision)
        for input_idx in range(layer.num_inputs):
            input_tensor = layer.get_input(input_idx)
            if input_tensor and input_tensor.is_shape_tensor:
                return False
        
        return True
    
    def configure_builder(self):
        """Configure builder settings."""
        if self.verbose:
            print("\nConfiguring builder...")
        
        self.config = self.builder.create_builder_config()
        
        # Set workspace size
        workspace_bytes = self.workspace_mb * (1 << 20)  # Convert MB to bytes
        self.config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_bytes)
        
        if self.verbose:
            print(f"  Workspace size: {self.workspace_mb} MB")
        
        # Enable FP16 mode
        self.config.set_flag(trt.BuilderFlag.FP16)
        if self.verbose:
            print("  FP16 mode: ENABLED")
        
        # Enable precision constraints
        # This ensures TensorRT respects our layer precision settings
        self.config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
        if self.verbose:
            print("  Precision constraints: PREFER")
        
        # Optionally enable other optimizations
        # self.config.set_flag(trt.BuilderFlag.TF32)  # Enable TF32 for Ampere+ GPUs
    
    def build_engine(self):
        """Build the TensorRT engine."""
        if self.verbose:
            print("\nBuilding TensorRT engine...")
            print("This may take several minutes...")
        
        # Build serialized network
        serialized_engine = self.builder.build_serialized_network(self.network, self.config)
        
        if serialized_engine is None:
            print("ERROR: Failed to build engine")
            sys.exit(1)
        
        # Save engine to file
        if self.verbose:
            print(f"\nSaving engine to: {self.output_path}")
        
        with open(self.output_path, 'wb') as f:
            f.write(serialized_engine)
        
        engine_size_mb = len(serialized_engine) / (1 << 20)
        print(f"✓ Engine built successfully")
        print(f"  Engine size: {engine_size_mb:.2f} MB")
    
    def build(self):
        """Execute the complete build process."""
        print("=" * 70)
        print("Safe FP16 TensorRT Engine Builder")
        print("=" * 70)
        
        self.load_precision_config()
        self.create_network()
        self.configure_builder()
        self.apply_precision_constraints()
        self.build_engine()
        
        print("\n" + "=" * 70)
        print("Build Complete!")
        print("=" * 70)
        print(f"\nEngine saved to: {self.output_path}")
        print("\nNext steps:")
        print("  1. Validate the engine with test data")
        print("  2. Compare outputs with FP32 baseline")
        print("  3. Deploy to production if validation passes")


def main():
    parser = argparse.ArgumentParser(
        description="Build TensorRT engine with safe FP16 conversion",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Build engine with precision configuration
  python build_safe_fp16_engine.py \\
      --model model.onnx \\
      --precision-config config.json \\
      --output model_fp16.engine
  
  # Build with larger workspace and verbose output
  python build_safe_fp16_engine.py \\
      --model model.onnx \\
      --precision-config config.json \\
      --output model_fp16.engine \\
      --workspace 8192 \\
      --verbose
        """
    )
    
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to ONNX model file"
    )
    
    parser.add_argument(
        "--precision-config",
        type=str,
        required=True,
        help="Path to precision configuration JSON (from analyze_onnx_model.py)"
    )
    
    parser.add_argument(
        "--output", "-o",
        type=str,
        required=True,
        help="Output path for TensorRT engine file"
    )
    
    parser.add_argument(
        "--workspace",
        type=int,
        default=4096,
        help="Workspace size in MB (default: 4096)"
    )
    
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging"
    )
    
    args = parser.parse_args()
    
    # Validate inputs
    if not os.path.exists(args.model):
        print(f"Error: Model file not found: {args.model}")
        sys.exit(1)
    
    if not os.path.exists(args.precision_config):
        print(f"Error: Precision config file not found: {args.precision_config}")
        sys.exit(1)
    
    # Create builder and build engine
    builder = SafeFP16EngineBuilder(
        model_path=args.model,
        precision_config_path=args.precision_config,
        output_path=args.output,
        workspace_mb=args.workspace,
        verbose=args.verbose
    )
    
    builder.build()


if __name__ == "__main__":
    main()
