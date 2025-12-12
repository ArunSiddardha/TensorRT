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
Analyze ONNX model and generate precision configuration for safe FP16 conversion.

This script analyzes an ONNX model to identify which layers should remain in FP32
precision during TensorRT FP16 conversion, based on PyTorch AMP behavior.
"""

import argparse
import json
import sys
from typing import Dict, List, Set, Tuple
from collections import defaultdict

try:
    import onnx
    from onnx import numpy_helper
except ImportError:
    print("Error: onnx package is required. Install with: pip install onnx")
    sys.exit(1)


# PyTorch AMP operation categorization based on:
# https://pytorch.org/docs/stable/amp.html#op-specific-behavior

# Operations that PyTorch AMP keeps in FP32 for numerical stability
AMP_FP32_OPS = {
    # Normalization operations
    "BatchNormalization",
    "InstanceNormalization", 
    "LayerNormalization",
    "GroupNormalization",
    "LpNormalization",
    
    # Softmax and related
    "Softmax",
    "LogSoftmax",
    
    # Reduction operations (can accumulate errors)
    "ReduceSum",
    "ReduceMean",
    "ReduceL1",
    "ReduceL2",
    "ReduceLogSum",
    "ReduceLogSumExp",
    "ReduceSumSquare",
    
    # Mathematical operations prone to overflow/underflow
    "Exp",
    "Log",
    "Sqrt",
    "Pow",
    "Reciprocal",
    
    # Loss functions
    "SoftmaxCrossEntropyLoss",
    "NegativeLogLikelihoodLoss",
    
    # Cumulative operations
    "CumSum",
}

# Operations that are safe for FP16 in PyTorch AMP
AMP_FP16_OPS = {
    # Convolution and linear
    "Conv",
    "ConvTranspose",
    "Gemm",
    "MatMul",
    
    # Activation functions
    "Relu",
    "LeakyRelu",
    "PRelu",
    "Elu",
    "Selu",
    "Sigmoid",  # Safe when not in critical numerical paths
    "Tanh",     # Safe when not in critical numerical paths
    "Gelu",
    "Swish",
    "Mish",
    
    # Pooling
    "MaxPool",
    "AveragePool",
    "GlobalAveragePool",
    "GlobalMaxPool",
    
    # Element-wise operations
    "Add",
    "Sub",
    "Mul",
    "Div",  # Safe when denominator is not near zero
    
    # Reshaping operations
    "Reshape",
    "Transpose",
    "Squeeze",
    "Unsqueeze",
    "Flatten",
    "Concat",
    "Split",
    "Slice",
    "Gather",
    "Scatter",
    
    # Other safe operations
    "Clip",
    "Pad",
    "Resize",
    "Upsample",
}

# Operations that need context-dependent decisions
AMP_CONDITIONAL_OPS = {
    "Div": "Check if denominator can be near zero",
    "Sigmoid": "Keep FP32 if used in attention or loss computation",
    "Tanh": "Keep FP32 if used in LSTM or critical paths",
    "Mul": "Keep FP32 if multiplying very small/large values",
    "ReduceMax": "Usually safe for FP16, but keep FP32 if used in normalization",
    "ReduceMin": "Usually safe for FP16, but keep FP32 if used in normalization",
}


class ONNXModelAnalyzer:
    """Analyzes ONNX model to generate safe FP16 conversion configuration."""
    
    def __init__(self, model_path: str, amp_mode: str = "balanced", verbose: bool = False):
        """
        Initialize the analyzer.
        
        Args:
            model_path: Path to ONNX model file
            amp_mode: AMP mode - 'conservative', 'balanced', or 'aggressive'
            verbose: Enable verbose logging
        """
        self.model_path = model_path
        self.amp_mode = amp_mode
        self.verbose = verbose
        self.model = None
        self.graph = None
        
        # Statistics
        self.op_type_counts = defaultdict(int)
        self.layer_info = []
        
    def load_model(self):
        """Load and validate ONNX model."""
        if self.verbose:
            print(f"Loading ONNX model from: {self.model_path}")
        
        try:
            self.model = onnx.load(self.model_path)
            onnx.checker.check_model(self.model)
            self.graph = self.model.graph
            
            if self.verbose:
                print(f"Model loaded successfully")
                print(f"IR Version: {self.model.ir_version}")
                print(f"Producer: {self.model.producer_name} {self.model.producer_version}")
                print(f"Graph name: {self.graph.name}")
                print(f"Number of nodes: {len(self.graph.node)}")
                
        except Exception as e:
            print(f"Error loading ONNX model: {e}")
            sys.exit(1)
    
    def analyze_graph(self):
        """Analyze the ONNX graph and collect layer information."""
        if self.verbose:
            print("\nAnalyzing graph nodes...")
        
        for idx, node in enumerate(self.graph.node):
            op_type = node.op_type
            self.op_type_counts[op_type] += 1
            
            layer_info = {
                "index": idx,
                "name": node.name if node.name else f"{op_type}_{idx}",
                "op_type": op_type,
                "inputs": list(node.input),
                "outputs": list(node.output),
                "attributes": self._extract_attributes(node),
            }
            
            self.layer_info.append(layer_info)
        
        if self.verbose:
            print(f"\nFound {len(self.op_type_counts)} unique operation types:")
            for op_type, count in sorted(self.op_type_counts.items()):
                print(f"  {op_type}: {count}")
    
    def _extract_attributes(self, node) -> Dict:
        """Extract attributes from ONNX node."""
        attributes = {}
        for attr in node.attribute:
            if attr.HasField('f'):
                attributes[attr.name] = attr.f
            elif attr.HasField('i'):
                attributes[attr.name] = attr.i
            elif attr.HasField('s'):
                attributes[attr.name] = attr.s.decode('utf-8')
            elif attr.floats:
                attributes[attr.name] = list(attr.floats)
            elif attr.ints:
                attributes[attr.name] = list(attr.ints)
            elif attr.strings:
                attributes[attr.name] = [s.decode('utf-8') for s in attr.strings]
        return attributes
    
    def determine_layer_precision(self, layer_info: Dict) -> Tuple[str, str]:
        """
        Determine the precision for a layer based on AMP mode and op type.
        
        Args:
            layer_info: Dictionary containing layer information
            
        Returns:
            Tuple of (precision, reason)
        """
        op_type = layer_info["op_type"]
        
        # Check if it's a known FP32 operation
        if op_type in AMP_FP32_OPS:
            return "fp32", f"PyTorch AMP keeps {op_type} in FP32 for numerical stability"
        
        # Check if it's a known safe FP16 operation
        if op_type in AMP_FP16_OPS:
            if self.amp_mode == "conservative":
                # In conservative mode, be more cautious
                if op_type in ["Sigmoid", "Tanh", "Div"]:
                    return "fp32", f"Conservative mode: {op_type} kept in FP32"
            return "fp16", f"{op_type} is safe for FP16"
        
        # Handle conditional operations
        if op_type in AMP_CONDITIONAL_OPS:
            reason = AMP_CONDITIONAL_OPS[op_type]
            if self.amp_mode == "aggressive":
                return "fp16", f"Aggressive mode: {op_type} converted to FP16 (Note: {reason})"
            else:
                return "fp32", f"Conservative/Balanced mode: {op_type} kept in FP32 ({reason})"
        
        # Unknown operations - be conservative
        if self.amp_mode == "aggressive":
            return "fp16", f"Unknown operation {op_type}, using FP16 (aggressive mode)"
        else:
            return "fp32", f"Unknown operation {op_type}, keeping FP32 for safety"
    
    def generate_precision_config(self) -> Dict:
        """
        Generate precision configuration for TensorRT.
        
        Returns:
            Dictionary containing precision configuration
        """
        if self.verbose:
            print(f"\nGenerating precision configuration (mode: {self.amp_mode})...")
        
        config = {
            "model_path": self.model_path,
            "amp_mode": self.amp_mode,
            "default_precision": "fp16",
            "layer_precisions": {},
            "operator_type_rules": {},
            "statistics": {
                "total_layers": len(self.layer_info),
                "fp32_layers": 0,
                "fp16_layers": 0,
            },
            "warnings": []
        }
        
        # Determine precision for each layer
        for layer_info in self.layer_info:
            precision, reason = self.determine_layer_precision(layer_info)
            
            if precision == "fp32":
                config["layer_precisions"][layer_info["name"]] = {
                    "precision": "fp32",
                    "op_type": layer_info["op_type"],
                    "reason": reason
                }
                config["statistics"]["fp32_layers"] += 1
            else:
                config["statistics"]["fp16_layers"] += 1
            
            if self.verbose and precision == "fp32":
                print(f"  Layer '{layer_info['name']}' ({layer_info['op_type']}): FP32 - {reason}")
        
        # Generate operator type rules
        for op_type in self.op_type_counts.keys():
            dummy_layer = {"op_type": op_type, "name": f"dummy_{op_type}"}
            precision, reason = self.determine_layer_precision(dummy_layer)
            config["operator_type_rules"][op_type] = {
                "precision": precision,
                "reason": reason
            }
        
        # Add warnings for conditional operations
        for layer_info in self.layer_info:
            if layer_info["op_type"] in AMP_CONDITIONAL_OPS:
                warning = {
                    "layer": layer_info["name"],
                    "op_type": layer_info["op_type"],
                    "message": AMP_CONDITIONAL_OPS[layer_info["op_type"]]
                }
                config["warnings"].append(warning)
        
        # Print summary
        total = config["statistics"]["total_layers"]
        fp32_count = config["statistics"]["fp32_layers"]
        fp16_count = config["statistics"]["fp16_layers"]
        fp32_pct = (fp32_count / total * 100) if total > 0 else 0
        fp16_pct = (fp16_count / total * 100) if total > 0 else 0
        
        print(f"\nPrecision Configuration Summary:")
        print(f"  Total layers: {total}")
        print(f"  FP32 layers: {fp32_count} ({fp32_pct:.1f}%)")
        print(f"  FP16 layers: {fp16_count} ({fp16_pct:.1f}%)")
        
        if config["warnings"]:
            print(f"\n⚠️  {len(config['warnings'])} warnings for conditional operations")
            print("   Review the output JSON for details")
        
        return config
    
    def save_config(self, config: Dict, output_path: str):
        """Save configuration to JSON file."""
        if self.verbose:
            print(f"\nSaving configuration to: {output_path}")
        
        with open(output_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        print(f"✓ Configuration saved successfully")


def main():
    parser = argparse.ArgumentParser(
        description="Analyze ONNX model and generate safe FP16 conversion configuration",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze model with balanced mode (default)
  python analyze_onnx_model.py --model model.onnx --output config.json
  
  # Use conservative mode (keeps more layers in FP32)
  python analyze_onnx_model.py --model model.onnx --amp-mode conservative -o config.json
  
  # Use aggressive mode (converts more layers to FP16)
  python analyze_onnx_model.py --model model.onnx --amp-mode aggressive -o config.json -v
        """
    )
    
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to ONNX model file"
    )
    
    parser.add_argument(
        "--output", "-o",
        type=str,
        required=True,
        help="Output path for precision configuration JSON"
    )
    
    parser.add_argument(
        "--amp-mode",
        type=str,
        choices=["conservative", "balanced", "aggressive"],
        default="balanced",
        help="AMP mode: conservative (safest), balanced (default), aggressive (fastest)"
    )
    
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging"
    )
    
    args = parser.parse_args()
    
    # Create analyzer and run analysis
    analyzer = ONNXModelAnalyzer(
        model_path=args.model,
        amp_mode=args.amp_mode,
        verbose=args.verbose
    )
    
    analyzer.load_model()
    analyzer.analyze_graph()
    config = analyzer.generate_precision_config()
    analyzer.save_config(config, args.output)
    
    print("\n✓ Analysis complete!")
    print(f"\nNext steps:")
    print(f"  1. Review the configuration: {args.output}")
    print(f"  2. Build TensorRT engine: python build_safe_fp16_engine.py --model {args.model} --precision-config {args.output}")


if __name__ == "__main__":
    main()
