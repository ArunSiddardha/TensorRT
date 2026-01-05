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
Analyzer tool to recommend which ONNX layers should remain in FP32 for safe TensorRT FP16 conversion.

This tool analyzes an ONNX model and provides recommendations on which layers should
be kept in FP32 precision when building a TensorRT FP16 engine, based on:
1. PyTorch AMP precision information (if available)
2. Numerically sensitive operation types
3. Data flow analysis
"""

import json
import argparse
from typing import Dict, List, Set, Tuple, Optional
from collections import defaultdict


try:
    import onnx
    from onnx import numpy_helper
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False
    print("Warning: ONNX not available. Install with: pip install onnx")


# Operations that are typically numerically sensitive
SENSITIVE_OPS = {
    "Softmax",
    "LogSoftmax",
    "LayerNormalization",
    "InstanceNormalization",
    "BatchNormalization",
    "GroupNormalization",
    "Exp",
    "Log",
    "Sqrt",
    "Reciprocal",
    "Pow",
    "Div",
}

# Operations that may need FP32 depending on context
POTENTIALLY_SENSITIVE_OPS = {
    "Sigmoid",
    "Tanh",
    "ReduceSum",
    "ReduceMean",
    "ReduceMax",
    "ReduceMin",
    "Mul",
    "Add",
    "Sub",
}

# Operations that produce large values that may overflow FP16
LARGE_VALUE_OPS = {
    "Exp",
    "Pow",
    "Mul",
}


class ONNXPrecisionAnalyzer:
    """
    Analyzes ONNX models to recommend FP32 layers for TensorRT FP16 conversion.
    """
    
    def __init__(self, model_path: str):
        """
        Initialize analyzer with ONNX model.
        
        Args:
            model_path: Path to ONNX model file
        """
        if not ONNX_AVAILABLE:
            raise RuntimeError("ONNX is required. Install with: pip install onnx")
        
        self.model = onnx.load(model_path)
        self.graph = self.model.graph
        self.nodes_by_name = {node.name: node for node in self.graph.node}
        self.nodes_by_output = {output: node for node in self.graph.node for output in node.output}
        self.recommended_fp32_nodes = set()
        self.reasons = defaultdict(list)
    
    def analyze(
        self,
        amp_map: Optional[Dict] = None,
        include_sensitive_ops: bool = True,
        include_potentially_sensitive: bool = False,
        analyze_data_flow: bool = True
    ) -> Tuple[Set[str], Dict[str, List[str]]]:
        """
        Analyze the model and recommend FP32 layers.
        
        Args:
            amp_map: AMP precision map from PyTorch training
            include_sensitive_ops: Include known sensitive operations
            include_potentially_sensitive: Include potentially sensitive operations
            analyze_data_flow: Perform data flow analysis
            
        Returns:
            Tuple of (set of recommended FP32 node names, dict of reasons)
        """
        # 1. Add nodes based on AMP information
        if amp_map:
            self._analyze_amp_map(amp_map)
        
        # 2. Add known sensitive operations
        if include_sensitive_ops:
            self._analyze_sensitive_ops(SENSITIVE_OPS)
        
        # 3. Add potentially sensitive operations
        if include_potentially_sensitive:
            self._analyze_sensitive_ops(POTENTIALLY_SENSITIVE_OPS)
        
        # 4. Perform data flow analysis
        if analyze_data_flow:
            self._analyze_data_flow()
        
        return self.recommended_fp32_nodes, dict(self.reasons)
    
    def _analyze_amp_map(self, amp_map: Dict):
        """
        Analyze AMP precision map and mark corresponding ONNX nodes.
        
        Args:
            amp_map: Dictionary containing FP32 operation types from PyTorch AMP
        """
        fp32_ops = set(amp_map.get("fp32_operations", []))
        
        for node in self.graph.node:
            if node.op_type in fp32_ops:
                self.recommended_fp32_nodes.add(node.name)
                self.reasons[node.name].append(f"FP32 in PyTorch AMP training (op_type: {node.op_type})")
    
    def _analyze_sensitive_ops(self, sensitive_ops: Set[str]):
        """
        Mark nodes with sensitive operation types.
        
        Args:
            sensitive_ops: Set of operation types to mark as FP32
        """
        for node in self.graph.node:
            if node.op_type in sensitive_ops:
                self.recommended_fp32_nodes.add(node.name)
                self.reasons[node.name].append(f"Numerically sensitive operation: {node.op_type}")
    
    def _analyze_data_flow(self):
        """
        Analyze data flow to identify additional nodes that should be FP32.
        
        This includes:
        - Nodes that feed into FP32 nodes
        - Nodes in critical paths (e.g., residual connections with normalization)
        """
        # Find nodes that directly feed into FP32 nodes
        fp32_producers = set()
        
        for node_name in self.recommended_fp32_nodes:
            if node_name in self.nodes_by_name:
                node = self.nodes_by_name[node_name]
                for input_name in node.input:
                    if input_name in self.nodes_by_output:
                        producer = self.nodes_by_output[input_name]
                        # If producer is a large value operation, mark it as FP32
                        if producer.op_type in LARGE_VALUE_OPS:
                            fp32_producers.add(producer.name)
                            self.reasons[producer.name].append(
                                f"Produces input for FP32 node '{node_name}' and may generate large values"
                            )
        
        self.recommended_fp32_nodes.update(fp32_producers)
    
    def get_statistics(self) -> Dict:
        """
        Get statistics about the analysis.
        
        Returns:
            Dictionary with analysis statistics
        """
        total_nodes = len(self.graph.node)
        fp32_nodes = len(self.recommended_fp32_nodes)
        
        op_type_counts = defaultdict(int)
        for node_name in self.recommended_fp32_nodes:
            if node_name in self.nodes_by_name:
                node = self.nodes_by_name[node_name]
                op_type_counts[node.op_type] += 1
        
        return {
            "total_nodes": total_nodes,
            "recommended_fp32_nodes": fp32_nodes,
            "percentage": (fp32_nodes / total_nodes * 100) if total_nodes > 0 else 0,
            "op_type_distribution": dict(op_type_counts)
        }
    
    def save_recommendations(self, output_path: str):
        """
        Save recommendations to JSON file.
        
        Args:
            output_path: Path to save JSON file
        """
        data = {
            "fp32_layers": sorted(list(self.recommended_fp32_nodes)),
            "reasons": {k: v for k, v in self.reasons.items()},
            "statistics": self.get_statistics()
        }
        
        with open(output_path, "w") as f:
            json.dump(data, f, indent=2)
        
        print(f"\nSaved recommendations to {output_path}")
    
    def print_report(self):
        """Print analysis report to console."""
        stats = self.get_statistics()
        
        print("\n" + "="*80)
        print("ONNX Model FP16 Conversion Analysis Report")
        print("="*80)
        
        print(f"\nModel Statistics:")
        print(f"  Total nodes: {stats['total_nodes']}")
        print(f"  Recommended FP32 nodes: {stats['recommended_fp32_nodes']}")
        print(f"  Percentage: {stats['percentage']:.2f}%")
        
        print(f"\nOperation Type Distribution (FP32 recommendations):")
        for op_type, count in sorted(stats['op_type_distribution'].items(), key=lambda x: -x[1]):
            print(f"  {op_type}: {count}")
        
        print(f"\nTop 10 Recommended FP32 Layers:")
        for i, node_name in enumerate(sorted(list(self.recommended_fp32_nodes))[:10], 1):
            if node_name in self.nodes_by_name:
                node = self.nodes_by_name[node_name]
                print(f"  {i}. {node_name} ({node.op_type})")
                if node_name in self.reasons:
                    for reason in self.reasons[node_name]:
                        print(f"     - {reason}")
        
        if len(self.recommended_fp32_nodes) > 10:
            print(f"  ... and {len(self.recommended_fp32_nodes) - 10} more")
        
        print("\n" + "="*80)


def main():
    parser = argparse.ArgumentParser(
        description="Analyze ONNX model and recommend FP32 layers for TensorRT FP16 conversion",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic analysis with default settings
  python amp_precision_analyzer.py model.onnx --output recommendations.json
  
  # Analysis with AMP precision map
  python amp_precision_analyzer.py model.onnx --amp-map amp_precision_map.json --output recommendations.json
  
  # Conservative analysis (include potentially sensitive ops)
  python amp_precision_analyzer.py model.onnx --include-potentially-sensitive --output recommendations.json
        """
    )
    
    parser.add_argument(
        "model",
        type=str,
        help="Path to ONNX model file"
    )
    
    parser.add_argument(
        "--amp-map",
        type=str,
        help="Path to AMP precision map JSON file from extract_amp_precision.py"
    )
    
    parser.add_argument(
        "--output",
        type=str,
        default="recommended_fp32_layers.json",
        help="Output JSON file path (default: recommended_fp32_layers.json)"
    )
    
    parser.add_argument(
        "--include-potentially-sensitive",
        action="store_true",
        help="Include potentially sensitive operations (more conservative)"
    )
    
    parser.add_argument(
        "--no-data-flow-analysis",
        action="store_true",
        help="Disable data flow analysis"
    )
    
    parser.add_argument(
        "--no-report",
        action="store_true",
        help="Don't print analysis report to console"
    )
    
    args = parser.parse_args()
    
    if not ONNX_AVAILABLE:
        print("Error: ONNX is required. Install with: pip install onnx")
        return 1
    
    # Load AMP map if provided
    amp_map = None
    if args.amp_map:
        try:
            with open(args.amp_map, "r") as f:
                amp_map = json.load(f)
            print(f"Loaded AMP precision map from {args.amp_map}")
        except Exception as e:
            print(f"Warning: Could not load AMP map: {e}")
    
    # Analyze model
    print(f"Analyzing ONNX model: {args.model}")
    analyzer = ONNXPrecisionAnalyzer(args.model)
    
    analyzer.analyze(
        amp_map=amp_map,
        include_sensitive_ops=True,
        include_potentially_sensitive=args.include_potentially_sensitive,
        analyze_data_flow=not args.no_data_flow_analysis
    )
    
    # Print report
    if not args.no_report:
        analyzer.print_report()
    
    # Save recommendations
    analyzer.save_recommendations(args.output)
    
    print(f"\nNext steps:")
    print(f"  1. Review the recommendations in {args.output}")
    print(f"  2. Build TensorRT engine with precision constraints:")
    print(f"     polygraphy run {args.model} --trt --fp16 --precision-constraints obey \\")
    print(f"         --trt-network-postprocess-script apply_amp_constraints.py \\")
    print(f"         --trt-npps-args fp32_layers:{args.output}")
    
    return 0


if __name__ == "__main__":
    exit(main())
