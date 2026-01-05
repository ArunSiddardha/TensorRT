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
ONNX Layout Manipulator using ONNX GraphSurgeon

This module provides utilities to manipulate ONNX models to encourage NHWC layout
selection in TensorRT by strategically inserting Transpose operations.

Usage:
    python onnx_layout_manipulator.py --input model.onnx --output model_nhwc.onnx
"""

import onnx
import onnx_graphsurgeon as gs
import numpy as np
from typing import List, Optional, Tuple
import argparse


class ONNXLayoutManipulator:
    """
    Manipulate ONNX graphs to encourage NHWC layout in TensorRT.
    
    This class provides methods to insert strategic Transpose nodes that guide
    TensorRT's layout selection toward NHWC formats.
    """
    
    def __init__(self, model_path: str):
        """
        Initialize the layout manipulator.
        
        Args:
            model_path: Path to input ONNX model
        """
        self.model = onnx.load(model_path)
        self.graph = gs.import_onnx(self.model)
        self.transpose_count = 0
        
    def insert_nhwc_transposes_at_convs(self) -> None:
        """
        Insert NCHW→NHWC transposes before Conv layers and NHWC→NCHW after.
        
        This "tricks" TensorRT into selecting NHWC tactics for convolutions
        by making NHWC the natural format.
        """
        conv_nodes = [node for node in self.graph.nodes if node.op == "Conv"]
        
        print(f"Found {len(conv_nodes)} Conv nodes")
        
        for conv_node in conv_nodes:
            # Insert NCHW→NHWC transpose before Conv
            self._insert_transpose_before(conv_node, perm=[0, 2, 3, 1])
            
            # Insert NHWC→NCHW transpose after Conv
            self._insert_transpose_after(conv_node, perm=[0, 3, 1, 2])
        
        print(f"Inserted {self.transpose_count} Transpose nodes")
    
    def insert_nhwc_hint_at_input(self) -> None:
        """
        Insert NCHW→NHWC transpose at model input.
        
        This encourages the entire graph to operate in NHWC.
        """
        for input_tensor in self.graph.inputs:
            # Create transpose node
            transpose_out = gs.Variable(
                name=f"{input_tensor.name}_nhwc",
                dtype=input_tensor.dtype,
                shape=None  # Will be inferred
            )
            
            transpose_node = gs.Node(
                op="Transpose",
                name=f"transpose_input_{input_tensor.name}",
                attrs={"perm": [0, 2, 3, 1]},  # NCHW → NHWC
                inputs=[input_tensor],
                outputs=[transpose_out]
            )
            
            # Update consumers to use transposed input
            for node in self.graph.nodes:
                for i, inp in enumerate(node.inputs):
                    if inp == input_tensor:
                        node.inputs[i] = transpose_out
            
            self.graph.nodes.append(transpose_node)
            self.transpose_count += 1
        
        print(f"Inserted NHWC hint at {len(self.graph.inputs)} input(s)")
    
    def insert_nhwc_hint_at_output(self) -> None:
        """
        Insert NHWC→NCHW transpose at model output.
        
        This maintains output compatibility while encouraging NHWC internally.
        """
        for output_tensor in self.graph.outputs:
            # Find the node producing this output
            producer = None
            for node in self.graph.nodes:
                if output_tensor in node.outputs:
                    producer = node
                    break
            
            if producer:
                # Create intermediate tensor
                intermediate = gs.Variable(
                    name=f"{output_tensor.name}_nhwc",
                    dtype=output_tensor.dtype,
                    shape=None
                )
                
                # Update producer to output to intermediate
                output_idx = producer.outputs.index(output_tensor)
                producer.outputs[output_idx] = intermediate
                
                # Create transpose node
                transpose_node = gs.Node(
                    op="Transpose",
                    name=f"transpose_output_{output_tensor.name}",
                    attrs={"perm": [0, 3, 1, 2]},  # NHWC → NCHW
                    inputs=[intermediate],
                    outputs=[output_tensor]
                )
                
                self.graph.nodes.append(transpose_node)
                self.transpose_count += 1
        
        print(f"Inserted NHWC hint at {len(self.graph.outputs)} output(s)")
    
    def remove_redundant_transposes(self) -> None:
        """
        Remove back-to-back transpose pairs that cancel out.
        
        This cleanup step removes Transpose→Transpose sequences with inverse
        permutations.
        """
        removed_count = 0
        
        for node in self.graph.nodes:
            if node.op == "Transpose":
                # Check if output feeds into another Transpose
                for consumer in node.outputs[0].outputs:
                    if consumer.op == "Transpose":
                        perm1 = node.attrs.get("perm", [0, 1, 2, 3])
                        perm2 = consumer.attrs.get("perm", [0, 1, 2, 3])
                        
                        # Check if permutations are inverses
                        if self._are_inverse_perms(perm1, perm2):
                            # Bypass both transposes
                            input_tensor = node.inputs[0]
                            output_tensor = consumer.outputs[0]
                            
                            # Update all consumers of output to use input
                            for downstream in output_tensor.outputs:
                                for i, inp in enumerate(downstream.inputs):
                                    if inp == output_tensor:
                                        downstream.inputs[i] = input_tensor
                            
                            removed_count += 2
        
        # Clean up disconnected nodes
        self.graph.cleanup()
        
        if removed_count > 0:
            print(f"Removed {removed_count} redundant Transpose nodes")
    
    def mark_convs_for_nhwc(self) -> None:
        """
        Add metadata to Conv nodes suggesting NHWC layout.
        
        Note: This is experimental and may not be supported by all TensorRT versions.
        """
        for node in self.graph.nodes:
            if node.op == "Conv":
                # Add custom attribute (may be ignored by TensorRT)
                node.attrs["preferred_layout"] = "NHWC"
    
    def save(self, output_path: str) -> None:
        """
        Save the modified ONNX model.
        
        Args:
            output_path: Path to save modified model
        """
        # Clean up graph
        self.graph.cleanup()
        
        # Export to ONNX
        model = gs.export_onnx(self.graph)
        
        # Run shape inference
        model = onnx.shape_inference.infer_shapes(model)
        
        # Save
        onnx.save(model, output_path)
        print(f"Saved modified model to {output_path}")
    
    def _insert_transpose_before(self, node: gs.Node, perm: List[int]) -> None:
        """Insert a Transpose node before the given node."""
        for i, input_tensor in enumerate(node.inputs):
            if isinstance(input_tensor, gs.Variable):
                # Create new intermediate tensor
                transposed = gs.Variable(
                    name=f"{input_tensor.name}_transposed_{self.transpose_count}",
                    dtype=input_tensor.dtype,
                    shape=None
                )
                
                # Create transpose node
                transpose_node = gs.Node(
                    op="Transpose",
                    name=f"transpose_before_{node.name}_{i}",
                    attrs={"perm": perm},
                    inputs=[input_tensor],
                    outputs=[transposed]
                )
                
                # Update node input
                node.inputs[i] = transposed
                
                # Add transpose to graph
                self.graph.nodes.append(transpose_node)
                self.transpose_count += 1
    
    def _insert_transpose_after(self, node: gs.Node, perm: List[int]) -> None:
        """Insert a Transpose node after the given node."""
        for i, output_tensor in enumerate(node.outputs):
            if isinstance(output_tensor, gs.Variable):
                # Create new intermediate tensor
                intermediate = gs.Variable(
                    name=f"{output_tensor.name}_pre_transpose_{self.transpose_count}",
                    dtype=output_tensor.dtype,
                    shape=None
                )
                
                # Update node output
                original_output = node.outputs[i]
                node.outputs[i] = intermediate
                
                # Create transpose node
                transpose_node = gs.Node(
                    op="Transpose",
                    name=f"transpose_after_{node.name}_{i}",
                    attrs={"perm": perm},
                    inputs=[intermediate],
                    outputs=[original_output]
                )
                
                # Add transpose to graph
                self.graph.nodes.append(transpose_node)
                self.transpose_count += 1
    
    def _are_inverse_perms(self, perm1: List[int], perm2: List[int]) -> bool:
        """Check if two permutations are inverses of each other."""
        if len(perm1) != len(perm2):
            return False
        
        # Apply perm1 then perm2 and check if we get identity
        result = [perm2[perm1[i]] for i in range(len(perm1))]
        return result == list(range(len(perm1)))


def manipulate_onnx_for_nhwc(input_path: str, output_path: str, 
                              strategy: str = "insert_transposes") -> None:
    """
    Main function to manipulate ONNX model for NHWC layout.
    
    Args:
        input_path: Input ONNX model path
        output_path: Output ONNX model path
        strategy: Manipulation strategy - "insert_transposes", "input_output_hints", or "full"
    """
    print(f"Loading ONNX model from {input_path}")
    manipulator = ONNXLayoutManipulator(input_path)
    
    if strategy == "insert_transposes":
        print("Strategy: Insert transposes around Conv layers")
        manipulator.insert_nhwc_transposes_at_convs()
        manipulator.remove_redundant_transposes()
    
    elif strategy == "input_output_hints":
        print("Strategy: Insert NHWC hints at input/output")
        manipulator.insert_nhwc_hint_at_input()
        manipulator.insert_nhwc_hint_at_output()
    
    elif strategy == "full":
        print("Strategy: Full NHWC manipulation")
        manipulator.insert_nhwc_hint_at_input()
        manipulator.insert_nhwc_transposes_at_convs()
        manipulator.insert_nhwc_hint_at_output()
        manipulator.remove_redundant_transposes()
    
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
    
    manipulator.save(output_path)
    print("Done!")


def main():
    """Command-line interface."""
    parser = argparse.ArgumentParser(
        description="Manipulate ONNX models to encourage NHWC layout in TensorRT"
    )
    parser.add_argument(
        "--input", "-i",
        required=True,
        help="Input ONNX model path"
    )
    parser.add_argument(
        "--output", "-o",
        required=True,
        help="Output ONNX model path"
    )
    parser.add_argument(
        "--strategy", "-s",
        choices=["insert_transposes", "input_output_hints", "full"],
        default="insert_transposes",
        help="Manipulation strategy (default: insert_transposes)"
    )
    
    args = parser.parse_args()
    
    manipulate_onnx_for_nhwc(args.input, args.output, args.strategy)


if __name__ == "__main__":
    main()
