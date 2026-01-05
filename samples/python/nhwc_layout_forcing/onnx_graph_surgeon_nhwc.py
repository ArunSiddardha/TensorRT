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
ONNX Graph Surgeon utilities for forcing NHWC layout.

This module provides tools to modify ONNX graphs to prefer NHWC layout:
1. Insert explicit Transpose nodes to convert NCHW → NHWC
2. Add layout hints for TensorRT
3. Reorder Q/DQ nodes to avoid format locking

Usage:
    python onnx_graph_surgeon_nhwc.py --input model.onnx --output model_nhwc.onnx
"""

import argparse
import logging
import sys
from typing import List, Optional, Set

import onnx
import onnx.helper as oh
import numpy as np

try:
    import onnx_graphsurgeon as gs
    HAS_GRAPH_SURGEON = True
except ImportError:
    HAS_GRAPH_SURGEON = False
    print("Warning: onnx-graphsurgeon not installed. Install with: pip install onnx-graphsurgeon")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ONNXGraphSurgeon")


class NHWCGraphTransformer:
    """
    Transform ONNX graphs to prefer NHWC layout.
    """
    
    def __init__(self, verbose: bool = False):
        """
        Initialize the graph transformer.
        
        Args:
            verbose: Enable verbose logging
        """
        self.verbose = verbose
        if verbose:
            logger.setLevel(logging.DEBUG)
        
        # Layers that typically benefit from NHWC
        self.nhwc_friendly_ops = {
            'Conv', 'ConvTranspose', 'MaxPool', 'AveragePool',
            'BatchNormalization', 'InstanceNormalization',
            'LeakyRelu', 'Relu', 'Sigmoid', 'Tanh',
            'Add', 'Mul', 'Sub', 'Div'
        }
        
        # Layers that require specific layouts
        self.layout_sensitive_ops = {
            'Conv', 'ConvTranspose', 'MaxPool', 'AveragePool',
            'BatchNormalization', 'InstanceNormalization'
        }
    
    def insert_nchw_to_nhwc_transpose(
        self,
        graph: 'gs.Graph',
        tensor: 'gs.Variable',
        name_prefix: str = "nchw_to_nhwc"
    ) -> 'gs.Variable':
        """
        Insert a Transpose node to convert NCHW to NHWC.
        
        Args:
            graph: ONNX GraphSurgeon graph
            tensor: Input tensor in NCHW format
            name_prefix: Prefix for generated node names
            
        Returns:
            Output tensor in NHWC format
        """
        if not HAS_GRAPH_SURGEON:
            raise RuntimeError("onnx-graphsurgeon is required")
        
        # Create transpose node: NCHW (0,1,2,3) → NHWC (0,2,3,1)
        transpose_node = gs.Node(
            op="Transpose",
            name=f"{name_prefix}_{tensor.name}",
            attrs={"perm": [0, 2, 3, 1]},
            inputs=[tensor],
            outputs=[gs.Variable(name=f"{tensor.name}_nhwc", dtype=tensor.dtype)]
        )
        
        graph.nodes.append(transpose_node)
        
        if self.verbose:
            logger.debug(f"Inserted NCHW→NHWC transpose for: {tensor.name}")
        
        return transpose_node.outputs[0]
    
    def insert_nhwc_to_nchw_transpose(
        self,
        graph: 'gs.Graph',
        tensor: 'gs.Variable',
        name_prefix: str = "nhwc_to_nchw"
    ) -> 'gs.Variable':
        """
        Insert a Transpose node to convert NHWC to NCHW.
        
        Args:
            graph: ONNX GraphSurgeon graph
            tensor: Input tensor in NHWC format
            name_prefix: Prefix for generated node names
            
        Returns:
            Output tensor in NCHW format
        """
        if not HAS_GRAPH_SURGEON:
            raise RuntimeError("onnx-graphsurgeon is required")
        
        # Create transpose node: NHWC (0,2,3,1) → NCHW (0,3,1,2)
        transpose_node = gs.Node(
            op="Transpose",
            name=f"{name_prefix}_{tensor.name}",
            attrs={"perm": [0, 3, 1, 2]},
            inputs=[tensor],
            outputs=[gs.Variable(name=f"{tensor.name}_nchw", dtype=tensor.dtype)]
        )
        
        graph.nodes.append(transpose_node)
        
        if self.verbose:
            logger.debug(f"Inserted NHWC→NCHW transpose for: {tensor.name}")
        
        return transpose_node.outputs[0]
    
    def force_nhwc_for_conv_blocks(
        self,
        model_path: str,
        output_path: str,
        target_ops: Optional[Set[str]] = None
    ) -> bool:
        """
        Force NHWC layout for convolution blocks in an ONNX model.
        
        This function:
        1. Identifies convolution blocks (Conv + BN + Activation)
        2. Inserts Transpose nodes to convert to NHWC before the block
        3. Inserts Transpose nodes to convert back to NCHW after the block
        
        Args:
            model_path: Path to input ONNX model
            output_path: Path to output modified ONNX model
            target_ops: Set of operation types to target (default: Conv ops)
            
        Returns:
            True if successful, False otherwise
        """
        if not HAS_GRAPH_SURGEON:
            logger.error("onnx-graphsurgeon is required. Install with: pip install onnx-graphsurgeon")
            return False
        
        logger.info(f"Loading ONNX model: {model_path}")
        graph = gs.import_onnx(onnx.load(model_path))
        
        if target_ops is None:
            target_ops = {'Conv', 'ConvTranspose'}
        
        logger.info(f"Targeting operations: {target_ops}")
        
        # Find all target operations
        target_nodes = [node for node in graph.nodes if node.op in target_ops]
        logger.info(f"Found {len(target_nodes)} target operations")
        
        # Insert transposes around each target operation
        for node in target_nodes:
            if self.verbose:
                logger.debug(f"Processing node: {node.name} ({node.op})")
            
            # Insert NCHW→NHWC before the operation
            original_input = node.inputs[0]
            nhwc_input = self.insert_nchw_to_nhwc_transpose(
                graph, original_input, f"pre_{node.name}"
            )
            node.inputs[0] = nhwc_input
            
            # Insert NHWC→NCHW after the operation
            original_output = node.outputs[0]
            nhwc_output = gs.Variable(
                name=f"{original_output.name}_nhwc_temp",
                dtype=original_output.dtype
            )
            node.outputs[0] = nhwc_output
            
            nchw_output = self.insert_nhwc_to_nchw_transpose(
                graph, nhwc_output, f"post_{node.name}"
            )
            
            # Reconnect consumers to use the transposed output
            for consumer in original_output.outputs:
                for i, inp in enumerate(consumer.inputs):
                    if inp == original_output:
                        consumer.inputs[i] = nchw_output
        
        # Clean up and optimize
        graph.cleanup().toposort()
        
        # Export modified model
        logger.info(f"Saving modified model: {output_path}")
        onnx.save(gs.export_onnx(graph), output_path)
        
        logger.info("Graph transformation completed successfully")
        return True
    
    def optimize_transpose_chains(
        self,
        model_path: str,
        output_path: str
    ) -> bool:
        """
        Optimize chains of Transpose operations.
        
        This function removes redundant transpose pairs (NCHW→NHWC→NCHW).
        
        Args:
            model_path: Path to input ONNX model
            output_path: Path to output optimized ONNX model
            
        Returns:
            True if successful, False otherwise
        """
        if not HAS_GRAPH_SURGEON:
            logger.error("onnx-graphsurgeon is required")
            return False
        
        logger.info(f"Loading ONNX model: {model_path}")
        graph = gs.import_onnx(onnx.load(model_path))
        
        # Find transpose pairs
        removed_count = 0
        
        for node in graph.nodes:
            if node.op != "Transpose":
                continue
            
            # Check if output feeds into another Transpose
            if len(node.outputs[0].outputs) != 1:
                continue
            
            next_node = node.outputs[0].outputs[0]
            if next_node.op != "Transpose":
                continue
            
            # Check if permutations cancel out
            perm1 = node.attrs.get("perm", [0, 1, 2, 3])
            perm2 = next_node.attrs.get("perm", [0, 1, 2, 3])
            
            # Apply perm2 to perm1
            combined = [perm1[i] for i in perm2]
            
            # Check if combined is identity
            if combined == list(range(len(combined))):
                # Remove both transposes
                input_tensor = node.inputs[0]
                output_tensor = next_node.outputs[0]
                
                # Reconnect consumers
                for consumer in output_tensor.outputs:
                    for i, inp in enumerate(consumer.inputs):
                        if inp == output_tensor:
                            consumer.inputs[i] = input_tensor
                
                removed_count += 1
                
                if self.verbose:
                    logger.debug(f"Removed transpose pair: {node.name} + {next_node.name}")
        
        logger.info(f"Removed {removed_count} redundant transpose pairs")
        
        # Clean up and optimize
        graph.cleanup().toposort()
        
        # Export optimized model
        logger.info(f"Saving optimized model: {output_path}")
        onnx.save(gs.export_onnx(graph), output_path)
        
        return True
    
    def add_layout_hints(
        self,
        model_path: str,
        output_path: str,
        layout: str = "NHWC"
    ) -> bool:
        """
        Add layout hints to ONNX model metadata.
        
        This adds metadata that TensorRT can use as hints for layout selection.
        
        Args:
            model_path: Path to input ONNX model
            output_path: Path to output model with hints
            layout: Preferred layout ("NHWC" or "NCHW")
            
        Returns:
            True if successful, False otherwise
        """
        logger.info(f"Loading ONNX model: {model_path}")
        model = onnx.load(model_path)
        
        # Add metadata
        metadata = model.metadata_props.add()
        metadata.key = "tensorrt.preferred_layout"
        metadata.value = layout
        
        logger.info(f"Added layout hint: {layout}")
        
        # Save model
        logger.info(f"Saving model with hints: {output_path}")
        onnx.save(model, output_path)
        
        return True


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="ONNX Graph Surgeon for NHWC layout forcing",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help='Path to input ONNX model'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        required=True,
        help='Path to output modified ONNX model'
    )
    
    parser.add_argument(
        '--mode',
        type=str,
        choices=['force-nhwc', 'optimize', 'add-hints'],
        default='force-nhwc',
        help='Transformation mode'
    )
    
    parser.add_argument(
        '--target-ops',
        type=str,
        nargs='+',
        default=['Conv', 'ConvTranspose'],
        help='Target operation types for force-nhwc mode'
    )
    
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )
    
    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()
    
    if not HAS_GRAPH_SURGEON and args.mode in ['force-nhwc', 'optimize']:
        logger.error("onnx-graphsurgeon is required for this mode")
        logger.error("Install with: pip install onnx-graphsurgeon")
        return 1
    
    transformer = NHWCGraphTransformer(verbose=args.verbose)
    
    success = False
    
    if args.mode == 'force-nhwc':
        logger.info("Mode: Force NHWC layout for convolution blocks")
        success = transformer.force_nhwc_for_conv_blocks(
            args.input,
            args.output,
            target_ops=set(args.target_ops)
        )
    
    elif args.mode == 'optimize':
        logger.info("Mode: Optimize transpose chains")
        success = transformer.optimize_transpose_chains(
            args.input,
            args.output
        )
    
    elif args.mode == 'add-hints':
        logger.info("Mode: Add layout hints to metadata")
        success = transformer.add_layout_hints(
            args.input,
            args.output,
            layout="NHWC"
        )
    
    if success:
        logger.info("="*80)
        logger.info("Graph transformation completed successfully!")
        logger.info("="*80)
        logger.info(f"\nOutput model: {args.output}")
        logger.info("\nNext steps:")
        logger.info("  1. Verify the modified model:")
        logger.info(f"     python -m onnx.checker {args.output}")
        logger.info("  2. Build TensorRT engine:")
        logger.info(f"     python build_engine_nhwc.py --onnx {args.output} --engine model.plan --fp16")
        return 0
    else:
        logger.error("Graph transformation failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
