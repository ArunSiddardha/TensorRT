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

"""ONNX export utilities for PyTorch models."""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import torch
import onnx
from .utils import setup_logger, check_operator_support

logger = setup_logger(__name__)


class ONNXExporter:
    """Export PyTorch models to ONNX format."""
    
    def __init__(
        self,
        model: torch.nn.Module,
        model_type: str = "generic",
        opset_version: int = 17,
    ):
        """
        Initialize ONNXExporter.
        
        Args:
            model: PyTorch model to export
            model_type: Type of model (diffusion, multimodal, etc.)
            opset_version: ONNX opset version
        """
        self.model = model
        self.model_type = model_type
        self.opset_version = opset_version
        
        logger.info(f"Initializing ONNXExporter for {model_type} model")
        logger.info(f"Using ONNX opset version: {opset_version}")
    
    def export(
        self,
        output_path: str,
        input_shapes: Optional[Dict[str, Tuple[int, ...]]] = None,
        dynamic_axes: Optional[Dict[str, Union[List[int], Dict[int, str]]]] = None,
        input_names: Optional[List[str]] = None,
        output_names: Optional[List[str]] = None,
        validate: bool = True,
    ) -> str:
        """
        Export model to ONNX format.
        
        Args:
            output_path: Output ONNX file path
            input_shapes: Dictionary of input shapes
            dynamic_axes: Dynamic axes configuration
            input_names: List of input names
            output_names: List of output names
            validate: Whether to validate exported model
            
        Returns:
            Path to exported ONNX model
        """
        logger.info(f"Exporting model to ONNX: {output_path}")
        
        # Set model to eval mode
        self.model.eval()
        
        # Generate dummy inputs
        dummy_inputs = self._generate_dummy_inputs(input_shapes)
        
        # Default input/output names
        if input_names is None:
            input_names = [f"input_{i}" for i in range(len(dummy_inputs))]
        if output_names is None:
            output_names = ["output"]
        
        # Export to ONNX
        try:
            with torch.no_grad():
                torch.onnx.export(
                    self.model,
                    dummy_inputs,
                    output_path,
                    export_params=True,
                    opset_version=self.opset_version,
                    do_constant_folding=True,
                    input_names=input_names,
                    output_names=output_names,
                    dynamic_axes=dynamic_axes,
                    verbose=False,
                )
            
            logger.info(f"Successfully exported model to: {output_path}")
            
            # Validate exported model
            if validate:
                self._validate_onnx_model(output_path)
            
            return output_path
            
        except Exception as e:
            logger.error(f"Failed to export model to ONNX: {e}")
            raise
    
    def _generate_dummy_inputs(
        self,
        input_shapes: Optional[Dict[str, Tuple[int, ...]]] = None
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, ...]]:
        """
        Generate dummy inputs for ONNX export.
        
        Args:
            input_shapes: Dictionary of input shapes
            
        Returns:
            Dummy input tensor(s)
        """
        if input_shapes is None:
            # Default shapes based on model type
            if self.model_type == "diffusion":
                input_shapes = {
                    "latent": (1, 4, 64, 64),
                    "timestep": (1,),
                    "encoder_hidden_states": (1, 77, 768),
                }
            elif self.model_type == "multimodal":
                input_shapes = {
                    "input_ids": (1, 512),
                    "pixel_values": (1, 3, 224, 224),
                }
            elif self.model_type == "audio":
                input_shapes = {
                    "input_features": (1, 80, 3000),
                }
            elif self.model_type == "nlp":
                input_shapes = {
                    "input_ids": (1, 512),
                    "attention_mask": (1, 512),
                }
            elif self.model_type == "vision":
                input_shapes = {
                    "pixel_values": (1, 3, 224, 224),
                }
            else:
                input_shapes = {
                    "input": (1, 3, 224, 224),
                }
        
        # Generate dummy tensors
        dummy_inputs = []
        for name, shape in input_shapes.items():
            tensor = torch.randn(*shape, device=self.model.device, dtype=torch.float32)
            dummy_inputs.append(tensor)
        
        if len(dummy_inputs) == 1:
            return dummy_inputs[0]
        return tuple(dummy_inputs)
    
    def _validate_onnx_model(self, onnx_path: str) -> None:
        """
        Validate exported ONNX model.
        
        Args:
            onnx_path: Path to ONNX model
        """
        try:
            logger.info("Validating ONNX model...")
            
            # Load and check model
            onnx_model = onnx.load(onnx_path)
            onnx.checker.check_model(onnx_model)
            
            logger.info("ONNX model validation passed")
            
            # Check operator support
            op_support = check_operator_support(onnx_path)
            
            if op_support.get("has_unsupported"):
                logger.warning(
                    f"Found unsupported operators: {op_support['unsupported']}"
                )
                logger.warning(
                    "These operators may cause issues during TensorRT conversion"
                )
            else:
                logger.info("All operators are supported by TensorRT")
            
        except Exception as e:
            logger.error(f"ONNX model validation failed: {e}")
            raise
    
    def optimize_onnx(
        self,
        onnx_path: str,
        output_path: Optional[str] = None,
    ) -> str:
        """
        Optimize ONNX model using onnx-graphsurgeon.
        
        Args:
            onnx_path: Input ONNX model path
            output_path: Output optimized ONNX model path
            
        Returns:
            Path to optimized ONNX model
        """
        if output_path is None:
            output_path = onnx_path.replace(".onnx", "_optimized.onnx")
        
        try:
            logger.info(f"Optimizing ONNX model: {onnx_path}")
            
            # Load model
            model = onnx.load(onnx_path)
            
            # Apply optimizations
            from onnx import optimizer
            
            passes = [
                'eliminate_identity',
                'eliminate_nop_transpose',
                'eliminate_nop_pad',
                'eliminate_unused_initializer',
                'fuse_consecutive_transposes',
                'fuse_transpose_into_gemm',
                'fuse_bn_into_conv',
            ]
            
            optimized_model = optimizer.optimize(model, passes)
            
            # Save optimized model
            onnx.save(optimized_model, output_path)
            
            logger.info(f"Optimized ONNX model saved to: {output_path}")
            
            return output_path
            
        except Exception as e:
            logger.error(f"ONNX optimization failed: {e}")
            logger.warning("Continuing with unoptimized model")
            return onnx_path
    
    def get_model_info(self, onnx_path: str) -> Dict[str, Any]:
        """
        Get information about ONNX model.
        
        Args:
            onnx_path: Path to ONNX model
            
        Returns:
            Dictionary with model information
        """
        try:
            model = onnx.load(onnx_path)
            
            # Get input/output info
            inputs = []
            for input_tensor in model.graph.input:
                shape = [dim.dim_value for dim in input_tensor.type.tensor_type.shape.dim]
                inputs.append({
                    "name": input_tensor.name,
                    "shape": shape,
                    "dtype": input_tensor.type.tensor_type.elem_type,
                })
            
            outputs = []
            for output_tensor in model.graph.output:
                shape = [dim.dim_value for dim in output_tensor.type.tensor_type.shape.dim]
                outputs.append({
                    "name": output_tensor.name,
                    "shape": shape,
                    "dtype": output_tensor.type.tensor_type.elem_type,
                })
            
            # Get operator info
            operators = {}
            for node in model.graph.node:
                op_type = node.op_type
                operators[op_type] = operators.get(op_type, 0) + 1
            
            return {
                "opset_version": model.opset_import[0].version,
                "inputs": inputs,
                "outputs": outputs,
                "operators": operators,
                "total_nodes": len(model.graph.node),
            }
            
        except Exception as e:
            logger.error(f"Failed to get model info: {e}")
            return {}
