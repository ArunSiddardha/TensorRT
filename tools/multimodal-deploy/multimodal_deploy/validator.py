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

"""Model validation and testing utilities."""

import numpy as np
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from .utils import setup_logger

logger = setup_logger(__name__)


class ModelValidator:
    """Validate model conversions and deployments."""
    
    def __init__(self, tolerance: float = 1e-3):
        """
        Initialize ModelValidator.
        
        Args:
            tolerance: Tolerance for numerical comparisons
        """
        self.tolerance = tolerance
        logger.info(f"Initializing ModelValidator with tolerance: {tolerance}")
    
    def validate_onnx_export(
        self,
        pytorch_model: Any,
        onnx_path: str,
        input_data: Dict[str, np.ndarray],
    ) -> Dict[str, Any]:
        """
        Validate ONNX export by comparing outputs.
        
        Args:
            pytorch_model: Original PyTorch model
            onnx_path: Path to exported ONNX model
            input_data: Dictionary of input data
            
        Returns:
            Validation results
        """
        logger.info("Validating ONNX export...")
        
        try:
            import torch
            import onnxruntime as ort
            
            # Get PyTorch output
            pytorch_model.eval()
            with torch.no_grad():
                torch_inputs = {k: torch.from_numpy(v) for k, v in input_data.items()}
                if len(torch_inputs) == 1:
                    torch_output = pytorch_model(list(torch_inputs.values())[0])
                else:
                    torch_output = pytorch_model(**torch_inputs)
                
                if isinstance(torch_output, tuple):
                    torch_output = torch_output[0]
                
                torch_output_np = torch_output.cpu().numpy()
            
            # Get ONNX output
            ort_session = ort.InferenceSession(onnx_path)
            onnx_output = ort_session.run(None, input_data)[0]
            
            # Compare outputs
            max_diff = np.max(np.abs(torch_output_np - onnx_output))
            mean_diff = np.mean(np.abs(torch_output_np - onnx_output))
            
            passed = max_diff < self.tolerance
            
            results = {
                "passed": passed,
                "max_difference": float(max_diff),
                "mean_difference": float(mean_diff),
                "tolerance": self.tolerance,
            }
            
            if passed:
                logger.info(f"✓ ONNX validation passed (max_diff: {max_diff:.6f})")
            else:
                logger.warning(f"✗ ONNX validation failed (max_diff: {max_diff:.6f})")
            
            return results
            
        except Exception as e:
            logger.error(f"ONNX validation failed: {e}")
            return {
                "passed": False,
                "error": str(e),
            }
    
    def validate_trt_engine(
        self,
        onnx_path: str,
        engine_path: str,
        input_data: Dict[str, np.ndarray],
    ) -> Dict[str, Any]:
        """
        Validate TensorRT engine by comparing with ONNX outputs.
        
        Args:
            onnx_path: Path to ONNX model
            engine_path: Path to TensorRT engine
            input_data: Dictionary of input data
            
        Returns:
            Validation results
        """
        logger.info("Validating TensorRT engine...")
        
        try:
            import onnxruntime as ort
            import tensorrt as trt
            import pycuda.driver as cuda
            import pycuda.autoinit
            
            # Get ONNX output
            ort_session = ort.InferenceSession(onnx_path)
            onnx_output = ort_session.run(None, input_data)[0]
            
            # Get TensorRT output
            TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
            runtime = trt.Runtime(TRT_LOGGER)
            
            with open(engine_path, 'rb') as f:
                engine = runtime.deserialize_cuda_engine(f.read())
            
            context = engine.create_execution_context()
            
            # Allocate buffers
            bindings = []
            outputs = []
            
            for i in range(engine.num_io_tensors):
                name = engine.get_tensor_name(i)
                shape = engine.get_tensor_shape(name)
                dtype = trt.nptype(engine.get_tensor_dtype(name))
                mode = engine.get_tensor_mode(name)
                
                size = trt.volume(shape)
                host_mem = cuda.pagelocked_empty(size, dtype)
                device_mem = cuda.mem_alloc(host_mem.nbytes)
                
                bindings.append(int(device_mem))
                
                if mode == trt.TensorIOMode.INPUT:
                    # Copy input data
                    if name in input_data:
                        np.copyto(host_mem, input_data[name].ravel())
                        cuda.memcpy_htod(device_mem, host_mem)
                else:
                    outputs.append((host_mem, device_mem, shape))
            
            # Execute
            context.execute_v2(bindings)
            
            # Copy output
            trt_output = outputs[0][0]
            cuda.memcpy_dtoh(trt_output, outputs[0][1])
            trt_output = trt_output.reshape(outputs[0][2])
            
            # Compare outputs
            max_diff = np.max(np.abs(onnx_output - trt_output))
            mean_diff = np.mean(np.abs(onnx_output - trt_output))
            
            passed = max_diff < self.tolerance
            
            results = {
                "passed": passed,
                "max_difference": float(max_diff),
                "mean_difference": float(mean_diff),
                "tolerance": self.tolerance,
            }
            
            if passed:
                logger.info(f"✓ TensorRT validation passed (max_diff: {max_diff:.6f})")
            else:
                logger.warning(f"✗ TensorRT validation failed (max_diff: {max_diff:.6f})")
            
            return results
            
        except Exception as e:
            logger.error(f"TensorRT validation failed: {e}")
            return {
                "passed": False,
                "error": str(e),
            }
    
    def validate_triton_deployment(
        self,
        model_name: str,
        triton_url: str,
        input_data: Dict[str, np.ndarray],
        expected_output: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Validate Triton Server deployment.
        
        Args:
            model_name: Model name in Triton
            triton_url: Triton server URL
            input_data: Dictionary of input data
            expected_output: Expected output for comparison
            
        Returns:
            Validation results
        """
        logger.info(f"Validating Triton deployment: {model_name}")
        
        try:
            import tritonclient.http as httpclient
            
            # Create Triton client
            client = httpclient.InferenceServerClient(url=triton_url)
            
            # Check if model is ready
            if not client.is_model_ready(model_name):
                return {
                    "passed": False,
                    "error": f"Model {model_name} is not ready",
                }
            
            # Prepare inputs
            inputs = []
            for name, data in input_data.items():
                input_obj = httpclient.InferInput(name, data.shape, "FP32")
                input_obj.set_data_from_numpy(data)
                inputs.append(input_obj)
            
            # Prepare outputs
            outputs = [httpclient.InferRequestedOutput("output")]
            
            # Inference
            response = client.infer(model_name, inputs, outputs=outputs)
            triton_output = response.as_numpy("output")
            
            results = {
                "passed": True,
                "output_shape": triton_output.shape,
                "output_dtype": str(triton_output.dtype),
            }
            
            # Compare with expected output if provided
            if expected_output is not None:
                max_diff = np.max(np.abs(expected_output - triton_output))
                mean_diff = np.mean(np.abs(expected_output - triton_output))
                
                passed = max_diff < self.tolerance
                
                results.update({
                    "passed": passed,
                    "max_difference": float(max_diff),
                    "mean_difference": float(mean_diff),
                    "tolerance": self.tolerance,
                })
                
                if passed:
                    logger.info(f"✓ Triton validation passed (max_diff: {max_diff:.6f})")
                else:
                    logger.warning(f"✗ Triton validation failed (max_diff: {max_diff:.6f})")
            else:
                logger.info("✓ Triton inference successful (no comparison)")
            
            return results
            
        except Exception as e:
            logger.error(f"Triton validation failed: {e}")
            return {
                "passed": False,
                "error": str(e),
            }
    
    def run_full_validation(
        self,
        pytorch_model: Any,
        onnx_path: str,
        engine_path: str,
        input_data: Dict[str, np.ndarray],
        triton_config: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """
        Run full validation pipeline.
        
        Args:
            pytorch_model: Original PyTorch model
            onnx_path: Path to ONNX model
            engine_path: Path to TensorRT engine
            input_data: Dictionary of input data
            triton_config: Optional Triton configuration
            
        Returns:
            Complete validation results
        """
        logger.info("Running full validation pipeline...")
        
        results = {
            "onnx_validation": self.validate_onnx_export(
                pytorch_model, onnx_path, input_data
            ),
            "trt_validation": self.validate_trt_engine(
                onnx_path, engine_path, input_data
            ),
        }
        
        if triton_config:
            results["triton_validation"] = self.validate_triton_deployment(
                model_name=triton_config["model_name"],
                triton_url=triton_config["url"],
                input_data=input_data,
            )
        
        # Overall pass/fail
        all_passed = all(
            v.get("passed", False) for v in results.values()
        )
        
        results["overall_passed"] = all_passed
        
        if all_passed:
            logger.info("✓ Full validation passed")
        else:
            logger.warning("✗ Full validation failed")
        
        return results
