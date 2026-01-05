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

"""TensorRT engine builder from ONNX models."""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import tensorrt as trt
from .utils import setup_logger, format_bytes

logger = setup_logger(__name__)

# TensorRT logger
TRT_LOGGER = trt.Logger(trt.Logger.INFO)


class TRTBuilder:
    """Build TensorRT engines from ONNX models."""
    
    def __init__(
        self,
        onnx_path: str,
        precision: str = "fp16",
        max_workspace_size: int = 4 * (1024 ** 3),  # 4GB
    ):
        """
        Initialize TRTBuilder.
        
        Args:
            onnx_path: Path to ONNX model
            precision: Precision mode (fp32, fp16, int8)
            max_workspace_size: Maximum workspace size in bytes
        """
        self.onnx_path = onnx_path
        self.precision = precision.lower()
        self.max_workspace_size = max_workspace_size
        
        if not Path(onnx_path).exists():
            raise FileNotFoundError(f"ONNX model not found: {onnx_path}")
        
        logger.info(f"Initializing TRTBuilder for: {onnx_path}")
        logger.info(f"Precision: {self.precision}")
        logger.info(f"Max workspace size: {format_bytes(max_workspace_size)}")
    
    def build(
        self,
        output_path: str,
        max_batch_size: int = 1,
        profiles: Optional[List[Dict[str, Dict[str, Tuple]]]] = None,
        calibration_cache: Optional[str] = None,
    ) -> str:
        """
        Build TensorRT engine from ONNX model.
        
        Args:
            output_path: Output engine file path
            max_batch_size: Maximum batch size
            profiles: List of optimization profiles for dynamic shapes
            calibration_cache: Path to INT8 calibration cache
            
        Returns:
            Path to built engine
        """
        logger.info(f"Building TensorRT engine: {output_path}")
        
        # Create builder and network
        builder = trt.Builder(TRT_LOGGER)
        network = builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        )
        parser = trt.OnnxParser(network, TRT_LOGGER)
        
        # Parse ONNX model
        logger.info("Parsing ONNX model...")
        with open(self.onnx_path, 'rb') as f:
            if not parser.parse(f.read()):
                for error in range(parser.num_errors):
                    logger.error(f"ONNX Parser Error: {parser.get_error(error)}")
                raise RuntimeError("Failed to parse ONNX model")
        
        logger.info(f"Successfully parsed ONNX model with {network.num_layers} layers")
        
        # Create builder config
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, self.max_workspace_size)
        
        # Set precision
        if self.precision == "fp16":
            if builder.platform_has_fast_fp16:
                config.set_flag(trt.BuilderFlag.FP16)
                logger.info("FP16 mode enabled")
            else:
                logger.warning("FP16 not supported on this platform, using FP32")
        elif self.precision == "int8":
            if builder.platform_has_fast_int8:
                config.set_flag(trt.BuilderFlag.INT8)
                logger.info("INT8 mode enabled")
                
                if calibration_cache:
                    # Set INT8 calibrator
                    logger.info(f"Using calibration cache: {calibration_cache}")
                    # Note: Actual calibrator implementation would go here
                else:
                    logger.warning("No calibration cache provided for INT8 mode")
            else:
                logger.warning("INT8 not supported on this platform, using FP32")
        
        # Configure optimization profiles for dynamic shapes
        if profiles:
            logger.info(f"Configuring {len(profiles)} optimization profile(s)")
            for i, profile_dict in enumerate(profiles):
                profile = builder.create_optimization_profile()
                
                for input_name, shapes in profile_dict.items():
                    min_shape = shapes.get("min", shapes.get("opt"))
                    opt_shape = shapes.get("opt")
                    max_shape = shapes.get("max", shapes.get("opt"))
                    
                    profile.set_shape(input_name, min_shape, opt_shape, max_shape)
                    logger.info(
                        f"Profile {i} - {input_name}: "
                        f"min={min_shape}, opt={opt_shape}, max={max_shape}"
                    )
                
                config.add_optimization_profile(profile)
        
        # Build engine
        logger.info("Building TensorRT engine (this may take several minutes)...")
        try:
            serialized_engine = builder.build_serialized_network(network, config)
            
            if serialized_engine is None:
                raise RuntimeError("Failed to build TensorRT engine")
            
            # Save engine
            with open(output_path, 'wb') as f:
                f.write(serialized_engine)
            
            engine_size = Path(output_path).stat().st_size
            logger.info(f"Successfully built engine: {output_path}")
            logger.info(f"Engine size: {format_bytes(engine_size)}")
            
            return output_path
            
        except Exception as e:
            logger.error(f"Failed to build TensorRT engine: {e}")
            raise
    
    def auto_detect_profiles(
        self,
        batch_sizes: Optional[List[int]] = None,
    ) -> List[Dict[str, Dict[str, Tuple]]]:
        """
        Auto-detect optimization profiles from ONNX model.
        
        Args:
            batch_sizes: List of batch sizes to optimize for
            
        Returns:
            List of optimization profiles
        """
        if batch_sizes is None:
            batch_sizes = [1, 4, 8]
        
        logger.info("Auto-detecting optimization profiles...")
        
        try:
            import onnx
            model = onnx.load(self.onnx_path)
            
            profiles = []
            
            for batch_size in batch_sizes:
                profile = {}
                
                for input_tensor in model.graph.input:
                    input_name = input_tensor.name
                    shape = [dim.dim_value if dim.dim_value > 0 else batch_size 
                            for dim in input_tensor.type.tensor_type.shape.dim]
                    
                    # Replace dynamic dimensions with batch size
                    shape[0] = batch_size
                    
                    profile[input_name] = {
                        "min": tuple(shape),
                        "opt": tuple(shape),
                        "max": tuple(shape),
                    }
                
                profiles.append(profile)
            
            logger.info(f"Generated {len(profiles)} optimization profiles")
            return profiles
            
        except Exception as e:
            logger.error(f"Failed to auto-detect profiles: {e}")
            return []
    
    def get_engine_info(self, engine_path: str) -> Dict[str, Any]:
        """
        Get information about TensorRT engine.
        
        Args:
            engine_path: Path to engine file
            
        Returns:
            Dictionary with engine information
        """
        try:
            runtime = trt.Runtime(TRT_LOGGER)
            
            with open(engine_path, 'rb') as f:
                engine = runtime.deserialize_cuda_engine(f.read())
            
            if engine is None:
                return {"error": "Failed to deserialize engine"}
            
            # Get input/output info
            inputs = []
            outputs = []
            
            for i in range(engine.num_io_tensors):
                name = engine.get_tensor_name(i)
                shape = engine.get_tensor_shape(name)
                dtype = engine.get_tensor_dtype(name)
                mode = engine.get_tensor_mode(name)
                
                tensor_info = {
                    "name": name,
                    "shape": list(shape),
                    "dtype": str(dtype),
                }
                
                if mode == trt.TensorIOMode.INPUT:
                    inputs.append(tensor_info)
                else:
                    outputs.append(tensor_info)
            
            return {
                "num_layers": engine.num_layers,
                "max_batch_size": engine.max_batch_size,
                "device_memory_size": engine.device_memory_size,
                "inputs": inputs,
                "outputs": outputs,
            }
            
        except Exception as e:
            logger.error(f"Failed to get engine info: {e}")
            return {"error": str(e)}
    
    def benchmark_engine(
        self,
        engine_path: str,
        num_iterations: int = 100,
    ) -> Dict[str, float]:
        """
        Benchmark TensorRT engine performance.
        
        Args:
            engine_path: Path to engine file
            num_iterations: Number of iterations for benchmarking
            
        Returns:
            Dictionary with benchmark results
        """
        try:
            import time
            import numpy as np
            import pycuda.driver as cuda
            import pycuda.autoinit
            
            logger.info(f"Benchmarking engine: {engine_path}")
            
            # Load engine
            runtime = trt.Runtime(TRT_LOGGER)
            with open(engine_path, 'rb') as f:
                engine = runtime.deserialize_cuda_engine(f.read())
            
            context = engine.create_execution_context()
            
            # Allocate buffers
            bindings = []
            for i in range(engine.num_io_tensors):
                name = engine.get_tensor_name(i)
                shape = engine.get_tensor_shape(name)
                dtype = trt.nptype(engine.get_tensor_dtype(name))
                
                # Allocate memory
                size = trt.volume(shape)
                host_mem = cuda.pagelocked_empty(size, dtype)
                device_mem = cuda.mem_alloc(host_mem.nbytes)
                
                bindings.append({
                    "host": host_mem,
                    "device": device_mem,
                    "name": name,
                })
            
            # Warm-up
            for _ in range(10):
                context.execute_v2([b["device"] for b in bindings])
            
            # Benchmark
            latencies = []
            for _ in range(num_iterations):
                start = time.perf_counter()
                context.execute_v2([b["device"] for b in bindings])
                cuda.Context.synchronize()
                end = time.perf_counter()
                latencies.append((end - start) * 1000)  # Convert to ms
            
            latencies = np.array(latencies)
            
            results = {
                "mean_latency_ms": float(np.mean(latencies)),
                "median_latency_ms": float(np.median(latencies)),
                "std_latency_ms": float(np.std(latencies)),
                "min_latency_ms": float(np.min(latencies)),
                "max_latency_ms": float(np.max(latencies)),
                "throughput_qps": 1000.0 / float(np.mean(latencies)),
            }
            
            logger.info(f"Benchmark results: {results}")
            return results
            
        except Exception as e:
            logger.error(f"Benchmarking failed: {e}")
            return {}
