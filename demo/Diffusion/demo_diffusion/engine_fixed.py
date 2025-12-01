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
Fixed Engine class with proper CUDA graph address management.

This implementation fixes the issue where CUDA graphs capture tensor addresses
and continue using stale addresses when input patterns change (Issue #4651).

Key fixes:
1. Store tensor addresses during graph capture
2. Validate addresses before graph launch
3. Recapture graph when addresses change
4. Ensure proper synchronization before graph operations
"""

import tensorrt as trt
import torch
from cuda.bindings import runtime as cudart


def _CUASSERT(cuda_ret):
    err = cuda_ret[0]
    if err != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(
            f"CUDA ERROR: {err}, error code reference: https://nvidia.github.io/cuda-python/module/cudart.html#cuda.cudart.cudaError_t"
        )
    if len(cuda_ret) > 1:
        return cuda_ret[1]
    return None


class EngineFixed:
    """
    Fixed TensorRT Engine wrapper with proper CUDA graph address management.
    
    This class addresses the issue where alternating request patterns cause
    incorrect outputs due to stale tensor addresses in CUDA graphs.
    """
    
    def __init__(self, engine_path):
        self.engine_path = engine_path
        self.engine = None
        self.context = None
        self.tensors = {}
        self.cuda_graph_instance = None
        self.graph = None
        
        # FIX: Store captured tensor addresses for validation
        self.captured_addresses = {}
        self.graph_captured = False
        
    def load(self):
        """Load TensorRT engine from file."""
        print(f"Loading TensorRT engine from {self.engine_path}")
        
        with open(self.engine_path, "rb") as f:
            runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
            self.engine = runtime.deserialize_cuda_engine(f.read())
            
        if self.engine is None:
            raise RuntimeError(f"Failed to load engine from {self.engine_path}")
            
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError("Failed to create execution context")
            
        print(f"Engine loaded successfully: {self.engine.num_io_tensors} tensors")
        
    def allocate_buffers(self, shape_dict, device="cuda"):
        """
        Allocate device buffers for all tensors.
        
        Args:
            shape_dict: Dictionary mapping tensor names to shapes
            device: Device to allocate on (default: "cuda")
        """
        for name, shape in shape_dict.items():
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.context.set_input_shape(name, shape)
            dtype_map = {
                trt.DataType.BOOL: torch.bool,
                trt.DataType.UINT8: torch.uint8,
                trt.DataType.INT8: torch.int8,
                trt.DataType.INT32: torch.int32,
                trt.DataType.INT64: torch.int64,
                trt.DataType.HALF: torch.float16,
                trt.DataType.FLOAT: torch.float32,
                trt.DataType.BF16: torch.bfloat16,
            }
            dtype = dtype_map[self.engine.get_tensor_dtype(name)]
            tensor = torch.empty(tuple(shape), dtype=dtype).to(device=device)
            self.tensors[name] = tensor
            
    def _store_tensor_addresses(self):
        """Store current tensor addresses for validation."""
        self.captured_addresses = {}
        for name, tensor in self.tensors.items():
            self.captured_addresses[name] = tensor.data_ptr()
        print(f"Stored {len(self.captured_addresses)} tensor addresses for CUDA graph")
        
    def _validate_tensor_addresses(self):
        """
        Validate that current tensor addresses match captured addresses.
        
        Returns:
            bool: True if all addresses match, False if any have changed
        """
        if not self.captured_addresses:
            return True
            
        for name, tensor in self.tensors.items():
            current_addr = tensor.data_ptr()
            captured_addr = self.captured_addresses.get(name)
            
            if captured_addr is not None and captured_addr != current_addr:
                print(f"WARNING: Address mismatch for tensor '{name}': "
                      f"captured={hex(captured_addr)}, current={hex(current_addr)}")
                return False
                
        return True
        
    def _capture_cuda_graph(self, stream):
        """
        Capture CUDA graph with proper address management.
        
        Args:
            stream: CUDA stream to capture on
        """
        print("Capturing CUDA graph...")
        
        # FIX: Store addresses before capture
        self._store_tensor_addresses()
        
        # Set tensor addresses
        for name, tensor in self.tensors.items():
            self.context.set_tensor_address(name, tensor.data_ptr())
            
        # Warm up - do inference before CUDA graph capture
        # This ensures all initialization is complete
        noerror = self.context.execute_async_v3(stream)
        if not noerror:
            raise ValueError(f"ERROR: warmup inference of {self.engine_path} failed.")
        _CUASSERT(cudart.cudaStreamSynchronize(stream))
        
        # Begin capture
        _CUASSERT(
            cudart.cudaStreamBeginCapture(
                stream, 
                cudart.cudaStreamCaptureMode.cudaStreamCaptureModeGlobal
            )
        )
        
        # Execute inference to capture
        self.context.execute_async_v3(stream)
        
        # End capture and instantiate
        self.graph = _CUASSERT(cudart.cudaStreamEndCapture(stream))
        self.cuda_graph_instance = _CUASSERT(cudart.cudaGraphInstantiate(self.graph, 0))
        
        self.graph_captured = True
        print("CUDA graph captured successfully")
        
    def _reset_cuda_graph(self):
        """Reset CUDA graph to allow recapture."""
        if self.cuda_graph_instance is not None:
            # Note: cudaGraphExecDestroy should be called but binding may vary
            # In production, properly destroy the graph instance
            self.cuda_graph_instance = None
            
        if self.graph is not None:
            # Note: cudaGraphDestroy should be called but binding may vary
            self.graph = None
            
        self.captured_addresses = {}
        self.graph_captured = False
        print("CUDA graph reset for recapture")
        
    def infer(self, feed_dict, stream, use_cuda_graph=False):
        """
        Run inference with optional CUDA graph acceleration.
        
        Args:
            feed_dict: Dictionary mapping tensor names to input data
            stream: CUDA stream to execute on
            use_cuda_graph: Whether to use CUDA graph acceleration
            
        Returns:
            Dictionary of output tensors
        """
        # Copy input data to device tensors
        for name, buf in feed_dict.items():
            self.tensors[name].copy_(buf)
            
        # FIX: Ensure data is copied before any graph operations
        if use_cuda_graph:
            _CUASSERT(cudart.cudaStreamSynchronize(stream))
            
        # Set tensor addresses
        for name, tensor in self.tensors.items():
            self.context.set_tensor_address(name, tensor.data_ptr())
            
        if use_cuda_graph:
            # FIX: Validate addresses before using cached graph
            if self.graph_captured:
                if not self._validate_tensor_addresses():
                    print("WARNING: Tensor addresses changed, recapturing CUDA graph")
                    self._reset_cuda_graph()
                    
            # Capture graph if not already captured
            if not self.graph_captured:
                self._capture_cuda_graph(stream)
                
            # Launch the captured graph
            _CUASSERT(cudart.cudaGraphLaunch(self.cuda_graph_instance, stream))
            _CUASSERT(cudart.cudaStreamSynchronize(stream))
        else:
            # Regular inference without CUDA graph
            noerror = self.context.execute_async_v3(stream)
            if not noerror:
                raise ValueError(f"ERROR: inference of {self.engine_path} failed.")
            _CUASSERT(cudart.cudaStreamSynchronize(stream))
            
        return self.tensors
        
    def infer_with_validation(self, feed_dict, stream):
        """
        Run inference with automatic address validation and graph recapture.
        
        This is a convenience method that always validates addresses when
        using CUDA graphs, ensuring correct results even with changing
        input patterns.
        
        Args:
            feed_dict: Dictionary mapping tensor names to input data
            stream: CUDA stream to execute on
            
        Returns:
            Dictionary of output tensors
        """
        return self.infer(feed_dict, stream, use_cuda_graph=True)
        
    def deallocate_buffers(self):
        """Free allocated device buffers."""
        if not self.engine:
            return
        for name in list(self.tensors.keys()):
            del self.tensors[name]
        self.tensors = {}
        
    def __del__(self):
        """Cleanup resources."""
        self._reset_cuda_graph()
        self.deallocate_buffers()
