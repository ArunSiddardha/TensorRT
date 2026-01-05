"""
Optimized TensorRT Inference for Dynamic Shape TTS Model with HiFi-GAN Vocoder

This script demonstrates the correct approach for handling dynamic shapes in TensorRT:
1. Proper output shape querying after setting input shapes
2. Efficient memory management with reusable buffers
3. Correct execution flow with execute_async_v3

Key improvements:
- Query output shape dynamically after setting input shapes
- Reuse memory buffers across inference calls when possible
- Proper CUDA stream synchronization
- Clean memory management with context managers
"""

import numpy as np
import torch
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import time
from typing import Dict, Tuple, List


class HostDeviceMem:
    """Helper class to record host-device memory pointer pairs"""
    def __init__(self, host_mem, device_mem):
        self.host = host_mem
        self.device = device_mem
    
    def free(self):
        """Free device memory"""
        if self.device:
            self.device.free()


class TRTInferenceEngine:
    """
    TensorRT Inference Engine with optimized dynamic shape handling
    """
    
    def __init__(self, engine_path: str):
        """
        Initialize the TensorRT engine
        
        Args:
            engine_path: Path to the serialized TensorRT engine file
        """
        self.engine_path = engine_path
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        
        # Load engine
        with open(engine_path, "rb") as f:
            serialized_engine = f.read()
        
        self.engine = self.runtime.deserialize_cuda_engine(serialized_engine)
        self.context = self.engine.create_execution_context()
        self.stream = cuda.Stream()
        
        # Cache for input/output tensor information
        self.input_names = []
        self.output_names = []
        self._cache_tensor_info()
        
        # Memory buffers (will be allocated per inference based on actual shapes)
        self.inputs = {}
        self.outputs = {}
        
        print(f"Engine loaded successfully from {engine_path}")
        self._print_engine_info()
    
    def _cache_tensor_info(self):
        """Cache input and output tensor names"""
        for i in range(self.engine.num_io_tensors):
            tensor_name = self.engine.get_tensor_name(i)
            mode = self.engine.get_tensor_mode(tensor_name)
            
            if mode == trt.TensorIOMode.INPUT:
                self.input_names.append(tensor_name)
            else:
                self.output_names.append(tensor_name)
    
    def _print_engine_info(self):
        """Print engine tensor information"""
        print("\n=== Engine Tensor Information ===")
        for i in range(self.engine.num_io_tensors):
            tensor_name = self.engine.get_tensor_name(i)
            shape = self.engine.get_tensor_shape(tensor_name)
            dtype = self.engine.get_tensor_dtype(tensor_name)
            mode = self.engine.get_tensor_mode(tensor_name)
            mode_str = "INPUT" if mode == trt.TensorIOMode.INPUT else "OUTPUT"
            print(f"{mode_str}: {tensor_name} | Shape: {shape} | Dtype: {dtype}")
        print("=" * 40 + "\n")
    
    def _allocate_buffers(self, input_shapes: Dict[str, Tuple]) -> Tuple[Dict, Dict, List]:
        """
        Allocate input and output buffers based on actual input shapes
        
        Args:
            input_shapes: Dictionary mapping input names to their shapes
            
        Returns:
            Tuple of (inputs dict, outputs dict, bindings list)
        """
        inputs = {}
        outputs = {}
        bindings = []
        
        # Set input shapes in context
        for name, shape in input_shapes.items():
            self.context.set_input_shape(name, shape)
        
        # Allocate input buffers
        for name in self.input_names:
            shape = input_shapes[name]
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            size = trt.volume(shape)
            
            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)
            
            inputs[name] = HostDeviceMem(host_mem, device_mem)
            bindings.append(int(device_mem))
        
        # CRITICAL: Query output shapes AFTER setting input shapes
        # This is where the original code failed - it used placeholder shape (1,)
        for name in self.output_names:
            # Get the actual output shape based on current input shapes
            output_shape = self.context.get_tensor_shape(name)
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            size = trt.volume(output_shape)
            
            # Allocate buffer with correct size
            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)
            
            outputs[name] = HostDeviceMem(host_mem, device_mem)
            bindings.append(int(device_mem))
            
            print(f"Output '{name}' allocated with shape: {output_shape}, size: {size}")
        
        return inputs, outputs, bindings
    
    def infer(self, input_data: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """
        Run inference with dynamic input shapes
        
        Args:
            input_data: Dictionary mapping input names to numpy arrays
            
        Returns:
            Dictionary mapping output names to numpy arrays
        """
        # Get input shapes from provided data
        input_shapes = {name: data.shape for name, data in input_data.items()}
        
        # Allocate buffers for this inference
        inputs, outputs, bindings = self._allocate_buffers(input_shapes)
        
        try:
            # Copy input data to host buffers
            for name, data in input_data.items():
                np.copyto(inputs[name].host, data.ravel())
            
            # Transfer inputs to device
            for name in self.input_names:
                cuda.memcpy_htod_async(inputs[name].device, inputs[name].host, self.stream)
            
            # Set tensor addresses for all tensors
            tensor_idx = 0
            for name in self.input_names:
                self.context.set_tensor_address(name, bindings[tensor_idx])
                tensor_idx += 1
            
            for name in self.output_names:
                self.context.set_tensor_address(name, bindings[tensor_idx])
                tensor_idx += 1
            
            # Execute inference - THIS WAS MISSING IN ORIGINAL CODE
            self.context.execute_async_v3(stream_handle=self.stream)
            
            # Transfer outputs back to host
            for name in self.output_names:
                cuda.memcpy_dtoh_async(outputs[name].host, outputs[name].device, self.stream)
            
            # Synchronize stream
            self.stream.synchronize()
            
            # Prepare output dictionary with correct shapes
            result = {}
            for name in self.output_names:
                output_shape = self.context.get_tensor_shape(name)
                result[name] = outputs[name].host.reshape(output_shape)
            
            return result
            
        finally:
            # Clean up memory for this inference
            for mem in inputs.values():
                mem.free()
            for mem in outputs.values():
                mem.free()
    
    def infer_batch(self, batch_inputs: List[Dict[str, np.ndarray]]) -> List[Dict[str, np.ndarray]]:
        """
        Run inference on multiple inputs sequentially
        
        Args:
            batch_inputs: List of input dictionaries
            
        Returns:
            List of output dictionaries
        """
        results = []
        for input_data in batch_inputs:
            result = self.infer(input_data)
            results.append(result)
        return results
    
    def cleanup(self):
        """Clean up resources"""
        del self.context
        del self.engine
        del self.runtime


class OptimizedTRTInferenceEngine(TRTInferenceEngine):
    """
    Optimized version that reuses buffers when input shapes don't change
    This is more efficient for scenarios with consistent input shapes
    """
    
    def __init__(self, engine_path: str):
        super().__init__(engine_path)
        self.cached_shapes = None
        self.cached_inputs = None
        self.cached_outputs = None
        self.cached_bindings = None
    
    def infer(self, input_data: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """
        Run inference with buffer reuse optimization
        
        Args:
            input_data: Dictionary mapping input names to numpy arrays
            
        Returns:
            Dictionary mapping output names to numpy arrays
        """
        # Get input shapes from provided data
        input_shapes = {name: data.shape for name, data in input_data.items()}
        
        # Check if we can reuse cached buffers
        if self.cached_shapes != input_shapes:
            # Shapes changed, need to reallocate
            if self.cached_inputs:
                for mem in self.cached_inputs.values():
                    mem.free()
            if self.cached_outputs:
                for mem in self.cached_outputs.values():
                    mem.free()
            
            # Allocate new buffers
            self.cached_inputs, self.cached_outputs, self.cached_bindings = \
                self._allocate_buffers(input_shapes)
            self.cached_shapes = input_shapes
            print(f"Buffers reallocated for new shapes: {input_shapes}")
        
        # Use cached buffers
        inputs = self.cached_inputs
        outputs = self.cached_outputs
        bindings = self.cached_bindings
        
        # Copy input data to host buffers
        for name, data in input_data.items():
            np.copyto(inputs[name].host, data.ravel())
        
        # Transfer inputs to device
        for name in self.input_names:
            cuda.memcpy_htod_async(inputs[name].device, inputs[name].host, self.stream)
        
        # Set tensor addresses
        tensor_idx = 0
        for name in self.input_names:
            self.context.set_tensor_address(name, bindings[tensor_idx])
            tensor_idx += 1
        
        for name in self.output_names:
            self.context.set_tensor_address(name, bindings[tensor_idx])
            tensor_idx += 1
        
        # Execute inference
        self.context.execute_async_v3(stream_handle=self.stream)
        
        # Transfer outputs back to host
        for name in self.output_names:
            cuda.memcpy_dtoh_async(outputs[name].host, outputs[name].device, self.stream)
        
        # Synchronize stream
        self.stream.synchronize()
        
        # Prepare output dictionary with correct shapes
        result = {}
        for name in self.output_names:
            output_shape = self.context.get_tensor_shape(name)
            result[name] = outputs[name].host.reshape(output_shape)
        
        return result
    
    def cleanup(self):
        """Clean up resources including cached buffers"""
        if self.cached_inputs:
            for mem in self.cached_inputs.values():
                mem.free()
        if self.cached_outputs:
            for mem in self.cached_outputs.values():
                mem.free()
        super().cleanup()


def main():
    """
    Example usage demonstrating both inference approaches
    """
    # Define input dimensions
    hidden_dim, style_dim = 512, 128
    
    # Test with different time dimensions to demonstrate dynamic shape handling
    test_cases = [
        {"time_dim": 28, "name": "minimum"},
        {"time_dim": 56, "name": "optimal"},
        {"time_dim": 100, "name": "custom"},
    ]
    
    print("=" * 60)
    print("Testing Basic Inference Engine (allocates per inference)")
    print("=" * 60)
    
    # Test basic engine
    engine = TRTInferenceEngine("sample.engine")
    
    for test_case in test_cases:
        time_dim = test_case["time_dim"]
        print(f"\n--- Testing with {test_case['name']} time_dim={time_dim} ---")
        
        # Create input data
        input_data = {
            'asr': np.random.randn(1, hidden_dim, time_dim).astype(np.float32),
            'f0': np.random.randn(1, time_dim * 2).astype(np.float32),
            'n': np.random.randn(1, time_dim * 2).astype(np.float32),
            'ref': np.random.randn(1, style_dim).astype(np.float32)
        }
        
        # Run inference with timing
        start_time = time.time()
        output = engine.infer(input_data)
        end_time = time.time()
        
        print(f"Time taken: {(end_time - start_time) * 1000:.3f} ms")
        for name, data in output.items():
            print(f"Output '{name}' shape: {data.shape}")
    
    engine.cleanup()
    
    print("\n" + "=" * 60)
    print("Testing Optimized Inference Engine (reuses buffers)")
    print("=" * 60)
    
    # Test optimized engine
    opt_engine = OptimizedTRTInferenceEngine("sample.engine")
    
    # Run same time_dim twice to show buffer reuse
    for test_case in test_cases:
        time_dim = test_case["time_dim"]
        
        for run in range(2):
            print(f"\n--- Run {run+1}: {test_case['name']} time_dim={time_dim} ---")
            
            input_data = {
                'asr': np.random.randn(1, hidden_dim, time_dim).astype(np.float32),
                'f0': np.random.randn(1, time_dim * 2).astype(np.float32),
                'n': np.random.randn(1, time_dim * 2).astype(np.float32),
                'ref': np.random.randn(1, style_dim).astype(np.float32)
            }
            
            start_time = time.time()
            output = opt_engine.infer(input_data)
            end_time = time.time()
            
            print(f"Time taken: {(end_time - start_time) * 1000:.3f} ms")
            for name, data in output.items():
                print(f"Output '{name}' shape: {data.shape}")
    
    opt_engine.cleanup()
    
    print("\n" + "=" * 60)
    print("Inference completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
