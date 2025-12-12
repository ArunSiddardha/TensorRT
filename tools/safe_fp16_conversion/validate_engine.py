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
Validate TensorRT FP16 engine against FP32 baseline.

This script compares outputs from FP16 TensorRT engine with FP32 ONNX model
to ensure numerical stability.
"""

import argparse
import sys
import numpy as np
from typing import Dict, List, Tuple

try:
    import tensorrt as trt
    import pycuda.driver as cuda
    import pycuda.autoinit
except ImportError:
    print("Error: tensorrt and pycuda are required")
    print("Install with: pip install tensorrt pycuda")
    sys.exit(1)

try:
    import onnxruntime as ort
except ImportError:
    print("Warning: onnxruntime not found. FP32 baseline comparison will not be available.")
    ort = None


class TRTInference:
    """TensorRT inference wrapper."""
    
    def __init__(self, engine_path: str, verbose: bool = False):
        """Initialize TensorRT inference."""
        self.verbose = verbose
        self.logger = trt.Logger(trt.Logger.INFO if verbose else trt.Logger.WARNING)
        
        # Load engine
        if self.verbose:
            print(f"Loading TensorRT engine: {engine_path}")
        
        with open(engine_path, 'rb') as f:
            engine_data = f.read()
        
        runtime = trt.Runtime(self.logger)
        self.engine = runtime.deserialize_cuda_engine(engine_data)
        self.context = self.engine.create_execution_context()
        
        # Get input/output info
        self.inputs = []
        self.outputs = []
        self.bindings = []
        
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            dtype = self.engine.get_tensor_dtype(name)
            shape = self.engine.get_tensor_shape(name)
            
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.inputs.append((name, dtype, shape))
            else:
                self.outputs.append((name, dtype, shape))
        
        if self.verbose:
            print(f"Engine loaded:")
            print(f"  Inputs: {len(self.inputs)}")
            for name, dtype, shape in self.inputs:
                print(f"    {name}: {shape} ({dtype})")
            print(f"  Outputs: {len(self.outputs)}")
            for name, dtype, shape in self.outputs:
                print(f"    {name}: {shape} ({dtype})")
    
    def infer(self, input_data: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Run inference."""
        # Allocate device memory
        d_inputs = {}
        d_outputs = {}
        
        # Allocate and copy inputs
        for name, dtype, shape in self.inputs:
            if name not in input_data:
                raise ValueError(f"Missing input: {name}")
            
            data = input_data[name]
            d_input = cuda.mem_alloc(data.nbytes)
            cuda.memcpy_htod(d_input, data)
            d_inputs[name] = d_input
            self.context.set_tensor_address(name, int(d_input))
        
        # Allocate outputs
        for name, dtype, shape in self.outputs:
            # Calculate size
            size = np.prod(shape) if -1 not in shape else 1024 * 1024  # Default size for dynamic
            output_array = np.zeros(size, dtype=trt.nptype(dtype))
            d_output = cuda.mem_alloc(output_array.nbytes)
            d_outputs[name] = (d_output, output_array)
            self.context.set_tensor_address(name, int(d_output))
        
        # Execute
        self.context.execute_async_v3(cuda.Stream().handle)
        
        # Copy outputs back
        results = {}
        for name, (d_output, output_array) in d_outputs.items():
            cuda.memcpy_dtoh(output_array, d_output)
            results[name] = output_array
        
        return results


class ONNXInference:
    """ONNX Runtime inference wrapper."""
    
    def __init__(self, model_path: str, verbose: bool = False):
        """Initialize ONNX Runtime inference."""
        if ort is None:
            raise ImportError("onnxruntime is required for FP32 baseline")
        
        self.verbose = verbose
        
        if self.verbose:
            print(f"Loading ONNX model: {model_path}")
        
        self.session = ort.InferenceSession(model_path)
        
        self.inputs = [(i.name, i.shape, i.type) for i in self.session.get_inputs()]
        self.outputs = [(o.name, o.shape, o.type) for o in self.session.get_outputs()]
        
        if self.verbose:
            print(f"Model loaded:")
            print(f"  Inputs: {len(self.inputs)}")
            for name, shape, dtype in self.inputs:
                print(f"    {name}: {shape} ({dtype})")
            print(f"  Outputs: {len(self.outputs)}")
            for name, shape, dtype in self.outputs:
                print(f"    {name}: {shape} ({dtype})")
    
    def infer(self, input_data: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Run inference."""
        results = self.session.run(None, input_data)
        return {name: result for (name, _, _), result in zip(self.outputs, results)}


def compare_outputs(
    fp32_outputs: Dict[str, np.ndarray],
    fp16_outputs: Dict[str, np.ndarray],
    tolerance: float = 0.01
) -> Tuple[bool, Dict]:
    """
    Compare FP32 and FP16 outputs.
    
    Returns:
        Tuple of (passed, metrics)
    """
    metrics = {}
    passed = True
    
    for name in fp32_outputs.keys():
        if name not in fp16_outputs:
            print(f"Warning: Output {name} not found in FP16 results")
            continue
        
        fp32_out = fp32_outputs[name].flatten()
        fp16_out = fp16_outputs[name].flatten()
        
        # Check for NaN/Inf
        fp32_has_nan = np.isnan(fp32_out).any() or np.isinf(fp32_out).any()
        fp16_has_nan = np.isnan(fp16_out).any() or np.isinf(fp16_out).any()
        
        # Calculate metrics
        abs_diff = np.abs(fp32_out - fp16_out)
        rel_diff = abs_diff / (np.abs(fp32_out) + 1e-8)
        
        max_abs_diff = np.max(abs_diff)
        mean_abs_diff = np.mean(abs_diff)
        max_rel_diff = np.max(rel_diff)
        mean_rel_diff = np.mean(rel_diff)
        
        output_passed = (
            not fp16_has_nan and
            max_rel_diff < tolerance
        )
        
        metrics[name] = {
            "fp32_has_nan": fp32_has_nan,
            "fp16_has_nan": fp16_has_nan,
            "max_abs_diff": float(max_abs_diff),
            "mean_abs_diff": float(mean_abs_diff),
            "max_rel_diff": float(max_rel_diff),
            "mean_rel_diff": float(mean_rel_diff),
            "passed": output_passed
        }
        
        if not output_passed:
            passed = False
    
    return passed, metrics


def main():
    parser = argparse.ArgumentParser(
        description="Validate TensorRT FP16 engine against FP32 baseline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example:
  python validate_engine.py \\
      --fp32-model model.onnx \\
      --fp16-engine model_fp16.engine \\
      --test-data test_input.npy \\
      --tolerance 0.01
        """
    )
    
    parser.add_argument(
        "--fp32-model",
        type=str,
        required=True,
        help="Path to FP32 ONNX model"
    )
    
    parser.add_argument(
        "--fp16-engine",
        type=str,
        required=True,
        help="Path to FP16 TensorRT engine"
    )
    
    parser.add_argument(
        "--test-data",
        type=str,
        required=True,
        help="Path to test input data (.npy file or directory)"
    )
    
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.01,
        help="Relative error tolerance (default: 0.01 = 1%%)"
    )
    
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose output"
    )
    
    args = parser.parse_args()
    
    print("="*70)
    print("TensorRT FP16 Engine Validation")
    print("="*70)
    
    # Load test data
    if args.verbose:
        print(f"\nLoading test data: {args.test_data}")
    
    test_data = np.load(args.test_data, allow_pickle=True)
    if isinstance(test_data, np.ndarray) and test_data.dtype == object:
        test_data = test_data.item()
    
    # Initialize inference engines
    fp32_engine = ONNXInference(args.fp32_model, verbose=args.verbose)
    fp16_engine = TRTInference(args.fp16_engine, verbose=args.verbose)
    
    # Run inference
    print("\nRunning FP32 baseline inference...")
    fp32_outputs = fp32_engine.infer(test_data)
    
    print("Running FP16 TensorRT inference...")
    fp16_outputs = fp16_engine.infer(test_data)
    
    # Compare outputs
    print("\nComparing outputs...")
    passed, metrics = compare_outputs(fp32_outputs, fp16_outputs, args.tolerance)
    
    # Print results
    print("\n" + "="*70)
    print("Validation Results")
    print("="*70)
    
    for name, m in metrics.items():
        print(f"\nOutput: {name}")
        print(f"  FP32 has NaN/Inf: {m['fp32_has_nan']}")
        print(f"  FP16 has NaN/Inf: {m['fp16_has_nan']}")
        print(f"  Max absolute diff: {m['max_abs_diff']:.6e}")
        print(f"  Mean absolute diff: {m['mean_abs_diff']:.6e}")
        print(f"  Max relative diff: {m['max_rel_diff']:.6f} ({m['max_rel_diff']*100:.2f}%)")
        print(f"  Mean relative diff: {m['mean_rel_diff']:.6f} ({m['mean_rel_diff']*100:.2f}%)")
        print(f"  Status: {'✓ PASSED' if m['passed'] else '✗ FAILED'}")
    
    print("\n" + "="*70)
    if passed:
        print("✓ Validation PASSED - FP16 engine is numerically stable")
        print("="*70)
        return 0
    else:
        print("✗ Validation FAILED - Numerical issues detected")
        print("="*70)
        print("\nRecommendations:")
        print("  1. Try 'conservative' AMP mode")
        print("  2. Manually mark problematic layers as FP32")
        print("  3. Check for operations with extreme value ranges")
        return 1


if __name__ == "__main__":
    sys.exit(main())
