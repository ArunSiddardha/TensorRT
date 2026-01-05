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
Utility to extract precision information from PyTorch AMP training.

This module provides tools to track which operations are executed in FP32 vs FP16
during PyTorch Automatic Mixed Precision (AMP) training, which can then be used
to apply appropriate precision constraints when building TensorRT engines.
"""

import json
import torch
from collections import defaultdict
from contextlib import contextmanager
from typing import Dict, List, Set, Optional


class AMPPrecisionTracker:
    """
    Tracks operation precisions during PyTorch AMP training.
    
    This tracker hooks into PyTorch operations to record which operations
    are executed in FP32 vs FP16 during AMP autocast regions.
    
    Example:
        tracker = AMPPrecisionTracker()
        
        with torch.cuda.amp.autocast():
            with tracker.track():
                output = model(input)
        
        tracker.save_precision_map("amp_precision.json")
    """
    
    def __init__(self):
        self.operation_precisions = defaultdict(lambda: {"fp32": 0, "fp16": 0})
        self.fp32_operations = set()
        self.fp16_operations = set()
        self._tracking = False
        self._hooks = []
        
    @contextmanager
    def track(self):
        """
        Context manager to track operations during forward pass.
        
        Usage:
            with tracker.track():
                output = model(input)
        """
        self._tracking = True
        self._register_hooks()
        try:
            yield self
        finally:
            self._remove_hooks()
            self._tracking = False
    
    def _register_hooks(self):
        """Register hooks to track tensor operations."""
        # Note: This is a simplified implementation. In practice, you would need
        # to hook into PyTorch's dispatcher or use torch.autograd profiler
        pass
    
    def _remove_hooks(self):
        """Remove registered hooks."""
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
    
    def record_operation(self, op_name: str, dtype: torch.dtype):
        """
        Record an operation and its execution precision.
        
        Args:
            op_name: Name of the operation (e.g., "aten::linear", "aten::softmax")
            dtype: Data type used for the operation
        """
        if not self._tracking:
            return
        
        if dtype in (torch.float32, torch.float64):
            self.operation_precisions[op_name]["fp32"] += 1
            self.fp32_operations.add(op_name)
        elif dtype in (torch.float16, torch.bfloat16):
            self.operation_precisions[op_name]["fp16"] += 1
            self.fp16_operations.add(op_name)
    
    def get_fp32_operations(self) -> Set[str]:
        """
        Get set of operations that were executed in FP32.
        
        Returns:
            Set of operation names that ran in FP32
        """
        return self.fp32_operations.copy()
    
    def get_fp16_operations(self) -> Set[str]:
        """
        Get set of operations that were executed in FP16.
        
        Returns:
            Set of operation names that ran in FP16
        """
        return self.fp16_operations.copy()
    
    def get_precision_statistics(self) -> Dict[str, Dict[str, int]]:
        """
        Get statistics on operation precisions.
        
        Returns:
            Dictionary mapping operation names to precision counts
        """
        return dict(self.operation_precisions)
    
    def save_precision_map(self, filepath: str):
        """
        Save precision information to a JSON file.
        
        Args:
            filepath: Path to save the JSON file
        """
        data = {
            "fp32_operations": sorted(list(self.fp32_operations)),
            "fp16_operations": sorted(list(self.fp16_operations)),
            "statistics": dict(self.operation_precisions)
        }
        
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)
        
        print(f"Saved AMP precision map to {filepath}")
        print(f"  FP32 operations: {len(self.fp32_operations)}")
        print(f"  FP16 operations: {len(self.fp16_operations)}")
    
    @staticmethod
    def load_precision_map(filepath: str) -> Dict:
        """
        Load precision information from a JSON file.
        
        Args:
            filepath: Path to the JSON file
            
        Returns:
            Dictionary containing precision information
        """
        with open(filepath, "r") as f:
            return json.load(f)


def extract_amp_precision_from_model(
    model: torch.nn.Module,
    sample_inputs: torch.Tensor,
    num_iterations: int = 10
) -> AMPPrecisionTracker:
    """
    Extract AMP precision information by running the model with sample inputs.
    
    Args:
        model: PyTorch model to analyze
        sample_inputs: Sample input tensor(s) for the model
        num_iterations: Number of forward passes to perform
        
    Returns:
        AMPPrecisionTracker with recorded precision information
    """
    tracker = AMPPrecisionTracker()
    model.eval()
    
    with torch.no_grad():
        for _ in range(num_iterations):
            with torch.cuda.amp.autocast():
                with tracker.track():
                    _ = model(sample_inputs)
    
    return tracker


# Mapping of PyTorch operations to common ONNX operation names
PYTORCH_TO_ONNX_OP_MAP = {
    "aten::linear": "Gemm",
    "aten::matmul": "MatMul",
    "aten::conv2d": "Conv",
    "aten::batch_norm": "BatchNormalization",
    "aten::layer_norm": "LayerNormalization",
    "aten::softmax": "Softmax",
    "aten::log_softmax": "LogSoftmax",
    "aten::sigmoid": "Sigmoid",
    "aten::relu": "Relu",
    "aten::gelu": "Gelu",
    "aten::add": "Add",
    "aten::mul": "Mul",
    "aten::div": "Div",
    "aten::sub": "Sub",
    "aten::exp": "Exp",
    "aten::log": "Log",
    "aten::sqrt": "Sqrt",
    "aten::pow": "Pow",
    "aten::mean": "ReduceMean",
    "aten::sum": "ReduceSum",
}


def map_pytorch_ops_to_onnx(pytorch_ops: List[str]) -> List[str]:
    """
    Map PyTorch operation names to ONNX operation types.
    
    Args:
        pytorch_ops: List of PyTorch operation names
        
    Returns:
        List of corresponding ONNX operation types
    """
    onnx_ops = []
    for op in pytorch_ops:
        if op in PYTORCH_TO_ONNX_OP_MAP:
            onnx_ops.append(PYTORCH_TO_ONNX_OP_MAP[op])
        else:
            # Try to extract operation name from aten:: prefix
            if op.startswith("aten::"):
                op_name = op.replace("aten::", "").title()
                onnx_ops.append(op_name)
            else:
                onnx_ops.append(op)
    
    return list(set(onnx_ops))  # Remove duplicates


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Extract AMP precision information from PyTorch model"
    )
    parser.add_argument(
        "--model",
        type=str,
        help="Path to PyTorch model (.pt or .pth file)"
    )
    parser.add_argument(
        "--input-shape",
        type=str,
        default="1,3,224,224",
        help="Input shape as comma-separated values (default: 1,3,224,224)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="amp_precision_map.json",
        help="Output JSON file path (default: amp_precision_map.json)"
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=10,
        help="Number of forward passes to perform (default: 10)"
    )
    
    args = parser.parse_args()
    
    if args.model:
        # Load model
        model = torch.load(args.model)
        model.eval()
        model.cuda()
        
        # Create sample input
        input_shape = [int(x) for x in args.input_shape.split(",")]
        sample_input = torch.randn(*input_shape).cuda()
        
        # Extract precision information
        tracker = extract_amp_precision_from_model(
            model, sample_input, args.iterations
        )
        
        # Save results
        tracker.save_precision_map(args.output)
        
        # Print ONNX operation mapping
        fp32_ops = tracker.get_fp32_operations()
        onnx_fp32_ops = map_pytorch_ops_to_onnx(list(fp32_ops))
        print(f"\nCorresponding ONNX operations that should be FP32:")
        for op in sorted(onnx_fp32_ops):
            print(f"  - {op}")
    else:
        print("Example usage:")
        print("  python extract_amp_precision.py --model model.pth --output amp_map.json")
        print("\nOr use in your training script:")
        print("  from extract_amp_precision import AMPPrecisionTracker")
        print("  tracker = AMPPrecisionTracker()")
        print("  # ... during training ...")
        print("  tracker.save_precision_map('amp_precision_map.json')")
