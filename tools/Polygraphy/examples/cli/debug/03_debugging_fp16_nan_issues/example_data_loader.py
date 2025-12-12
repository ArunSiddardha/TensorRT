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
Example data loader for debugging FP16 NaN issues.

This script demonstrates how to create a data loader that provides
appropriate input data for FP16 debugging.

Usage:
    polygraphy run model.onnx --trt --fp16 \
        --data-loader-script example_data_loader.py \
        --validate --fail-fast
"""

import numpy as np


def load_data():
    """
    Load input data for the model.
    
    This function is called by Polygraphy to get input data.
    It should return a dictionary mapping input names to numpy arrays.
    
    Returns:
        dict: Dictionary of input_name -> numpy array
    """
    # Example: Single input with shape (1, 3, 224, 224)
    # Adjust the shape and input name according to your model
    
    # Generate random data with reasonable range for FP16
    # FP16 range is approximately ±65504, but for stability,
    # it's better to keep values in a smaller range
    input_data = np.random.randn(1, 3, 224, 224).astype(np.float32) * 0.5
    
    return {
        "input": input_data  # Replace "input" with your actual input name
    }


def load_data_normalized():
    """
    Alternative: Load data with normalization (common for image models).
    
    This is useful for models that expect normalized inputs.
    """
    # Generate random data in [0, 1] range
    input_data = np.random.rand(1, 3, 224, 224).astype(np.float32)
    
    # Apply ImageNet normalization (example)
    mean = np.array([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1)
    std = np.array([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1)
    input_data = (input_data - mean) / std
    
    return {"input": input_data}


def load_data_from_file():
    """
    Alternative: Load real data from a file.
    
    This is useful when debugging with actual inputs that cause NaN.
    """
    # Example: Load from numpy file
    # input_data = np.load("input_data.npy")
    
    # Example: Load from image file
    # from PIL import Image
    # img = Image.open("test_image.jpg")
    # input_data = np.array(img).astype(np.float32)
    # input_data = np.transpose(input_data, (2, 0, 1))  # HWC to CHW
    # input_data = np.expand_dims(input_data, 0)  # Add batch dimension
    # input_data = input_data / 255.0  # Normalize to [0, 1]
    
    # For this example, just use random data
    input_data = np.random.randn(1, 3, 224, 224).astype(np.float32) * 0.5
    
    return {"input": input_data}


def load_data_multiple_inputs():
    """
    Alternative: Load data for models with multiple inputs.
    """
    return {
        "input1": np.random.randn(1, 3, 224, 224).astype(np.float32) * 0.5,
        "input2": np.random.randn(1, 512).astype(np.float32) * 0.5,
        "input3": np.array([[1, 2, 3, 4]], dtype=np.int32),
    }


def load_data_with_validation():
    """
    Alternative: Load data with validation to ensure it's FP16-safe.
    """
    input_data = np.random.randn(1, 3, 224, 224).astype(np.float32) * 0.5
    
    # Check for values that might cause issues in FP16
    max_fp16 = 65504.0
    if np.abs(input_data).max() > max_fp16:
        print(f"WARNING: Input data contains values exceeding FP16 range!")
        # Clip to safe range
        input_data = np.clip(input_data, -max_fp16, max_fp16)
    
    # Check for NaN or Inf in input
    if np.isnan(input_data).any():
        print("WARNING: Input data contains NaN values!")
    if np.isinf(input_data).any():
        print("WARNING: Input data contains Inf values!")
    
    print(f"Input data stats: min={input_data.min():.4f}, "
          f"max={input_data.max():.4f}, "
          f"mean={input_data.mean():.4f}, "
          f"std={input_data.std():.4f}")
    
    return {"input": input_data}


# By default, Polygraphy will call load_data()
# To use a different function, you can specify it like:
# --data-loader-script example_data_loader.py:load_data_normalized


if __name__ == "__main__":
    print("This script is meant to be used with Polygraphy's --data-loader-script option")
    print("\nExample usage:")
    print("  polygraphy run model.onnx --trt --fp16 \\")
    print("      --data-loader-script example_data_loader.py \\")
    print("      --validate --fail-fast")
    print("\nTo use a specific function:")
    print("  polygraphy run model.onnx --trt --fp16 \\")
    print("      --data-loader-script example_data_loader.py:load_data_normalized \\")
    print("      --validate --fail-fast")
