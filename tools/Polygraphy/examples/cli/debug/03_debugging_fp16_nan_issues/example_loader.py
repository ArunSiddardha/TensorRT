"""
Example data loader script for debugging FP16 NaN issues.

This script demonstrates how to:
1. Load and validate input data
2. Check data ranges for FP16 compatibility
3. Apply normalization or clipping as needed

Usage:
    polygraphy run model.onnx --trt --fp16 \
        --data-loader-script example_loader.py
"""

import numpy as np


def load_data():
    """
    Load input data for the model.
    
    Returns:
        Dictionary mapping input names to numpy arrays
    """
    # Example: Generate synthetic data
    # Replace this with your actual data loading logic
    
    # For a model with input shape [1, 3, 224, 224]
    input_data = np.random.randn(1, 3, 224, 224).astype(np.float32)
    
    # Check data statistics
    print(f"[Data Loader] Input data statistics:")
    print(f"  Shape: {input_data.shape}")
    print(f"  Dtype: {input_data.dtype}")
    print(f"  Min: {np.min(input_data):.6f}")
    print(f"  Max: {np.max(input_data):.6f}")
    print(f"  Mean: {np.mean(input_data):.6f}")
    print(f"  Std: {np.std(input_data):.6f}")
    
    # Check for FP16 compatibility
    fp16_max = 65504.0
    fp16_min = -65504.0
    
    if np.max(input_data) > fp16_max or np.min(input_data) < fp16_min:
        print(f"[Data Loader] WARNING: Input data exceeds FP16 range [{fp16_min}, {fp16_max}]")
        print(f"[Data Loader] Clipping data to FP16 safe range...")
        input_data = np.clip(input_data, fp16_min, fp16_max)
    
    # Check for NaN or Inf in input data
    if np.any(np.isnan(input_data)):
        print(f"[Data Loader] ERROR: Input data contains NaN values!")
        raise ValueError("Input data contains NaN values")
    
    if np.any(np.isinf(input_data)):
        print(f"[Data Loader] ERROR: Input data contains Inf values!")
        raise ValueError("Input data contains Inf values")
    
    # Return dictionary with input name as key
    # Replace "input" with your actual input tensor name
    return {"input": input_data}


def load_data_normalized():
    """
    Load and normalize input data.
    
    Normalization helps keep values in a range suitable for FP16.
    """
    # Load raw data
    input_data = np.random.randn(1, 3, 224, 224).astype(np.float32) * 100  # Simulate large values
    
    print(f"[Data Loader] Raw data range: [{np.min(input_data):.2f}, {np.max(input_data):.2f}]")
    
    # Normalize to [0, 1] range
    data_min = np.min(input_data)
    data_max = np.max(input_data)
    input_data = (input_data - data_min) / (data_max - data_min + 1e-8)
    
    print(f"[Data Loader] Normalized data range: [{np.min(input_data):.6f}, {np.max(input_data):.6f}]")
    
    return {"input": input_data}


def load_data_standardized():
    """
    Load and standardize input data (zero mean, unit variance).
    
    Standardization is another common normalization technique.
    """
    # Load raw data
    input_data = np.random.randn(1, 3, 224, 224).astype(np.float32) * 100
    
    print(f"[Data Loader] Raw data - Mean: {np.mean(input_data):.2f}, Std: {np.std(input_data):.2f}")
    
    # Standardize
    mean = np.mean(input_data)
    std = np.std(input_data)
    input_data = (input_data - mean) / (std + 1e-8)
    
    print(f"[Data Loader] Standardized data - Mean: {np.mean(input_data):.6f}, Std: {np.std(input_data):.6f}")
    
    return {"input": input_data}


def load_data_from_file():
    """
    Load data from a file (e.g., image, numpy array, etc.).
    
    This is a template for loading real data.
    """
    # Example: Load from numpy file
    # input_data = np.load("input_data.npy")
    
    # Example: Load image
    # from PIL import Image
    # img = Image.open("input_image.jpg")
    # input_data = np.array(img).astype(np.float32)
    # input_data = np.transpose(input_data, (2, 0, 1))  # HWC to CHW
    # input_data = np.expand_dims(input_data, 0)  # Add batch dimension
    
    # For this example, use synthetic data
    input_data = np.random.randn(1, 3, 224, 224).astype(np.float32)
    
    # Normalize to [0, 1] (common for image data)
    input_data = (input_data - np.min(input_data)) / (np.max(input_data) - np.min(input_data) + 1e-8)
    
    # Scale to typical image range if needed
    # input_data = input_data * 255.0  # [0, 255]
    # Or normalize with ImageNet statistics
    # mean = np.array([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1)
    # std = np.array([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1)
    # input_data = (input_data - mean) / std
    
    return {"input": input_data}


def load_data_multi_input():
    """
    Load data for models with multiple inputs.
    """
    # Example: Model with two inputs
    input1 = np.random.randn(1, 3, 224, 224).astype(np.float32)
    input2 = np.random.randn(1, 10).astype(np.float32)
    
    # Normalize both inputs
    input1 = (input1 - np.mean(input1)) / (np.std(input1) + 1e-8)
    input2 = (input2 - np.mean(input2)) / (np.std(input2) + 1e-8)
    
    # Clip to FP16 safe range
    fp16_max = 65504.0
    fp16_min = -65504.0
    input1 = np.clip(input1, fp16_min, fp16_max)
    input2 = np.clip(input2, fp16_min, fp16_max)
    
    print(f"[Data Loader] Input1 range: [{np.min(input1):.6f}, {np.max(input1):.6f}]")
    print(f"[Data Loader] Input2 range: [{np.min(input2):.6f}, {np.max(input2):.6f}]")
    
    return {
        "input1": input1,
        "input2": input2,
    }


# Uncomment one of these to use a different loading strategy:
# load_data = load_data_normalized
# load_data = load_data_standardized
# load_data = load_data_from_file
# load_data = load_data_multi_input
