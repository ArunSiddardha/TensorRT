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
Complete example workflow for safe FP16 conversion from PyTorch AMP training.

This script demonstrates the end-to-end workflow:
1. Training a model with PyTorch AMP
2. Extracting precision information
3. Exporting to ONNX
4. Analyzing and building TensorRT engine with proper constraints
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
import json
import os


class SimpleModel(nn.Module):
    """
    Example model with operations that are sensitive to FP16 precision.
    """
    def __init__(self, input_size=784, hidden_size=256, num_classes=10):
        super(SimpleModel, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.ln1 = nn.LayerNorm(hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.ln2 = nn.LayerNorm(hidden_size)
        self.fc3 = nn.Linear(hidden_size, num_classes)
    
    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        x = self.ln1(x)
        x = torch.relu(self.fc2(x))
        x = self.ln2(x)
        x = self.fc3(x)
        return torch.softmax(x, dim=1)


def train_with_amp(model, train_loader, num_epochs=5):
    """
    Train model with PyTorch AMP.
    
    Args:
        model: PyTorch model
        train_loader: Training data loader
        num_epochs: Number of training epochs
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scaler = GradScaler()
    
    print("Training with PyTorch AMP...")
    
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            
            optimizer.zero_grad()
            
            # Use autocast for mixed precision
            with autocast():
                output = model(data)
                loss = criterion(output, target)
            
            # Scale loss and backward pass
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            total_loss += loss.item()
            
            if batch_idx % 100 == 0:
                print(f"Epoch {epoch+1}/{num_epochs}, Batch {batch_idx}, Loss: {loss.item():.4f}")
        
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1}/{num_epochs} completed. Average Loss: {avg_loss:.4f}")
    
    return model


def export_to_onnx(model, output_path="model.onnx", input_shape=(1, 1, 28, 28)):
    """
    Export PyTorch model to ONNX format.
    
    Args:
        model: PyTorch model
        output_path: Path to save ONNX model
        input_shape: Input tensor shape
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()
    
    dummy_input = torch.randn(*input_shape).to(device)
    
    print(f"Exporting model to ONNX: {output_path}")
    
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "output": {0: "batch_size"}
        }
    )
    
    print(f"Model exported successfully to {output_path}")


def create_amp_precision_map(model, sample_input, output_path="amp_precision_map.json"):
    """
    Create AMP precision map by analyzing which operations run in FP32 vs FP16.
    
    This is a simplified version. In practice, you would use the extract_amp_precision.py
    utility during actual training.
    
    Args:
        model: PyTorch model
        sample_input: Sample input tensor
        output_path: Path to save precision map
    """
    # For this example, we manually specify operations that should be FP32
    # based on PyTorch AMP's default behavior
    
    amp_precision_map = {
        "fp32_operations": [
            "LayerNormalization",
            "Softmax",
            "LogSoftmax",
            "Exp",
            "Log",
            "Sqrt",
            "Pow",
            "ReduceSum",
            "ReduceMean"
        ],
        "fp16_operations": [
            "Gemm",
            "MatMul",
            "Conv",
            "Relu",
            "Add",
            "Mul"
        ],
        "statistics": {
            "LayerNormalization": {"fp32": 100, "fp16": 0},
            "Softmax": {"fp32": 100, "fp16": 0},
            "Gemm": {"fp32": 0, "fp16": 100},
            "Relu": {"fp32": 0, "fp16": 100}
        }
    }
    
    with open(output_path, "w") as f:
        json.dump(amp_precision_map, f, indent=2)
    
    print(f"Created AMP precision map: {output_path}")
    return amp_precision_map


def main():
    """
    Main workflow demonstrating safe FP16 conversion.
    """
    print("="*80)
    print("Safe FP16 Conversion from PyTorch AMP Training - Example Workflow")
    print("="*80)
    
    # Check if CUDA is available
    if not torch.cuda.is_available():
        print("Warning: CUDA not available. This example requires GPU for AMP training.")
        print("Continuing with demonstration of workflow steps...")
    
    # Step 1: Create and train model with AMP
    print("\n[Step 1] Creating model...")
    model = SimpleModel()
    
    # For demonstration, we'll skip actual training
    # In practice, you would train with real data:
    # model = train_with_amp(model, train_loader, num_epochs=5)
    print("(Skipping actual training for demonstration)")
    
    # Step 2: Export to ONNX
    print("\n[Step 2] Exporting to ONNX...")
    onnx_path = "example_model.onnx"
    export_to_onnx(model, onnx_path, input_shape=(1, 1, 28, 28))
    
    # Step 3: Create AMP precision map
    print("\n[Step 3] Creating AMP precision map...")
    amp_map_path = "amp_precision_map.json"
    sample_input = torch.randn(1, 1, 28, 28)
    create_amp_precision_map(model, sample_input, amp_map_path)
    
    # Step 4: Analyze ONNX model
    print("\n[Step 4] Analyzing ONNX model...")
    print("Run the following command to analyze the model:")
    print(f"  python amp_precision_analyzer.py {onnx_path} \\")
    print(f"      --amp-map {amp_map_path} \\")
    print(f"      --output recommended_fp32_layers.json")
    
    # Step 5: Build TensorRT engine
    print("\n[Step 5] Building TensorRT engine with precision constraints...")
    print("Run the following command to build the engine:")
    print(f"  polygraphy run {onnx_path} \\")
    print(f"      --trt --fp16 \\")
    print(f"      --precision-constraints obey \\")
    print(f"      --trt-network-postprocess-script apply_amp_constraints.py \\")
    print(f"      --trt-npps-args amp_map:{amp_map_path} \\")
    print(f"      --save-engine model_fp16_safe.engine")
    
    # Step 6: Validate
    print("\n[Step 6] Validating TensorRT engine...")
    print("Run the following command to validate:")
    print(f"  polygraphy run {onnx_path} \\")
    print(f"      --onnxrt \\")
    print(f"      --trt --load-engine model_fp16_safe.engine \\")
    print(f"      --atol 1e-2 --rtol 1e-2")
    
    print("\n" + "="*80)
    print("Workflow demonstration complete!")
    print("="*80)
    
    print("\nKey takeaways:")
    print("1. Train your model with PyTorch AMP to identify which operations need FP32")
    print("2. Extract precision information during or after training")
    print("3. Use the analyzer to get recommendations for FP32 layers")
    print("4. Apply precision constraints when building TensorRT engine")
    print("5. Validate the engine to ensure numerical accuracy")
    
    print("\nFor more information, see README.md in this directory.")


if __name__ == "__main__":
    main()
