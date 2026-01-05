#!/usr/bin/env python3
"""
Workaround examples for Issue #4641: Cask Convolution isConsistent Check Failed

This script demonstrates various workarounds for the TensorRT dynamic shape
issue with stride=4, kernel=4, padding=0 convolutions.
"""

import torch
import torch.nn as nn
import tensorrt as trt
import numpy as np
from typing import List, Tuple


# ============================================================================
# Workaround 1: Multiple Optimization Profiles
# ============================================================================

def create_engine_with_multiple_profiles(
    onnx_path: str,
    engine_path: str,
    logger: trt.Logger
) -> bool:
    """
    Build TensorRT engine with multiple optimization profiles to avoid
    the wide dynamic range that triggers the Cask convolution issue.
    """
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, logger)
    
    # Parse ONNX model
    with open(onnx_path, 'rb') as f:
        if not parser.parse(f.read()):
            print("Failed to parse ONNX model")
            for error in range(parser.num_errors):
                print(parser.get_error(error))
            return False
    
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)  # 8GB
    
    # Profile 1: Small to medium inputs (32-256)
    profile1 = builder.create_optimization_profile()
    profile1.set_shape("left_image", (1, 3, 32, 320), (1, 3, 128, 320), (1, 3, 256, 320))
    profile1.set_shape("right_image", (1, 3, 32, 320), (1, 3, 128, 320), (1, 3, 256, 320))
    config.add_optimization_profile(profile1)
    
    # Profile 2: Medium to large inputs (256-480)
    profile2 = builder.create_optimization_profile()
    profile2.set_shape("left_image", (1, 3, 256, 320), (1, 3, 320, 320), (1, 3, 480, 640))
    profile2.set_shape("right_image", (1, 3, 256, 320), (1, 3, 320, 320), (1, 3, 480, 640))
    config.add_optimization_profile(profile2)
    
    # Build engine
    serialized_engine = builder.build_serialized_network(network, config)
    if serialized_engine is None:
        print("Failed to build engine")
        return False
    
    # Save engine
    with open(engine_path, 'wb') as f:
        f.write(serialized_engine)
    
    print(f"Successfully built engine with multiple profiles: {engine_path}")
    return True


# ============================================================================
# Workaround 2: Modified Convolution Architectures
# ============================================================================

class OriginalConvolution(nn.Module):
    """Original problematic convolution layer"""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=4, padding=0)
    
    def forward(self, x):
        return self.conv(x)


class ModifiedConvWithPadding(nn.Module):
    """Workaround 2A: Add padding to avoid the issue"""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        # Adding padding=1 may avoid the consistency check issue
        # Note: Output dimensions will be different
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=4, padding=1)
    
    def forward(self, x):
        return self.conv(x)


class ModifiedConvTwoStage(nn.Module):
    """Workaround 2B: Replace with two stride-2 convolutions"""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        # Two stride-2 convolutions achieve 4x downsampling
        # This is more reliable with dynamic shapes
        mid_channels = (in_channels + out_channels) // 2
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(mid_channels, out_channels, kernel_size=3, stride=2, padding=1)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        return x


class ModifiedConvWithPooling(nn.Module):
    """Workaround 2C: Use 1x1 conv + pooling"""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        # Separate channel transformation from spatial downsampling
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)
        self.pool = nn.AvgPool2d(kernel_size=4, stride=4)
    
    def forward(self, x):
        x = self.conv(x)
        x = self.pool(x)
        return x


class ModifiedConvDepthwiseSeparable(nn.Module):
    """Alternative: Depthwise separable convolution"""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        # Depthwise separable convolution for efficient downsampling
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, 
            kernel_size=4, stride=4, padding=0, groups=in_channels
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1)
    
    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x


# ============================================================================
# Workaround 3: Disable Cask Convolution Tactics
# ============================================================================

def create_engine_without_cask_tactics(
    onnx_path: str,
    engine_path: str,
    logger: trt.Logger
) -> bool:
    """
    Build TensorRT engine with Cask convolution tactics disabled.
    """
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, logger)
    
    # Parse ONNX model
    with open(onnx_path, 'rb') as f:
        if not parser.parse(f.read()):
            print("Failed to parse ONNX model")
            return False
    
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)
    
    # Disable CASK tactics - use only cuBLAS, cuBLAS-LT, and cuDNN
    tactic_sources = (
        1 << int(trt.TacticSource.CUBLAS) |
        1 << int(trt.TacticSource.CUBLAS_LT) |
        1 << int(trt.TacticSource.CUDNN)
    )
    config.set_tactic_sources(tactic_sources)
    
    # Set optimization profile
    profile = builder.create_optimization_profile()
    profile.set_shape("left_image", (1, 3, 32, 320), (1, 3, 320, 320), (1, 3, 480, 640))
    profile.set_shape("right_image", (1, 3, 32, 320), (1, 3, 320, 320), (1, 3, 480, 640))
    config.add_optimization_profile(profile)
    
    # Build engine
    serialized_engine = builder.build_serialized_network(network, config)
    if serialized_engine is None:
        print("Failed to build engine")
        return False
    
    # Save engine
    with open(engine_path, 'wb') as f:
        f.write(serialized_engine)
    
    print(f"Successfully built engine without Cask tactics: {engine_path}")
    return True


# ============================================================================
# Workaround 4: Input Dimension Constraints
# ============================================================================

def pad_to_multiple(tensor: torch.Tensor, multiple: int = 32) -> Tuple[torch.Tensor, Tuple[int, int]]:
    """
    Pad input tensor to ensure dimensions are multiples of the specified value.
    Returns padded tensor and the padding amounts (pad_h, pad_w).
    """
    h, w = tensor.shape[-2:]
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    
    if pad_h > 0 or pad_w > 0:
        tensor = torch.nn.functional.pad(tensor, (0, pad_w, 0, pad_h), mode='constant', value=0)
    
    return tensor, (pad_h, pad_w)


def unpad_output(tensor: torch.Tensor, pad_h: int, pad_w: int, stride: int = 4) -> torch.Tensor:
    """
    Remove padding from output tensor after processing.
    """
    if pad_h > 0 or pad_w > 0:
        out_pad_h = pad_h // stride
        out_pad_w = pad_w // stride
        if out_pad_h > 0:
            tensor = tensor[..., :-out_pad_h, :]
        if out_pad_w > 0:
            tensor = tensor[..., :, :-out_pad_w]
    return tensor


class PaddedInferenceWrapper(nn.Module):
    """
    Wrapper that pads inputs to multiples of 32 before inference
    and unpads outputs accordingly.
    """
    def __init__(self, model: nn.Module, multiple: int = 32, stride: int = 4):
        super().__init__()
        self.model = model
        self.multiple = multiple
        self.stride = stride
    
    def forward(self, left_image, right_image):
        # Pad inputs
        left_padded, (pad_h, pad_w) = pad_to_multiple(left_image, self.multiple)
        right_padded, _ = pad_to_multiple(right_image, self.multiple)
        
        # Run inference
        output = self.model(left_padded, right_padded)
        
        # Unpad output
        output = unpad_output(output, pad_h, pad_w, self.stride)
        
        return output


# ============================================================================
# Testing and Validation
# ============================================================================

def test_convolution_equivalence():
    """
    Test that modified convolutions produce similar output shapes.
    """
    in_channels, out_channels = 64, 32
    batch_size = 1
    
    # Test different input sizes
    test_sizes = [(32, 320), (128, 320), (256, 320), (320, 320), (480, 640)]
    
    models = {
        "Original": OriginalConvolution(in_channels, out_channels),
        "With Padding": ModifiedConvWithPadding(in_channels, out_channels),
        "Two Stage": ModifiedConvTwoStage(in_channels, out_channels),
        "With Pooling": ModifiedConvWithPooling(in_channels, out_channels),
        "Depthwise Sep": ModifiedConvDepthwiseSeparable(in_channels, out_channels),
    }
    
    print("Testing convolution alternatives:")
    print("=" * 80)
    
    for h, w in test_sizes:
        print(f"\nInput size: {h}x{w}")
        x = torch.randn(batch_size, in_channels, h, w)
        
        for name, model in models.items():
            model.eval()
            with torch.no_grad():
                try:
                    output = model(x)
                    print(f"  {name:20s}: Output shape = {tuple(output.shape)}")
                except Exception as e:
                    print(f"  {name:20s}: Error - {str(e)}")


def verify_dynamic_shape_compatibility(model: nn.Module, input_shapes: List[Tuple[int, int]]):
    """
    Verify that a model works with various dynamic input shapes.
    """
    print("\nVerifying dynamic shape compatibility:")
    print("=" * 80)
    
    model.eval()
    in_channels = 3
    
    for h, w in input_shapes:
        left = torch.randn(1, in_channels, h, w)
        right = torch.randn(1, in_channels, h, w)
        
        try:
            with torch.no_grad():
                output = model(left, right)
            print(f"  ✓ Shape {h}x{w}: Success (output: {tuple(output.shape)})")
        except Exception as e:
            print(f"  ✗ Shape {h}x{w}: Failed - {str(e)}")


# ============================================================================
# Main Example Usage
# ============================================================================

if __name__ == "__main__":
    print("TensorRT Issue #4641 Workaround Examples")
    print("=" * 80)
    
    # Test convolution alternatives
    test_convolution_equivalence()
    
    # Example: Test padding wrapper
    print("\n\nTesting padding wrapper:")
    print("=" * 80)
    
    class DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = OriginalConvolution(3, 32)
        
        def forward(self, left, right):
            return self.conv(left)
    
    model = DummyModel()
    wrapped_model = PaddedInferenceWrapper(model, multiple=32, stride=4)
    
    # Test with non-multiple-of-32 sizes
    test_shapes = [(33, 320), (100, 200), (250, 300)]
    verify_dynamic_shape_compatibility(wrapped_model, test_shapes)
    
    print("\n" + "=" * 80)
    print("For TensorRT engine building examples, use:")
    print("  - create_engine_with_multiple_profiles()")
    print("  - create_engine_without_cask_tactics()")
    print("=" * 80)
