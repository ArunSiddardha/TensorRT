#!/usr/bin/env python3
"""
Workaround for TensorRT Conv2D Issue #4678
Provides alternative implementations for Conv2D with kernel_size=stride=[14,14]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Union


class Conv2DPatchExtraction(nn.Module):
    """
    Workaround for TensorRT bug with kernel_size=stride=14
    
    This implementation uses unfold to extract non-overlapping patches,
    then applies a 1x1 convolution. This is mathematically equivalent
    to Conv2D with kernel_size=stride but avoids the TensorRT bug.
    
    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels
        kernel_size: Size of the convolution kernel (must equal stride)
        stride: Stride of the convolution (must equal kernel_size)
        bias: If True, adds a learnable bias
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Tuple[int, int]] = 14,
        stride: Union[int, Tuple[int, int]] = 14,
        bias: bool = True
    ):
        super().__init__()
        
        # Ensure kernel_size and stride are tuples
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        if isinstance(stride, int):
            stride = (stride, stride)
        
        # Verify that kernel_size == stride (required for this workaround)
        assert kernel_size == stride, \
            f"This workaround requires kernel_size == stride, got {kernel_size} != {stride}"
        
        self.kernel_size = kernel_size
        self.stride = stride
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # Create a 1x1 convolution that processes flattened patches
        # Input: [B, in_channels * kH * kW, num_patches_h, num_patches_w]
        # Output: [B, out_channels, num_patches_h, num_patches_w]
        patch_size = in_channels * kernel_size[0] * kernel_size[1]
        self.conv1x1 = nn.Conv2d(patch_size, out_channels, kernel_size=1, bias=bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass using patch extraction
        
        Args:
            x: Input tensor of shape [B, C, H, W]
            
        Returns:
            Output tensor of shape [B, out_channels, H_out, W_out]
            where H_out = (H - kernel_h) / stride_h + 1
                  W_out = (W - kernel_w) / stride_w + 1
        """
        B, C, H, W = x.shape
        kH, kW = self.kernel_size
        sH, sW = self.stride
        
        # Calculate output dimensions
        H_out = (H - kH) // sH + 1
        W_out = (W - kW) // sW + 1
        
        # Extract non-overlapping patches using unfold
        # unfold output: [B, C * kH * kW, num_patches]
        patches = F.unfold(x, kernel_size=self.kernel_size, stride=self.stride)
        
        # Reshape to [B, C * kH * kW, H_out, W_out]
        patches = patches.view(B, C * kH * kW, H_out, W_out)
        
        # Apply 1x1 convolution
        out = self.conv1x1(patches)
        
        return out
    
    def load_from_conv2d(self, conv2d: nn.Conv2d):
        """
        Load weights from a standard Conv2d layer
        
        Args:
            conv2d: Source Conv2d layer with kernel_size=stride
        """
        # Reshape Conv2d weights from [out_ch, in_ch, kH, kW] 
        # to [out_ch, in_ch * kH * kW, 1, 1] for 1x1 conv
        weight = conv2d.weight.data
        out_ch, in_ch, kH, kW = weight.shape
        
        # Flatten spatial dimensions
        weight_reshaped = weight.view(out_ch, in_ch * kH * kW, 1, 1)
        self.conv1x1.weight.data = weight_reshaped
        
        if conv2d.bias is not None:
            self.conv1x1.bias.data = conv2d.bias.data


class Conv2DDecomposed(nn.Module):
    """
    Workaround using decomposed convolutions with smaller strides
    
    Decomposes a Conv2D(kernel=14, stride=14) into multiple smaller
    convolutions that are less likely to trigger the TensorRT bug.
    
    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels
        decomposition: Tuple of (kernel, stride) pairs for decomposition
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        decomposition: Tuple[Tuple[int, int], ...] = ((7, 7), (2, 2)),
        bias: bool = True
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # Build sequential convolutions
        layers = []
        current_channels = in_channels
        
        for i, (kernel, stride) in enumerate(decomposition):
            # Last layer outputs desired channels, others use intermediate size
            if i == len(decomposition) - 1:
                next_channels = out_channels
            else:
                # Use geometric mean for intermediate channels
                next_channels = int((in_channels * out_channels) ** 0.5)
            
            layers.append(nn.Conv2d(
                current_channels,
                next_channels,
                kernel_size=kernel,
                stride=stride,
                bias=bias if i == len(decomposition) - 1 else False
            ))
            
            # Add activation between layers (except last)
            if i < len(decomposition) - 1:
                layers.append(nn.ReLU(inplace=True))
            
            current_channels = next_channels
        
        self.conv_sequence = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_sequence(x)


class Conv2DAdaptive(nn.Module):
    """
    Adaptive Conv2D that automatically selects implementation
    
    Uses standard Conv2D for most cases, but switches to workaround
    when kernel_size=stride=14 is detected.
    
    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels
        kernel_size: Size of the convolution kernel
        stride: Stride of the convolution
        padding: Padding added to input
        bias: If True, adds a learnable bias
        use_workaround: If True, force workaround; if False, auto-detect
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Tuple[int, int]],
        stride: Union[int, Tuple[int, int]] = 1,
        padding: Union[int, Tuple[int, int]] = 0,
        bias: bool = True,
        use_workaround: bool = None
    ):
        super().__init__()
        
        # Normalize to tuples
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        if isinstance(stride, int):
            stride = (stride, stride)
        if isinstance(padding, int):
            padding = (padding, padding)
        
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        
        # Auto-detect if workaround is needed
        if use_workaround is None:
            # Use workaround for kernel_size=stride=14 with no padding
            use_workaround = (
                kernel_size == (14, 14) and 
                stride == (14, 14) and 
                padding == (0, 0)
            )
        
        if use_workaround:
            print(f"Using Conv2DPatchExtraction workaround for kernel={kernel_size}, stride={stride}")
            self.conv = Conv2DPatchExtraction(
                in_channels, out_channels, kernel_size, stride, bias
            )
        else:
            self.conv = nn.Conv2d(
                in_channels, out_channels, kernel_size, stride, padding, bias=bias
            )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


def replace_conv2d_in_model(model: nn.Module, verbose: bool = True) -> nn.Module:
    """
    Recursively replace problematic Conv2D layers in a model
    
    Args:
        model: PyTorch model to modify
        verbose: If True, print replacement information
        
    Returns:
        Modified model with workarounds applied
    """
    for name, module in model.named_children():
        if isinstance(module, nn.Conv2d):
            # Check if this Conv2D needs workaround
            kernel_size = module.kernel_size
            stride = module.stride
            padding = module.padding
            
            # Detect problematic configuration
            if (kernel_size == (14, 14) and 
                stride == (14, 14) and 
                padding == (0, 0)):
                
                if verbose:
                    print(f"Replacing {name}: Conv2d(kernel={kernel_size}, stride={stride})")
                
                # Create workaround layer
                new_conv = Conv2DPatchExtraction(
                    module.in_channels,
                    module.out_channels,
                    kernel_size=kernel_size[0],
                    stride=stride[0],
                    bias=module.bias is not None
                )
                
                # Copy weights
                new_conv.load_from_conv2d(module)
                
                # Replace in model
                setattr(model, name, new_conv)
        else:
            # Recursively process child modules
            replace_conv2d_in_model(module, verbose)
    
    return model


# Example usage
if __name__ == "__main__":
    print("Conv2D Workaround for TensorRT Issue #4678")
    print("=" * 60)
    
    # Test configuration
    batch_size = 1
    in_channels = 3
    out_channels = 1024
    input_size = 1008
    kernel_size = 14
    stride = 14
    
    # Create test input
    x = torch.randn(batch_size, in_channels, input_size, input_size)
    
    print(f"\nTest Configuration:")
    print(f"  Input shape: {x.shape}")
    print(f"  Kernel size: {kernel_size}x{kernel_size}")
    print(f"  Stride: {stride}x{stride}")
    print(f"  Output channels: {out_channels}")
    
    # Test 1: Standard Conv2D
    print("\n1. Standard Conv2D:")
    conv_standard = nn.Conv2d(in_channels, out_channels, kernel_size, stride)
    with torch.no_grad():
        out_standard = conv_standard(x)
    print(f"   Output shape: {out_standard.shape}")
    
    # Test 2: Patch Extraction Workaround
    print("\n2. Patch Extraction Workaround:")
    conv_patch = Conv2DPatchExtraction(in_channels, out_channels, kernel_size, stride)
    conv_patch.load_from_conv2d(conv_standard)
    with torch.no_grad():
        out_patch = conv_patch(x)
    print(f"   Output shape: {out_patch.shape}")
    
    # Verify equivalence
    diff = (out_standard - out_patch).abs().max().item()
    print(f"   Max difference: {diff:.2e}")
    print(f"   Equivalent: {diff < 1e-5}")
    
    # Test 3: Decomposed Workaround
    print("\n3. Decomposed Workaround:")
    conv_decomposed = Conv2DDecomposed(in_channels, out_channels)
    with torch.no_grad():
        out_decomposed = conv_decomposed(x)
    print(f"   Output shape: {out_decomposed.shape}")
    
    # Test 4: Adaptive Conv2D
    print("\n4. Adaptive Conv2D (auto-detects workaround):")
    conv_adaptive = Conv2DAdaptive(in_channels, out_channels, kernel_size, stride)
    with torch.no_grad():
        out_adaptive = conv_adaptive(x)
    print(f"   Output shape: {out_adaptive.shape}")
    
    print("\n" + "=" * 60)
    print("All tests completed successfully!")
