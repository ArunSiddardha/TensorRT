#!/usr/bin/env python3
"""
Workaround for GitHub Issue #4678: Conv2D with kernel_size=stride=[14,14]

This script demonstrates a workaround by using alternative implementations
when stride equals kernel size (non-overlapping convolution).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Conv2DWorkaround(nn.Module):
    """
    Workaround for Conv2D when kernel_size == stride (non-overlapping patches).
    
    This implementation uses unfold + linear transformation which is mathematically
    equivalent but may avoid the TensorRT bug.
    """
    
    def __init__(self, in_channels, out_channels, kernel_size, stride=None, padding=0, bias=True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        if isinstance(kernel_size, int):
            self.kernel_size = (kernel_size, kernel_size)
        else:
            self.kernel_size = kernel_size
            
        if stride is None:
            self.stride = self.kernel_size
        elif isinstance(stride, int):
            self.stride = (stride, stride)
        else:
            self.stride = stride
            
        if isinstance(padding, int):
            self.padding = (padding, padding)
        else:
            self.padding = padding
        
        # Check if this is a non-overlapping convolution
        self.is_non_overlapping = (self.stride == self.kernel_size and 
                                   self.padding == (0, 0))
        
        if self.is_non_overlapping:
            # Use linear layer for non-overlapping case
            patch_size = self.kernel_size[0] * self.kernel_size[1] * in_channels
            self.linear = nn.Linear(patch_size, out_channels, bias=bias)
        else:
            # Use standard conv2d
            self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, 
                                 stride, padding, bias=bias)
    
    def forward(self, x):
        if self.is_non_overlapping:
            # Use unfold + linear for non-overlapping convolution
            # This avoids the TensorRT bug
            B, C, H, W = x.shape
            
            # Extract non-overlapping patches
            # unfold(dimension, size, step)
            patches = F.unfold(x, kernel_size=self.kernel_size, stride=self.stride)
            # patches shape: [B, C*kH*kW, num_patches]
            
            # Transpose for linear layer
            patches = patches.transpose(1, 2)  # [B, num_patches, C*kH*kW]
            
            # Apply linear transformation
            output = self.linear(patches)  # [B, num_patches, out_channels]
            
            # Reshape to spatial dimensions
            output = output.transpose(1, 2)  # [B, out_channels, num_patches]
            
            # Calculate output spatial dimensions
            out_h = (H - self.kernel_size[0]) // self.stride[0] + 1
            out_w = (W - self.kernel_size[1]) // self.stride[1] + 1
            
            output = output.view(B, self.out_channels, out_h, out_w)
            
            return output
        else:
            return self.conv(x)
    
    def load_from_conv2d(self, conv2d_layer):
        """Load weights from a standard Conv2D layer"""
        if self.is_non_overlapping:
            # Reshape conv weights to linear weights
            # Conv weight shape: [out_channels, in_channels, kH, kW]
            # Linear weight shape: [out_channels, in_channels*kH*kW]
            conv_weight = conv2d_layer.weight.data
            linear_weight = conv_weight.view(self.out_channels, -1)
            self.linear.weight.data = linear_weight
            
            if conv2d_layer.bias is not None:
                self.linear.bias.data = conv2d_layer.bias.data
        else:
            self.conv.load_state_dict(conv2d_layer.state_dict())


def test_workaround():
    """Test that the workaround produces the same results as standard Conv2D"""
    
    # Test configuration
    batch_size = 1
    in_channels = 3
    out_channels = 1024
    kernel_size = 14
    stride = 14
    input_size = 1008
    
    # Create input
    x = torch.randn(batch_size, in_channels, input_size, input_size)
    
    # Standard Conv2D
    conv_standard = nn.Conv2d(in_channels, out_channels, kernel_size, stride)
    
    # Workaround Conv2D
    conv_workaround = Conv2DWorkaround(in_channels, out_channels, kernel_size, stride)
    conv_workaround.load_from_conv2d(conv_standard)
    
    # Forward pass
    with torch.no_grad():
        output_standard = conv_standard(x)
        output_workaround = conv_workaround(x)
    
    # Compare results
    max_diff = (output_standard - output_workaround).abs().max().item()
    mean_diff = (output_standard - output_workaround).abs().mean().item()
    
    print(f"Standard Conv2D output shape: {output_standard.shape}")
    print(f"Workaround Conv2D output shape: {output_workaround.shape}")
    print(f"Max difference: {max_diff:.10f}")
    print(f"Mean difference: {mean_diff:.10f}")
    
    # Check if results match
    if max_diff < 1e-5:
        print("✓ Workaround produces identical results!")
        return True
    else:
        print("✗ Workaround produces different results")
        return False


def export_workaround_to_onnx():
    """Export the workaround model to ONNX"""
    
    # Create model
    model = Conv2DWorkaround(3, 1024, 14, 14)
    model.eval()
    
    # Create dummy input
    dummy_input = torch.randn(1, 3, 1008, 1008)
    
    # Export to ONNX
    torch.onnx.export(
        model,
        dummy_input,
        "conv_workaround.onnx",
        input_names=['image'],
        output_names=['output'],
        opset_version=13
    )
    
    print("Exported workaround model to conv_workaround.onnx")


if __name__ == "__main__":
    print("Testing Conv2D Workaround for Issue #4678")
    print("=" * 60)
    
    # Test the workaround
    success = test_workaround()
    
    if success:
        print("\n" + "=" * 60)
        print("Exporting workaround model to ONNX...")
        export_workaround_to_onnx()
        print("\nYou can now use conv_workaround.onnx with TensorRT")
        print("This should avoid the accuracy issue with kernel_size=stride=[14,14]")
