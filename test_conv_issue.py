#!/usr/bin/env python3
"""
Test script to reproduce GitHub Issue #4678:
TensorRT result is incorrect when Conv2D kernel_size and stride are both [14, 14]
"""

import os
import sys
import torch
import numpy as np

def download_test_image():
    """Download the test image from GitHub"""
    import urllib.request
    url = "https://github.com/user-attachments/assets/18dd13ae-c030-42f4-86f7-1ae4e1cfe422"
    try:
        urllib.request.urlretrieve(url, "test_image.jpg")
        print("Downloaded test_image.jpg")
        return True
    except Exception as e:
        print(f"Failed to download test image: {e}")
        # Create a dummy image for testing
        from PIL import Image
        img = Image.new('RGB', (1008, 1008), color='red')
        img.save('test_image.jpg')
        print("Created dummy test_image.jpg")
        return True

def test_conv2d_issue():
    """Reproduce the Conv2D issue with kernel_size and stride [14, 14]"""
    
    try:
        import onnxruntime
        import tensorrt as trt
        from PIL import Image
        from torchvision.transforms import v2
    except ImportError as e:
        print(f"Missing required package: {e}")
        print("Please install: pip install onnxruntime tensorrt pillow torchvision")
        return False
    
    # Download or create test image
    if not os.path.exists('test_image.jpg'):
        download_test_image()
    
    # Load and preprocess image
    image = Image.open('test_image.jpg')
    width, height = image.size
    print(f"Image size: {width}x{height}")
    
    image = v2.functional.to_image(image)
    transform = v2.Compose([
        v2.ToDtype(torch.uint8, scale=True),
        v2.Resize(size=(1008, 1008)),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    image = transform(image).unsqueeze(0).to('cuda').to(torch.float32)
    print(f"Preprocessed image shape: {image.shape}")
    
    # Create Conv2D model with kernel_size and stride [14, 14]
    model = torch.nn.Sequential(
        torch.nn.Conv2d(3, 1024, kernel_size=(14, 14), stride=(14, 14))
    ).to('cuda').eval()
    print("Created Conv2D model with kernel_size=(14, 14), stride=(14, 14)")
    
    # Export to ONNX
    torch.onnx.export(
        model, image, "conv.onnx",
        input_names=['image'],
        output_names=['output']
    )
    print("Exported model to conv.onnx")
    
    # Build TensorRT engine
    print("Building TensorRT engine...")
    os.system("trtexec --onnx=conv.onnx --saveEngine=conv.engine")
    
    if not os.path.exists('conv.engine'):
        print("ERROR: Failed to create TensorRT engine")
        return False
    
    # Run TensorRT inference
    print("Running TensorRT inference...")
    with open('conv.engine', "rb") as f, trt.Runtime(trt.Logger()) as runtime:
        engine = runtime.deserialize_cuda_engine(f.read())
        context = engine.create_execution_context()
    
    trt_input = [image.clone()]
    trt_output = [torch.empty(1, 1024, 72, 72, dtype=torch.float32, device='cuda')]
    bindings = [v.data_ptr() for v in (trt_input + trt_output)]
    context.execute_v2(bindings=bindings)
    
    # Run ONNX Runtime inference
    print("Running ONNX Runtime inference...")
    sess = onnxruntime.InferenceSession('conv.onnx', providers=["CUDAExecutionProvider"])
    onnx_output = sess.run(['output'], {'image': image.clone().cpu().numpy()})
    
    # Compare results
    trt_output_tensor = trt_output[0]
    onnx_output_tensor = torch.from_numpy(onnx_output[0]).to(trt_output_tensor)
    
    assert trt_output_tensor.shape == onnx_output_tensor.shape, \
        f"Shape mismatch: TRT {trt_output_tensor.shape} vs ONNX {onnx_output_tensor.shape}"
    
    max_diff = (trt_output_tensor - onnx_output_tensor).abs().max()
    mean_diff = (trt_output_tensor - onnx_output_tensor).abs().mean()
    
    print(f"\n{'='*60}")
    print(f"Results:")
    print(f"  Max Diff:  {max_diff.item():.6f}")
    print(f"  Mean Diff: {mean_diff.item():.6f}")
    print(f"  TRT output range:  [{trt_output_tensor.min().item():.6f}, {trt_output_tensor.max().item():.6f}]")
    print(f"  ONNX output range: [{onnx_output_tensor.min().item():.6f}, {onnx_output_tensor.max().item():.6f}]")
    print(f"{'='*60}\n")
    
    # Check if the difference is significant
    if max_diff > 0.1:
        print(f"⚠️  ISSUE CONFIRMED: Max difference {max_diff.item():.6f} exceeds threshold 0.1")
        return False
    else:
        print(f"✓ PASS: Max difference {max_diff.item():.6f} is within acceptable range")
        return True

if __name__ == "__main__":
    success = test_conv2d_issue()
    sys.exit(0 if success else 1)
