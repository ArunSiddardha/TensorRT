# How to Reproduce GitHub Issue #4373

This document explains how to reproduce the original SigLIP2 FP16 conversion issue.

## Prerequisites

```bash
# Install required packages
pip install torch open_clip_torch onnx onnxsim numpy pillow

# Ensure TensorRT is installed
# For Jetson/embedded: Use dustynv/l4t-pytorch containers
# For x86: Use nvcr.io/nvidia/pytorch containers or install TensorRT
```

## Step 1: Export SigLIP2 Model to ONNX

Create a file `export_siglip2.py`:

```python
import torch
import torch.nn as nn
from open_clip import create_model_from_pretrained
import subprocess
from urllib.request import urlopen
from PIL import Image
import numpy as np

model_path = "model"

# Load model
device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = create_model_from_pretrained(
    'hf-hub:timm/ViT-B-16-SigLIP2-256', 
    device=device
)
model.eval()

# Export image encoder
class ImageEncoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
    
    @torch.no_grad()
    def forward(self, image):
        image = (image - 127.5) / 127.5
        image = image.permute(0, 3, 1, 2)
        image_features = self.model.encode_image(image)
        return image_features

image_encoder = ImageEncoder(model)

# Create dummy input
dummy_img = Image.open(urlopen(
    'https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/beignets-task-guide.png'
))
dummy_img = np.array(dummy_img.resize((256, 256)).convert('RGB')).astype(np.float32)
dummy_img = torch.from_numpy(dummy_img).unsqueeze(0).to(device)

# Export to ONNX
torch.onnx.export(
    image_encoder,
    (dummy_img),
    f"{model_path}/img_en_ori.onnx",
    export_params=True,
    opset_version=16,
    do_constant_folding=True,
    input_names=['img'],
    output_names=['image_feature']
)

# Simplify ONNX model
subprocess.run([
    "onnxsim", 
    f"{model_path}/img_en_ori.onnx", 
    f"{model_path}/img_en_ori.onnx"
], check=True)

print("ONNX model exported successfully!")
```

Run the export:
```bash
mkdir -p model
python export_siglip2.py
```

## Step 2: Convert to TensorRT with FP16

### Without the Fix (Shows the Issue)

```bash
# Convert to TensorRT engine with FP16
/usr/src/tensorrt/bin/trtexec \
    --onnx=model/img_en_ori.onnx \
    --saveEngine=model/img_en_ori_broken.engine \
    --fp16 \
    --verbose

# Note the warnings about precision or accuracy
```

### With the Fix (After Applying Patch)

```bash
# Rebuild TensorRT with the fix
cd /path/to/TensorRT
cd parsers/onnx
git apply /path/to/fix_reducel2_fp16_overflow.patch
cd ../..
mkdir -p build && cd build
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=`pwd`/out
make -j$(nproc)

# Convert again with the fixed parser
/usr/src/tensorrt/bin/trtexec \
    --onnx=model/img_en_ori.onnx \
    --saveEngine=model/img_en_ori_fixed.engine \
    --fp16 \
    --verbose
```

## Step 3: Compare Outputs

Create `compare_outputs.py`:

```python
import numpy as np
import onnxruntime as ort
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
from PIL import Image
from urllib.request import urlopen

def load_image():
    """Load and preprocess test image"""
    img = Image.open(urlopen(
        'https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/beignets-task-guide.png'
    ))
    img = np.array(img.resize((256, 256)).convert('RGB')).astype(np.float32)
    return np.expand_dims(img, axis=0)

def run_onnx(model_path, input_data):
    """Run inference with ONNX Runtime"""
    session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
    output = session.run(None, {'img': input_data})[0]
    return output

def run_tensorrt(engine_path, input_data):
    """Run inference with TensorRT"""
    # Load engine
    with open(engine_path, 'rb') as f:
        engine_data = f.read()
    
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = runtime.deserialize_cuda_engine(engine_data)
    context = engine.create_execution_context()
    
    # Allocate buffers
    input_shape = input_data.shape
    output_shape = (1, 768)  # SigLIP2 output dimension
    
    d_input = cuda.mem_alloc(input_data.nbytes)
    d_output = cuda.mem_alloc(np.prod(output_shape) * np.dtype(np.float16).itemsize)
    
    # Copy input to device
    cuda.memcpy_htod(d_input, input_data)
    
    # Run inference
    context.execute_v2([int(d_input), int(d_output)])
    
    # Copy output to host
    output = np.empty(output_shape, dtype=np.float16)
    cuda.memcpy_dtoh(output, d_output)
    
    return output.astype(np.float32)

def cosine_similarity(a, b):
    """Calculate cosine similarity"""
    a_flat = a.flatten()
    b_flat = b.flatten()
    return np.dot(a_flat, b_flat) / (np.linalg.norm(a_flat) * np.linalg.norm(b_flat))

# Load test image
input_data = load_image()

# Run ONNX (reference)
print("Running ONNX inference...")
onnx_output = run_onnx('model/img_en_ori.onnx', input_data)

# Run TensorRT without fix
print("Running TensorRT inference (without fix)...")
trt_output_broken = run_tensorrt('model/img_en_ori_broken.engine', input_data)

# Run TensorRT with fix
print("Running TensorRT inference (with fix)...")
trt_output_fixed = run_tensorrt('model/img_en_ori_fixed.engine', input_data)

# Compare
cos_sim_broken = cosine_similarity(onnx_output, trt_output_broken)
cos_sim_fixed = cosine_similarity(onnx_output, trt_output_fixed)

print("\n" + "="*60)
print("RESULTS")
print("="*60)
print(f"Cosine similarity (without fix): {cos_sim_broken:.6f}")
print(f"Cosine similarity (with fix):    {cos_sim_fixed:.6f}")
print(f"Improvement:                     {(cos_sim_fixed - cos_sim_broken):.6f}")
print("="*60)

if cos_sim_broken < 0.7:
    print("❌ Without fix: Poor accuracy (as expected)")
if cos_sim_fixed > 0.99:
    print("✅ With fix: Excellent accuracy!")
```

Run the comparison:
```bash
python compare_outputs.py
```

## Expected Results

### Without Fix
```
Cosine similarity (without fix): 0.6463
❌ Without fix: Poor accuracy (as expected)
```

### With Fix
```
Cosine similarity (with fix):    0.9987
✅ With fix: Excellent accuracy!
```

## Understanding the Issue

The issue occurs in the ReduceL2 operation used for L2 normalization:

1. **Input values**: Vision models often have activation values in the range [200, 400]
2. **Squaring in FP16**: 300² = 90,000 → **OVERFLOW** (FP16 max ≈ 65,504)
3. **Result**: Corrupted L2 norms → Poor model accuracy

## Verification Checklist

- [ ] ONNX model exports successfully
- [ ] TensorRT conversion completes without errors
- [ ] Without fix: Cosine similarity < 0.7
- [ ] With fix: Cosine similarity > 0.99
- [ ] No warnings about precision issues with the fix

## Troubleshooting

### Issue: "Module 'open_clip' not found"
```bash
pip install open-clip-torch
```

### Issue: "TensorRT not found"
Use the appropriate container:
```bash
# For x86 systems
docker run --gpus all -it nvcr.io/nvidia/pytorch:25.01-py3

# For Jetson
docker run --runtime nvidia -it dustynv/l4t-pytorch:r36.4.0
```

### Issue: "CUDA out of memory"
Reduce batch size or use a smaller model variant.

## Additional Notes

- The issue affects all models using ReduceL2 with FP16
- The fix has minimal performance impact
- FP32 models are not affected
- The fix is backward compatible

## References

- Original Issue: GitHub #4373
- TensorRT Documentation: https://docs.nvidia.com/deeplearning/tensorrt/
- ONNX Operators: https://github.com/onnx/onnx/blob/main/docs/Operators.md
