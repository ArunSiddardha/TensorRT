# Integration Guide: Conv2D Workaround for Issue #4678

## Overview

This guide helps you integrate the Conv2D workaround into your existing projects to fix TensorRT accuracy issues with `kernel_size=stride=[14,14]`.

## Quick Integration (5 minutes)

### Step 1: Copy the Workaround File

Copy `conv_workaround.py` to your project directory:

```bash
cp conv_workaround.py /path/to/your/project/
```

### Step 2: Import and Apply

Add these lines to your model loading code:

```python
from conv_workaround import replace_conv2d_in_model

# After loading your model
model = load_your_model()  # Your existing code
model = replace_conv2d_in_model(model, verbose=True)  # Add this line
```

### Step 3: Test

Run your existing inference pipeline. The workaround is transparent and requires no other changes.

## Detailed Integration Scenarios

### Scenario 1: Training a New Model

If you're training a model from scratch:

```python
import torch.nn as nn
from conv_workaround import Conv2DPatchExtraction

class YourModel(nn.Module):
    def __init__(self):
        super().__init__()
        # Use workaround from the start
        self.patch_embed = Conv2DPatchExtraction(
            in_channels=3,
            out_channels=768,
            kernel_size=14,
            stride=14
        )
        # ... rest of your model
    
    def forward(self, x):
        x = self.patch_embed(x)
        # ... rest of forward pass
        return x

# Train normally
model = YourModel()
# Training code...
```

### Scenario 2: Converting Existing Pretrained Model

If you have a pretrained model with problematic Conv2D layers:

```python
import torch
from conv_workaround import replace_conv2d_in_model

# Load pretrained model
model = torch.load('pretrained_model.pth')
# or
# model = YourModel()
# model.load_state_dict(torch.load('weights.pth'))

# Fix problematic layers (weights are preserved)
model = replace_conv2d_in_model(model, verbose=True)

# Save fixed model
torch.save(model.state_dict(), 'fixed_model.pth')

# Or export to ONNX
dummy_input = torch.randn(1, 3, 224, 224)
torch.onnx.export(model, dummy_input, 'fixed_model.onnx')
```

### Scenario 3: Hugging Face Transformers

For models from Hugging Face (e.g., ViT):

```python
from transformers import ViTModel, ViTConfig
from conv_workaround import replace_conv2d_in_model
import torch

# Load pretrained ViT
model = ViTModel.from_pretrained('google/vit-base-patch14-224')

# Apply workaround
model = replace_conv2d_in_model(model, verbose=True)

# Export to ONNX
model.eval()
dummy_input = torch.randn(1, 3, 224, 224)
torch.onnx.export(
    model,
    dummy_input,
    'vit_fixed.onnx',
    input_names=['pixel_values'],
    output_names=['last_hidden_state'],
    dynamic_axes={
        'pixel_values': {0: 'batch'},
        'last_hidden_state': {0: 'batch'}
    }
)

# Build TensorRT engine
# trtexec --onnx=vit_fixed.onnx --saveEngine=vit_fixed.engine --fp16
```

### Scenario 4: Custom Vision Transformer

For custom ViT implementations:

```python
import torch.nn as nn
from conv_workaround import Conv2DPatchExtraction

class VisionTransformer(nn.Module):
    def __init__(self, img_size=224, patch_size=14, in_chans=3, 
                 embed_dim=768, depth=12, num_heads=12):
        super().__init__()
        
        # Replace standard patch embedding
        # OLD: self.patch_embed = nn.Conv2d(in_chans, embed_dim, patch_size, patch_size)
        # NEW:
        self.patch_embed = Conv2DPatchExtraction(
            in_chans, embed_dim, 
            kernel_size=patch_size, 
            stride=patch_size
        )
        
        # Rest of ViT architecture
        self.pos_embed = nn.Parameter(torch.zeros(1, (img_size // patch_size) ** 2, embed_dim))
        self.transformer = nn.TransformerEncoder(...)
        # ...
    
    def forward(self, x):
        # Patch embedding
        x = self.patch_embed(x)  # [B, embed_dim, H', W']
        
        # Flatten patches
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)  # [B, num_patches, embed_dim]
        
        # Add positional embedding
        x = x + self.pos_embed
        
        # Transformer
        x = self.transformer(x)
        return x
```

### Scenario 5: ONNX Model Post-Processing

If you already have an ONNX model with the issue:

```python
import onnx
from onnx import numpy_helper
import torch
from conv_workaround import Conv2DPatchExtraction

# This is more complex and requires ONNX graph manipulation
# Recommended approach: Fix in PyTorch before ONNX export

# Load ONNX model
model = onnx.load('model_with_issue.onnx')

# Option 1: Convert back to PyTorch, fix, re-export
# (Requires onnx2pytorch or similar)

# Option 2: Manually edit ONNX graph
# (Complex, not recommended)

# RECOMMENDED: Fix in PyTorch before ONNX export
```

## TensorRT Deployment Pipeline

### Complete Pipeline with Workaround

```python
import torch
import torch.onnx
from conv_workaround import replace_conv2d_in_model
import subprocess

# 1. Load and fix model
model = YourModel()
model.load_state_dict(torch.load('weights.pth'))
model = replace_conv2d_in_model(model, verbose=True)
model.eval()

# 2. Export to ONNX
dummy_input = torch.randn(1, 3, 1008, 1008)
torch.onnx.export(
    model,
    dummy_input,
    'model_fixed.onnx',
    input_names=['input'],
    output_names=['output'],
    dynamic_axes={'input': {0: 'batch'}, 'output': {0: 'batch'}},
    opset_version=13
)

# 3. Verify ONNX model
import onnx
onnx_model = onnx.load('model_fixed.onnx')
onnx.checker.check_model(onnx_model)
print("ONNX model is valid")

# 4. Build TensorRT engine
subprocess.run([
    'trtexec',
    '--onnx=model_fixed.onnx',
    '--saveEngine=model_fixed.engine',
    '--fp16',  # Optional: use FP16 for speed
    '--workspace=4096',  # 4GB workspace
    '--verbose'
])

# 5. Test accuracy
import tensorrt as trt
import numpy as np

# Load engine
with open('model_fixed.engine', 'rb') as f:
    engine_data = f.read()

runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
engine = runtime.deserialize_cuda_engine(engine_data)
context = engine.create_execution_context()

# Run inference and compare with PyTorch
# (Add your inference code here)
```

## Validation Checklist

After integration, verify:

- [ ] Model loads without errors
- [ ] Output shapes are correct
- [ ] Accuracy is improved (compare with ONNX Runtime)
- [ ] Performance is acceptable
- [ ] ONNX export succeeds
- [ ] TensorRT engine builds successfully
- [ ] TensorRT inference produces correct results

## Common Integration Issues

### Issue 1: "Module not found: conv_workaround"

**Solution**: Ensure `conv_workaround.py` is in your Python path:

```python
import sys
sys.path.append('/path/to/workaround/directory')
from conv_workaround import replace_conv2d_in_model
```

### Issue 2: "Weights not loading correctly"

**Solution**: Use the `load_from_conv2d` method:

```python
# After creating workaround layer
workaround_conv = Conv2DPatchExtraction(3, 768, 14, 14)
workaround_conv.load_from_conv2d(original_conv)
```

### Issue 3: "Output shape mismatch"

**Solution**: Verify input size is compatible:

```python
# For kernel=14, stride=14, input size must be >= 14
# Output size = (input_size - 14) / 14 + 1
# Example: 1008 -> 72, 224 -> 16, 448 -> 32
```

### Issue 4: "ONNX export fails"

**Solution**: Ensure you're using a compatible opset version:

```python
torch.onnx.export(
    model, dummy_input, 'model.onnx',
    opset_version=13,  # Use 11, 12, or 13
    do_constant_folding=True
)
```

### Issue 5: "TensorRT build fails"

**Solution**: Check TensorRT version and ONNX compatibility:

```bash
# Verify ONNX model
python -m onnxruntime.tools.check_onnx_model model.onnx

# Try with verbose output
trtexec --onnx=model.onnx --verbose --saveEngine=model.engine
```

## Performance Optimization Tips

### 1. Use FP16 Precision

```bash
trtexec --onnx=model.onnx --fp16 --saveEngine=model_fp16.engine
```

### 2. Optimize Workspace Size

```bash
trtexec --onnx=model.onnx --workspace=8192 --saveEngine=model.engine
```

### 3. Enable Tactic Selection

```bash
trtexec --onnx=model.onnx --tacticSources=+CUDNN,+CUBLAS --saveEngine=model.engine
```

### 4. Profile and Optimize

```python
# Add profiling
import torch.profiler

with torch.profiler.profile(
    activities=[
        torch.profiler.ProfilerActivity.CPU,
        torch.profiler.ProfilerActivity.CUDA,
    ]
) as prof:
    output = model(input)

print(prof.key_averages().table(sort_by="cuda_time_total"))
```

## Testing Your Integration

### Basic Accuracy Test

```python
import torch
import numpy as np

# Load models
model_original = load_original_model()
model_fixed = load_fixed_model()

# Test input
test_input = torch.randn(1, 3, 1008, 1008)

# Compare outputs
with torch.no_grad():
    out_original = model_original(test_input)
    out_fixed = model_fixed(test_input)

# Check difference
diff = (out_original - out_fixed).abs().max().item()
print(f"Max difference: {diff}")

# Should be very small (< 1e-5)
assert diff < 1e-5, f"Outputs differ by {diff}"
```

### TensorRT Accuracy Test

```python
import torch
import onnxruntime
import tensorrt as trt
import numpy as np

# 1. PyTorch inference
model = load_fixed_model()
model.eval()
test_input = torch.randn(1, 3, 1008, 1008)
with torch.no_grad():
    pytorch_output = model(test_input).cpu().numpy()

# 2. ONNX Runtime inference
sess = onnxruntime.InferenceSession('model_fixed.onnx')
onnx_output = sess.run(['output'], {'input': test_input.numpy()})[0]

# 3. TensorRT inference
with open('model_fixed.engine', 'rb') as f:
    engine = trt.Runtime(trt.Logger()).deserialize_cuda_engine(f.read())
context = engine.create_execution_context()
# (Add TensorRT inference code)

# Compare
print(f"PyTorch vs ONNX: {np.abs(pytorch_output - onnx_output).max()}")
print(f"PyTorch vs TensorRT: {np.abs(pytorch_output - trt_output).max()}")
```

## Support and Resources

- **Documentation**: See `ISSUE_4678_FIX_README.md`
- **Technical Analysis**: See `ISSUE_4678_ANALYSIS.md`
- **Test Suite**: Run `test_workaround.py`
- **GitHub Issue**: https://github.com/NVIDIA/TensorRT/issues/4678

## Next Steps

1. ✅ Integrate workaround into your project
2. ✅ Test accuracy improvement
3. ✅ Validate TensorRT deployment
4. ✅ Monitor for official TensorRT fix
5. ✅ Share your experience with the community

---

**Last Updated**: January 5, 2026  
**Compatibility**: TensorRT 10.x, PyTorch 1.x/2.x, ONNX opset 11-13
