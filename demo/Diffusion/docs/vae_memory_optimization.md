# VAE Memory Optimization for TensorRT

## Issue #3749: VAE Model Memory Usage

### Problem Description

When compiling the VAE (Variational Autoencoder) model of Stable Diffusion XL (SDXL) with TensorRT, users experienced excessive GPU memory allocation. Despite the compiled VAE engine file being only ~98MB, the `device_memory_size` reported 12GB of required VRAM, making it impossible to load the model on GPUs with limited memory (e.g., RTX 4080 with 16GB).

### Root Cause

TensorRT's builder was allocating an overly conservative workspace memory pool for the VAE model during engine compilation. The `device_memory_size` represents the workspace memory needed during inference, which is separate from the engine file size. Without explicit memory pool limits, TensorRT may allocate significantly more memory than necessary.

### Solution

We've implemented a memory pool limit feature that allows users to constrain the workspace memory allocation during TensorRT engine building. This optimization is particularly beneficial for VAE models, which typically don't require large workspace memory.

## Implementation Details

### 1. Engine Build Memory Pool Limit

The `Engine.build()` method in `demo_diffusion/engine.py` now supports a `memory_pool_limit` parameter:

```python
engine.build(
    onnx_path,
    # ... other parameters ...
    memory_pool_limit="1G",  # Limit workspace memory to 1GB
)
```

This parameter is passed to the TensorRT builder via polygraphy's `--pool-limit workspace:<size>` flag.

### 2. VAE Model Default Configuration

All VAE model classes now include a default `memory_pool_limit` attribute set to `"1G"` (1 gigabyte):

- `VAEModel` (decoder)
- `VAEEncoderModel` (encoder)
- `SD3_VAEDecoderModel`
- `SD3_VAEEncoderModel`
- `AutoencoderKLWanModel`
- `AutoencoderKLWanEncoderModel`

This default value is sufficient for most VAE models and significantly reduces memory requirements compared to the unconstrained allocation.

### 3. Pipeline Integration

The pipeline build methods automatically detect and use the `memory_pool_limit` attribute from model objects:

```python
memory_pool_limit = getattr(obj, 'memory_pool_limit', None)
engine.build(
    # ... other parameters ...
    memory_pool_limit=memory_pool_limit,
)
```

## Usage

### Default Behavior (Recommended)

By default, VAE models will now use a 1GB memory pool limit automatically. No code changes are required:

```bash
# Build SDXL pipeline with optimized VAE memory usage
python3 demo_txt2img_xl.py "a beautiful landscape" \
    --version=xl-1.0 \
    --onnx-dir onnx-sdxl \
    --engine-dir engine-sdxl
```

### Custom Memory Pool Limit

If you need to customize the memory pool limit for VAE models, you can pass the `vae_memory_pool_limit` parameter when initializing the model:

```python
from demo_diffusion.model import VAEModel

vae = VAEModel(
    version="xl-1.0",
    pipeline=pipeline_type,
    device="cuda",
    hf_token=hf_token,
    verbose=True,
    framework_model_dir="pytorch_model",
    fp16=True,
    vae_memory_pool_limit="512M",  # Use 512MB instead of default 1GB
)
```

### Disabling Memory Pool Limit

To disable the memory pool limit and use TensorRT's default behavior:

```python
vae = VAEModel(
    # ... other parameters ...
    vae_memory_pool_limit=None,  # No memory pool limit
)
```

## Memory Pool Limit Format

The memory pool limit accepts the following formats:
- `"512M"` - 512 megabytes
- `"1G"` - 1 gigabyte
- `"2G"` - 2 gigabytes
- `"1073741824"` - Bytes (1GB)

## Benefits

1. **Reduced VRAM Usage**: VAE models now require significantly less GPU memory during inference
2. **Better GPU Utilization**: More memory available for other models in the pipeline
3. **Compatibility**: Enables running SDXL and other pipelines on GPUs with limited VRAM
4. **No Performance Impact**: The memory pool limit doesn't affect inference speed or quality

## Expected Results

### Before Optimization
- VAE engine file size: ~98MB
- VAE device_memory_size: ~12GB
- Total VRAM required: Unable to fit on 16GB GPU

### After Optimization
- VAE engine file size: ~98MB
- VAE device_memory_size: ~1GB (or less)
- Total VRAM required: Fits comfortably on 16GB GPU with room for other models

## Troubleshooting

### If you encounter "out of memory" errors during VAE inference:

1. **Increase the memory pool limit**:
   ```python
   vae_memory_pool_limit="2G"  # Try 2GB instead of 1GB
   ```

2. **Check other models**: Ensure other models in the pipeline aren't consuming excessive memory

3. **Use low VRAM mode**: Enable the `--low-vram` flag to load/unload models dynamically

### If VAE inference fails or produces incorrect results:

1. **Increase the memory pool limit**: Some complex VAE architectures may need more workspace memory
2. **Remove the limit**: Set `vae_memory_pool_limit=None` to use TensorRT's default allocation
3. **Check TensorRT version**: Ensure you're using TensorRT 9.2 or later

## Technical Notes

- The memory pool limit only affects the workspace memory allocation during inference
- The engine file size remains unchanged
- This optimization is applied during engine building, not during inference
- The limit is enforced by TensorRT's builder and may be adjusted slightly based on model requirements

## Related Issues

- GitHub Issue #3749: VAE model of SDXL requires 12GB of GPU memory after TensorRT compilation

## References

- [TensorRT Memory Management](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#memory-management)
- [Polygraphy Pool Limit Documentation](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#polygraphy)
