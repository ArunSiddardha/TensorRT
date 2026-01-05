# NHWC Layout Examples for TensorRT on Blackwell GPUs

This directory contains example code demonstrating how to force NHWC (channels-last) layout for convolutions in mixed CNN-Transformer networks on TensorRT 10.10 for Blackwell GPUs.

## Files

- `nhwc_example.cpp` - C++ implementation
- `nhwc_example.py` - Python implementation
- `../NHWC_LAYOUT_GUIDE.md` - Comprehensive guide

## Problem

When building mixed CNN-Transformer models on Blackwell GPUs, TensorRT may default CNN layers (Backbone, BiFPN) to NCHW format while Transformer and 3D Deconvolution layers use NHWC. This creates "Reformat" nodes that add latency overhead.

## Solution

Force NHWC layout throughout the network by:

1. Setting allowed formats on network inputs/outputs
2. Using IAlgorithmSelector to prefer NHWC tactics
3. Enabling appropriate builder flags

## Building C++ Example

```bash
# Compile
g++ -std=c++14 nhwc_example.cpp -o nhwc_example \
    -I/path/to/TensorRT/include \
    -L/path/to/TensorRT/lib \
    -lnvinfer -lnvonnxparser

# Run
./nhwc_example model.onnx output.engine
```

## Running Python Example

```bash
# Make executable
chmod +x nhwc_example.py

# Run
./nhwc_example.py model.onnx output.engine

# Or with python
python3 nhwc_example.py model.onnx output.engine
```

## Expected Output

```
Building TensorRT engine with forced NHWC layout
Input ONNX: model.onnx
Output Engine: output.engine

Setting NHWC format on 1 inputs
  Input 0: input -> NHWC
Setting NHWC format on 1 outputs
  Output 0: output -> NHWC
Algorithm selector set to prefer NHWC tactics
FP16 mode enabled
TF32 mode enabled
Building engine...
Selected X algorithms
Engine saved to output.engine

Verifying tensor formats:
  input: HWC (NHWC)
  backbone_out: HWC (NHWC)
  bifpn_out: HWC (NHWC)
  transformer_out: HWC (NHWC)
  output: HWC (NHWC)

Success! Engine built with NHWC layout
```

## Verification

To verify that reformat nodes are eliminated:

### Using trtexec

```bash
trtexec --onnx=model.onnx \
        --saveEngine=output.engine \
        --inputIOFormats=fp16:hwc \
        --outputIOFormats=fp16:hwc \
        --fp16 \
        --dumpLayerInfo
```

Look for "Reformat" layers in the output. With proper NHWC forcing, you should see minimal or no reformat layers.

### Using nsys Profiling

```bash
nsys profile --stats=true ./your_inference_app

# Check for reformat kernels
nsys stats report.qdrep | grep -i reformat
```

## Performance Benefits

Expected improvements on Blackwell GPUs:

- **Reduced Latency**: Eliminated reformat overhead
- **Better Tensor Core Utilization**: NHWC is native format for Blackwell
- **Improved Memory Access**: Optimized for channels-last data layout

## Notes

- This approach is specific to TensorRT 10.10+ on Blackwell GPUs
- For older architectures (Ampere, Hopper), NCHW might be more efficient
- Always profile to verify performance improvements
- Q/DQ nodes do not lock format to NCHW - format is inherited from tensor settings

## Troubleshooting

### Reformats Still Appear

If you still see reformat nodes:

1. Check that ALL intermediate tensors allow NHWC
2. Verify IAlgorithmSelector is properly implemented
3. Inspect layer info with `trtexec --dumpLayerInfo`
4. Ensure you're targeting Blackwell GPUs (SM 100, 120)

### Q/DQ Models

For INT8 quantization:

1. Set allowed formats BEFORE adding Q/DQ nodes
2. Use `--int8` flag with trtexec
3. Verify Q/DQ nodes don't force NCHW

### Performance Validation

1. Profile with `nsys` to check for reformat kernels
2. Compare latency with baseline (NCHW)
3. Verify Tensor Core utilization with `ncu`

## Additional Resources

- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
- [Blackwell Architecture Guide](https://docs.nvidia.com/deeplearning/tensorrt/archives/)
- [sampleIOFormats](../samples/sampleIOFormats/)
- [NHWC_LAYOUT_GUIDE.md](../NHWC_LAYOUT_GUIDE.md)

## Support

For issues or questions:
- TensorRT Forums: https://forums.developer.nvidia.com/c/accelerated-computing/deep-learning/tensorrt/
- GitHub Issues: https://github.com/NVIDIA/TensorRT/issues
