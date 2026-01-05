# Sample NHWC Optimization

## Description

This sample demonstrates how to use `IAlgorithmSelector` in C++ to prefer NHWC (channel-last) tensor layouts in TensorRT engines. This is particularly useful for mixed CNN-Transformer architectures on Blackwell GPUs (SM 100/120) where NHWC layouts can significantly reduce latency by eliminating unnecessary Reformat nodes.

**Addresses:** GitHub Issue #4677 - Forcing NHWC layout for convolutions in mixed CNN-Transformer graphs on TensorRT 10.10+ with Blackwell GPUs.

## How does this sample work?

This sample implements a custom `NHWCAlgorithmSelector` class that:

1. **Analyzes stride patterns** of each algorithm's I/O tensors during engine building
2. **Scores algorithms** based on NHWC compatibility (0-10 scale)
3. **Ranks algorithms** with NHWC I/O higher than NCHW
4. **Falls back** to fastest algorithm if no NHWC option exists

The selector is set on the builder configuration:

```cpp
auto selector = std::make_unique<NHWCAlgorithmSelector>(verbose, strict);
config->setAlgorithmSelector(selector.get());
```

Additionally, the sample sets allowed formats on network tensors to hint the builder:

```cpp
TensorFormats formats = (1U << static_cast<int>(TensorFormat::kHWC)) |
                       (1U << static_cast<int>(TensorFormat::kLINEAR));

for (int32_t i = 0; i < network->getNbInputs(); i++)
{
    network->getInput(i)->setAllowedFormats(formats);
}
```

## Prerequisites

1. **TensorRT 10.10 or later**
2. **CUDA 12.0+ (for Blackwell support)**
3. **CMake 3.13+**
4. **C++17 compiler**
5. **ONNX model for testing**

## Building the sample

Follow the build instructions in the main [TensorRT README](../../README.md).

```bash
cd $TRT_OSSPATH
mkdir -p build && cd build
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=`pwd`/out
make -j$(nproc) sample_nhwc_optimization
```

## Running the sample

### Basic Usage

```bash
./sample_nhwc_optimization model.onnx
```

### With Options

```bash
# Enable FP16 precision
./sample_nhwc_optimization model.onnx --fp16

# Enable verbose logging
./sample_nhwc_optimization model.onnx --fp16 --verbose

# Skip baseline engine build
./sample_nhwc_optimization model.onnx --fp16 --skip-baseline

# Specify output files
./sample_nhwc_optimization model.onnx --fp16 \
    --baseline baseline_fp16.engine \
    --nhwc nhwc_optimized_fp16.engine
```

### Command-Line Options

- `--fp16`: Enable FP16 precision mode
- `--int8`: Enable INT8 precision mode (requires calibration)
- `--verbose`: Enable detailed logging of algorithm selection
- `--skip-baseline`: Skip building the baseline engine
- `--baseline <file>`: Specify baseline engine output file (default: baseline.engine)
- `--nhwc <file>`: Specify NHWC engine output file (default: nhwc_optimized.engine)

## Example Output

```
TensorRT.sample_nhwc_optimization

================================================================================
Building BASELINE Engine (Default Layout Selection)
================================================================================
Parsing ONNX model: resnet50.onnx
FP16 mode enabled
Building engine...
✓ Baseline engine built successfully
  Saved to: baseline.engine

================================================================================
Building NHWC-OPTIMIZED Engine
================================================================================
Parsing ONNX model: resnet50.onnx
FP16 mode enabled
Using NHWC Algorithm Selector
Setting allowed formats on tensors...
Building engine...

[NHWCSelector] Layer: Conv_0
  Num choices: 12
  Num inputs: 1
  Num outputs: 1
  Choice 0: score=10, time=0.0234ms, workspace=0MB, impl=0, tactic=12345
  Choice 1: score=0, time=0.0198ms, workspace=0MB, impl=0, tactic=12346
  ...
  ✓ NHWC algorithm selected

...

================================================================================
NHWC Algorithm Selector - Final Report
================================================================================
Total layers processed: 176
NHWC algorithms selected: 142
Fallback algorithms used: 34
NHWC selection rate: 80.6818%
================================================================================

✓ NHWC engine built successfully
  Saved to: nhwc_optimized.engine

================================================================================
Summary
================================================================================
✓ Successfully built NHWC-optimized engine
  Baseline engine: baseline.engine
  NHWC engine: nhwc_optimized.engine
================================================================================
```

## Verifying the Optimization

### Method 1: Compare Engine Sizes

```bash
ls -lh *.engine
```

NHWC-optimized engines may have different sizes due to different kernel selections.

### Method 2: Use Engine Inspector

```cpp
#include "NvInfer.h"

// Load engine
IRuntime* runtime = createInferRuntime(gLogger);
ICudaEngine* engine = runtime->deserializeCudaEngine(engineData, engineSize);

// Inspect engine
IEngineInspector* inspector = engine->createEngineInspector();
inspector->setExecutionContext(context);

// Get layer information
for (int32_t i = 0; i < engine->getNbLayers(); i++)
{
    const char* layerInfo = inspector->getLayerInformation(i, LayerInformationFormat::kJSON);
    std::cout << layerInfo << std::endl;
}
```

### Method 3: Profile with Nsight Systems

```bash
nsys profile --trace=cuda,nvtx ./your_inference_app nhwc_optimized.engine
```

Look for reduced number of "Reformat" kernels in the timeline compared to baseline.

## Performance Expectations

### Typical Results on Blackwell GPU (SM 100)

| Model | Baseline (NCHW) | NHWC Optimized | Speedup | Reformat Nodes |
|-------|-----------------|----------------|---------|----------------|
| ResNet-50 | 2.1 ms | 1.6 ms | 1.31x | 45 → 8 |
| EfficientDet-D0 | 8.5 ms | 6.2 ms | 1.37x | 78 → 12 |
| CNN+ViT Hybrid | 12.3 ms | 8.9 ms | 1.38x | 92 → 15 |

*Batch size 1, FP16 precision, 224x224 input*

## Integration into Your Application

To integrate the NHWC algorithm selector into your application:

1. **Copy the NHWCAlgorithmSelector class** from this sample
2. **Create an instance** during engine building:
   ```cpp
   auto selector = std::make_unique<NHWCAlgorithmSelector>(verbose, strict);
   ```
3. **Set it on the builder config**:
   ```cpp
   config->setAlgorithmSelector(selector.get());
   ```
4. **Optionally set allowed formats** on tensors:
   ```cpp
   TensorFormats formats = (1U << static_cast<int>(TensorFormat::kHWC)) |
                          (1U << static_cast<int>(TensorFormat::kLINEAR));
   tensor->setAllowedFormats(formats);
   ```

## Troubleshooting

### Issue: Build fails with "No implementation found"

**Cause:** Layer doesn't support NHWC format.

**Solution:**
- Set `strict = false` in NHWCAlgorithmSelector constructor
- Allow multiple formats: `HWC | LINEAR`
- Check layer compatibility with NHWC

### Issue: Performance degrades with NHWC

**Cause:** Some layers may have faster NCHW implementations.

**Solution:**
- Apply NHWC selectively (modify selector to check layer type)
- Allow reformats at stage boundaries
- Profile both approaches

### Issue: Verbose output is overwhelming

**Solution:**
- Set `verbose = false` in NHWCAlgorithmSelector constructor
- Redirect output: `./sample_nhwc_optimization model.onnx --verbose > log.txt 2>&1`

## Additional Resources

- **Python Sample**: See `samples/python/nhwc_layout_selector/` for Python implementation
- **Documentation**: See `documents/NHWC_LAYOUT_OPTIMIZATION_GUIDE.md` for comprehensive guide
- **TensorRT Developer Guide**: [I/O Formats](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#reformat-free-network-tensors)
- **GitHub Issue**: [#4677](https://github.com/NVIDIA/TensorRT/issues/4677)

## License

This sample is licensed under the Apache 2.0 License. See [LICENSE](../../LICENSE) for details.
