# Fix for GitHub Issue #4590

## Issue Summary

**Title:** Jetson Thor (SM 110) advertises FP8/FP4 throughput but TensorRT silently falls back to FP32 when FP8/FP4 flags are enabled

**Problem:** 
- Jetson Thor datasheet claims 1,035 TFLOPS (Dense FP4 | Sparse FP8 | Sparse INT8) and 517 TFLOPS (Dense FP8 | Sparse FP16)
- When users set `BuilderFlag.FP8` or `BuilderFlag.FP4` on Jetson Thor (compute capability 11.0), TensorRT silently builds FP32 engines
- No error or warning indicates the fallback
- Users waste time debugging, expecting FP8/FP4 performance but getting FP32

## Solution

This fix adds GPU capability validation before building engines with FP8/FP4 flags. When unsupported precision modes are requested, TensorRT now emits clear WARNING messages through the ILogger interface.

### Changes Made

#### 1. Added GPU Capability Checking Functions (`python/include/utils.h` and `python/src/utils.cpp`)

- `getGpuComputeCapability()`: Queries the current GPU's compute capability
- `isFP8Supported()`: Checks if FP8 is supported on the current GPU
  - Returns `true` for: Hopper (SM 90+), Ada Lovelace (SM 89)
  - Returns `false` for: Jetson Thor (SM 110), Ampere (SM 80-87), and others
- `isFP4Supported()`: Checks if FP4 is supported (currently returns `false` for all GPUs as FP4 is experimental)
- `validateBuilderFlagsForGpu()`: Validates builder configuration and emits warnings

#### 2. Modified Python Bindings (`python/src/infer/pyCore.cpp`)

Added validation wrappers for:
- `build_serialized_network` (both overloads)
- `build_serialized_network_to_stream`
- `build_engine_with_config`

Each wrapper calls `validateBuilderFlagsForGpu()` before building to check if FP8/FP4 flags are set on unsupported hardware.

#### 3. Warning Messages

When FP8/FP4 is requested on unsupported hardware, users now see:

```
[TRT] [W] BuilderFlag::FP8 is set, but FP8 is not supported on <GPU Name> (compute capability X.Y). 
TensorRT will silently fall back to FP32, which may result in larger engine sizes and lower performance than expected.
[TRT] [W] FP8 is supported on:
[TRT] [W]   - NVIDIA Hopper GPUs (SM 90+): H100, H200
[TRT] [W]   - NVIDIA Ada Lovelace GPUs (SM 89): RTX 40 series
[TRT] [W] Consider using BuilderFlag::FP16 or BuilderFlag::INT8 instead for better performance on this hardware.
```

Special warning for Jetson Thor:
```
[TRT] [W] Jetson Thor (SM 110) advertises FP8/FP4 throughput in marketing materials, 
but TensorRT does not currently support true FP8/FP4 acceleration on this platform. 
The engine will use FP32 precision instead. 
For optimal performance on Jetson Thor, use BuilderFlag::FP16 or BuilderFlag::INT8.
```

### Backward Compatibility

- ✅ Builds still succeed (no breaking changes)
- ✅ Engines are still created with FP32 fallback
- ✅ Only adds informative warnings
- ✅ No API changes required

### Supported Hardware for FP8/FP4

#### FP8 Support:
- ✅ NVIDIA Hopper GPUs (SM 90+): H100, H200
- ✅ NVIDIA Ada Lovelace GPUs (SM 89): RTX 4090, RTX 4080, etc.
- ❌ Jetson Thor (SM 110) - despite marketing claims
- ❌ NVIDIA Ampere GPUs (SM 80-87): A100, RTX 30 series
- ❌ Older architectures

#### FP4 Support:
- ❌ Currently not supported on any hardware (experimental)

### Testing

Two test scripts are provided:

1. **`tests/test_fp8_fp4_validation.py`**: Comprehensive test suite
   - Tests FP8 validation warnings
   - Tests FP4 validation warnings
   - Tests with ONNX models
   - Displays GPU information

2. **`tests/reproduce_issue_4590.py`**: Reproduction script for the original issue
   - Demonstrates the problem and verifies the fix
   - Tests FP8, FP4, and FP16 builds
   - Shows expected vs actual behavior

#### Running Tests

```bash
# Run comprehensive test suite
python3 tests/test_fp8_fp4_validation.py

# Run issue reproduction script
python3 tests/reproduce_issue_4590.py
```

### Example Usage

```python
import tensorrt as trt

logger = trt.Logger(trt.Logger.VERBOSE)
builder = trt.Builder(logger)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
config = builder.create_builder_config()

# Set FP8 flag
config.set_flag(trt.BuilderFlag.FP8)

# Build network - will emit warning if FP8 is not supported
serialized_engine = builder.build_serialized_network(network, config)
```

### Files Modified

1. `python/include/utils.h` - Added GPU capability checking function declarations
2. `python/src/utils.cpp` - Implemented GPU capability checking and validation
3. `python/src/infer/pyCore.cpp` - Added validation wrappers for build methods
4. `CHANGELOG.md` - Documented the fix
5. `tests/test_fp8_fp4_validation.py` - Comprehensive test suite (new)
6. `tests/reproduce_issue_4590.py` - Issue reproduction script (new)
7. `FIX_ISSUE_4590.md` - This documentation (new)

### Building with the Fix

After applying this fix, rebuild TensorRT OSS:

```bash
cd $TRT_OSSPATH
mkdir -p build && cd build
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=`pwd`/out
make -j$(nproc)
```

### Future Improvements

Potential enhancements for future releases:

1. Add a strict mode flag that fails the build instead of warning
2. Provide more detailed hardware capability information
3. Add validation for other precision modes (INT4, etc.)
4. Include performance estimates for different precision modes
5. Add telemetry to track how often fallbacks occur

### References

- Original Issue: https://github.com/NVIDIA/TensorRT/issues/4590
- TensorRT Documentation: https://docs.nvidia.com/deeplearning/tensorrt/
- CUDA Compute Capabilities: https://developer.nvidia.com/cuda-gpus

### Contact

For questions or issues related to this fix, please comment on the original GitHub issue #4590.
