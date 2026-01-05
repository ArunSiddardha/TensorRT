# Quick Start Guide: Issue #4590 Fix

## What Was Fixed?

TensorRT now warns users when they request FP8/FP4 precision on unsupported hardware (like Jetson Thor SM 110) instead of silently falling back to FP32.

## Quick Verification

```bash
# 1. Verify all changes are in place
./verify_fix.sh

# 2. Build TensorRT OSS (if needed)
cd build
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=`pwd`/out
make -j$(nproc)

# 3. Run tests
python3 tests/reproduce_issue_4590.py
```

## What You'll See

### On Unsupported Hardware (e.g., Jetson Thor, Ampere)

```python
import tensorrt as trt

logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
config = builder.create_builder_config()
config.set_flag(trt.BuilderFlag.FP8)

# You'll now see:
# [TRT] [W] BuilderFlag::FP8 is set, but FP8 is not supported on 
#           <Your GPU> (compute capability X.Y).
# [TRT] [W] Consider using BuilderFlag::FP16 or BuilderFlag::INT8 instead.
```

### On Supported Hardware (Hopper, Ada Lovelace)

No warning - FP8 will be used as expected.

## Files Changed

**Modified:**
- `python/include/utils.h` - Added GPU capability checking functions
- `python/src/utils.cpp` - Implemented validation logic
- `python/src/infer/pyCore.cpp` - Integrated validation into builder
- `CHANGELOG.md` - Documented the fix

**New:**
- `tests/test_fp8_fp4_validation.py` - Comprehensive test suite
- `tests/reproduce_issue_4590.py` - Issue reproduction script
- Documentation files (this and others)

## Supported Hardware

### FP8 Support ✅
- NVIDIA Hopper (SM 90+): H100, H200
- NVIDIA Ada Lovelace (SM 89): RTX 4090, 4080, etc.

### Not Supported ❌
- Jetson Thor (SM 110) - despite marketing claims
- NVIDIA Ampere (SM 80-87): A100, RTX 30 series
- Older architectures

### FP4 Support
- Currently not supported on any hardware (experimental)

## Recommended Precision by GPU

| GPU | Best Precision |
|-----|---------------|
| H100, H200 | FP8, FP16 |
| RTX 4090, 4080 | FP8, FP16 |
| Jetson Thor | **FP16, INT8** |
| A100 | FP16, INT8 |
| RTX 3090, 3080 | FP16, INT8 |

## Example Code

```python
import tensorrt as trt

# Create logger to see warnings
logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
network = builder.create_network(
    1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
)

# Add your network layers here
input_tensor = network.add_input(name="input", dtype=trt.float32, shape=(1, 3, 224, 224))
# ... add more layers ...

# Create config
config = builder.create_builder_config()
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)

# Try FP8 (will warn if unsupported)
config.set_flag(trt.BuilderFlag.FP8)

# Build - warnings will appear here
engine = builder.build_serialized_network(network, config)

# If you see warnings, try FP16 instead:
# config.clear_flag(trt.BuilderFlag.FP8)
# config.set_flag(trt.BuilderFlag.FP16)
# engine = builder.build_serialized_network(network, config)
```

## Troubleshooting

### "No warnings appear"
- Your GPU supports FP8 (Hopper or Ada Lovelace)
- Or logger severity is set too high (use `trt.Logger.WARNING` or lower)

### "Build fails"
- This fix only adds warnings, doesn't cause failures
- Check for other issues in your network definition

### "Want to disable warnings"
- Set logger severity to ERROR: `trt.Logger(trt.Logger.ERROR)`
- Or use supported precision modes (FP16, INT8)

## More Information

- **Detailed Fix Documentation**: `FIX_ISSUE_4590.md`
- **Implementation Details**: `IMPLEMENTATION_SUMMARY.md`
- **Solution Overview**: `SOLUTION_SUMMARY.md`
- **Original Issue**: GitHub Issue #4590

## Questions?

See the comprehensive documentation files or refer to the original GitHub issue #4590.
