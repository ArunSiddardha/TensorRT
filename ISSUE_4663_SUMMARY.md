# GitHub Issue #4663 Fix Summary

## Issue
TensorRT engine builder was attempting to allocate 100% of GPU VRAM during build without considering memory already in use, causing out-of-memory errors on systems where the OS reserves VRAM (e.g., Windows + WSL with WDDM driver).

## Root Cause
The `kTACTIC_DRAM` memory pool (which controls device DRAM used by the optimizer during engine building) had no command-line interface to limit its allocation. It defaulted to 100% of GPU memory on non-embedded devices.

## Solution
Added support for the `tacticDRAM` memory pool in the `--memPoolSize` command-line option, allowing users to explicitly limit GPU memory usage during engine building.

## Files Modified

### 1. `samples/common/sampleOptions.h`
**Line 226**: Added new field to `BuildOptions` class:
```cpp
// Unit in MB.
double tacticDRAM{-1.0};
```

### 2. `samples/common/sampleOptions.cpp`
**Lines 1216-1220**: Added parsing logic for `tacticDRAM`:
```cpp
else if (memPoolName == "tacticDRAM")
{
    // use unit in MB.
    tacticDRAM = memPoolSize / 1.0_MiB;
}
```

**Line 2608**: Updated help documentation to include `tacticDRAM` in supported pools:
```cpp
R"(pool ::= "workspace"|"dlaSRAM"|"dlaLocalDRAM"|"dlaGlobalDRAM"|"tacticSharedMem"|"tacticDRAM")"
```

### 3. `samples/common/sampleEngines.cpp`
**Lines 693-696**: Added logic to set `kTACTIC_DRAM` memory pool limit:
```cpp
if (build.tacticDRAM >= 0)
{
    config.setMemoryPoolLimit(MemoryPoolType::kTACTIC_DRAM, roundToBytes(build.tacticDRAM));
}
```

## Usage Examples

### Command Line (trtexec)
```bash
# Limit optimizer to 8GB during engine build
trtexec --onnx=model.onnx --saveEngine=engine.trt --memPoolSize=tacticDRAM:8G --fp16

# Multiple memory pool limits
trtexec --onnx=model.onnx --saveEngine=engine.trt --memPoolSize=tacticDRAM:8G,workspace:4G --fp16
```

### Python API
```python
import tensorrt as trt

config = builder.create_builder_config()
# Limit to 8 GB
config.set_memory_pool_limit(trt.MemoryPoolType.TACTIC_DRAM, 8 * (1 << 30))
```

## Testing
- Created comprehensive test suite in `test_tactic_dram_fix.cpp`
- Created usage examples in `examples/limit_tactic_dram_example.sh` and `examples/limit_tactic_dram_example.py`
- Verified all code changes compile and integrate correctly

## Backward Compatibility
✓ Fully backward compatible
- Default behavior unchanged (uses 100% GPU memory if not specified)
- Existing scripts work without modification
- New option is opt-in only

## Impact
- Resolves out-of-memory errors on Windows + WSL systems
- Enables multi-process GPU sharing during engine building
- Provides fine-grained control over memory allocation
- Aligns with existing memory pool limit patterns

## Documentation
- Created comprehensive fix documentation in `ISSUE_4663_FIX.md`
- Updated help text in `sampleOptions.cpp`
- Provided usage examples for both CLI and Python API

## Verification
To verify the fix works:
1. Build TensorRT with the changes
2. Run: `trtexec --onnx=model.onnx --saveEngine=engine.trt --memPoolSize=tacticDRAM:8G --monitorMemory`
3. Observe that TensorRT respects the 8GB limit and doesn't cause OOM errors

## Related Memory Pools
For reference, all supported memory pools in `--memPoolSize`:
- `workspace`: Intermediate buffers during inference (default: max device memory)
- `tacticDRAM`: Device DRAM for optimizer during build (default: 100% GPU memory) **[NEW]**
- `tacticSharedMem`: Shared memory for CUDA kernels (default: device max)
- `dlaSRAM`: DLA managed SRAM (default: 1 MiB)
- `dlaLocalDRAM`: DLA local DRAM (default: 1 GiB)
- `dlaGlobalDRAM`: DLA global DRAM (default: 512 MiB)
