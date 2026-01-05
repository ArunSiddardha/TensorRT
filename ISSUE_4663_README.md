# Fix for GitHub Issue #4663

## Quick Start

### Problem
TensorRT engine builder tries to allocate 100% of GPU VRAM, causing out-of-memory errors when the OS has already reserved some VRAM (common on Windows + WSL).

### Solution
Use the new `--memPoolSize=tacticDRAM:X` option to limit GPU memory during engine building.

### Example
```bash
# Limit to 10GB (good for 12GB GPU on Windows+WSL)
trtexec --onnx=model.onnx --saveEngine=engine.trt --memPoolSize=tacticDRAM:10G --fp16
```

## Files in This Fix

1. **ISSUE_4663_SUMMARY.md** - Technical summary of changes
2. **ISSUE_4663_FIX.md** - Comprehensive documentation and usage guide
3. **issue_4663.patch** - Git patch file for the changes
4. **test_tactic_dram_fix.cpp** - Test suite to verify the fix
5. **examples/limit_tactic_dram_example.sh** - Shell script examples
6. **examples/limit_tactic_dram_example.py** - Python API examples

## Modified Source Files

1. `samples/common/sampleOptions.h` - Added `tacticDRAM` field
2. `samples/common/sampleOptions.cpp` - Added parsing and help text
3. `samples/common/sampleEngines.cpp` - Added memory pool limit setting

## How to Apply This Fix

### Option 1: Manual Application
The changes have already been applied to the source files in this repository.

### Option 2: Using the Patch File
```bash
cd /path/to/TensorRT
git apply issue_4663.patch
```

### Option 3: Manual Editing
Follow the changes documented in `ISSUE_4663_SUMMARY.md`

## Testing the Fix

### Build TensorRT
```bash
cd /path/to/TensorRT
mkdir -p build && cd build
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=`pwd`/out
make -j$(nproc)
```

### Run Test (Optional)
```bash
# Compile the test
g++ -o test_tactic_dram_fix test_tactic_dram_fix.cpp \
  -I/path/to/TensorRT/include \
  -I/path/to/TensorRT/samples/common \
  -L/path/to/TensorRT/lib \
  -lnvinfer -std=c++14

# Run the test
./test_tactic_dram_fix
```

### Verify with Real Model
```bash
# Check available GPU memory
nvidia-smi

# Build engine with memory limit
trtexec --onnx=your_model.onnx \
  --saveEngine=engine.trt \
  --memPoolSize=tacticDRAM:8G \
  --monitorMemory \
  --verbose
```

## Usage Recommendations

### For Windows + WSL Users
Reserve 1-2 GB for OS/display:
- 12 GB GPU → `--memPoolSize=tacticDRAM:10G`
- 16 GB GPU → `--memPoolSize=tacticDRAM:14G`
- 24 GB GPU → `--memPoolSize=tacticDRAM:22G`

### For Multi-GPU Systems
Set limit per GPU based on available memory.

### For Shared GPU Environments
Check available memory first:
```bash
nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits
```
Then set limit to 80% of free memory.

## Python API Usage

```python
import tensorrt as trt

builder = trt.Builder(logger)
config = builder.create_builder_config()

# Limit to 8 GB
config.set_memory_pool_limit(trt.MemoryPoolType.TACTIC_DRAM, 8 * (1 << 30))

# Build engine...
```

## Supported Memory Pools

| Pool | Description | Default | Unit |
|------|-------------|---------|------|
| `workspace` | Intermediate buffers | Max device memory | MB |
| `tacticDRAM` | Optimizer memory (NEW) | 100% GPU memory | MB |
| `tacticSharedMem` | Shared memory | Device max | KB |
| `dlaSRAM` | DLA SRAM | 1 MiB | MB |
| `dlaLocalDRAM` | DLA local DRAM | 1 GiB | MB |
| `dlaGlobalDRAM` | DLA global DRAM | 512 MiB | MB |

## Size Suffixes

- `K` or `KiB` - Kibibytes (1024 bytes)
- `M` or `MiB` - Mebibytes (1024 KiB)
- `G` or `GiB` - Gibibytes (1024 MiB)
- No suffix - Mebibytes (MB) by default

## Troubleshooting

### Still Getting OOM Errors?
1. Check actual free memory: `nvidia-smi`
2. Lower the limit: `--memPoolSize=tacticDRAM:6G`
3. Enable monitoring: `--monitorMemory`
4. Check for other GPU processes: `nvidia-smi pmon`

### Build Fails with "Unknown memory pool: tacticDRAM"?
The fix hasn't been applied. Apply the patch or manually edit the files.

### Want to See Memory Usage?
Use `--monitorMemory` flag:
```bash
trtexec --onnx=model.onnx --saveEngine=engine.trt \
  --memPoolSize=tacticDRAM:8G --monitorMemory
```

## Additional Resources

- **Full Documentation**: See `ISSUE_4663_FIX.md`
- **Technical Details**: See `ISSUE_4663_SUMMARY.md`
- **Examples**: See `examples/` directory
- **Tests**: See `test_tactic_dram_fix.cpp`

## Support

For issues or questions:
1. Check the documentation files in this fix
2. Review the examples in `examples/` directory
3. Refer to TensorRT documentation on memory management
4. Post on TensorRT forums with reference to Issue #4663

## License

This fix is provided under the same license as TensorRT (Apache 2.0).
