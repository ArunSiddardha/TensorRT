# Issue #3610 - Step-by-Step Action Plan

## Immediate Actions (Do This First)

### Step 1: Verify Your TensorRT Installation

```bash
# Check TensorRT version
python3 -c "import tensorrt as trt; print(f'TensorRT version: {trt.__version__}')"

# Check library locations
ls -la /usr/lib/x86_64-linux-gnu/libnvinfer* | grep "8.5.3"

# Verify library dependencies
ldd /usr/lib/x86_64-linux-gnu/libnvinfer_plugin.so.8
```

**Expected Result**: All libraries should be version 8.5.3.1 and properly linked.

**If libraries are mixed versions**: This is your problem. Reinstall TensorRT cleanly.

### Step 2: Test Without Custom Plugin

Before investigating LayerNormalization, verify your custom Col2Im plugin isn't causing issues:

```bash
# Backup your custom-built libraries
sudo cp /usr/lib/x86_64-linux-gnu/libnvinfer_plugin.so.8 \
        /usr/lib/x86_64-linux-gnu/libnvinfer_plugin.so.8.custom.backup

# Restore original TensorRT 8.5.3.1 libraries
# (from your original TensorRT download)
sudo cp /path/to/original/TensorRT-8.5.3.1/lib/libnvinfer_plugin.so.8.5.3 \
        /usr/lib/x86_64-linux-gnu/libnvinfer_plugin.so.8.5.3

sudo ldconfig
```

**Then test**: Try building your engine again.

- **If it works**: Your custom Col2Im plugin build caused the issue
- **If it still fails**: The problem is elsewhere (proceed to Step 3)

### Step 3: Run Diagnostic Script

Save this as `diagnose.py`:

```python
#!/usr/bin/env python3
import tensorrt as trt
import sys

def quick_test():
    print("TensorRT Quick Diagnostic")
    print("=" * 50)
    print(f"TensorRT Version: {trt.__version__}")
    
    logger = trt.Logger(trt.Logger.WARNING)
    
    # Initialize plugins
    trt.init_libnvinfer_plugins(logger, namespace="")
    print("✓ Plugin library initialized")
    
    # Create a simple network with normalization
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    
    # Add input
    input_tensor = network.add_input(name="input", dtype=trt.float32, shape=(1, 10, 768))
    
    # Add normalization
    import numpy as np
    scale = np.ones((768,), dtype=np.float32)
    bias = np.zeros((768,), dtype=np.float32)
    
    scale_const = network.add_constant(shape=(768,), weights=trt.Weights(scale))
    bias_const = network.add_constant(shape=(768,), weights=trt.Weights(bias))
    
    try:
        norm_layer = network.add_normalization(
            input_tensor,
            scale_const.get_output(0),
            bias_const.get_output(0),
            1 << 2  # Normalize over last axis
        )
        norm_layer.epsilon = 1e-5
        network.mark_output(norm_layer.get_output(0))
        print("✓ Normalization layer created")
        
        # Try to build
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
        
        print("Building engine...")
        engine = builder.build_serialized_network(network, config)
        
        if engine:
            print("✓ SUCCESS: Engine built successfully!")
            print("  Your TensorRT supports LayerNormalization")
            return True
        else:
            print("✗ FAILED: Could not build engine")
            print("  This is the same error you're experiencing")
            return False
            
    except Exception as e:
        print(f"✗ ERROR: {e}")
        return False

if __name__ == "__main__":
    success = quick_test()
    sys.exit(0 if success else 1)
```

Run it:
```bash
python3 diagnose.py
```

**Interpretation**:
- ✓ **Success**: TensorRT works, issue is model-specific
- ✗ **Failure**: TensorRT installation is broken

## If Diagnostic Test Fails

### Action A: Clean Reinstall TensorRT

```bash
# 1. Remove existing TensorRT
sudo apt-get remove --purge tensorrt* libnvinfer* libnvonnxparsers* libnvparsers*

# 2. Download fresh TensorRT 8.5.3.1
cd ~/Downloads
wget https://developer.nvidia.com/downloads/.../TensorRT-8.5.3.1.Linux.x86_64-gnu.cuda-11.8.tar.gz

# 3. Extract
tar -xzvf TensorRT-8.5.3.1.Linux.x86_64-gnu.cuda-11.8.tar.gz

# 4. Install
cd TensorRT-8.5.3.1
sudo cp -r lib/* /usr/lib/x86_64-linux-gnu/
sudo cp -r include/* /usr/include/x86_64-linux-gnu/
sudo ldconfig

# 5. Install Python package
cd python
pip3 install tensorrt-8.5.3.1-cp38-none-linux_x86_64.whl  # Adjust for your Python version

# 6. Verify
python3 -c "import tensorrt as trt; print(trt.__version__)"
```

### Action B: Rebuild Custom Col2Im Plugin Correctly

If you need your custom Col2Im plugin:

```bash
# 1. Clone TensorRT OSS 8.5.3
cd ~/workspace
git clone -b release/8.5 https://github.com/NVIDIA/TensorRT.git TensorRT-8.5
cd TensorRT-8.5
git checkout release/8.5

# 2. Make your Col2Im modifications
# Edit plugin/col2imPlugin/... (or wherever your plugin is)

# 3. Build ONLY the plugin library
mkdir build && cd build
cmake .. \
    -DTRT_LIB_DIR=/usr/lib/x86_64-linux-gnu \
    -DTRT_OUT_DIR=$(pwd)/out \
    -DBUILD_PLUGINS=ON \
    -DBUILD_PARSERS=OFF \
    -DBUILD_SAMPLES=OFF

make -j$(nproc)

# 4. Install ONLY the plugin library
sudo cp out/libnvinfer_plugin.so.8.5.3 /usr/lib/x86_64-linux-gnu/
sudo ldconfig

# 5. Test again
python3 diagnose.py
```

## If Diagnostic Test Succeeds

The issue is model-specific. Proceed with these steps:

### Action C: Analyze Your ONNX Model

```python
#!/usr/bin/env python3
import onnx
import sys

def analyze_model(model_path):
    model = onnx.load(model_path)
    print(f"Analyzing: {model_path}")
    print(f"Opset version: {model.opset_import[0].version}")
    print()
    
    # Find LayerNormalization nodes
    for node in model.graph.node:
        if node.op_type == "LayerNormalization":
            print(f"LayerNormalization node: {node.name}")
            print(f"  Inputs: {list(node.input)}")
            
            # Check attributes
            for attr in node.attribute:
                if attr.name == "epsilon":
                    print(f"  Epsilon: {attr.f}")
                elif attr.name == "axis":
                    print(f"  Axis: {attr.i}")
            
            # Find input shapes
            for inp in node.input:
                for vi in list(model.graph.value_info) + list(model.graph.input):
                    if vi.name == inp:
                        shape = [d.dim_value for d in vi.type.tensor_type.shape.dim]
                        print(f"  Input '{inp}' shape: {shape}")
            print()

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 analyze_model.py model.onnx")
        sys.exit(1)
    analyze_model(sys.argv[1])
```

Run:
```bash
python3 analyze_model.py your_model.onnx
```

Look for:
- Unusual axis values
- Very large or very small epsilon values
- Dynamic dimensions that might cause issues

### Action D: Try Building with Verbose Logging

Modify your engine building code:

```python
import tensorrt as trt

# Create verbose logger
class VerboseLogger(trt.ILogger):
    def log(self, severity, msg):
        print(f"[{severity}] {msg}")

logger = VerboseLogger()
logger.min_severity = trt.Logger.VERBOSE

# Rest of your engine building code...
builder = trt.Builder(logger)
# ... etc
```

Or in C++:
```cpp
class VerboseLogger : public nvinfer1::ILogger {
    void log(Severity severity, const char* msg) noexcept override {
        std::cout << "[" << static_cast<int>(severity) << "] " << msg << std::endl;
    }
};

VerboseLogger logger;
// Use this logger everywhere
```

**Look for**: Specific error messages about why tactics are being skipped.

### Action E: Try Workarounds

1. **Different workspace size**:
```python
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)  # 4GB
```

2. **Enable FP16**:
```python
config.set_flag(trt.BuilderFlag.FP16)
```

3. **Simplify model**:
```python
# Re-export with older opset
torch.onnx.export(model, dummy_input, "model.onnx", opset_version=13)
```

## Long-Term Solution: Upgrade TensorRT

**Strongly Recommended**: Upgrade to TensorRT 8.6.1 or later

### Why Upgrade?

1. **Better LayerNormalization support**: More optimized, more stable
2. **Bug fixes**: Many issues from 8.5.x are fixed
3. **Better hardware support**: Especially for newer GPUs
4. **Active development**: 8.5.x is no longer maintained

### How to Upgrade

```bash
# 1. Download TensorRT 8.6.1 (or latest)
# From: https://developer.nvidia.com/tensorrt

# 2. Follow same installation steps as above

# 3. Rebuild your custom Col2Im plugin against new version

# 4. Test
```

## Decision Tree

```
Start: "Could not find any implementation for LayerNormalization"
│
├─ Run diagnose.py
│  │
│  ├─ SUCCESS → Issue is model-specific
│  │  └─ Follow "Action C" (Analyze model)
│  │
│  └─ FAILURE → TensorRT installation broken
│     │
│     ├─ Test without custom plugin (Step 2)
│     │  │
│     │  ├─ Works → Custom plugin is the problem
│     │  │  └─ Follow "Action B" (Rebuild plugin correctly)
│     │  │
│     │  └─ Still fails → TensorRT installation corrupted
│     │     └─ Follow "Action A" (Clean reinstall)
│     │
│     └─ After fix, test again with diagnose.py
│
└─ If all else fails → Upgrade to TensorRT 8.6.1+ (Long-term solution)
```

## Expected Timeline

- **Quick fix** (if simple issue): 1-2 hours
- **Clean reinstall**: 2-4 hours
- **Custom plugin rebuild**: 4-8 hours
- **TensorRT upgrade**: 1 day (including testing)

## Success Criteria

You'll know it's fixed when:
1. ✓ `diagnose.py` succeeds
2. ✓ Your model builds without errors
3. ✓ Engine runs inference correctly

## Still Having Issues?

If you've tried everything above and still have problems:

1. **Gather information**:
   - Output of `diagnose.py`
   - Verbose TensorRT logs
   - ONNX model structure (from `analyze_model.py`)
   - Exact TensorRT version and CUDA version

2. **Check**:
   - GPU driver version: `nvidia-smi`
   - CUDA version: `nvcc --version`
   - cuDNN version: `cat /usr/include/cudnn_version.h | grep CUDNN_MAJOR`

3. **Consider**:
   - Testing on a different GPU
   - Using TensorRT container from NVIDIA NGC
   - Simplifying your model to isolate the issue

## Summary

**The core issue**: Your approach of renaming the plugin is incorrect. The ONNX parser doesn't use that plugin.

**The real problem**: Either TensorRT installation is corrupted (likely from custom build), or there's a model-specific issue.

**The solution**: Follow the diagnostic steps above to identify and fix the root cause.

**Best long-term solution**: Upgrade to TensorRT 8.6.1 or later.
