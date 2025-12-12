# Solution for GitHub Issue #4650: TensorRT Installation Guide

## Issue Summary
User requested guidance on setting up TensorRT with ONNX support for NVIDIA hardware with SM 7.5 or higher compute capability.

## Solution Provided

This solution includes comprehensive documentation and automated setup tools for installing TensorRT with full ONNX support on systems with NVIDIA GPUs having compute capability SM 7.5 or higher.

---

## 📁 Files Created

### 1. **TENSORRT_SETUP_GUIDE.md** (Main Documentation)
   - **Location**: `/vercel/sandbox/TENSORRT_SETUP_GUIDE.md`
   - **Purpose**: Complete setup guide with multiple installation methods
   - **Contents**:
     - Prerequisites and hardware requirements
     - Three installation methods:
       1. Quick Install (Python package) - Easiest
       2. Full Install (Build from source) - Most control
       3. Docker Install (Containerized) - Best for development
     - Verification procedures
     - ONNX support documentation
     - Troubleshooting guide
     - Performance optimization tips

### 2. **setup_tensorrt.sh** (Automated Setup Script)
   - **Location**: `/vercel/sandbox/setup_tensorrt.sh`
   - **Purpose**: Automated installation script for Linux systems
   - **Features**:
     - Automatic OS detection (Ubuntu, Amazon Linux)
     - GPU capability verification
     - Interactive installation method selection
     - Dependency installation
     - Post-installation verification
   - **Usage**:
     ```bash
     chmod +x setup_tensorrt.sh
     ./setup_tensorrt.sh
     ```

### 3. **onnx_to_tensorrt_example.py** (Working Example)
   - **Location**: `/vercel/sandbox/examples/onnx_to_tensorrt_example.py`
   - **Purpose**: Complete Python example demonstrating ONNX to TensorRT conversion
   - **Features**:
     - GPU compute capability checking
     - ONNX model creation
     - TensorRT engine building (FP32 and FP16)
     - Detailed logging and error handling
   - **Usage**:
     ```bash
     python3 examples/onnx_to_tensorrt_example.py
     ```

### 4. **ONNX_SETUP_README.md** (Examples Documentation)
   - **Location**: `/vercel/sandbox/examples/ONNX_SETUP_README.md`
   - **Purpose**: Quick reference guide for ONNX-TensorRT workflows
   - **Contents**:
     - Quick start instructions
     - Code examples
     - Performance optimization tips
     - Common model conversion examples
     - Troubleshooting

---

## 🚀 Quick Start Guide

### Option 1: Automated Installation (Recommended)

```bash
# Run the automated setup script
./setup_tensorrt.sh

# Follow the interactive prompts to choose:
# 1. Quick Install (Python package)
# 2. Full Install (Build from source)
# 3. Docker Install (Containerized)
```

### Option 2: Manual Quick Install

```bash
# Install CUDA Toolkit (if not already installed)
# For Ubuntu:
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update
sudo apt-get -y install cuda-toolkit-12-9

# Install TensorRT and ONNX support
pip install tensorrt onnx onnxruntime numpy

# Verify installation
python3 -c "import tensorrt as trt; print(f'TensorRT version: {trt.__version__}')"
```

### Option 3: Try the Example

```bash
# Run the ONNX to TensorRT example
cd examples
python3 onnx_to_tensorrt_example.py
```

---

## 🎯 Supported Hardware (SM 7.5+)

| Compute Capability | GPU Examples |
|-------------------|--------------|
| **SM 7.5** | RTX 2060, 2070, 2080, 2080 Ti, Quadro RTX 5000/6000/8000, T4 |
| **SM 8.0** | A100, A30 |
| **SM 8.6** | RTX 3060, 3070, 3080, 3090, A10, A40 |
| **SM 8.7** | Jetson AGX Orin |
| **SM 8.9** | RTX 4060, 4070, 4080, 4090, L4, L40 |
| **SM 9.0** | H100, H200 |
| **SM 10.0** | Blackwell series |
| **SM 11.0** | Next-gen architectures (CUDA 13.0+) |
| **SM 12.0** | RTX 5060, 5070, 5080, 5090 |

---

## 📋 Installation Methods Comparison

| Method | Difficulty | Time | Best For | ONNX Support |
|--------|-----------|------|----------|--------------|
| **Python Package** | Easy | 5 min | Quick start, Python users | ✅ Built-in |
| **Build from Source** | Medium | 30-60 min | Developers, custom builds | ✅ Full control |
| **Docker** | Medium | 20-40 min | Development, consistency | ✅ Pre-configured |

---

## 🔍 Verification Steps

After installation, verify your setup:

```bash
# 1. Check TensorRT version
python3 -c "import tensorrt as trt; print(f'TensorRT: {trt.__version__}')"

# 2. Check GPU compute capability
nvidia-smi --query-gpu=compute_cap --format=csv

# 3. Run the verification example
python3 examples/onnx_to_tensorrt_example.py

# 4. Test ONNX conversion (if you have an ONNX model)
trtexec --onnx=your_model.onnx --saveEngine=your_model.trt --fp16
```

---

## 📚 Key Features of This Solution

### 1. **Comprehensive Documentation**
   - Step-by-step instructions for all skill levels
   - Multiple installation paths to suit different needs
   - Detailed troubleshooting section
   - Performance optimization guidelines

### 2. **Automated Setup**
   - Interactive script handles dependencies
   - OS detection and adaptation
   - GPU capability verification
   - Post-installation testing

### 3. **Working Examples**
   - Complete Python example with ONNX
   - Both FP32 and FP16 engine building
   - Detailed comments and error handling
   - Ready to run and modify

### 4. **ONNX Support**
   - Built-in ONNX parser documentation
   - Conversion examples
   - Optimization tips for SM 7.5+ GPUs
   - Common model conversion recipes

---

## 🛠️ Common Use Cases

### Use Case 1: Convert Existing ONNX Model

```bash
# Using trtexec
trtexec --onnx=model.onnx \
        --saveEngine=model.trt \
        --fp16 \
        --workspace=4096

# Using Python
python3 examples/onnx_to_tensorrt_example.py your_model.onnx
```

### Use Case 2: Optimize for Your GPU

```bash
# Build with specific GPU architecture (e.g., SM 8.9 for RTX 4090)
cmake .. -DGPU_ARCHS="89" -DBUILD_PARSERS=ON
make -j$(nproc)
```

### Use Case 3: Development Environment

```bash
# Use Docker for consistent environment
./docker/build.sh --file docker/ubuntu-24.04.Dockerfile --tag tensorrt-dev
./docker/launch.sh --tag tensorrt-dev --gpus all
```

---

## 🔧 Troubleshooting Quick Reference

| Issue | Solution |
|-------|----------|
| CUDA driver insufficient | Update NVIDIA driver: `sudo apt-get install nvidia-driver-535` |
| libnvinfer.so not found | Set LD_LIBRARY_PATH: `export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH` |
| ONNX parser not found | Install: `pip install tensorrt` or build with `-DBUILD_PARSERS=ON` |
| Out of memory | Reduce workspace: `config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 512 << 20)` |
| Unsupported ONNX op | Check compatibility: `polygraphy inspect capability model.onnx` |

---

## 📖 Documentation Structure

```
/vercel/sandbox/
├── TENSORRT_SETUP_GUIDE.md          # Main setup guide (comprehensive)
├── ISSUE_4650_SOLUTION.md           # This file (solution summary)
├── setup_tensorrt.sh                # Automated setup script
├── examples/
│   ├── onnx_to_tensorrt_example.py  # Working Python example
│   └── ONNX_SETUP_README.md         # Quick reference guide
└── README.md                         # Original TensorRT README
```

---

## 🎓 Learning Path

### Beginner
1. Read the Quick Start section in `TENSORRT_SETUP_GUIDE.md`
2. Run `./setup_tensorrt.sh` and choose option 1 (Quick Install)
3. Try the example: `python3 examples/onnx_to_tensorrt_example.py`

### Intermediate
1. Read the Full Installation section
2. Build TensorRT from source with ONNX support
3. Convert your own ONNX models using the examples
4. Experiment with FP16 and INT8 optimizations

### Advanced
1. Use Docker for development environment
2. Build custom plugins
3. Optimize for specific GPU architectures
4. Implement INT8 calibration for production

---

## 🔗 Additional Resources

- **Main Setup Guide**: `TENSORRT_SETUP_GUIDE.md` - Complete installation guide
- **Examples README**: `examples/ONNX_SETUP_README.md` - Quick reference
- **TensorRT Docs**: https://docs.nvidia.com/deeplearning/tensorrt/
- **ONNX Models**: https://github.com/onnx/models
- **TensorRT GitHub**: https://github.com/NVIDIA/TensorRT
- **Developer Forums**: https://forums.developer.nvidia.com/c/ai/tensorrt/

---

## ✅ Solution Checklist

- [x] Comprehensive setup guide for SM 7.5+ GPUs
- [x] Multiple installation methods (Python, Source, Docker)
- [x] Automated setup script with OS detection
- [x] Working ONNX to TensorRT example
- [x] GPU capability verification
- [x] ONNX support documentation
- [x] Performance optimization tips
- [x] Troubleshooting guide
- [x] Quick reference documentation
- [x] Verification procedures

---

## 🎉 Summary

This solution provides everything needed to set up TensorRT with ONNX support on NVIDIA hardware with SM 7.5 or higher compute capability:

1. **📖 Documentation**: Comprehensive guides for all skill levels
2. **🤖 Automation**: Interactive setup script for easy installation
3. **💻 Examples**: Working code demonstrating ONNX conversion
4. **🔍 Verification**: Tools to ensure correct installation
5. **🚀 Optimization**: Tips for getting the best performance

**Get Started Now:**
```bash
# Read the guide
cat TENSORRT_SETUP_GUIDE.md

# Or run the automated setup
./setup_tensorrt.sh

# Or try the example
python3 examples/onnx_to_tensorrt_example.py
```

For questions or issues, refer to the troubleshooting sections in the documentation or visit the NVIDIA Developer Forums.

---

**Issue Status**: ✅ **RESOLVED**

The user now has complete documentation and tools to set up TensorRT with ONNX support on their NVIDIA hardware (SM 7.5+).
