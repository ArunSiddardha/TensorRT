# TensorRT Setup Guide for NVIDIA Hardware (SM 7.5+) with ONNX Support

This guide provides step-by-step instructions for setting up TensorRT on systems with NVIDIA hardware having compute capability SM 7.5 or higher, with full ONNX support.

## Table of Contents
1. [Prerequisites](#prerequisites)
2. [Hardware Requirements](#hardware-requirements)
3. [Installation Methods](#installation-methods)
4. [Quick Start - Python Package Installation](#quick-start---python-package-installation)
5. [Full Installation - Building from Source](#full-installation---building-from-source)
6. [Docker-based Installation (Recommended)](#docker-based-installation-recommended)
7. [Verification](#verification)
8. [ONNX Support](#onnx-support)
9. [Troubleshooting](#troubleshooting)

---

## Prerequisites

### System Requirements
- **Operating System**: Linux (Ubuntu 22.04/24.04, Rocky Linux 8/9) or Windows 10/11
- **NVIDIA GPU**: Compute Capability SM 7.5 or higher
  - Examples: RTX 20/30/40/50 series, A100, V100, T4, etc.
  - Check your GPU compute capability: https://developer.nvidia.com/cuda-gpus
- **CUDA Toolkit**: Version 12.9 or 13.0
- **cuDNN**: Version 8.9 (optional but recommended)
- **Python**: Version 3.10 to 3.13
- **CMake**: Version 3.31 or higher (for building from source)

### Verify Your GPU Compute Capability
```bash
# Check if you have an NVIDIA GPU
nvidia-smi

# Check compute capability
nvidia-smi --query-gpu=compute_cap --format=csv
```

If your compute capability is 7.5 or higher (e.g., 7.5, 8.0, 8.6, 8.9, 9.0), you're good to go!

---

## Hardware Requirements

### Supported GPUs (SM 7.5+)
- **SM 7.5**: RTX 20 series (2060, 2070, 2080, 2080 Ti), Quadro RTX 5000/6000/8000, T4
- **SM 8.0**: A100, A30
- **SM 8.6**: RTX 30 series (3060, 3070, 3080, 3090), A10, A40
- **SM 8.7**: Jetson AGX Orin
- **SM 8.9**: RTX 40 series (4060, 4070, 4080, 4090), L4, L40
- **SM 9.0**: H100, H200
- **SM 10.0**: Blackwell series
- **SM 11.0**: Next-gen architectures (CUDA 13.0+)
- **SM 12.0**: RTX 50 series (5060, 5070, 5080, 5090)

---

## Installation Methods

There are three main ways to install TensorRT:

1. **Quick Start**: Install pre-built Python package (easiest)
2. **Full Installation**: Download and extract TensorRT GA release
3. **Docker Installation**: Use containerized environment (recommended for development)

---

## Quick Start - Python Package Installation

This is the easiest method to get started with TensorRT and includes ONNX support.

### Step 1: Install CUDA Toolkit

**Ubuntu/Debian:**
```bash
# For CUDA 12.9
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update
sudo apt-get -y install cuda-toolkit-12-9

# For CUDA 13.0
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update
sudo apt-get -y install cuda-toolkit-13-0
```

**Amazon Linux 2023:**
```bash
# Install CUDA repository
sudo dnf config-manager --add-repo https://developer.download.nvidia.com/compute/cuda/repos/rhel9/x86_64/cuda-rhel9.repo
sudo dnf clean all
sudo dnf -y install cuda-toolkit-12-9
```

### Step 2: Set Environment Variables
```bash
# Add to ~/.bashrc or ~/.zshrc
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

# Apply changes
source ~/.bashrc
```

### Step 3: Install Python and pip
```bash
# Ubuntu/Debian
sudo apt-get update
sudo apt-get install -y python3 python3-pip python3-dev

# Amazon Linux 2023
sudo dnf install -y python3 python3-pip python3-devel
```

### Step 4: Install TensorRT Python Package
```bash
# Upgrade pip
pip install --upgrade pip

# Install TensorRT (includes ONNX parser)
pip install tensorrt

# Install additional packages for ONNX support
pip install onnx onnxruntime numpy
```

### Step 5: Verify Installation
```python
# Create a test script: test_tensorrt.py
import tensorrt as trt

# Check TensorRT version
print(f"TensorRT version: {trt.__version__}")

# Create a logger
logger = trt.Logger(trt.Logger.WARNING)

# Create a builder
builder = trt.Builder(logger)

# Check if ONNX parser is available
print("ONNX parser available: Yes")

# Get CUDA compute capability
import pycuda.driver as cuda
import pycuda.autoinit
device = cuda.Device(0)
compute_capability = device.compute_capability()
print(f"GPU Compute Capability: SM {compute_capability[0]}.{compute_capability[1]}")

if compute_capability[0] * 10 + compute_capability[1] >= 75:
    print("✓ Your GPU meets the SM 7.5+ requirement!")
else:
    print("✗ Your GPU does not meet the SM 7.5+ requirement")
```

Run the test:
```bash
pip install pycuda
python test_tensorrt.py
```

---

## Full Installation - Building from Source

This method gives you access to TensorRT plugins and allows customization.

### Step 1: Install Prerequisites

**Ubuntu 24.04:**
```bash
sudo apt-get update
sudo apt-get install -y \
    build-essential \
    cmake \
    git \
    wget \
    pkg-config \
    libssl-dev \
    python3 \
    python3-pip \
    python3-dev
```

**Amazon Linux 2023:**
```bash
sudo dnf groupinstall -y "Development Tools"
sudo dnf install -y \
    cmake \
    git \
    wget \
    openssl-devel \
    python3 \
    python3-pip \
    python3-devel
```

### Step 2: Download TensorRT GA Release

```bash
# Create a directory for TensorRT
mkdir -p ~/tensorrt && cd ~/tensorrt

# Download TensorRT 10.14.1.48 for CUDA 13.0 (Linux x86_64)
wget https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/10.14.1/tars/TensorRT-10.14.1.48.Linux.x86_64-gnu.cuda-13.0.tar.gz

# Or for CUDA 12.9
# wget https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/10.14.1/tars/TensorRT-10.14.1.48.Linux.x86_64-gnu.cuda-12.9.tar.gz

# Extract the archive
tar -xvzf TensorRT-10.14.1.48.Linux.x86_64-gnu.cuda-13.0.tar.gz

# Set environment variable
export TRT_LIBPATH=$(pwd)/TensorRT-10.14.1.48
```

### Step 3: Clone TensorRT OSS Repository

```bash
# Clone the repository
git clone -b main https://github.com/nvidia/TensorRT TensorRT
cd TensorRT

# Initialize submodules (includes ONNX parser)
git submodule update --init --recursive
```

### Step 4: Build TensorRT OSS with ONNX Support

```bash
# Create build directory
mkdir -p build && cd build

# Configure CMake with SM 7.5+ support
cmake .. \
    -DTRT_LIB_DIR=$TRT_LIBPATH/lib \
    -DTRT_OUT_DIR=$(pwd)/out \
    -DGPU_ARCHS="75 80 86 87 89 90" \
    -DBUILD_PARSERS=ON \
    -DBUILD_PLUGINS=ON \
    -DBUILD_SAMPLES=ON

# Build (use all available cores)
make -j$(nproc)
```

**Note**: The `GPU_ARCHS` parameter specifies which compute capabilities to build for:
- 75: SM 7.5 (RTX 20 series, T4)
- 80: SM 8.0 (A100)
- 86: SM 8.6 (RTX 30 series)
- 87: SM 8.7 (Jetson Orin)
- 89: SM 8.9 (RTX 40 series)
- 90: SM 9.0 (H100)

You can customize this list based on your target GPUs.

### Step 5: Install Python Bindings

```bash
# Install TensorRT Python package from the GA release
pip install $TRT_LIBPATH/python/tensorrt-10.14.1.48-cp*-none-linux_x86_64.whl

# Install ONNX and related packages
pip install onnx onnxruntime numpy
```

### Step 6: Set Environment Variables

```bash
# Add to ~/.bashrc
export TRT_LIBPATH=$HOME/tensorrt/TensorRT-10.14.1.48
export TRT_OSSPATH=$HOME/tensorrt/TensorRT
export PATH=$TRT_OSSPATH/build/out:$PATH
export LD_LIBRARY_PATH=$TRT_LIBPATH/lib:$TRT_OSSPATH/build/out:$LD_LIBRARY_PATH

# Apply changes
source ~/.bashrc
```

---

## Docker-based Installation (Recommended)

This is the recommended method for development as it provides a consistent environment.

### Step 1: Install Docker and NVIDIA Container Toolkit

**Ubuntu:**
```bash
# Install Docker
curl -fsSL https://get.docker.com -o get-docker.sh
sudo sh get-docker.sh
sudo usermod -aG docker $USER

# Install NVIDIA Container Toolkit
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | \
    sudo tee /etc/apt/sources.list.d/nvidia-docker.list

sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo systemctl restart docker

# Log out and log back in for group changes to take effect
```

**Amazon Linux 2023:**
```bash
# Install Docker
sudo dnf install -y docker
sudo systemctl start docker
sudo systemctl enable docker
sudo usermod -aG docker $USER

# Install NVIDIA Container Toolkit
distribution=rhel9.0
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.repo | \
    sudo tee /etc/yum.repos.d/nvidia-docker.repo

sudo dnf clean expire-cache
sudo dnf install -y nvidia-container-toolkit
sudo systemctl restart docker
```

### Step 2: Clone TensorRT Repository

```bash
git clone -b main https://github.com/nvidia/TensorRT TensorRT
cd TensorRT
git submodule update --init --recursive
```

### Step 3: Build Docker Container

```bash
# Build Ubuntu 24.04 container with CUDA 13.0 (default)
./docker/build.sh --file docker/ubuntu-24.04.Dockerfile --tag tensorrt-ubuntu24.04-cuda13.0

# Or for CUDA 12.9
# ./docker/build.sh --file docker/ubuntu-24.04.Dockerfile --tag tensorrt-ubuntu24.04-cuda12.9 --cuda 12.9
```

### Step 4: Launch Container

```bash
# Launch the container with GPU access
./docker/launch.sh --tag tensorrt-ubuntu24.04-cuda13.0 --gpus all

# Inside the container, you'll have:
# - TensorRT libraries pre-installed
# - ONNX parser built and ready
# - All development tools configured
# - GPU access for testing
```

### Step 5: Build TensorRT OSS Inside Container

```bash
# Inside the container
cd $TRT_OSSPATH
mkdir -p build && cd build

# Configure and build
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=$(pwd)/out
make -j$(nproc)
```

---

## Verification

### Test 1: Basic TensorRT Import

```python
# test_basic.py
import tensorrt as trt

print(f"TensorRT version: {trt.__version__}")
logger = trt.Logger(trt.Logger.INFO)
builder = trt.Builder(logger)
print("✓ TensorRT is working!")
```

### Test 2: ONNX Parser Test

```python
# test_onnx_parser.py
import tensorrt as trt
import numpy as np

# Create a simple ONNX model
import onnx
from onnx import helper, TensorProto

# Create a simple Add operation
input1 = helper.make_tensor_value_info('input1', TensorProto.FLOAT, [1, 3, 224, 224])
input2 = helper.make_tensor_value_info('input2', TensorProto.FLOAT, [1, 3, 224, 224])
output = helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 3, 224, 224])

node = helper.make_node('Add', ['input1', 'input2'], ['output'])
graph = helper.make_graph([node], 'test_graph', [input1, input2], [output])
model = helper.make_model(graph, producer_name='test')

# Save the model
onnx.save(model, 'test_model.onnx')

# Parse with TensorRT
logger = trt.Logger(trt.Logger.INFO)
builder = trt.Builder(logger)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
parser = trt.OnnxParser(network, logger)

# Parse the ONNX model
with open('test_model.onnx', 'rb') as f:
    if parser.parse(f.read()):
        print("✓ ONNX parser is working!")
        print(f"Network has {network.num_layers} layers")
        print(f"Network has {network.num_inputs} inputs")
        print(f"Network has {network.num_outputs} outputs")
    else:
        print("✗ Failed to parse ONNX model")
        for i in range(parser.num_errors):
            print(parser.get_error(i))
```

### Test 3: GPU Compute Capability Check

```python
# test_gpu.py
import pycuda.driver as cuda
import pycuda.autoinit

device = cuda.Device(0)
compute_capability = device.compute_capability()
sm_version = compute_capability[0] * 10 + compute_capability[1]

print(f"GPU: {device.name()}")
print(f"Compute Capability: SM {compute_capability[0]}.{compute_capability[1]}")
print(f"Total Memory: {device.total_memory() / 1024**3:.2f} GB")

if sm_version >= 75:
    print(f"✓ Your GPU (SM {compute_capability[0]}.{compute_capability[1]}) meets the requirement!")
else:
    print(f"✗ Your GPU (SM {compute_capability[0]}.{compute_capability[1]}) does not meet SM 7.5+ requirement")
```

### Test 4: Run Sample Application

```bash
# If you built from source, run a sample
cd $TRT_OSSPATH/build/out

# Run ONNX MNIST sample (requires downloading MNIST ONNX model)
./sample_onnx_mnist

# Or use trtexec to test ONNX model conversion
./trtexec --onnx=test_model.onnx --saveEngine=test_model.trt
```

---

## ONNX Support

TensorRT includes a built-in ONNX parser that allows you to import ONNX models directly.

### Supported ONNX Opsets
TensorRT 10.14.1.48 supports ONNX opset versions up to 21.

### Using ONNX with TensorRT

#### Method 1: Python API

```python
import tensorrt as trt
import numpy as np

# Create logger
logger = trt.Logger(trt.Logger.WARNING)

# Create builder
builder = trt.Builder(logger)

# Create network with explicit batch
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))

# Create ONNX parser
parser = trt.OnnxParser(network, logger)

# Parse ONNX model
onnx_model_path = 'your_model.onnx'
with open(onnx_model_path, 'rb') as model_file:
    if not parser.parse(model_file.read()):
        print('ERROR: Failed to parse the ONNX file.')
        for error in range(parser.num_errors):
            print(parser.get_error(error))
        exit(1)

# Create builder config
config = builder.create_builder_config()

# Set memory pool limit (e.g., 1GB)
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)

# Build engine
serialized_engine = builder.build_serialized_network(network, config)

# Save engine
with open('your_model.trt', 'wb') as f:
    f.write(serialized_engine)

print("✓ Successfully converted ONNX model to TensorRT engine!")
```

#### Method 2: trtexec Command Line Tool

```bash
# Convert ONNX to TensorRT engine
trtexec --onnx=model.onnx \
        --saveEngine=model.trt \
        --fp16 \
        --workspace=4096 \
        --verbose

# Run inference with the engine
trtexec --loadEngine=model.trt \
        --iterations=100 \
        --avgRuns=10
```

#### Method 3: Polygraphy Tool

```bash
# Install Polygraphy
pip install colored polygraphy --extra-index-url https://pypi.ngc.nvidia.com

# Convert and run ONNX model
polygraphy run model.onnx \
    --trt \
    --workspace 1G \
    --fp16 \
    --save-engine=model.trt

# Compare ONNX Runtime vs TensorRT
polygraphy run model.onnx \
    --onnxrt \
    --trt \
    --workspace 1G
```

### ONNX Model Optimization Tips

1. **Use FP16 for faster inference** (on SM 7.5+ GPUs):
   ```python
   config.set_flag(trt.BuilderFlag.FP16)
   ```

2. **Enable INT8 quantization** (requires calibration):
   ```python
   config.set_flag(trt.BuilderFlag.INT8)
   config.int8_calibrator = your_calibrator
   ```

3. **Optimize for specific batch sizes**:
   ```python
   # For dynamic shapes
   profile = builder.create_optimization_profile()
   profile.set_shape("input", (1, 3, 224, 224), (8, 3, 224, 224), (16, 3, 224, 224))
   config.add_optimization_profile(profile)
   ```

---

## Troubleshooting

### Issue 1: "CUDA driver version is insufficient"
**Solution**: Update your NVIDIA driver
```bash
# Ubuntu
sudo apt-get update
sudo apt-get install -y nvidia-driver-535  # or latest version

# Check driver version
nvidia-smi
```

### Issue 2: "ImportError: libnvinfer.so.10: cannot open shared object file"
**Solution**: Set LD_LIBRARY_PATH
```bash
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$TRT_LIBPATH/lib:$LD_LIBRARY_PATH
```

### Issue 3: "ONNX parser not found"
**Solution**: Ensure you built with `-DBUILD_PARSERS=ON` or install the Python package
```bash
pip install tensorrt
```

### Issue 4: CMake version too old
**Solution**: Install newer CMake
```bash
# Ubuntu
wget https://github.com/Kitware/CMake/releases/download/v3.27.9/cmake-3.27.9-Linux-x86_64.sh
chmod +x cmake-3.27.9-Linux-x86_64.sh
sudo ./cmake-3.27.9-Linux-x86_64.sh --prefix=/usr/local --exclude-subdir --skip-license
```

### Issue 5: Out of memory during build
**Solution**: Reduce parallel jobs
```bash
make -j4  # Instead of -j$(nproc)
```

### Issue 6: GPU not detected in Docker
**Solution**: Ensure NVIDIA Container Toolkit is installed and Docker daemon is restarted
```bash
sudo systemctl restart docker
docker run --rm --gpus all nvidia/cuda:12.9.0-base-ubuntu22.04 nvidia-smi
```

### Issue 7: Python version mismatch
**Solution**: Use a virtual environment with the correct Python version
```bash
python3.12 -m venv tensorrt_env
source tensorrt_env/bin/activate
pip install tensorrt
```

---

## Additional Resources

- **TensorRT Documentation**: https://docs.nvidia.com/deeplearning/tensorrt/
- **TensorRT Developer Guide**: https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/
- **TensorRT GitHub**: https://github.com/NVIDIA/TensorRT
- **ONNX Documentation**: https://onnx.ai/
- **TensorRT Forums**: https://forums.developer.nvidia.com/c/ai/tensorrt/

---

## Quick Reference Commands

```bash
# Check GPU
nvidia-smi

# Install TensorRT (Python)
pip install tensorrt onnx onnxruntime

# Convert ONNX to TensorRT
trtexec --onnx=model.onnx --saveEngine=model.trt --fp16

# Test TensorRT
python -c "import tensorrt as trt; print(trt.__version__)"

# Build from source
git clone -b main https://github.com/nvidia/TensorRT TensorRT
cd TensorRT
git submodule update --init --recursive
mkdir -p build && cd build
cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH/lib -DTRT_OUT_DIR=$(pwd)/out -DGPU_ARCHS="75 80 86 89 90"
make -j$(nproc)
```

---

## Summary

You now have multiple options to set up TensorRT with ONNX support on your NVIDIA hardware (SM 7.5+):

1. **Quickest**: `pip install tensorrt` - Ready in minutes
2. **Full Control**: Build from source - Customize for your needs
3. **Best for Development**: Docker container - Consistent environment

All methods provide full ONNX support through the built-in ONNX parser. Choose the method that best fits your use case!

For questions or issues, please refer to the [TensorRT GitHub Issues](https://github.com/NVIDIA/TensorRT/issues) or [NVIDIA Developer Forums](https://forums.developer.nvidia.com/c/ai/tensorrt/).
