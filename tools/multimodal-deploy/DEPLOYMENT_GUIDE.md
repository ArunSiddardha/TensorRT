# TensorRT Multi-Modal Model Deployment Guide

Complete guide for deploying multi-modal models using the one-click containerized workflow.

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [Installation](#installation)
3. [Quick Start](#quick-start)
4. [Deployment Workflows](#deployment-workflows)
5. [Configuration](#configuration)
6. [Troubleshooting](#troubleshooting)
7. [Performance Optimization](#performance-optimization)
8. [Production Deployment](#production-deployment)

## Prerequisites

### Hardware Requirements

- **GPU**: NVIDIA GPU with compute capability 7.0+ (Volta, Turing, Ampere, Ada, Hopper, Blackwell)
  - Recommended: H100, H200, RTX 5090, B200, B300
  - Minimum: RTX 3090, A100, V100
- **Memory**: 
  - System RAM: 32GB+ recommended
  - GPU Memory: 24GB+ for large models
- **Storage**: 100GB+ free space for models and artifacts

### Software Requirements

- **Operating System**: Ubuntu 20.04/22.04/24.04 or Rocky Linux 8/9
- **CUDA**: 12.9+ or 13.0+
- **Docker**: 19.03+ with NVIDIA Container Toolkit
- **Python**: 3.10, 3.11, 3.12, or 3.13
- **NVIDIA Driver**: 535+ (for CUDA 12.x) or 550+ (for CUDA 13.x)

### Verify Prerequisites

```bash
# Check NVIDIA driver
nvidia-smi

# Check CUDA version
nvcc --version

# Check Docker
docker --version

# Check NVIDIA Container Toolkit
docker run --rm --gpus all nvidia/cuda:12.9.0-base-ubuntu24.04 nvidia-smi
```

## Installation

### Option 1: Native Installation

```bash
# Clone repository
cd tools/multimodal-deploy

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install package
pip install -e .

# Verify installation
trt-multimodal-deploy --help
```

### Option 2: Docker Installation

```bash
# Build Docker image
cd tools/multimodal-deploy
docker build -f docker/Dockerfile.multimodal -t trt-multimodal:latest .

# Verify installation
docker run --rm trt-multimodal:latest trt-multimodal-deploy --help
```

### Option 3: Docker Compose

```bash
# Start all services
cd tools/multimodal-deploy
docker-compose -f docker/docker-compose.yml up -d

# Check status
docker-compose -f docker/docker-compose.yml ps
```

## Quick Start

### Deploy Your First Model

```bash
# Deploy FLUX.1 diffusion model
trt-multimodal-deploy \
  --model black-forest-labs/FLUX.1-dev \
  --output-dir ./models/flux \
  --enable-triton \
  --enable-fp16 \
  --auto-profiles \
  --verbose
```

### Start Triton Server

```bash
# Start Triton with deployed model
tritonserver --model-repository=./models/flux/triton_models
```

### Test Deployment

```bash
# Check server health
curl http://localhost:8000/v2/health/ready

# Check model status
curl http://localhost:8000/v2/models/flux-1-dev/ready

# Get model metadata
curl http://localhost:8000/v2/models/flux-1-dev
```

## Deployment Workflows

### Workflow 1: Basic Deployment

Simple deployment without Triton Server:

```bash
trt-multimodal-deploy \
  --model openai/whisper-large-v3 \
  --output-dir ./models/whisper \
  --enable-fp16
```

**Output:**
- `whisper.onnx` - ONNX model
- `whisper.engine` - TensorRT engine

### Workflow 2: Production Deployment with Triton

Full deployment with Triton Server integration:

```bash
trt-multimodal-deploy \
  --model Qwen/Qwen2-VL-7B-Instruct \
  --config configs/qwen_vl_config.yaml \
  --output-dir ./models/qwen-vl \
  --enable-triton \
  --enable-fp16 \
  --auto-profiles \
  --validate \
  --verbose
```

**Output:**
- ONNX model
- TensorRT engine
- Triton model repository with config.pbtxt
- Validation results

### Workflow 3: Docker-based Deployment

Containerized deployment for reproducibility:

```bash
# Using Docker run
docker run --rm --gpus all \
  -v $(pwd)/models:/models \
  trt-multimodal:latest \
  trt-multimodal-deploy \
    --model black-forest-labs/FLUX.1-dev \
    --output-dir /models \
    --enable-triton \
    --enable-fp16

# Using Docker Compose
docker-compose -f docker/docker-compose.yml up
```

### Workflow 4: Batch Deployment

Deploy multiple models using configuration files:

```bash
# Deploy FLUX
trt-multimodal-deploy --config configs/flux_config.yaml

# Deploy Qwen-VL
trt-multimodal-deploy --config configs/qwen_vl_config.yaml

# Deploy Whisper
trt-multimodal-deploy --config configs/whisper_config.yaml
```

### Workflow 5: INT8 Quantization

Deploy with INT8 quantization for maximum performance:

```bash
# Prepare calibration data
python prepare_calibration_data.py --output calibration.npy

# Deploy with INT8
trt-multimodal-deploy \
  --model your-model \
  --enable-int8 \
  --calibration-data calibration.npy \
  --output-dir ./models/int8
```

## Configuration

### Configuration File Structure

```yaml
model:
  name: "model-name"
  source: "huggingface/model-id"
  type: "diffusion|multimodal|audio|nlp|vision"

onnx:
  opset_version: 17
  dynamic_axes:
    input_name:
      0: batch
      1: sequence

tensorrt:
  precision: "fp16"
  max_batch_size: 8
  workspace_size: 4  # GB
  profiles:
    - name: "default"
      input_name:
        min: [1, 128]
        opt: [4, 512]
        max: [8, 2048]

triton:
  inputs:
    - name: "input"
      data_type: "TYPE_FP32"
      dims: [-1]
  outputs:
    - name: "output"
      data_type: "TYPE_FP32"
      dims: [-1]
  instance_group:
    - count: 1
      kind: "KIND_GPU"
  dynamic_batching:
    preferred_batch_size: [1, 4, 8]
    max_queue_delay_microseconds: 100
```

### Dynamic Shape Profiles

Configure multiple optimization profiles for different input sizes:

```yaml
tensorrt:
  profiles:
    - name: "small"
      input:
        min: [1, 3, 224, 224]
        opt: [1, 3, 224, 224]
        max: [1, 3, 224, 224]
    
    - name: "medium"
      input:
        min: [1, 3, 512, 512]
        opt: [4, 3, 512, 512]
        max: [8, 3, 512, 512]
    
    - name: "large"
      input:
        min: [1, 3, 1024, 1024]
        opt: [4, 3, 1024, 1024]
        max: [8, 3, 1024, 1024]
```

### Triton Server Configuration

#### Dynamic Batching

```yaml
triton:
  dynamic_batching:
    preferred_batch_size: [1, 2, 4, 8]
    max_queue_delay_microseconds: 100
    preserve_ordering: false
    priority_levels: 0
    default_priority_level: 0
```

#### Instance Groups

```yaml
triton:
  instance_group:
    # Single GPU
    - count: 1
      kind: "KIND_GPU"
      gpus: [0]
    
    # Multiple GPUs
    - count: 2
      kind: "KIND_GPU"
      gpus: [0, 1]
    
    # CPU fallback
    - count: 1
      kind: "KIND_CPU"
```

#### Optimization Settings

```yaml
triton:
  optimization:
    cuda:
      graphs: true
      busy_wait_events: true
      graph_spec:
        batch_size: 1
        input:
          input_name: [1, 3, 224, 224]
    
    execution_accelerators:
      - name: "tensorrt"
        parameters:
          precision_mode: "FP16"
          max_workspace_size_bytes: "4294967296"
          max_cached_engines: "100"
```

## Troubleshooting

### Common Issues

#### 1. ONNX Export Failures

**Problem**: Unsupported operators (OneHot, IsNaN, etc.)

**Solution**:
```bash
# Try different opset version
trt-multimodal-deploy --model your-model --config config.yaml

# In config.yaml:
onnx:
  opset_version: 16  # Try 16, 15, or 14
```

#### 2. TensorRT Build Failures

**Problem**: Out of memory during engine build

**Solution**:
```yaml
tensorrt:
  workspace_size: 2  # Reduce from 4GB to 2GB
  max_batch_size: 4  # Reduce batch size
```

**Problem**: Unsupported layer types

**Solution**:
```bash
# Check operator support
python -c "
from multimodal_deploy.utils import check_operator_support
result = check_operator_support('model.onnx')
print(result)
"
```

#### 3. Triton Server Issues

**Problem**: Model fails to load

**Solution**:
```bash
# Check logs
docker logs triton-inference-server

# Validate config
cat triton_models/model-name/config.pbtxt

# Test with verbose logging
tritonserver --model-repository=./triton_models --log-verbose=1
```

#### 4. Performance Issues

**Problem**: Low throughput

**Solution**:
```yaml
triton:
  dynamic_batching:
    preferred_batch_size: [8, 16]  # Increase batch sizes
    max_queue_delay_microseconds: 500  # Increase delay
  
  instance_group:
    - count: 2  # Increase instance count
      kind: "KIND_GPU"
```

### Debug Mode

Enable verbose logging for detailed debugging:

```bash
trt-multimodal-deploy \
  --model your-model \
  --verbose \
  2>&1 | tee deployment.log
```

### Validation

Run full validation pipeline:

```bash
trt-multimodal-deploy \
  --model your-model \
  --validate \
  --verbose
```

## Performance Optimization

### 1. Precision Selection

| Precision | Speed | Accuracy | Memory | Use Case |
|-----------|-------|----------|--------|----------|
| FP32 | 1x | Highest | High | Development, debugging |
| FP16 | 2-3x | High | Medium | Production (recommended) |
| INT8 | 4-5x | Good | Low | High-throughput production |

### 2. Batch Size Optimization

```bash
# Benchmark different batch sizes
for bs in 1 2 4 8 16; do
  echo "Testing batch size: $bs"
  # Run benchmark with batch size $bs
done
```

### 3. Dynamic Shape Profiles

Optimize for your actual workload:

```yaml
tensorrt:
  profiles:
    - name: "production"
      input:
        min: [1, 3, 512, 512]    # Minimum expected
        opt: [4, 3, 1024, 1024]  # Most common
        max: [8, 3, 2048, 2048]  # Maximum expected
```

### 4. CUDA Graphs

Enable CUDA graphs for reduced kernel launch overhead:

```yaml
triton:
  optimization:
    cuda:
      graphs: true
      graph_spec:
        batch_size: 4
```

### 5. Multi-GPU Deployment

```yaml
triton:
  instance_group:
    - count: 1
      kind: "KIND_GPU"
      gpus: [0]
    - count: 1
      kind: "KIND_GPU"
      gpus: [1]
```

## Production Deployment

### High Availability Setup

```yaml
# docker-compose-ha.yml
version: '3.8'

services:
  triton-1:
    image: nvcr.io/nvidia/tritonserver:24.12-py3
    deploy:
      replicas: 2
    # ... configuration

  load-balancer:
    image: nginx:latest
    ports:
      - "8000:8000"
    # ... configuration
```

### Monitoring

```bash
# Prometheus metrics
curl http://localhost:8002/metrics

# Model statistics
curl http://localhost:8000/v2/models/model-name/stats
```

### Auto-scaling

```yaml
# Kubernetes deployment
apiVersion: apps/v1
kind: Deployment
metadata:
  name: triton-deployment
spec:
  replicas: 3
  template:
    spec:
      containers:
      - name: triton
        image: trt-multimodal:latest
        resources:
          limits:
            nvidia.com/gpu: 1
```

### Backup and Recovery

```bash
# Backup model repository
tar -czf triton_models_backup.tar.gz triton_models/

# Restore
tar -xzf triton_models_backup.tar.gz
```

## Best Practices

1. **Always validate** deployments before production
2. **Use configuration files** for reproducibility
3. **Version control** your configs and deployment scripts
4. **Monitor performance** metrics in production
5. **Test with realistic workloads** before deployment
6. **Document** your deployment parameters
7. **Use Docker** for consistent environments
8. **Implement health checks** for production services
9. **Plan for scaling** from the start
10. **Keep models and configs** in version control

## Next Steps

- Review [examples/](examples/) for deployment scripts
- Check [configs/](configs/) for model-specific configurations
- Read [README.md](README.md) for API reference
- Join [TensorRT Community](https://forums.developer.nvidia.com/c/ai/tensorrt/17)

## Support

- GitHub Issues: [TensorRT Issues](https://github.com/NVIDIA/TensorRT/issues)
- Forums: [TensorRT Discussion Forums](https://devtalk.nvidia.com/default/board/304/tensorrt/)
- Documentation: [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html)
