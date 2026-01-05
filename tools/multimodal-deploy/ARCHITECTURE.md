# Architecture Overview

Technical architecture of the TensorRT Multi-Modal Model Deployment Tool.

## System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         User Interface                           │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │     CLI      │  │    Docker    │  │  Docker      │          │
│  │   Command    │  │     Run      │  │  Compose     │          │
│  └──────────────┘  └──────────────┘  └──────────────┘          │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Deployment Orchestrator                       │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │                    CLI Module (cli.py)                    │  │
│  │  - Argument parsing                                       │  │
│  │  - Configuration loading                                  │  │
│  │  - Workflow coordination                                  │  │
│  └──────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                      Core Components                             │
│                                                                  │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐         │
│  │    Model     │  │     ONNX     │  │  TensorRT    │         │
│  │   Loader     │→ │   Exporter   │→ │   Builder    │         │
│  └──────────────┘  └──────────────┘  └──────────────┘         │
│         │                  │                  │                 │
│         ▼                  ▼                  ▼                 │
│  ┌──────────────────────────────────────────────────┐         │
│  │           Triton Configuration Generator          │         │
│  └──────────────────────────────────────────────────┘         │
│                          │                                      │
│                          ▼                                      │
│  ┌──────────────────────────────────────────────────┐         │
│  │              Model Validator                      │         │
│  └──────────────────────────────────────────────────┘         │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Deployment Targets                            │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐         │
│  │    Local     │  │    Triton    │  │  Kubernetes  │         │
│  │  Filesystem  │  │    Server    │  │   Cluster    │         │
│  └──────────────┘  └──────────────┘  └──────────────┘         │
└─────────────────────────────────────────────────────────────────┘
```

## Component Details

### 1. Model Loader (`model_loader.py`)

**Purpose**: Load models from various sources (HuggingFace, local files, etc.)

**Key Features**:
- Auto-detection of model type (diffusion, multimodal, audio, NLP, vision)
- Support for HuggingFace Hub integration
- Automatic processor/tokenizer loading
- Memory-efficient loading with torch.float16

**Supported Model Types**:
- **Diffusion**: Stable Diffusion, FLUX, SDXL
- **Multi-Modal**: Qwen-VL, LLaVA, CLIP
- **Audio**: Whisper, Wav2Vec2
- **NLP**: BERT, GPT, T5, LLaMA
- **Vision**: ViT, ResNet, EfficientNet

**Flow**:
```
User Input → Model Type Detection → Load from Source → Return Model Dict
```

### 2. ONNX Exporter (`onnx_exporter.py`)

**Purpose**: Export PyTorch models to ONNX format with optimization

**Key Features**:
- Dynamic shape support
- Operator compatibility checking
- ONNX graph optimization
- Validation against PyTorch outputs

**Export Process**:
```
PyTorch Model → Generate Dummy Inputs → torch.onnx.export() → 
Validate → Optimize → ONNX Model
```

**Optimizations**:
- Constant folding
- Identity elimination
- Transpose fusion
- BatchNorm fusion into Conv

### 3. TensorRT Builder (`trt_builder.py`)

**Purpose**: Build optimized TensorRT engines from ONNX models

**Key Features**:
- FP32/FP16/INT8 precision support
- Dynamic shape optimization profiles
- Workspace size configuration
- Engine serialization

**Build Process**:
```
ONNX Model → Parse with OnnxParser → Configure Builder → 
Set Precision → Add Optimization Profiles → Build Engine → 
Serialize to File
```

**Optimization Profiles**:
- Min/Opt/Max shapes for each input
- Multiple profiles for different workloads
- Auto-detection from ONNX model

### 4. Triton Config Generator (`triton_config.py`)

**Purpose**: Generate Triton Inference Server model repository and configuration

**Key Features**:
- Model repository structure creation
- config.pbtxt generation
- Dynamic batching configuration
- Instance group management
- Ensemble model support

**Repository Structure**:
```
triton_models/
└── model-name/
    ├── config.pbtxt
    └── 1/
        └── model.plan
```

**Configuration Elements**:
- Input/output specifications
- Data types and shapes
- Batching strategy
- GPU allocation
- Optimization settings

### 5. Model Validator (`validator.py`)

**Purpose**: Validate model conversions and deployments

**Key Features**:
- ONNX export validation (PyTorch vs ONNX)
- TensorRT engine validation (ONNX vs TRT)
- Triton deployment validation
- Numerical accuracy checking

**Validation Pipeline**:
```
PyTorch Output → ONNX Output → TensorRT Output → Triton Output
       ↓              ↓              ↓                ↓
    Compare ←─────────┴──────────────┴────────────────┘
```

### 6. Utilities (`utils.py`)

**Purpose**: Common utilities and helper functions

**Key Features**:
- Colored logging
- Device information retrieval
- Operator compatibility checking
- Memory estimation
- Path validation

## Data Flow

### End-to-End Deployment Flow

```
1. User Command
   ↓
2. Load Configuration
   ↓
3. Initialize Model Loader
   ↓
4. Load Model from Source
   │  - Download from HuggingFace
   │  - Load to GPU
   │  - Load processor/tokenizer
   ↓
5. Export to ONNX
   │  - Generate dummy inputs
   │  - Export with dynamic axes
   │  - Validate export
   │  - Optimize graph
   ↓
6. Build TensorRT Engine
   │  - Parse ONNX model
   │  - Configure precision
   │  - Add optimization profiles
   │  - Build and serialize
   ↓
7. Generate Triton Config
   │  - Create model repository
   │  - Generate config.pbtxt
   │  - Copy engine file
   ↓
8. Validate Deployment (optional)
   │  - Test ONNX accuracy
   │  - Test TensorRT accuracy
   │  - Test Triton inference
   ↓
9. Output Results
   - Model artifacts
   - Triton repository
   - Validation report
```

## Docker Architecture

### Multi-Stage Build

```
Stage 1: TensorRT Base
  - CUDA development environment
  - TensorRT installation
  - Python dependencies

Stage 2: Triton Integration
  - Triton Server base image
  - TensorRT libraries
  - Additional dependencies

Stage 3: Deployment Tool
  - Copy deployment tool
  - Install tool package
  - Configure environment
```

### Container Services

**multimodal-deploy**: Interactive deployment container
- Purpose: Manual model deployment
- Access: Shell access for CLI commands

**triton-server**: Production inference server
- Purpose: Serve deployed models
- Ports: 8000 (HTTP), 8001 (gRPC), 8002 (Metrics)

**deployment-worker**: Automated deployment worker
- Purpose: Watch for deployment requests
- Function: Process deployment queue

## Configuration System

### Configuration Hierarchy

```
1. Default Values (in code)
   ↓
2. Configuration File (YAML)
   ↓
3. Command-Line Arguments
   ↓
4. Environment Variables
```

### Configuration Schema

```yaml
model:
  name: string
  source: string
  type: enum[diffusion, multimodal, audio, nlp, vision]
  revision: string (optional)

cache_dir: string (optional)
optimize_onnx: boolean

onnx:
  opset_version: integer
  dynamic_axes: dict

tensorrt:
  precision: enum[fp32, fp16, int8]
  max_batch_size: integer
  workspace_size: integer (GB)
  batch_sizes: list[integer]
  profiles: list[dict]

triton:
  inputs: list[dict]
  outputs: list[dict]
  instance_group: list[dict]
  dynamic_batching: dict
  optimization: dict
```

## Error Handling

### Error Categories

1. **Model Loading Errors**
   - Model not found
   - Incompatible model format
   - Memory allocation failure

2. **ONNX Export Errors**
   - Unsupported operators
   - Dynamic shape issues
   - Export timeout

3. **TensorRT Build Errors**
   - Operator not supported
   - Out of memory
   - Invalid optimization profile

4. **Triton Deployment Errors**
   - Invalid configuration
   - Model load failure
   - Port binding issues

### Error Recovery

```python
try:
    # Attempt operation
    result = operation()
except SpecificError as e:
    # Log error with context
    logger.error(f"Operation failed: {e}")
    
    # Attempt recovery
    if recoverable(e):
        result = fallback_operation()
    else:
        # Clean up and exit
        cleanup()
        raise
```

## Performance Considerations

### Memory Management

- **Model Loading**: Use torch.float16 by default
- **ONNX Export**: Generate minimal dummy inputs
- **TensorRT Build**: Configure workspace size appropriately
- **Inference**: Use dynamic batching for throughput

### Optimization Strategies

1. **Precision Selection**
   - FP16 for balanced performance/accuracy
   - INT8 for maximum throughput

2. **Batch Size Tuning**
   - Profile actual workload
   - Configure preferred batch sizes
   - Use dynamic batching

3. **Multi-GPU Deployment**
   - Multiple instance groups
   - Load balancing across GPUs

4. **CUDA Graphs**
   - Reduce kernel launch overhead
   - Enable for fixed-shape workloads

## Security Considerations

### Model Security

- Verify model sources (HuggingFace checksums)
- Scan for malicious code in custom models
- Use trusted base images

### Container Security

- Run as non-root user
- Limit container capabilities
- Use read-only filesystems where possible
- Scan images for vulnerabilities

### Network Security

- Use TLS for Triton Server
- Implement authentication/authorization
- Rate limiting for API endpoints

## Extensibility

### Adding New Model Types

```python
# In model_loader.py
def _load_new_model_type(self) -> Dict[str, Any]:
    """Load new model type."""
    # Implementation
    return {
        "type": "new_type",
        "model": model,
        "processor": processor,
    }
```

### Custom Optimization Profiles

```python
# In trt_builder.py
def custom_profile_generator(self, model_info):
    """Generate custom optimization profiles."""
    # Implementation
    return profiles
```

### Plugin System

Future enhancement: Plugin architecture for custom components

```python
# plugins/custom_exporter.py
class CustomExporter(BaseExporter):
    def export(self, model, output_path):
        # Custom export logic
        pass
```

## Testing Strategy

### Unit Tests

- Test each component independently
- Mock external dependencies
- Validate error handling

### Integration Tests

- Test full deployment pipeline
- Validate model accuracy
- Performance benchmarking

### End-to-End Tests

- Deploy real models
- Test Triton inference
- Validate production scenarios

## Monitoring and Observability

### Logging

- Structured logging with levels
- Colored output for CLI
- File logging for production

### Metrics

- Model load time
- Export duration
- Build time
- Inference latency
- Throughput (QPS)

### Tracing

- Request tracing through pipeline
- Performance profiling
- Bottleneck identification

## Future Enhancements

1. **Model Optimization**
   - Automatic quantization-aware training
   - Neural architecture search integration
   - Pruning and distillation support

2. **Deployment Targets**
   - Edge device support (Jetson)
   - Cloud platform integration (AWS, GCP, Azure)
   - Kubernetes operator

3. **Model Management**
   - Version control integration
   - A/B testing support
   - Canary deployments

4. **Monitoring**
   - Prometheus integration
   - Grafana dashboards
   - Alerting system

5. **Security**
   - Model encryption
   - Secure model serving
   - Audit logging
