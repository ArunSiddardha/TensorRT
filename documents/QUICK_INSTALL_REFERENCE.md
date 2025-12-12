# TensorRT Quick Installation Reference

## 🚀 Quick Install Commands

### Ubuntu 24.04 with CUDA 12.9

#### Method 1: Using Helper Script (Recommended)
```bash
./docker/install_tensorrt_deb.sh --version 10.13.3.9-1 --cuda 12.9
```

#### Method 2: Manual Installation
```bash
sudo apt-get install -y \
    libnvinfer10=10.13.3.9-1+cuda12.9 \
    libnvinfer-dev=10.13.3.9-1+cuda12.9 \
    libnvinfer-plugin10=10.13.3.9-1+cuda12.9 \
    libnvinfer-plugin-dev=10.13.3.9-1+cuda12.9 \
    libnvonnxparsers10=10.13.3.9-1+cuda12.9 \
    libnvonnxparsers-dev=10.13.3.9-1+cuda12.9 \
    python3-libnvinfer=10.13.3.9-1+cuda12.9
```

#### Method 3: Meta-Package
```bash
sudo apt-get install -y tensorrt=10.13.3.9-1+cuda12.9
```

## 🔍 Verification

```bash
# Check installation
dpkg -l | grep nvinfer

# Test Python
python3 -c 'import tensorrt as trt; print(trt.__version__)'
```

## ❌ Common Mistakes

### DON'T Use Wildcards
```bash
# ❌ This FAILS
sudo apt-get install 'libnvinfer*=10.13.3.9-1+cuda12.9'
```

**Why?** Wildcards match non-existent packages like:
- `libnvinfer-doc` (removed)
- `libnvinfer-*-cross-amd64` (not in standard repo)

## 📚 Full Documentation

- **Complete Guide**: [UBUNTU_INSTALLATION_GUIDE.md](UBUNTU_INSTALLATION_GUIDE.md)
- **Issue #4593 Resolution**: [ISSUE_4593_RESOLUTION.md](ISSUE_4593_RESOLUTION.md)
- **Helper Script**: `docker/install_tensorrt_deb.sh --help`

## 🛠️ Helper Script Options

```bash
# Dry run (see what would be installed)
./docker/install_tensorrt_deb.sh --version 10.13.3.9-1 --cuda 12.9 --dry-run

# Without Python
./docker/install_tensorrt_deb.sh --version 10.13.3.9-1 --cuda 12.9 --python no

# With samples
./docker/install_tensorrt_deb.sh --version 10.13.3.9-1 --cuda 12.9 --samples yes

# Help
./docker/install_tensorrt_deb.sh --help
```

## 🔧 Prerequisites

Before installing TensorRT:

1. **Install CUDA**:
   ```bash
   sudo apt-get install -y cuda-toolkit-12-9
   ```

2. **Install cuDNN** (optional):
   ```bash
   sudo apt-get install -y cudnn9-cuda-12
   ```

3. **Update package lists**:
   ```bash
   sudo apt-get update
   ```

## 💡 Tips

- Use explicit package names, not wildcards
- Check package availability: `apt-cache madison libnvinfer10`
- Pin versions to prevent updates: `sudo apt-mark hold libnvinfer10`
- For other CUDA versions, replace `12.9` with your version (e.g., `13.0`)

## 🆘 Troubleshooting

### Package not found?
```bash
# Check repository configuration
grep -r "developer.download.nvidia.com" /etc/apt/sources.list.d/
sudo apt-get update
```

### Version conflict?
```bash
# Remove old versions first
sudo apt-get remove --purge 'libnvinfer*' 'python3-libnvinfer*'
```

### Need different version?
Replace `10.13.3.9-1` with your desired version in all commands.

---

**For detailed information, see**: [UBUNTU_INSTALLATION_GUIDE.md](UBUNTU_INSTALLATION_GUIDE.md)
