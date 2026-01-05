# TensorRT Installation Documentation Index

This directory contains comprehensive documentation for installing TensorRT, with special focus on Ubuntu 24.04 installation issues (Issue #4593).

## 📚 Documentation Overview

### Quick Access

| Document | Purpose | Audience | Read Time |
|----------|---------|----------|-----------|
| [QUICK_START_UBUNTU_24.04.md](QUICK_START_UBUNTU_24.04.md) | Fast solutions for Ubuntu 24.04 | All users | 2 min |
| [UBUNTU_24.04_INSTALLATION_GUIDE.md](UBUNTU_24.04_INSTALLATION_GUIDE.md) | Comprehensive installation guide | All users | 10 min |
| [INSTALLATION_FAQ.md](INSTALLATION_FAQ.md) | Common questions and answers | Troubleshooting | 15 min |
| [ISSUE_4593_RESOLUTION.md](ISSUE_4593_RESOLUTION.md) | Technical resolution details | Developers | 10 min |

### Installation Script

| Script | Purpose | Usage |
|--------|---------|-------|
| [../docker/install_tensorrt_ubuntu2404.sh](../docker/install_tensorrt_ubuntu2404.sh) | Automated installer for Ubuntu 24.04 | `./docker/install_tensorrt_ubuntu2404.sh [VERSION] [CUDA_VERSION]` |

---

## 🚀 Getting Started

### I just want to install TensorRT quickly
→ Read [QUICK_START_UBUNTU_24.04.md](QUICK_START_UBUNTU_24.04.md)

### I'm having installation issues
→ Read [INSTALLATION_FAQ.md](INSTALLATION_FAQ.md)

### I need detailed installation instructions
→ Read [UBUNTU_24.04_INSTALLATION_GUIDE.md](UBUNTU_24.04_INSTALLATION_GUIDE.md)

### I want to understand the technical details
→ Read [ISSUE_4593_RESOLUTION.md](ISSUE_4593_RESOLUTION.md)

---

## 📖 Document Descriptions

### 1. QUICK_START_UBUNTU_24.04.md

**Purpose**: Get TensorRT installed as quickly as possible

**Contents**:
- 5 quick installation solutions
- Solution comparison table
- Verification steps
- Troubleshooting tips

**Best for**:
- Users who want immediate solutions
- Users familiar with Linux package management
- Quick reference during installation

**Key Features**:
- ⚡ Fast solutions (2-15 minutes)
- 🎯 Clear recommendations based on use case
- ✅ Verification commands included

---

### 2. UBUNTU_24.04_INSTALLATION_GUIDE.md

**Purpose**: Comprehensive guide for Ubuntu 24.04 installation

**Contents**:
- Detailed problem description
- Root cause analysis
- 4 installation options with pros/cons
- Complete package lists (available and missing)
- Verification procedures
- Best practices

**Best for**:
- First-time installers
- Users who want to understand the issue
- Reference documentation

**Key Features**:
- 📋 Complete package reference
- 🔍 Detailed explanations
- 💡 Multiple solution paths
- ✅ Verification steps

---

### 3. INSTALLATION_FAQ.md

**Purpose**: Answer common questions and troubleshoot issues

**Contents**:
- 15 frequently asked questions
- Troubleshooting guide
- Installation method comparison
- Verification procedures
- Links to additional resources

**Best for**:
- Troubleshooting installation issues
- Understanding different installation methods
- Finding answers to specific questions

**Key Features**:
- ❓ 15 Q&A pairs
- 🔧 Troubleshooting steps
- 📊 Comparison tables
- 🔗 Resource links

**Questions Covered**:
1. Why does wildcard installation fail?
2. What packages are missing?
3. Do I need the missing packages?
4. How to check package availability?
5. Installation method differences
6. How to install via pip?
7. How to install older versions?
8. How to fix "Package not available" errors?
9. Can I mix installation methods?
10. How to verify installation?
11. What if installation script fails?
12. Where to find more help?
13. Is this a TensorRT bug?
14. Can I use TensorRT without system packages?
15. What's the recommended method?

---

### 4. ISSUE_4593_RESOLUTION.md

**Purpose**: Technical documentation of the issue and resolution

**Contents**:
- Issue summary and root cause
- Missing packages list
- Solutions provided
- Documentation created
- Impact assessment
- Recommendations for users and NVIDIA
- Verification procedures

**Best for**:
- Developers and maintainers
- Understanding the technical details
- Contributing to the project
- NVIDIA engineers

**Key Features**:
- 🔬 Root cause analysis
- 📊 Impact assessment
- 🛠️ Technical solutions
- 📝 Recommendations

---

### 5. install_tensorrt_ubuntu2404.sh

**Purpose**: Automated installation script for Ubuntu 24.04

**Features**:
- ✅ Automatic package availability checking
- ✅ Excludes missing packages
- ✅ Installs all available core packages
- ✅ Verification after installation
- ✅ Clear error messages
- ✅ User-friendly output

**Usage**:
```bash
# Install specific version
./docker/install_tensorrt_ubuntu2404.sh 10.13.3.9-1 12.9

# Install latest version (default)
./docker/install_tensorrt_ubuntu2404.sh

# Install with CUDA 13.0
./docker/install_tensorrt_ubuntu2404.sh 10.14.1.48-1 13.0
```

**Best for**:
- Automated installations
- CI/CD pipelines
- Users who want a reliable installation method

---

## 🎯 Use Case Guide

### Use Case: Python-only Project

**Recommended**: pip installation

**Documents to read**:
1. [QUICK_START_UBUNTU_24.04.md](QUICK_START_UBUNTU_24.04.md) - Solution 2
2. [INSTALLATION_FAQ.md](INSTALLATION_FAQ.md) - Q6

**Command**:
```bash
pip install tensorrt
```

---

### Use Case: C++ Development

**Recommended**: Installation script or tarball

**Documents to read**:
1. [QUICK_START_UBUNTU_24.04.md](QUICK_START_UBUNTU_24.04.md) - Solution 1 or 3
2. [UBUNTU_24.04_INSTALLATION_GUIDE.md](UBUNTU_24.04_INSTALLATION_GUIDE.md) - Option 1 or 3

**Command**:
```bash
./docker/install_tensorrt_ubuntu2404.sh
```

---

### Use Case: Production Deployment

**Recommended**: Tarball or Docker

**Documents to read**:
1. [UBUNTU_24.04_INSTALLATION_GUIDE.md](UBUNTU_24.04_INSTALLATION_GUIDE.md) - Option 3
2. [INSTALLATION_FAQ.md](INSTALLATION_FAQ.md) - Q15

**Command**:
```bash
# Tarball method - see guide for details
wget <tensorrt-tarball-url>
```

---

### Use Case: Development/Testing

**Recommended**: Docker

**Documents to read**:
1. [QUICK_START_UBUNTU_24.04.md](QUICK_START_UBUNTU_24.04.md) - Solution 4
2. [INSTALLATION_FAQ.md](INSTALLATION_FAQ.md) - Q14

**Command**:
```bash
docker pull nvcr.io/nvidia/tensorrt:24.12-py3
```

---

### Use Case: CI/CD Pipeline

**Recommended**: Docker or pip

**Documents to read**:
1. [QUICK_START_UBUNTU_24.04.md](QUICK_START_UBUNTU_24.04.md) - Solution 2 or 4
2. [INSTALLATION_FAQ.md](INSTALLATION_FAQ.md) - Q5

**Command**:
```bash
# For Python-only
pip install tensorrt

# For full environment
docker pull nvcr.io/nvidia/tensorrt:24.12-py3
```

---

## 🔍 Troubleshooting Guide

### Problem: "Package not found" error

**Solution**: Read [INSTALLATION_FAQ.md](INSTALLATION_FAQ.md) - Q8

**Quick fix**:
```bash
# Use the installation script
./docker/install_tensorrt_ubuntu2404.sh
```

---

### Problem: Wildcard installation fails

**Solution**: Read [QUICK_START_UBUNTU_24.04.md](QUICK_START_UBUNTU_24.04.md)

**Quick fix**: Don't use wildcards, use explicit package names or the script

---

### Problem: Missing cross-compilation packages

**Solution**: Read [UBUNTU_24.04_INSTALLATION_GUIDE.md](UBUNTU_24.04_INSTALLATION_GUIDE.md)

**Quick fix**: You probably don't need them. Use Docker for cross-compilation.

---

### Problem: Installation script fails

**Solution**: Read [INSTALLATION_FAQ.md](INSTALLATION_FAQ.md) - Q11

**Quick fix**: Try pip installation instead

---

## 📊 Installation Method Comparison

| Method | Time | Difficulty | Python | C++ | System-wide | Pros | Cons |
|--------|------|------------|--------|-----|-------------|------|------|
| **Script** | 5 min | Easy | ✅ | ✅ | ✅ | Automatic, reliable | Requires repo |
| **pip** | 2 min | Easy | ✅ | ❌ | ❌ | Fastest, simple | Python only |
| **Tarball** | 10 min | Medium | ✅ | ✅ | ✅ | No repo needed | Manual setup |
| **Docker** | 15 min | Easy | ✅ | ✅ | ❌ | Pre-configured | Requires Docker |
| **Manual apt** | 5 min | Hard | ✅ | ✅ | ✅ | Full control | Verbose, error-prone |

---

## 🔗 Related Resources

### Official Documentation
- [TensorRT Installation Guide](https://docs.nvidia.com/deeplearning/tensorrt/install-guide/index.html)
- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html)
- [TensorRT Release Notes](https://docs.nvidia.com/deeplearning/tensorrt/release-notes/index.html)

### Community Resources
- [GitHub Issues](https://github.com/NVIDIA/TensorRT/issues)
- [NVIDIA Developer Forums](https://forums.developer.nvidia.com/c/accelerated-computing/deep-learning/tensorrt/)
- [TensorRT Discussion Forums](https://devtalk.nvidia.com/default/board/304/tensorrt/)

### Related Issues
- [Issue #4545](https://github.com/NVIDIA/TensorRT/issues/4545): Original wildcard installation method
- [Issue #4593](https://github.com/NVIDIA/TensorRT/issues/4593): Current broken repository issue

---

## 📝 Document Status

| Document | Status | Last Updated | Version |
|----------|--------|--------------|---------|
| QUICK_START_UBUNTU_24.04.md | ✅ Complete | 2026-01-05 | 1.0 |
| UBUNTU_24.04_INSTALLATION_GUIDE.md | ✅ Complete | 2026-01-05 | 1.0 |
| INSTALLATION_FAQ.md | ✅ Complete | 2026-01-05 | 1.0 |
| ISSUE_4593_RESOLUTION.md | ✅ Complete | 2026-01-05 | 1.0 |
| install_tensorrt_ubuntu2404.sh | ✅ Complete | 2026-01-05 | 1.0 |

---

## 🤝 Contributing

Found an issue or have a suggestion? Please:
1. Open an issue on [GitHub](https://github.com/NVIDIA/TensorRT/issues)
2. Submit a pull request with improvements
3. Share your experience on the forums

---

## 📞 Support

Need help? Try these resources in order:

1. **Quick Start Guide**: [QUICK_START_UBUNTU_24.04.md](QUICK_START_UBUNTU_24.04.md)
2. **FAQ**: [INSTALLATION_FAQ.md](INSTALLATION_FAQ.md)
3. **Full Guide**: [UBUNTU_24.04_INSTALLATION_GUIDE.md](UBUNTU_24.04_INSTALLATION_GUIDE.md)
4. **GitHub Issues**: [NVIDIA/TensorRT Issues](https://github.com/NVIDIA/TensorRT/issues)
5. **Forums**: [NVIDIA Developer Forums](https://forums.developer.nvidia.com/c/accelerated-computing/deep-learning/tensorrt/)

---

**Last Updated**: January 5, 2026  
**Maintained by**: NVIDIA TensorRT Team  
**Issue Reference**: #4593
