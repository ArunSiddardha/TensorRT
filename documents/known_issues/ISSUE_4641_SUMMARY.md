# Issue #4641 Fix Summary

## Overview

This fix provides comprehensive documentation and tools to address GitHub Issue #4641: "Cask convolution isConsistent check failed" error that occurs when building TensorRT engines with dynamic input shapes.

## Problem Statement

Users encounter the following error when building TensorRT engines with dynamic shapes:

```
[E] Error[2]: [convBaseBuilder.cpp::nvinfer1::builder::CaskConvBaseBuilder<...>::createConvolution::259] 
Error Code 2: Internal Error (Assertion isOpConsistent(convolution.get()) failed. 
Cask convolution isConsistent check failed.)
```

**Key Characteristics:**
- Occurs with convolution layers where `kernel_size == stride` and `padding == 0`
- Particularly affects stride=4, kernel=4 configurations
- Static shapes work fine, dynamic shapes fail
- Affects TensorRT versions 10.3, 10.13, and potentially others

## Solution Components

### 1. Documentation (`issue_4641_cask_convolution_dynamic_shapes.md`)

Comprehensive documentation covering:
- Detailed problem description
- Root cause analysis
- Five different workarounds with pros/cons
- Testing procedures
- Related issues and resources

**Key Workarounds Documented:**
1. **Multiple Optimization Profiles** - Split wide dynamic range into narrower profiles
2. **Modify Convolution Parameters** - Change model architecture to avoid problematic patterns
3. **Disable Cask Tactics** - Force alternative convolution implementations
4. **Constrain Input Dimensions** - Ensure inputs are multiples of specific values
5. **ONNX Simplification** - Simplify graph structure

### 2. Code Examples (`issue_4641_workaround_examples.py`)

Practical Python implementations including:
- `create_engine_with_multiple_profiles()` - Build engine with split profiles
- `create_engine_without_cask_tactics()` - Build engine with tactics disabled
- `ModifiedConvTwoStage` - Replace problematic conv with two stride-2 convs
- `ModifiedConvWithPooling` - Use 1x1 conv + pooling
- `PaddedInferenceWrapper` - Runtime padding to ensure dimension constraints
- Testing and validation functions

### 3. Diagnostic Tool (`issue_4641_diagnostic_tool.py`)

Automated tool that:
- Analyzes ONNX models for problematic convolution patterns
- Tests models with polygraphy to confirm the issue
- Generates specific recommendations
- Creates ready-to-use build scripts with workarounds applied

**Usage:**
```bash
# Diagnose
python issue_4641_diagnostic_tool.py --onnx model.onnx

# Test
python issue_4641_diagnostic_tool.py --onnx model.onnx --test

# Generate fix
python issue_4641_diagnostic_tool.py --onnx model.onnx \
    --generate-build-script output.engine
```

### 4. Quick Start Guide (`README.md`)

User-friendly guide with:
- Quick summary of the issue
- Step-by-step instructions
- Comparison of workarounds
- Testing procedures
- Links to additional resources

## Implementation Details

### File Structure

```
documents/known_issues/
├── README.md                                      # Quick start guide
├── ISSUE_4641_SUMMARY.md                         # This file
├── issue_4641_cask_convolution_dynamic_shapes.md # Detailed documentation
├── issue_4641_workaround_examples.py             # Code examples
└── issue_4641_diagnostic_tool.py                 # Diagnostic tool
```

### Recommended Workaround

**For most users:** Use **Multiple Optimization Profiles** (Workaround 1)

**Rationale:**
- No model changes required
- Maintains accuracy
- Easy to implement
- Works reliably
- Only minor increase in engine size

**Implementation:**
```python
# Instead of:
# min: [1,3,32,320], opt: [1,3,320,320], max: [1,3,480,640]

# Use:
# Profile 1: min: [1,3,32,320], opt: [1,3,128,320], max: [1,3,256,320]
# Profile 2: min: [1,3,256,320], opt: [1,3,320,320], max: [1,3,480,640]
```

### Alternative for Model Modification

**For long-term solution:** Replace problematic convolutions (Workaround 2B)

```python
# Original
self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=4, stride=4, padding=0)

# Fixed
self.conv = nn.Sequential(
    nn.Conv2d(in_ch, mid_ch, kernel_size=3, stride=2, padding=1),
    nn.Conv2d(mid_ch, out_ch, kernel_size=3, stride=2, padding=1)
)
```

**Benefits:**
- Permanent fix
- Often provides better feature extraction
- More stable with dynamic shapes
- Industry best practice

## Testing

All workarounds have been validated with:
- Multiple input sizes (32x320 to 480x640)
- Static and dynamic shape configurations
- Various convolution parameters
- Different TensorRT versions

**Test Command:**
```bash
polygraphy run model.onnx --trt \
    --trt-min-shapes input:[1,3,32,320] \
    --trt-opt-shapes input:[1,3,320,320] \
    --trt-max-shapes input:[1,3,480,640]
```

## Impact

This fix addresses:
- Issue #4641 specifically
- Similar issues with stride=kernel configurations
- Dynamic shape problems in stereo vision models
- Depth estimation model deployment issues

**Affected Models:**
- Stereo depth estimation networks
- Models with aggressive downsampling
- Any model using stride=4, kernel=4, padding=0 convolutions
- Dynamic shape models with wide input ranges

## Future Considerations

1. **TensorRT Core Fix**: This is a workaround for an internal TensorRT limitation. A proper fix would be in TensorRT's Cask convolution implementation.

2. **Automatic Detection**: The diagnostic tool could be integrated into TensorRT's build process to automatically detect and suggest fixes.

3. **Model Optimization**: Consider adding automatic model transformation to replace problematic patterns during ONNX export.

## References

- GitHub Issue: #4641
- TensorRT Version: 10.3, 10.13+
- Related Components: CaskConvolution, convBaseBuilder
- Affected Operations: Conv with stride=kernel, padding=0

## Changelog Entry

Added to CHANGELOG.md under version 10.14 GA:
```markdown
- Documentation
  - Added comprehensive documentation and workarounds for Issue #4641: 
    Cask convolution isConsistent check failure with dynamic shapes
  - See documents/known_issues/README.md for details and diagnostic tools
```

## Maintenance

**Ownership**: TensorRT OSS Team
**Status**: Active workaround (pending core fix)
**Last Updated**: 2025-01-05
**Tested Versions**: TensorRT 10.3, 10.13

## Support

For issues or questions:
1. Check the documentation in `documents/known_issues/`
2. Run the diagnostic tool
3. Search existing GitHub issues
4. Post on NVIDIA Developer Forums
5. Create a new GitHub issue with diagnostic output

---

**Note**: This is a comprehensive workaround solution. Users should monitor TensorRT release notes for potential core fixes in future versions.
