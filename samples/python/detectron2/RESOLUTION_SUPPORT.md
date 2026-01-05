# Lower Input Resolution Support for Detectron2 Mask R-CNN Sample

## Overview

This document describes the implementation of configurable input resolution support for the Detectron2 Mask R-CNN R50-FPN 3x sample in TensorRT. This feature addresses GitHub Issue #4670 by enabling users to use lower fixed input resolutions (e.g., 768×768) instead of only the default 1344×1344.

## Changes Made

### 1. Code Changes (`create_onnx.py`)

#### Added `input_resolution` Parameter
- Added a new `input_resolution` parameter to the `DET2GraphSurgeon` class constructor
- Default value: 1344 (maintains backward compatibility)
- Validates that the resolution is divisible by 32 (FPN requirement)
- Logs the selected resolution for user visibility

#### Updated `get_anchors()` Method
- Modified to use `self.input_resolution` instead of hardcoded 1344
- Updated documentation to reflect support for multiple resolutions

#### Added Command-Line Argument
- New `-r` / `--input_resolution` argument
- Type: integer
- Default: 1344
- Help text explains the divisibility-by-32 requirement

### 2. Documentation Changes (`README.md`)

#### Updated Changelog
- Added entry for January 2026 documenting the new feature

#### Added "Choosing Input Resolution" Section
- Lists common supported resolutions (640, 768, 1024, 1344)
- Explains trade-offs between resolutions
- Provides guidance on when to use each resolution

#### Updated Detectron2 Deployment Instructions
- Shows how to modify `export_model.py` for different resolutions
- Provides example commands for both 1344×1344 and 768×768

#### Updated "Create ONNX Graph" Section
- Changed table to show "Any resolution divisible by 32"
- Added example commands for both default and lower resolutions
- Documents the new `--input_resolution` parameter

#### Added "Resolution Considerations and Limitations" Section
- Lists benefits of lower resolutions (memory, speed, power)
- Lists limitations (small object detection, accuracy trade-offs)
- Provides recommendations for different use cases

## Usage Examples

### For Default Resolution (1344×1344)

```bash
# Export from Detectron2 (modify export_model.py first)
python detectron2/tools/deploy/export_model.py \
    --sample-image 1344x1344.jpg \
    --config-file detectron2/configs/COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml \
    --export-method tracing \
    --format onnx \
    --output ./ \
    MODEL.WEIGHTS path/to/model_final_f10217.pkl \
    MODEL.DEVICE cuda

# Convert ONNX (no --input_resolution needed, uses default)
python create_onnx.py \
    --exported_onnx /path/to/model.onnx \
    --onnx /path/to/converted.onnx \
    --det2_config /detectron2/configs/COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml \
    --det2_weights /model_final_f10217.pkl \
    --sample_image any_image.jpg
```

### For Lower Resolution (768×768)

```bash
# Export from Detectron2 (modify export_model.py first)
python detectron2/tools/deploy/export_model.py \
    --sample-image 768x768.jpg \
    --config-file detectron2/configs/COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml \
    --export-method tracing \
    --format onnx \
    --output ./ \
    MODEL.WEIGHTS path/to/model_final_f10217.pkl \
    MODEL.DEVICE cuda

# Convert ONNX (specify --input_resolution 768)
python create_onnx.py \
    --exported_onnx /path/to/model.onnx \
    --onnx /path/to/converted.onnx \
    --det2_config /detectron2/configs/COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml \
    --det2_weights /model_final_f10217.pkl \
    --sample_image any_image.jpg \
    --input_resolution 768
```

## Resolution Guidelines

### Recommended Resolutions by Use Case

| Use Case | Recommended Resolution | Rationale |
|----------|----------------------|-----------|
| Edge Devices | 640×640 or 768×768 | Minimal memory footprint, fastest inference |
| Real-time Applications | 768×768 or 1024×1024 | Balance between speed and accuracy |
| Accuracy-Critical | 1024×1024 or 1344×1344 | Better small object detection, higher mAP |
| Balanced Performance | 1024×1024 | Good compromise for most scenarios |

### Technical Constraints

- **Divisibility Requirement**: Resolution must be divisible by 32 due to FPN architecture
- **Valid Resolutions**: 640, 672, 704, 736, 768, 800, 832, 864, 896, 928, 960, 992, 1024, 1056, 1088, 1120, 1152, 1184, 1216, 1248, 1280, 1312, 1344, etc.
- **Common Choices**: 640, 768, 1024, 1344

### Expected Performance Impact

Based on typical object detection behavior:

- **768×768 vs 1344×1344**:
  - ~2-3× faster inference
  - ~2.5× less memory usage
  - ~2-5% lower mAP (varies by dataset and object sizes)
  
- **640×640 vs 1344×1344**:
  - ~3-4× faster inference
  - ~4× less memory usage
  - ~5-10% lower mAP (more significant for small objects)

## Backward Compatibility

All changes maintain full backward compatibility:
- Default resolution remains 1344×1344
- Existing scripts and workflows continue to work without modification
- New parameter is optional

## Testing Recommendations

When using a custom resolution:

1. **Validate on your dataset**: Test with representative images from your use case
2. **Measure accuracy**: Run evaluation on validation set to quantify mAP impact
3. **Profile performance**: Measure actual inference time and memory usage
4. **Check small objects**: Pay special attention to small object detection performance
5. **Verify edge cases**: Test with images containing objects at various scales

## Future Enhancements

Potential future improvements:
- Add resolution presets (e.g., `--preset edge`, `--preset balanced`, `--preset accuracy`)
- Automatic resolution recommendation based on target hardware
- Performance benchmarks for common resolutions
- Accuracy vs. speed trade-off curves

## References

- GitHub Issue: #4670
- Detectron2 Documentation: https://detectron2.readthedocs.io/
- TensorRT Documentation: https://docs.nvidia.com/deeplearning/tensorrt/
