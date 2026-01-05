# Quick Start Guide - NHWC Layout Forcing

## 30-Second Solution

```python
from nhwc_algorithm_selector import NHWCPreferringSelector

# Add these 3 lines to your TensorRT engine building code:
selector = NHWCPreferringSelector(prefer_nhwc=True, verbose=True)
config.algorithm_selector = selector
config.set_flag(trt.BuilderFlag.FP16)  # Enable FP16 for Tensor Cores
```

That's it! Your engine will now prefer NHWC layout.

## Command Line Usage

```bash
# Build engine with NHWC forcing
python build_engine_nhwc.py \
  --onnx your_model.onnx \
  --engine your_model.plan \
  --fp16 \
  --nhwc-mode prefer

# Benchmark
trtexec --loadEngine=your_model.plan --warmUp=500 --iterations=1000
```

## What This Solves

**Before:**
```
Backbone(NCHW) → [Reformat] → Transformer(NHWC) → [Reformat] → Output
                  ↑ Overhead!                      ↑ Overhead!
```

**After:**
```
Backbone(NHWC) → Transformer(NHWC) → Output
                 ↑ No reformats! Faster!
```

## Expected Results

- ✅ 1.3-1.4x speedup for mixed CNN-Transformer models
- ✅ Eliminated reformat nodes
- ✅ Better Tensor Core utilization on Blackwell GPUs

## Files You Need

1. `nhwc_algorithm_selector.py` - The core implementation
2. `build_engine_nhwc.py` - Complete engine builder (optional)

## Next Steps

1. **Test it:** `python test_nhwc_layout.py`
2. **Read more:** See `README.md` for detailed documentation
3. **Get help:** See `ISSUE_4677_SOLUTION.md` for troubleshooting

## Common Issues

**Q: Still seeing reformat nodes?**  
A: Lower the threshold: `min_nhwc_ratio=0.3`

**Q: Performance worse?**  
A: Make sure FP16 is enabled: `config.set_flag(trt.BuilderFlag.FP16)`

**Q: Quantized model issues?**  
A: Enable both: `config.set_flag(trt.BuilderFlag.FP16)` and `config.set_flag(trt.BuilderFlag.INT8)`

## Support

- Full docs: `README.md`
- Solution details: `ISSUE_4677_SOLUTION.md`
- Examples: `example_usage.py`
- Tests: `test_nhwc_layout.py`
