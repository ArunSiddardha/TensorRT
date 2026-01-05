#!/bin/bash

# Example: Building TensorRT Engine with Limited GPU Memory
# This script demonstrates how to use the new --memPoolSize=tacticDRAM option
# to limit GPU memory usage during engine building.

# This is particularly useful for:
# 1. Windows + WSL environments where OS reserves VRAM
# 2. Multi-process scenarios where GPU is shared
# 3. Systems with limited GPU memory

# Example 1: Basic usage with 8GB limit
echo "Example 1: Building engine with 8GB TACTIC_DRAM limit"
trtexec --onnx=model.onnx \
  --saveEngine=engine.trt \
  --memPoolSize=tacticDRAM:8G \
  --fp16

# Example 2: Multiple memory pool limits
echo "Example 2: Setting both TACTIC_DRAM and workspace limits"
trtexec --onnx=model.onnx \
  --saveEngine=engine.trt \
  --memPoolSize=tacticDRAM:8G,workspace:4G \
  --fp16

# Example 3: Conservative limit for Windows + WSL (12GB GPU)
echo "Example 3: Conservative limit for Windows + WSL"
trtexec --onnx=model.onnx \
  --saveEngine=engine.trt \
  --memPoolSize=tacticDRAM:10G \
  --monitorMemory \
  --fp16

# Example 4: Using different size suffixes
echo "Example 4: Using MB suffix"
trtexec --onnx=model.onnx \
  --saveEngine=engine.trt \
  --memPoolSize=tacticDRAM:8192M \
  --fp16

# Example 5: For the original issue (Kunoichi 7B model on 5070 GPU)
echo "Example 5: Original issue scenario"
trtllm-build \
  --checkpoint_dir /path/to/ckpt_kuno \
  --output_dir /path/to/kuno_eng_fp16 \
  --max_batch_size 1 \
  --max_input_len 1024 \
  --max_seq_len 1024 \
  --max_num_tokens 1024 \
  --kv_cache_type paged \
  --paged_kv_cache enable \
  --gpt_attention_plugin float16 \
  --gemm_plugin float16 \
  --monitor_memory \
  --log_level info \
  --memPoolSize=tacticDRAM:10G

echo "All examples completed!"
