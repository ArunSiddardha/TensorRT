#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""Utility functions for multi-modal deployment."""

import logging
import sys
from pathlib import Path
from typing import Dict, Any, Optional
import colorama
from colorama import Fore, Style

colorama.init(autoreset=True)


def setup_logger(name: str, level: int = logging.INFO, log_file: Optional[str] = None) -> logging.Logger:
    """
    Setup a logger with colored output.
    
    Args:
        name: Logger name
        level: Logging level
        log_file: Optional log file path
        
    Returns:
        Configured logger
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Console handler with colors
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    
    class ColoredFormatter(logging.Formatter):
        COLORS = {
            'DEBUG': Fore.CYAN,
            'INFO': Fore.GREEN,
            'WARNING': Fore.YELLOW,
            'ERROR': Fore.RED,
            'CRITICAL': Fore.RED + Style.BRIGHT,
        }
        
        def format(self, record):
            levelname = record.levelname
            if levelname in self.COLORS:
                record.levelname = f"{self.COLORS[levelname]}{levelname}{Style.RESET_ALL}"
            return super().format(record)
    
    console_formatter = ColoredFormatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)
    
    # File handler if specified
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)
    
    return logger


def get_device_info() -> Dict[str, Any]:
    """
    Get CUDA device information.
    
    Returns:
        Dictionary with device information
    """
    try:
        import torch
        
        if not torch.cuda.is_available():
            return {
                "available": False,
                "error": "CUDA not available"
            }
        
        device_count = torch.cuda.device_count()
        devices = []
        
        for i in range(device_count):
            props = torch.cuda.get_device_properties(i)
            devices.append({
                "id": i,
                "name": props.name,
                "compute_capability": f"{props.major}.{props.minor}",
                "total_memory_gb": props.total_memory / (1024**3),
                "multi_processor_count": props.multi_processor_count,
            })
        
        return {
            "available": True,
            "device_count": device_count,
            "devices": devices,
            "cuda_version": torch.version.cuda,
        }
    except Exception as e:
        return {
            "available": False,
            "error": str(e)
        }


def validate_model_path(model_path: str) -> Path:
    """
    Validate and return Path object for model.
    
    Args:
        model_path: Model path string
        
    Returns:
        Validated Path object
        
    Raises:
        ValueError: If path is invalid
    """
    path = Path(model_path)
    if not path.exists():
        raise ValueError(f"Model path does not exist: {model_path}")
    return path


def create_output_directory(output_dir: str, exist_ok: bool = True) -> Path:
    """
    Create output directory if it doesn't exist.
    
    Args:
        output_dir: Output directory path
        exist_ok: Whether to allow existing directory
        
    Returns:
        Path object for output directory
    """
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=exist_ok)
    return path


def format_bytes(bytes_value: int) -> str:
    """
    Format bytes to human-readable string.
    
    Args:
        bytes_value: Number of bytes
        
    Returns:
        Formatted string (e.g., "1.5 GB")
    """
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if bytes_value < 1024.0:
            return f"{bytes_value:.2f} {unit}"
        bytes_value /= 1024.0
    return f"{bytes_value:.2f} PB"


def get_model_type(model_name: str) -> str:
    """
    Infer model type from model name.
    
    Args:
        model_name: Model name or path
        
    Returns:
        Model type string
    """
    model_name_lower = model_name.lower()
    
    if any(x in model_name_lower for x in ['flux', 'stable-diffusion', 'sdxl']):
        return 'diffusion'
    elif any(x in model_name_lower for x in ['qwen-vl', 'llava', 'clip']):
        return 'multimodal'
    elif any(x in model_name_lower for x in ['whisper', 'wav2vec']):
        return 'audio'
    elif any(x in model_name_lower for x in ['bert', 'gpt', 't5', 'llama']):
        return 'nlp'
    elif any(x in model_name_lower for x in ['vit', 'resnet', 'efficientnet']):
        return 'vision'
    else:
        return 'unknown'


def check_operator_support(onnx_model_path: str) -> Dict[str, Any]:
    """
    Check ONNX operator support in TensorRT.
    
    Args:
        onnx_model_path: Path to ONNX model
        
    Returns:
        Dictionary with operator support information
    """
    try:
        import onnx
        
        model = onnx.load(onnx_model_path)
        operators = set()
        
        for node in model.graph.node:
            operators.add(node.op_type)
        
        # Known unsupported operators
        unsupported = {
            'OneHot', 'IsNaN', 'IsInf', 'NonZero', 'Unique',
            'TopK', 'RoiAlign', 'NonMaxSuppression'
        }
        
        found_unsupported = operators.intersection(unsupported)
        
        return {
            "total_operators": len(operators),
            "operators": sorted(list(operators)),
            "unsupported": sorted(list(found_unsupported)),
            "has_unsupported": len(found_unsupported) > 0,
        }
    except Exception as e:
        return {
            "error": str(e)
        }


def estimate_memory_requirements(
    batch_size: int,
    input_shapes: Dict[str, tuple],
    dtype: str = "fp16"
) -> Dict[str, float]:
    """
    Estimate memory requirements for model inference.
    
    Args:
        batch_size: Batch size
        input_shapes: Dictionary of input shapes
        dtype: Data type (fp32, fp16, int8)
        
    Returns:
        Dictionary with memory estimates in GB
    """
    dtype_sizes = {
        "fp32": 4,
        "fp16": 2,
        "int8": 1,
    }
    
    bytes_per_element = dtype_sizes.get(dtype, 4)
    
    total_elements = 0
    for shape in input_shapes.values():
        elements = batch_size
        for dim in shape:
            elements *= dim
        total_elements += elements
    
    input_memory = (total_elements * bytes_per_element) / (1024**3)
    
    # Rough estimates for activations and weights
    activation_memory = input_memory * 10  # Typical multiplier
    weight_memory = input_memory * 5  # Typical multiplier
    
    return {
        "input_memory_gb": input_memory,
        "estimated_activation_memory_gb": activation_memory,
        "estimated_weight_memory_gb": weight_memory,
        "total_estimated_gb": input_memory + activation_memory + weight_memory,
    }
