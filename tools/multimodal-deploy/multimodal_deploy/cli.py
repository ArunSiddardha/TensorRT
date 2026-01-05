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

"""Command-line interface for multi-modal model deployment."""

import sys
import click
import yaml
from pathlib import Path
from typing import Optional

from .model_loader import ModelLoader
from .onnx_exporter import ONNXExporter
from .trt_builder import TRTBuilder
from .triton_config import TritonConfig
from .validator import ModelValidator
from .utils import setup_logger, get_device_info, create_output_directory

logger = setup_logger(__name__)


@click.command()
@click.option(
    '--model',
    required=True,
    help='Model name (HuggingFace) or local path'
)
@click.option(
    '--revision',
    default=None,
    help='Model revision/commit hash'
)
@click.option(
    '--config',
    type=click.Path(exists=True),
    help='Configuration file path (YAML)'
)
@click.option(
    '--output-dir',
    default='./models',
    help='Output directory for models'
)
@click.option(
    '--enable-triton',
    is_flag=True,
    help='Enable Triton Server deployment'
)
@click.option(
    '--enable-fp16',
    is_flag=True,
    help='Enable FP16 precision'
)
@click.option(
    '--enable-int8',
    is_flag=True,
    help='Enable INT8 quantization'
)
@click.option(
    '--calibration-data',
    type=click.Path(exists=True),
    help='Calibration data for INT8'
)
@click.option(
    '--auto-profiles',
    is_flag=True,
    help='Auto-detect optimal shape profiles'
)
@click.option(
    '--validate',
    is_flag=True,
    help='Run validation after deployment'
)
@click.option(
    '--verbose',
    is_flag=True,
    help='Enable verbose logging'
)
def main(
    model: str,
    revision: Optional[str],
    config: Optional[str],
    output_dir: str,
    enable_triton: bool,
    enable_fp16: bool,
    enable_int8: bool,
    calibration_data: Optional[str],
    auto_profiles: bool,
    validate: bool,
    verbose: bool,
):
    """
    TensorRT Multi-Modal Model Deployment Tool
    
    One-click containerized workflow for deploying multi-modal models using
    ONNX → TensorRT → Triton Server pipeline.
    """
    # Setup logging
    import logging
    if verbose:
        logger.setLevel(logging.DEBUG)
    
    logger.info("=" * 80)
    logger.info("TensorRT Multi-Modal Model Deployment")
    logger.info("=" * 80)
    
    # Load configuration if provided
    config_dict = {}
    if config:
        logger.info(f"Loading configuration from: {config}")
        with open(config, 'r') as f:
            config_dict = yaml.safe_load(f)
    
    # Display device information
    device_info = get_device_info()
    if device_info.get("available"):
        logger.info(f"CUDA available: {device_info['device_count']} device(s)")
        for device in device_info['devices']:
            logger.info(
                f"  GPU {device['id']}: {device['name']} "
                f"(Compute {device['compute_capability']}, "
                f"{device['total_memory_gb']:.2f} GB)"
            )
    else:
        logger.error("CUDA not available!")
        logger.error(f"Error: {device_info.get('error')}")
        sys.exit(1)
    
    # Create output directory
    output_path = create_output_directory(output_dir)
    logger.info(f"Output directory: {output_path}")
    
    try:
        # Step 1: Load model
        logger.info("\n" + "=" * 80)
        logger.info("Step 1: Loading Model")
        logger.info("=" * 80)
        
        model_loader = ModelLoader(
            model_name_or_path=model,
            revision=revision,
            cache_dir=config_dict.get('cache_dir'),
        )
        model_dict = model_loader.load()
        
        logger.info(f"✓ Model loaded successfully (type: {model_dict['type']})")
        
        # Step 2: Export to ONNX
        logger.info("\n" + "=" * 80)
        logger.info("Step 2: Exporting to ONNX")
        logger.info("=" * 80)
        
        onnx_path = output_path / f"{Path(model).name.replace('/', '_')}.onnx"
        
        onnx_config = config_dict.get('onnx', {})
        exporter = ONNXExporter(
            model=model_dict['model'],
            model_type=model_dict['type'],
            opset_version=onnx_config.get('opset_version', 17),
        )
        
        onnx_path = exporter.export(
            output_path=str(onnx_path),
            dynamic_axes=onnx_config.get('dynamic_axes'),
            validate=True,
        )
        
        logger.info(f"✓ ONNX export successful: {onnx_path}")
        
        # Optimize ONNX
        if config_dict.get('optimize_onnx', True):
            onnx_path = exporter.optimize_onnx(onnx_path)
        
        # Step 3: Build TensorRT engine
        logger.info("\n" + "=" * 80)
        logger.info("Step 3: Building TensorRT Engine")
        logger.info("=" * 80)
        
        engine_path = output_path / f"{Path(model).name.replace('/', '_')}.engine"
        
        # Determine precision
        precision = "fp32"
        if enable_fp16:
            precision = "fp16"
        elif enable_int8:
            precision = "int8"
        
        trt_config = config_dict.get('tensorrt', {})
        builder = TRTBuilder(
            onnx_path=onnx_path,
            precision=precision,
            max_workspace_size=trt_config.get('workspace_size', 4) * (1024 ** 3),
        )
        
        # Get optimization profiles
        profiles = None
        if auto_profiles:
            profiles = builder.auto_detect_profiles(
                batch_sizes=trt_config.get('batch_sizes', [1, 4, 8])
            )
        elif 'profiles' in trt_config:
            profiles = trt_config['profiles']
        
        engine_path = builder.build(
            output_path=str(engine_path),
            max_batch_size=trt_config.get('max_batch_size', 8),
            profiles=profiles,
            calibration_cache=calibration_data,
        )
        
        logger.info(f"✓ TensorRT engine built successfully: {engine_path}")
        
        # Get engine info
        engine_info = builder.get_engine_info(engine_path)
        logger.info(f"Engine info: {engine_info}")
        
        # Step 4: Setup Triton Server (if enabled)
        if enable_triton:
            logger.info("\n" + "=" * 80)
            logger.info("Step 4: Setting up Triton Server")
            logger.info("=" * 80)
            
            model_name = Path(model).name.replace('/', '_')
            triton_config = TritonConfig(
                model_name=model_name,
                engine_path=engine_path,
                max_batch_size=trt_config.get('max_batch_size', 8),
            )
            
            triton_dir = output_path / "triton_models"
            triton_config_dict = config_dict.get('triton', {})
            
            model_repo = triton_config.generate(
                output_dir=str(triton_dir),
                inputs=triton_config_dict.get('inputs'),
                outputs=triton_config_dict.get('outputs'),
                instance_group=triton_config_dict.get('instance_group'),
                dynamic_batching=triton_config_dict.get('dynamic_batching'),
                optimization=triton_config_dict.get('optimization'),
            )
            
            logger.info(f"✓ Triton model repository created: {model_repo}")
            logger.info("\nTo start Triton Server:")
            logger.info(f"  tritonserver --model-repository={triton_dir}")
        
        # Step 5: Validation (if enabled)
        if validate:
            logger.info("\n" + "=" * 80)
            logger.info("Step 5: Validation")
            logger.info("=" * 80)
            
            validator = ModelValidator(tolerance=1e-3)
            
            # Generate dummy input for validation
            import numpy as np
            dummy_input = {"input": np.random.randn(1, 3, 224, 224).astype(np.float32)}
            
            # Validate ONNX
            onnx_results = validator.validate_onnx_export(
                pytorch_model=model_dict['model'],
                onnx_path=onnx_path,
                input_data=dummy_input,
            )
            
            if onnx_results.get('passed'):
                logger.info("✓ ONNX validation passed")
            else:
                logger.warning("✗ ONNX validation failed")
            
            # Validate TensorRT
            trt_results = validator.validate_trt_engine(
                onnx_path=onnx_path,
                engine_path=engine_path,
                input_data=dummy_input,
            )
            
            if trt_results.get('passed'):
                logger.info("✓ TensorRT validation passed")
            else:
                logger.warning("✗ TensorRT validation failed")
        
        # Summary
        logger.info("\n" + "=" * 80)
        logger.info("Deployment Summary")
        logger.info("=" * 80)
        logger.info(f"Model: {model}")
        logger.info(f"ONNX: {onnx_path}")
        logger.info(f"TensorRT Engine: {engine_path}")
        if enable_triton:
            logger.info(f"Triton Model Repository: {triton_dir}")
        logger.info("=" * 80)
        logger.info("✓ Deployment completed successfully!")
        
    except Exception as e:
        logger.error(f"\n✗ Deployment failed: {e}")
        if verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
