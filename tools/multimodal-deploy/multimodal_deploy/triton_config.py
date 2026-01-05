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

"""Triton Inference Server configuration generator."""

import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional
from .utils import setup_logger

logger = setup_logger(__name__)


class TritonConfig:
    """Generate Triton Inference Server model repository and configuration."""
    
    def __init__(
        self,
        model_name: str,
        engine_path: str,
        max_batch_size: int = 8,
        platform: str = "tensorrt_plan",
    ):
        """
        Initialize TritonConfig.
        
        Args:
            model_name: Model name for Triton
            engine_path: Path to TensorRT engine
            max_batch_size: Maximum batch size
            platform: Triton platform (tensorrt_plan, onnxruntime_onnx, etc.)
        """
        self.model_name = model_name
        self.engine_path = engine_path
        self.max_batch_size = max_batch_size
        self.platform = platform
        
        if not Path(engine_path).exists():
            raise FileNotFoundError(f"Engine file not found: {engine_path}")
        
        logger.info(f"Initializing TritonConfig for model: {model_name}")
    
    def generate(
        self,
        output_dir: str,
        inputs: Optional[List[Dict[str, Any]]] = None,
        outputs: Optional[List[Dict[str, Any]]] = None,
        instance_group: Optional[List[Dict[str, Any]]] = None,
        dynamic_batching: Optional[Dict[str, Any]] = None,
        optimization: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Generate Triton model repository.
        
        Args:
            output_dir: Output directory for model repository
            inputs: List of input configurations
            outputs: List of output configurations
            instance_group: Instance group configuration
            dynamic_batching: Dynamic batching configuration
            optimization: Optimization configuration
            
        Returns:
            Path to model repository
        """
        logger.info(f"Generating Triton model repository: {output_dir}")
        
        # Create model repository structure
        model_dir = Path(output_dir) / self.model_name
        version_dir = model_dir / "1"
        version_dir.mkdir(parents=True, exist_ok=True)
        
        # Copy engine to version directory
        engine_dest = version_dir / "model.plan"
        shutil.copy2(self.engine_path, engine_dest)
        logger.info(f"Copied engine to: {engine_dest}")
        
        # Generate config.pbtxt
        config_path = model_dir / "config.pbtxt"
        config_content = self._generate_config(
            inputs=inputs,
            outputs=outputs,
            instance_group=instance_group,
            dynamic_batching=dynamic_batching,
            optimization=optimization,
        )
        
        with open(config_path, 'w') as f:
            f.write(config_content)
        
        logger.info(f"Generated config: {config_path}")
        logger.info(f"Model repository ready at: {model_dir}")
        
        return str(model_dir)
    
    def _generate_config(
        self,
        inputs: Optional[List[Dict[str, Any]]] = None,
        outputs: Optional[List[Dict[str, Any]]] = None,
        instance_group: Optional[List[Dict[str, Any]]] = None,
        dynamic_batching: Optional[Dict[str, Any]]] = None,
        optimization: Optional[Dict[str, Any]]] = None,
    ) -> str:
        """
        Generate config.pbtxt content.
        
        Args:
            inputs: List of input configurations
            outputs: List of output configurations
            instance_group: Instance group configuration
            dynamic_batching: Dynamic batching configuration
            optimization: Optimization configuration
            
        Returns:
            Config file content
        """
        config_lines = [
            f'name: "{self.model_name}"',
            f'platform: "{self.platform}"',
            f'max_batch_size: {self.max_batch_size}',
            '',
        ]
        
        # Input configuration
        if inputs:
            for input_config in inputs:
                config_lines.extend([
                    'input [',
                    '  {',
                    f'    name: "{input_config["name"]}"',
                    f'    data_type: {input_config.get("data_type", "TYPE_FP32")}',
                    f'    dims: [{", ".join(map(str, input_config["dims"]))}]',
                    '  }',
                    ']',
                ])
        else:
            # Default input
            config_lines.extend([
                'input [',
                '  {',
                '    name: "input"',
                '    data_type: TYPE_FP32',
                '    dims: [-1]',
                '  }',
                ']',
            ])
        
        config_lines.append('')
        
        # Output configuration
        if outputs:
            for output_config in outputs:
                config_lines.extend([
                    'output [',
                    '  {',
                    f'    name: "{output_config["name"]}"',
                    f'    data_type: {output_config.get("data_type", "TYPE_FP32")}',
                    f'    dims: [{", ".join(map(str, output_config["dims"]))}]',
                    '  }',
                    ']',
                ])
        else:
            # Default output
            config_lines.extend([
                'output [',
                '  {',
                '    name: "output"',
                '    data_type: TYPE_FP32',
                '    dims: [-1]',
                '  }',
                ']',
            ])
        
        config_lines.append('')
        
        # Instance group configuration
        if instance_group:
            for group in instance_group:
                config_lines.extend([
                    'instance_group [',
                    '  {',
                    f'    count: {group.get("count", 1)}',
                    f'    kind: {group.get("kind", "KIND_GPU")}',
                ])
                
                if 'gpus' in group:
                    config_lines.append(f'    gpus: [{", ".join(map(str, group["gpus"]))}]')
                
                config_lines.extend([
                    '  }',
                    ']',
                ])
        else:
            # Default instance group
            config_lines.extend([
                'instance_group [',
                '  {',
                '    count: 1',
                '    kind: KIND_GPU',
                '  }',
                ']',
            ])
        
        config_lines.append('')
        
        # Dynamic batching configuration
        if dynamic_batching:
            config_lines.extend([
                'dynamic_batching {',
            ])
            
            if 'preferred_batch_size' in dynamic_batching:
                sizes = ', '.join(map(str, dynamic_batching['preferred_batch_size']))
                config_lines.append(f'  preferred_batch_size: [{sizes}]')
            
            if 'max_queue_delay_microseconds' in dynamic_batching:
                config_lines.append(
                    f'  max_queue_delay_microseconds: {dynamic_batching["max_queue_delay_microseconds"]}'
                )
            
            config_lines.extend([
                '}',
                '',
            ])
        
        # Optimization configuration
        if optimization:
            config_lines.extend([
                'optimization {',
            ])
            
            if 'cuda' in optimization:
                config_lines.extend([
                    '  cuda {',
                ])
                
                cuda_config = optimization['cuda']
                if 'graphs' in cuda_config:
                    config_lines.append(f'    graphs: {cuda_config["graphs"]}')
                if 'busy_wait_events' in cuda_config:
                    config_lines.append(f'    busy_wait_events: {cuda_config["busy_wait_events"]}')
                
                config_lines.extend([
                    '  }',
                ])
            
            if 'execution_accelerators' in optimization:
                config_lines.extend([
                    '  execution_accelerators {',
                ])
                
                for accel in optimization['execution_accelerators']:
                    config_lines.extend([
                        f'    gpu_execution_accelerator: [',
                        f'      {{',
                        f'        name: "{accel["name"]}"',
                    ])
                    
                    if 'parameters' in accel:
                        for key, value in accel['parameters'].items():
                            config_lines.append(f'        parameters {{ key: "{key}" value: "{value}" }}')
                    
                    config_lines.extend([
                        f'      }}',
                        f'    ]',
                    ])
                
                config_lines.extend([
                    '  }',
                ])
            
            config_lines.extend([
                '}',
                '',
            ])
        
        return '\n'.join(config_lines)
    
    def validate_config(self, config_path: str) -> bool:
        """
        Validate Triton configuration.
        
        Args:
            config_path: Path to config.pbtxt
            
        Returns:
            True if valid, False otherwise
        """
        try:
            # Basic validation - check if file exists and is readable
            with open(config_path, 'r') as f:
                content = f.read()
            
            # Check for required fields
            required_fields = ['name:', 'platform:', 'max_batch_size:']
            for field in required_fields:
                if field not in content:
                    logger.error(f"Missing required field: {field}")
                    return False
            
            logger.info("Configuration validation passed")
            return True
            
        except Exception as e:
            logger.error(f"Configuration validation failed: {e}")
            return False
    
    def generate_ensemble_config(
        self,
        output_dir: str,
        ensemble_name: str,
        models: List[Dict[str, Any]],
    ) -> str:
        """
        Generate ensemble model configuration.
        
        Args:
            output_dir: Output directory for model repository
            ensemble_name: Name of ensemble model
            models: List of model configurations in ensemble
            
        Returns:
            Path to ensemble model directory
        """
        logger.info(f"Generating ensemble configuration: {ensemble_name}")
        
        # Create ensemble model directory
        ensemble_dir = Path(output_dir) / ensemble_name
        ensemble_dir.mkdir(parents=True, exist_ok=True)
        
        # Generate ensemble config
        config_lines = [
            f'name: "{ensemble_name}"',
            'platform: "ensemble"',
            'max_batch_size: 0',
            '',
        ]
        
        # Add input/output specifications
        # (This would be customized based on the ensemble structure)
        
        config_lines.extend([
            'ensemble_scheduling {',
            '  step [',
        ])
        
        for i, model in enumerate(models):
            config_lines.extend([
                '    {',
                f'      model_name: "{model["name"]}"',
                f'      model_version: {model.get("version", -1)}',
            ])
            
            if 'input_map' in model:
                for key, value in model['input_map'].items():
                    config_lines.append(f'      input_map {{ key: "{key}" value: "{value}" }}')
            
            if 'output_map' in model:
                for key, value in model['output_map'].items():
                    config_lines.append(f'      output_map {{ key: "{key}" value: "{value}" }}')
            
            config_lines.extend([
                '    }',
            ])
        
        config_lines.extend([
            '  ]',
            '}',
        ])
        
        config_path = ensemble_dir / "config.pbtxt"
        with open(config_path, 'w') as f:
            f.write('\n'.join(config_lines))
        
        logger.info(f"Generated ensemble config: {config_path}")
        return str(ensemble_dir)
