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

"""Model loading utilities for various sources."""

import os
from pathlib import Path
from typing import Any, Dict, Optional, Union
import torch
from .utils import setup_logger, get_model_type

logger = setup_logger(__name__)


class ModelLoader:
    """Load models from various sources (HuggingFace, local, etc.)."""
    
    def __init__(
        self,
        model_name_or_path: str,
        revision: Optional[str] = None,
        cache_dir: Optional[str] = None,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.float16,
    ):
        """
        Initialize ModelLoader.
        
        Args:
            model_name_or_path: Model name (HuggingFace) or local path
            revision: Model revision/commit hash
            cache_dir: Cache directory for downloaded models
            device: Device to load model on
            torch_dtype: PyTorch data type
        """
        self.model_name_or_path = model_name_or_path
        self.revision = revision
        self.cache_dir = cache_dir
        self.device = device
        self.torch_dtype = torch_dtype
        self.model_type = get_model_type(model_name_or_path)
        
        logger.info(f"Initializing ModelLoader for: {model_name_or_path}")
        logger.info(f"Detected model type: {self.model_type}")
    
    def load(self) -> Dict[str, Any]:
        """
        Load model based on detected type.
        
        Returns:
            Dictionary containing model and related components
        """
        if self.model_type == "diffusion":
            return self._load_diffusion_model()
        elif self.model_type == "multimodal":
            return self._load_multimodal_model()
        elif self.model_type == "audio":
            return self._load_audio_model()
        elif self.model_type == "nlp":
            return self._load_nlp_model()
        elif self.model_type == "vision":
            return self._load_vision_model()
        else:
            return self._load_generic_model()
    
    def _load_diffusion_model(self) -> Dict[str, Any]:
        """Load diffusion models (Stable Diffusion, FLUX, etc.)."""
        try:
            from diffusers import DiffusionPipeline
            
            logger.info("Loading diffusion model...")
            
            pipeline = DiffusionPipeline.from_pretrained(
                self.model_name_or_path,
                revision=self.revision,
                cache_dir=self.cache_dir,
                torch_dtype=self.torch_dtype,
            )
            
            if self.device == "cuda":
                pipeline = pipeline.to(self.device)
            
            return {
                "type": "diffusion",
                "pipeline": pipeline,
                "model": pipeline.unet if hasattr(pipeline, "unet") else pipeline.transformer,
                "vae": pipeline.vae if hasattr(pipeline, "vae") else None,
                "text_encoder": pipeline.text_encoder if hasattr(pipeline, "text_encoder") else None,
                "tokenizer": pipeline.tokenizer if hasattr(pipeline, "tokenizer") else None,
            }
        except Exception as e:
            logger.error(f"Failed to load diffusion model: {e}")
            raise
    
    def _load_multimodal_model(self) -> Dict[str, Any]:
        """Load multi-modal models (Qwen-VL, LLaVA, CLIP, etc.)."""
        try:
            from transformers import AutoModel, AutoProcessor, AutoTokenizer
            
            logger.info("Loading multi-modal model...")
            
            model = AutoModel.from_pretrained(
                self.model_name_or_path,
                revision=self.revision,
                cache_dir=self.cache_dir,
                torch_dtype=self.torch_dtype,
                trust_remote_code=True,
            )
            
            if self.device == "cuda":
                model = model.to(self.device)
            
            # Try to load processor, fallback to tokenizer
            try:
                processor = AutoProcessor.from_pretrained(
                    self.model_name_or_path,
                    revision=self.revision,
                    cache_dir=self.cache_dir,
                    trust_remote_code=True,
                )
            except:
                processor = AutoTokenizer.from_pretrained(
                    self.model_name_or_path,
                    revision=self.revision,
                    cache_dir=self.cache_dir,
                    trust_remote_code=True,
                )
            
            return {
                "type": "multimodal",
                "model": model,
                "processor": processor,
            }
        except Exception as e:
            logger.error(f"Failed to load multi-modal model: {e}")
            raise
    
    def _load_audio_model(self) -> Dict[str, Any]:
        """Load audio models (Whisper, Wav2Vec2, etc.)."""
        try:
            from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
            
            logger.info("Loading audio model...")
            
            model = AutoModelForSpeechSeq2Seq.from_pretrained(
                self.model_name_or_path,
                revision=self.revision,
                cache_dir=self.cache_dir,
                torch_dtype=self.torch_dtype,
            )
            
            if self.device == "cuda":
                model = model.to(self.device)
            
            processor = AutoProcessor.from_pretrained(
                self.model_name_or_path,
                revision=self.revision,
                cache_dir=self.cache_dir,
            )
            
            return {
                "type": "audio",
                "model": model,
                "processor": processor,
            }
        except Exception as e:
            logger.error(f"Failed to load audio model: {e}")
            raise
    
    def _load_nlp_model(self) -> Dict[str, Any]:
        """Load NLP models (BERT, GPT, T5, etc.)."""
        try:
            from transformers import AutoModel, AutoTokenizer
            
            logger.info("Loading NLP model...")
            
            model = AutoModel.from_pretrained(
                self.model_name_or_path,
                revision=self.revision,
                cache_dir=self.cache_dir,
                torch_dtype=self.torch_dtype,
            )
            
            if self.device == "cuda":
                model = model.to(self.device)
            
            tokenizer = AutoTokenizer.from_pretrained(
                self.model_name_or_path,
                revision=self.revision,
                cache_dir=self.cache_dir,
            )
            
            return {
                "type": "nlp",
                "model": model,
                "tokenizer": tokenizer,
            }
        except Exception as e:
            logger.error(f"Failed to load NLP model: {e}")
            raise
    
    def _load_vision_model(self) -> Dict[str, Any]:
        """Load vision models (ViT, ResNet, etc.)."""
        try:
            from transformers import AutoModel, AutoImageProcessor
            
            logger.info("Loading vision model...")
            
            model = AutoModel.from_pretrained(
                self.model_name_or_path,
                revision=self.revision,
                cache_dir=self.cache_dir,
                torch_dtype=self.torch_dtype,
            )
            
            if self.device == "cuda":
                model = model.to(self.device)
            
            processor = AutoImageProcessor.from_pretrained(
                self.model_name_or_path,
                revision=self.revision,
                cache_dir=self.cache_dir,
            )
            
            return {
                "type": "vision",
                "model": model,
                "processor": processor,
            }
        except Exception as e:
            logger.error(f"Failed to load vision model: {e}")
            raise
    
    def _load_generic_model(self) -> Dict[str, Any]:
        """Load generic PyTorch model."""
        try:
            logger.info("Loading generic model...")
            
            if Path(self.model_name_or_path).exists():
                # Load from local path
                model = torch.load(self.model_name_or_path, map_location=self.device)
            else:
                # Try HuggingFace AutoModel
                from transformers import AutoModel
                model = AutoModel.from_pretrained(
                    self.model_name_or_path,
                    revision=self.revision,
                    cache_dir=self.cache_dir,
                    torch_dtype=self.torch_dtype,
                )
                if self.device == "cuda":
                    model = model.to(self.device)
            
            return {
                "type": "generic",
                "model": model,
            }
        except Exception as e:
            logger.error(f"Failed to load generic model: {e}")
            raise
