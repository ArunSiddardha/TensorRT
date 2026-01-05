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

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="trt-multimodal-deploy",
    version="1.0.0",
    author="NVIDIA CORPORATION",
    description="One-click containerized workflow for multi-modal model deployment using TensorRT and Triton Server",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/NVIDIA/TensorRT",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: Apache Software License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
    ],
    python_requires=">=3.10",
    install_requires=[
        "tensorrt>=10.0.0",
        "onnx>=1.15.0",
        "onnxruntime-gpu>=1.17.0",
        "torch>=2.0.0",
        "transformers>=4.35.0",
        "diffusers>=0.25.0",
        "accelerate>=0.25.0",
        "safetensors>=0.4.0",
        "huggingface-hub>=0.20.0",
        "pyyaml>=6.0",
        "click>=8.0.0",
        "colorama>=0.4.6",
        "tqdm>=4.65.0",
        "numpy>=1.24.0",
        "pillow>=10.0.0",
        "requests>=2.31.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
            "mypy>=1.5.0",
        ],
        "triton": [
            "tritonclient[all]>=2.40.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "trt-multimodal-deploy=multimodal_deploy.cli:main",
        ],
    },
    include_package_data=True,
    package_data={
        "multimodal_deploy": ["configs/*.yaml"],
    },
)
