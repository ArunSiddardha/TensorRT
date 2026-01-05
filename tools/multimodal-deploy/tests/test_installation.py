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

"""Test installation and basic functionality."""

import sys
import importlib


def test_imports():
    """Test that all modules can be imported."""
    print("Testing module imports...")
    
    modules = [
        "multimodal_deploy",
        "multimodal_deploy.model_loader",
        "multimodal_deploy.onnx_exporter",
        "multimodal_deploy.trt_builder",
        "multimodal_deploy.triton_config",
        "multimodal_deploy.validator",
        "multimodal_deploy.utils",
        "multimodal_deploy.cli",
    ]
    
    for module_name in modules:
        try:
            importlib.import_module(module_name)
            print(f"  ✓ {module_name}")
        except ImportError as e:
            print(f"  ✗ {module_name}: {e}")
            return False
    
    return True


def test_version():
    """Test version information."""
    print("\nTesting version information...")
    
    try:
        import multimodal_deploy
        print(f"  Version: {multimodal_deploy.__version__}")
        print(f"  Author: {multimodal_deploy.__author__}")
        return True
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        return False


def test_cli():
    """Test CLI availability."""
    print("\nTesting CLI availability...")
    
    try:
        from multimodal_deploy.cli import main
        print("  ✓ CLI main function available")
        return True
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        return False


def test_utils():
    """Test utility functions."""
    print("\nTesting utility functions...")
    
    try:
        from multimodal_deploy.utils import setup_logger, get_device_info
        
        # Test logger
        logger = setup_logger("test")
        print("  ✓ Logger setup successful")
        
        # Test device info
        device_info = get_device_info()
        if device_info.get("available"):
            print(f"  ✓ CUDA available: {device_info['device_count']} device(s)")
        else:
            print(f"  ⚠ CUDA not available: {device_info.get('error')}")
        
        return True
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        return False


def main():
    """Run all tests."""
    print("=" * 80)
    print("TensorRT Multi-Modal Deploy - Installation Test")
    print("=" * 80)
    
    tests = [
        ("Module Imports", test_imports),
        ("Version Information", test_version),
        ("CLI Availability", test_cli),
        ("Utility Functions", test_utils),
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"\n✗ {test_name} failed with exception: {e}")
            results.append((test_name, False))
    
    print("\n" + "=" * 80)
    print("Test Summary")
    print("=" * 80)
    
    for test_name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status}: {test_name}")
    
    all_passed = all(result for _, result in results)
    
    print("=" * 80)
    if all_passed:
        print("✓ All tests passed!")
        return 0
    else:
        print("✗ Some tests failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
