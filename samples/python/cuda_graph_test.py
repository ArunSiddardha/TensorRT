#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""
cuda_graph_test.py

This test verifies that CUDA graphs work correctly with TensorRT when tensor
addresses are updated between inferences. This specifically addresses GitHub Issue #4651.

The test creates a simple identity network and runs inference with CUDA graphs,
alternating between two different input buffers to ensure the graph uses the
correct addresses.
"""

import numpy as np
import tensorrt as trt
import torch
from cuda import cudart

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)


def _CUASSERT(cuda_ret):
    """Helper function to check CUDA return values."""
    err = cuda_ret[0]
    if err != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(
            f"CUDA ERROR: {err}, error code reference: "
            "https://nvidia.github.io/cuda-python/module/cudart.html#cuda.cudart.cudaError_t"
        )
    if len(cuda_ret) > 1:
        return cuda_ret[1]
    return None


def build_simple_engine():
    """Build a simple TensorRT engine with an identity operation."""
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1GB

    # Create input tensor
    input_tensor = network.add_input(name="input", dtype=trt.float32, shape=(1, 3, 224, 224))

    # Add identity layer (output = input)
    identity = network.add_identity(input_tensor)
    identity.get_output(0).name = "output"
    network.mark_output(identity.get_output(0))

    # Build engine
    serialized_engine = builder.build_serialized_network(network, config)
    if serialized_engine is None:
        raise RuntimeError("Failed to build engine")

    runtime = trt.Runtime(TRT_LOGGER)
    engine = runtime.deserialize_cuda_engine(serialized_engine)

    return engine


def test_cuda_graph_with_alternating_inputs():
    """
    Test CUDA graph with alternating input patterns.
    
    This test verifies that CUDA graphs work correctly when:
    1. Tensor addresses are updated before each graph launch
    2. Input patterns alternate (simulating the AAAAABBBBBAAAABBBB pattern from issue #4651)
    
    Returns:
        bool: True if test passed, False otherwise
    """
    print("Testing CUDA Graph with alternating input patterns...")

    # Build engine
    engine = build_simple_engine()
    context = engine.create_execution_context()

    # Create CUDA stream
    stream = _CUASSERT(cudart.cudaStreamCreate())

    # Allocate buffers
    shape = (1, 3, 224, 224)
    
    # Create two different input patterns
    input_a = torch.ones(shape, dtype=torch.float32, device='cuda')  # Pattern A: all ones
    input_b = torch.full(shape, 2.0, dtype=torch.float32, device='cuda')  # Pattern B: all twos
    output = torch.empty(shape, dtype=torch.float32, device='cuda')

    # Set initial tensor addresses
    context.set_tensor_address("input", input_a.data_ptr())
    context.set_tensor_address("output", output.data_ptr())

    # Warm up
    context.execute_async_v3(stream)
    _CUASSERT(cudart.cudaStreamSynchronize(stream))

    # Capture CUDA graph
    print("Capturing CUDA graph...")
    _CUASSERT(cudart.cudaStreamBeginCapture(stream, cudart.cudaStreamCaptureMode.cudaStreamCaptureModeGlobal))
    context.execute_async_v3(stream)
    graph = _CUASSERT(cudart.cudaStreamEndCapture(stream))
    graph_instance = _CUASSERT(cudart.cudaGraphInstantiate(graph, 0))
    print("CUDA graph captured successfully")

    # Test alternating pattern: AAAAABBBBBAAAABBBB
    pattern = "AAAAABBBBBAAAABBBB"
    test_passed = True

    for i, p in enumerate(pattern):
        current_input = input_a if p == 'A' else input_b
        expected_value = 1.0 if p == 'A' else 2.0

        # CRITICAL: Update tensor address before launching graph
        # This is the fix for GitHub Issue #4651
        context.set_tensor_address("input", current_input.data_ptr())
        context.set_tensor_address("output", output.data_ptr())

        # Launch graph
        _CUASSERT(cudart.cudaGraphLaunch(graph_instance, stream))
        _CUASSERT(cudart.cudaStreamSynchronize(stream))

        # Verify output
        output_cpu = output.cpu().numpy()
        
        # Check first few values
        if not np.allclose(output_cpu[:, :, :10, :10], expected_value, atol=1e-5):
            print(f"FAILED at iteration {i} (pattern {p}): "
                  f"Expected {expected_value}, got {output_cpu[0, 0, 0, 0]}")
            test_passed = False
        else:
            print(f"Iteration {i} (pattern {p}): PASSED")

    # Cleanup
    _CUASSERT(cudart.cudaGraphExecDestroy(graph_instance))
    _CUASSERT(cudart.cudaGraphDestroy(graph))
    _CUASSERT(cudart.cudaStreamDestroy(stream))

    if test_passed:
        print("\n✓ Test PASSED: CUDA graph correctly handles alternating input patterns")
    else:
        print("\n✗ Test FAILED: CUDA graph produced incorrect results")

    return test_passed


def test_without_address_update():
    """
    Test CUDA graph WITHOUT updating addresses (demonstrates the bug).
    
    This test intentionally does NOT update tensor addresses before graph launch
    to demonstrate the bug described in GitHub Issue #4651.
    
    Returns:
        bool: True if bug is reproduced (test detects incorrect behavior), False otherwise
    """
    print("\n" + "="*70)
    print("Testing CUDA Graph WITHOUT address updates (demonstrating the bug)...")
    print("="*70)

    # Build engine
    engine = build_simple_engine()
    context = engine.create_execution_context()

    # Create CUDA stream
    stream = _CUASSERT(cudart.cudaStreamCreate())

    # Allocate buffers
    shape = (1, 3, 224, 224)
    
    # Create two different input patterns
    input_a = torch.ones(shape, dtype=torch.float32, device='cuda')
    input_b = torch.full(shape, 2.0, dtype=torch.float32, device='cuda')
    output = torch.empty(shape, dtype=torch.float32, device='cuda')

    # Set initial tensor addresses with input_a
    context.set_tensor_address("input", input_a.data_ptr())
    context.set_tensor_address("output", output.data_ptr())

    # Warm up
    context.execute_async_v3(stream)
    _CUASSERT(cudart.cudaStreamSynchronize(stream))

    # Capture CUDA graph with input_a
    _CUASSERT(cudart.cudaStreamBeginCapture(stream, cudart.cudaStreamCaptureMode.cudaStreamCaptureModeGlobal))
    context.execute_async_v3(stream)
    graph = _CUASSERT(cudart.cudaStreamEndCapture(stream))
    graph_instance = _CUASSERT(cudart.cudaGraphInstantiate(graph, 0))

    # Now try to use input_b WITHOUT updating the address
    print("\nLaunching graph with input_b WITHOUT updating tensor address...")
    print("(Graph was captured with input_a)")
    
    # BUG: We don't update the tensor address here!
    # context.set_tensor_address("input", input_b.data_ptr())  # <-- This line is commented out
    
    _CUASSERT(cudart.cudaGraphLaunch(graph_instance, stream))
    _CUASSERT(cudart.cudaStreamSynchronize(stream))

    # Check output
    output_cpu = output.cpu().numpy()
    
    # The output should be 2.0 (from input_b), but will likely be 1.0 (from input_a)
    # because the graph still uses the captured address
    if np.allclose(output_cpu[:, :, :10, :10], 1.0, atol=1e-5):
        print(f"✓ Bug reproduced: Output is {output_cpu[0, 0, 0, 0]} (expected 2.0, got 1.0)")
        print("  This demonstrates the issue from GitHub Issue #4651")
        bug_reproduced = True
    else:
        print(f"✗ Bug not reproduced: Output is {output_cpu[0, 0, 0, 0]}")
        bug_reproduced = False

    # Cleanup
    _CUASSERT(cudart.cudaGraphExecDestroy(graph_instance))
    _CUASSERT(cudart.cudaGraphDestroy(graph))
    _CUASSERT(cudart.cudaStreamDestroy(stream))

    return bug_reproduced


def main():
    """Run all tests."""
    print("=== CUDA Graph Test for GitHub Issue #4651 ===")
    print("This test verifies that CUDA graphs work correctly when tensor")
    print("addresses are updated between inferences.\n")

    # First, demonstrate the bug
    bug_reproduced = test_without_address_update()
    
    # Then, show the fix
    print("\n" + "="*70)
    print("Testing with the FIX (updating addresses before graph launch)...")
    print("="*70)
    test_passed = test_cuda_graph_with_alternating_inputs()

    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    if bug_reproduced:
        print("✓ Successfully demonstrated the bug (without address updates)")
    else:
        print("✗ Could not reproduce the bug")
    
    if test_passed:
        print("✓ Fix verified: Test passed with address updates")
    else:
        print("✗ Fix failed: Test failed even with address updates")
    
    print("\nConclusion: Always call set_tensor_address() before cudaGraphLaunch()")
    
    return 0 if test_passed else 1


if __name__ == "__main__":
    exit(main())
