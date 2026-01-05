#!/usr/bin/env python3
"""
Diagnostic and Fix Tool for Issue #4641: Cask Convolution Dynamic Shape Issue

This tool helps diagnose and automatically apply fixes for the TensorRT
Cask convolution isConsistent error with dynamic shapes.

Usage:
    python issue_4641_diagnostic_tool.py --onnx model.onnx --test
    python issue_4641_diagnostic_tool.py --onnx model.onnx --fix --output fixed_model.onnx
"""

import argparse
import sys
import os
from typing import Dict, List, Tuple, Optional
import subprocess
import json


def check_dependencies():
    """Check if required dependencies are installed."""
    required = {
        'onnx': 'onnx',
        'onnx.helper': 'onnx',
        'onnx.numpy_helper': 'onnx',
        'numpy': 'numpy',
    }
    
    missing = []
    for module, package in required.items():
        try:
            __import__(module)
        except ImportError:
            if package not in missing:
                missing.append(package)
    
    if missing:
        print(f"Error: Missing required packages: {', '.join(missing)}")
        print(f"Install with: pip install {' '.join(missing)}")
        return False
    
    return True


def analyze_onnx_model(onnx_path: str) -> Dict:
    """
    Analyze ONNX model to find problematic convolution layers.
    """
    import onnx
    from onnx import numpy_helper
    
    print(f"\n{'='*80}")
    print(f"Analyzing ONNX model: {onnx_path}")
    print(f"{'='*80}\n")
    
    model = onnx.load(onnx_path)
    graph = model.graph
    
    problematic_convs = []
    all_convs = []
    
    # Analyze each node
    for node in graph.node:
        if node.op_type == 'Conv':
            conv_info = {
                'name': node.name,
                'input': node.input,
                'output': node.output,
                'attributes': {}
            }
            
            # Extract attributes
            for attr in node.attribute:
                if attr.name == 'kernel_shape':
                    conv_info['attributes']['kernel_shape'] = list(attr.ints)
                elif attr.name == 'strides':
                    conv_info['attributes']['strides'] = list(attr.ints)
                elif attr.name == 'pads':
                    conv_info['attributes']['pads'] = list(attr.ints)
                elif attr.name == 'dilations':
                    conv_info['attributes']['dilations'] = list(attr.ints)
            
            all_convs.append(conv_info)
            
            # Check if this matches the problematic pattern
            kernel = conv_info['attributes'].get('kernel_shape', [])
            strides = conv_info['attributes'].get('strides', [])
            pads = conv_info['attributes'].get('pads', [])
            
            # Problematic pattern: kernel=stride, padding=0, kernel>=4
            if (len(kernel) == 2 and len(strides) == 2 and
                kernel[0] == strides[0] and kernel[1] == strides[1] and
                kernel[0] >= 4 and
                sum(pads) == 0):
                
                conv_info['problematic'] = True
                conv_info['reason'] = (
                    f"Kernel={kernel}, Stride={strides}, Padding={pads} "
                    f"may trigger Cask convolution consistency check failure with dynamic shapes"
                )
                problematic_convs.append(conv_info)
    
    # Print results
    print(f"Total Conv layers found: {len(all_convs)}")
    print(f"Potentially problematic Conv layers: {len(problematic_convs)}\n")
    
    if problematic_convs:
        print("Problematic Convolution Layers:")
        print("-" * 80)
        for i, conv in enumerate(problematic_convs, 1):
            print(f"\n{i}. Layer: {conv['name']}")
            print(f"   Kernel: {conv['attributes'].get('kernel_shape', 'N/A')}")
            print(f"   Stride: {conv['attributes'].get('strides', 'N/A')}")
            print(f"   Padding: {conv['attributes'].get('pads', 'N/A')}")
            print(f"   Reason: {conv['reason']}")
    else:
        print("✓ No obviously problematic convolution patterns detected.")
        print("  (The issue may still occur due to other factors)")
    
    # Check for dynamic dimensions
    print(f"\n{'='*80}")
    print("Input Tensor Analysis:")
    print("-" * 80)
    
    has_dynamic = False
    for input_tensor in graph.input:
        shape = []
        for dim in input_tensor.type.tensor_type.shape.dim:
            if dim.dim_param:
                shape.append(f"{dim.dim_param} (dynamic)")
                has_dynamic = True
            else:
                shape.append(str(dim.dim_value))
        
        print(f"  {input_tensor.name}: [{', '.join(shape)}]")
    
    if has_dynamic:
        print("\n⚠ Model has dynamic dimensions - this increases likelihood of the issue")
    
    return {
        'all_convs': all_convs,
        'problematic_convs': problematic_convs,
        'has_dynamic_shapes': has_dynamic
    }


def test_with_polygraphy(onnx_path: str, test_dynamic: bool = True) -> bool:
    """
    Test the model with polygraphy to see if the issue occurs.
    """
    print(f"\n{'='*80}")
    print("Testing with Polygraphy")
    print(f"{'='*80}\n")
    
    # Check if polygraphy is available
    try:
        result = subprocess.run(['polygraphy', '--version'], 
                              capture_output=True, text=True, timeout=5)
        if result.returncode != 0:
            print("⚠ Polygraphy not found. Install with: pip install polygraphy")
            return False
    except (subprocess.TimeoutExpired, FileNotFoundError):
        print("⚠ Polygraphy not found. Install with: pip install polygraphy")
        return False
    
    # Test static shape first
    print("1. Testing with static shape (320x320)...")
    cmd_static = [
        'polygraphy', 'run', onnx_path,
        '--trt',
        '--input-shapes', 'left_image:[1,3,320,320]', 'right_image:[1,3,320,320]',
        '--trt-min-shapes', 'left_image:[1,3,320,320]', 'right_image:[1,3,320,320]',
        '--trt-opt-shapes', 'left_image:[1,3,320,320]', 'right_image:[1,3,320,320]',
        '--trt-max-shapes', 'left_image:[1,3,320,320]', 'right_image:[1,3,320,320]',
    ]
    
    try:
        result = subprocess.run(cmd_static, capture_output=True, text=True, timeout=300)
        if result.returncode == 0:
            print("   ✓ Static shape test PASSED")
            static_passed = True
        else:
            print("   ✗ Static shape test FAILED")
            print(f"   Error: {result.stderr[-500:]}")  # Last 500 chars
            static_passed = False
    except subprocess.TimeoutExpired:
        print("   ✗ Static shape test TIMEOUT")
        static_passed = False
    
    if not test_dynamic:
        return static_passed
    
    # Test dynamic shape
    print("\n2. Testing with dynamic shapes (32-480)...")
    cmd_dynamic = [
        'polygraphy', 'run', onnx_path,
        '--trt',
        '--trt-min-shapes', 'left_image:[1,3,32,320]', 'right_image:[1,3,32,320]',
        '--trt-opt-shapes', 'left_image:[1,3,320,320]', 'right_image:[1,3,320,320]',
        '--trt-max-shapes', 'left_image:[1,3,480,640]', 'right_image:[1,3,480,640]',
    ]
    
    try:
        result = subprocess.run(cmd_dynamic, capture_output=True, text=True, timeout=300)
        if result.returncode == 0:
            print("   ✓ Dynamic shape test PASSED")
            dynamic_passed = True
        else:
            print("   ✗ Dynamic shape test FAILED")
            # Check if it's the specific Cask convolution error
            if 'Cask convolution isConsistent check failed' in result.stderr:
                print("   ⚠ Confirmed: Issue #4641 detected!")
            else:
                print(f"   Error: {result.stderr[-500:]}")
            dynamic_passed = False
    except subprocess.TimeoutExpired:
        print("   ✗ Dynamic shape test TIMEOUT")
        dynamic_passed = False
    
    return static_passed and dynamic_passed


def generate_fix_recommendations(analysis: Dict) -> List[str]:
    """
    Generate specific fix recommendations based on analysis.
    """
    recommendations = []
    
    if analysis['problematic_convs']:
        recommendations.append(
            "RECOMMENDATION 1: Modify Problematic Convolution Layers\n"
            "  Replace stride=4, kernel=4, padding=0 convolutions with:\n"
            "  Option A: Two stride-2 convolutions (kernel=3, stride=2, padding=1)\n"
            "  Option B: 1x1 convolution + 4x4 average pooling\n"
            "  Option C: Add padding=1 (changes output dimensions)"
        )
    
    if analysis['has_dynamic_shapes']:
        recommendations.append(
            "RECOMMENDATION 2: Use Multiple Optimization Profiles\n"
            "  Instead of one wide dynamic range, use 2-3 narrower profiles:\n"
            "  Profile 1: min=[1,3,32,320], opt=[1,3,128,320], max=[1,3,256,320]\n"
            "  Profile 2: min=[1,3,256,320], opt=[1,3,320,320], max=[1,3,480,640]"
        )
        
        recommendations.append(
            "RECOMMENDATION 3: Disable Cask Convolution Tactics\n"
            "  When building TensorRT engine, set tactic sources to exclude Cask:\n"
            "  config.set_tactic_sources(CUBLAS | CUBLAS_LT | CUDNN)"
        )
    
    recommendations.append(
        "RECOMMENDATION 4: Constrain Input Dimensions\n"
        "  Ensure input dimensions are always multiples of 32:\n"
        "  - Pad inputs before inference\n"
        "  - Crop/unpad outputs after inference"
    )
    
    return recommendations


def print_recommendations(recommendations: List[str]):
    """Print fix recommendations."""
    print(f"\n{'='*80}")
    print("FIX RECOMMENDATIONS")
    print(f"{'='*80}\n")
    
    for i, rec in enumerate(recommendations, 1):
        print(f"{rec}\n")
    
    print(f"{'='*80}")
    print("For detailed implementation examples, see:")
    print("  - documents/known_issues/issue_4641_cask_convolution_dynamic_shapes.md")
    print("  - documents/known_issues/issue_4641_workaround_examples.py")
    print(f"{'='*80}\n")


def create_build_script(onnx_path: str, output_path: str, use_multiple_profiles: bool = True):
    """
    Create a Python script to build TensorRT engine with workarounds applied.
    """
    script_content = f'''#!/usr/bin/env python3
"""
Auto-generated TensorRT engine build script with Issue #4641 workarounds applied.
Generated for model: {onnx_path}
"""

import tensorrt as trt
import sys

def build_engine():
    """Build TensorRT engine with workarounds for Issue #4641."""
    
    # Create logger
    logger = trt.Logger(trt.Logger.INFO)
    
    # Create builder
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, logger)
    
    # Parse ONNX model
    print(f"Parsing ONNX model: {onnx_path}")
    with open("{onnx_path}", 'rb') as f:
        if not parser.parse(f.read()):
            print("Failed to parse ONNX model:")
            for error in range(parser.num_errors):
                print(f"  {{parser.get_error(error)}}")
            return False
    
    # Create builder config
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)  # 8GB
    
'''
    
    if use_multiple_profiles:
        script_content += '''    # WORKAROUND: Use multiple optimization profiles
    print("Applying workaround: Multiple optimization profiles")
    
    # Profile 1: Small to medium inputs
    profile1 = builder.create_optimization_profile()
    profile1.set_shape("left_image", (1, 3, 32, 320), (1, 3, 128, 320), (1, 3, 256, 320))
    profile1.set_shape("right_image", (1, 3, 32, 320), (1, 3, 128, 320), (1, 3, 256, 320))
    config.add_optimization_profile(profile1)
    
    # Profile 2: Medium to large inputs
    profile2 = builder.create_optimization_profile()
    profile2.set_shape("left_image", (1, 3, 256, 320), (1, 3, 320, 320), (1, 3, 480, 640))
    profile2.set_shape("right_image", (1, 3, 256, 320), (1, 3, 320, 320), (1, 3, 480, 640))
    config.add_optimization_profile(profile2)
    
'''
    else:
        script_content += '''    # WORKAROUND: Disable Cask convolution tactics
    print("Applying workaround: Disabling Cask tactics")
    
    tactic_sources = (
        1 << int(trt.TacticSource.CUBLAS) |
        1 << int(trt.TacticSource.CUBLAS_LT) |
        1 << int(trt.TacticSource.CUDNN)
    )
    config.set_tactic_sources(tactic_sources)
    
    # Single optimization profile
    profile = builder.create_optimization_profile()
    profile.set_shape("left_image", (1, 3, 32, 320), (1, 3, 320, 320), (1, 3, 480, 640))
    profile.set_shape("right_image", (1, 3, 32, 320), (1, 3, 320, 320), (1, 3, 480, 640))
    config.add_optimization_profile(profile)
    
'''
    
    script_content += f'''    # Build engine
    print("Building TensorRT engine...")
    serialized_engine = builder.build_serialized_network(network, config)
    
    if serialized_engine is None:
        print("Failed to build engine")
        return False
    
    # Save engine
    output_path = "{output_path}"
    print(f"Saving engine to: {{output_path}}")
    with open(output_path, 'wb') as f:
        f.write(serialized_engine)
    
    print("✓ Successfully built TensorRT engine with workarounds!")
    return True


if __name__ == "__main__":
    success = build_engine()
    sys.exit(0 if success else 1)
'''
    
    script_path = output_path.replace('.engine', '_build.py')
    with open(script_path, 'w') as f:
        f.write(script_content)
    
    # Make executable
    os.chmod(script_path, 0o755)
    
    print(f"\n✓ Created build script: {script_path}")
    print(f"  Run with: python {script_path}")
    
    return script_path


def main():
    parser = argparse.ArgumentParser(
        description='Diagnostic tool for TensorRT Issue #4641',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  # Analyze model and get recommendations
  python issue_4641_diagnostic_tool.py --onnx model.onnx
  
  # Analyze and test with polygraphy
  python issue_4641_diagnostic_tool.py --onnx model.onnx --test
  
  # Generate build script with workarounds
  python issue_4641_diagnostic_tool.py --onnx model.onnx --generate-build-script output.engine
        '''
    )
    
    parser.add_argument('--onnx', required=True, help='Path to ONNX model')
    parser.add_argument('--test', action='store_true', 
                       help='Test model with polygraphy')
    parser.add_argument('--generate-build-script', metavar='OUTPUT',
                       help='Generate TensorRT build script with workarounds')
    parser.add_argument('--no-multiple-profiles', action='store_true',
                       help='Use tactic disabling instead of multiple profiles')
    
    args = parser.parse_args()
    
    # Check dependencies
    if not check_dependencies():
        return 1
    
    # Check if ONNX file exists
    if not os.path.exists(args.onnx):
        print(f"Error: ONNX file not found: {args.onnx}")
        return 1
    
    # Analyze model
    analysis = analyze_onnx_model(args.onnx)
    
    # Test if requested
    if args.test:
        test_passed = test_with_polygraphy(args.onnx, test_dynamic=True)
        if not test_passed:
            print("\n⚠ Tests failed - Issue #4641 likely present")
    
    # Generate recommendations
    recommendations = generate_fix_recommendations(analysis)
    print_recommendations(recommendations)
    
    # Generate build script if requested
    if args.generate_build_script:
        create_build_script(
            args.onnx, 
            args.generate_build_script,
            use_multiple_profiles=not args.no_multiple_profiles
        )
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
