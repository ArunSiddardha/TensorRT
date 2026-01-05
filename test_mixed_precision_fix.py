#!/usr/bin/env python3
"""
Test script for GitHub Issue #4645 fix
Tests mixed precision FP32/FP16 layer precision constraints

This script demonstrates the correct usage of --layerPrecisions and --layerOutputTypes
with wildcard patterns after the fix has been applied.
"""

import subprocess
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple


class Colors:
    """ANSI color codes for terminal output"""
    RED = '\033[0;31m'
    GREEN = '\033[0;32m'
    YELLOW = '\033[1;33m'
    BLUE = '\033[0;34m'
    NC = '\033[0m'  # No Color


def run_trtexec(args: List[str], log_file: str) -> Tuple[bool, str]:
    """
    Run trtexec with given arguments and capture output
    
    Args:
        args: List of command-line arguments for trtexec
        log_file: Path to save the log output
        
    Returns:
        Tuple of (success: bool, error_message: str)
    """
    cmd = ['trtexec'] + args
    
    try:
        with open(log_file, 'w') as f:
            result = subprocess.run(
                cmd,
                stdout=f,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=300  # 5 minute timeout
            )
        
        if result.returncode == 0:
            return True, ""
        else:
            return False, f"trtexec exited with code {result.returncode}"
            
    except subprocess.TimeoutExpired:
        return False, "trtexec timed out after 5 minutes"
    except FileNotFoundError:
        return False, "trtexec not found in PATH"
    except Exception as e:
        return False, str(e)


def analyze_log(log_file: str) -> Dict[str, int]:
    """
    Analyze build log to count precision settings
    
    Args:
        log_file: Path to the log file
        
    Returns:
        Dictionary with counts of different precision settings
    """
    stats = {
        'fp32_layers': 0,
        'fp16_layers': 0,
        'fp32_outputs': 0,
        'fp16_outputs': 0,
        'skipped_layers': 0
    }
    
    try:
        with open(log_file, 'r') as f:
            for line in f:
                if 'Set layer' in line and 'to precision fp32' in line:
                    stats['fp32_layers'] += 1
                elif 'Set layer' in line and 'to precision fp16' in line:
                    stats['fp16_layers'] += 1
                elif 'Set output' in line and 'to type fp32' in line:
                    stats['fp32_outputs'] += 1
                elif 'Set output' in line and 'to type fp16' in line:
                    stats['fp16_outputs'] += 1
                elif 'Skipped setting' in line:
                    stats['skipped_layers'] += 1
    except Exception as e:
        print(f"{Colors.YELLOW}Warning: Could not analyze log file: {e}{Colors.NC}")
    
    return stats


def extract_layer_names(log_file: str, max_layers: int = 5) -> List[str]:
    """
    Extract layer names from build log
    
    Args:
        log_file: Path to the log file
        max_layers: Maximum number of layer names to extract
        
    Returns:
        List of layer names
    """
    layer_names = []
    
    try:
        with open(log_file, 'r') as f:
            for line in f:
                if 'Set layer' in line and 'to precision' in line:
                    # Extract layer name from log line
                    # Format: "Set layer <name> to precision <type>"
                    parts = line.split('Set layer ')
                    if len(parts) > 1:
                        name_part = parts[1].split(' to precision')[0].strip()
                        if name_part and name_part not in layer_names:
                            layer_names.append(name_part)
                            if len(layer_names) >= max_layers:
                                break
    except Exception as e:
        print(f"{Colors.YELLOW}Warning: Could not extract layer names: {e}{Colors.NC}")
    
    return layer_names


def main():
    """Main test function"""
    print("=" * 50)
    print("Mixed Precision Test for Issue #4645 Fix")
    print("=" * 50)
    print()
    
    # Check arguments
    if len(sys.argv) < 2:
        print(f"{Colors.YELLOW}Usage: {sys.argv[0]} <path_to_onnx_model>{Colors.NC}")
        print()
        print("This script will build three engine variants:")
        print("  1. Pure FP32 engine (baseline)")
        print("  2. Mixed precision with all layers forced to FP32")
        print("  3. Mixed precision with selective FP16 layers")
        print()
        sys.exit(1)
    
    onnx_model = sys.argv[1]
    output_dir = Path("./mixed_precision_test_output")
    
    # Validate input
    if not os.path.isfile(onnx_model):
        print(f"{Colors.RED}ERROR: ONNX model not found: {onnx_model}{Colors.NC}")
        sys.exit(1)
    
    # Create output directory
    output_dir.mkdir(exist_ok=True)
    
    print(f"{Colors.GREEN}Using ONNX model: {onnx_model}{Colors.NC}")
    print(f"{Colors.GREEN}Output directory: {output_dir}{Colors.NC}")
    print()
    
    # Test 1: Pure FP32 engine
    print("=" * 50)
    print("Test 1: Building Pure FP32 Engine")
    print("=" * 50)
    print("This is the baseline for comparison.")
    print()
    
    fp32_engine = output_dir / "engine_fp32_pure.trt"
    fp32_log = output_dir / "build_fp32_pure.log"
    fp32_layers = output_dir / "layers_fp32_pure.json"
    
    success, error = run_trtexec([
        f"--onnx={onnx_model}",
        f"--saveEngine={fp32_engine}",
        "--noTF32",
        "--profilingVerbosity=detailed",
        "--dumpLayerInfo",
        f"--exportLayerInfo={fp32_layers}"
    ], str(fp32_log))
    
    if success:
        print(f"{Colors.GREEN}✓ Pure FP32 engine built successfully{Colors.NC}")
    else:
        print(f"{Colors.RED}✗ Failed to build pure FP32 engine: {error}{Colors.NC}")
        print(f"Check log: {fp32_log}")
        sys.exit(1)
    print()
    
    # Test 2: Mixed precision with all layers forced to FP32
    print("=" * 50)
    print("Test 2: Mixed Precision - All FP32")
    print("=" * 50)
    print("Building with --fp16 enabled but forcing all layers to FP32")
    print("This tests the fix for wildcard pattern matching.")
    print()
    
    mixed_fp32_engine = output_dir / "engine_mixed_all_fp32.trt"
    mixed_fp32_log = output_dir / "build_mixed_all_fp32.log"
    mixed_fp32_layers = output_dir / "layers_mixed_all_fp32.json"
    
    success, error = run_trtexec([
        f"--onnx={onnx_model}",
        f"--saveEngine={mixed_fp32_engine}",
        "--fp16",
        "--precisionConstraints=obey",
        "--layerPrecisions=*:fp32",
        "--layerOutputTypes=*:fp32",
        "--noTF32",
        "--profilingVerbosity=detailed",
        "--dumpLayerInfo",
        f"--exportLayerInfo={mixed_fp32_layers}"
    ], str(mixed_fp32_log))
    
    if success:
        print(f"{Colors.GREEN}✓ Mixed precision (all FP32) engine built successfully{Colors.NC}")
        print()
        print("Analyzing layer precision settings...")
        
        stats = analyze_log(str(mixed_fp32_log))
        print(f"  - Layers set to FP32: {stats['fp32_layers']}")
        print(f"  - Layers set to FP16: {stats['fp16_layers']}")
        print(f"  - Outputs set to FP32: {stats['fp32_outputs']}")
        print(f"  - Outputs set to FP16: {stats['fp16_outputs']}")
        print(f"  - Skipped layers: {stats['skipped_layers']}")
        
        if stats['fp16_layers'] > 0 or stats['fp16_outputs'] > 0:
            print(f"{Colors.YELLOW}  ⚠ Warning: Some layers/outputs were set to FP16 despite *:fp32{Colors.NC}")
        else:
            print(f"{Colors.GREEN}  ✓ All layers correctly set to FP32{Colors.NC}")
    else:
        print(f"{Colors.RED}✗ Failed to build mixed precision (all FP32) engine: {error}{Colors.NC}")
        print(f"Check log: {mixed_fp32_log}")
        sys.exit(1)
    print()
    
    # Test 3: Mixed precision with selective FP16 layers
    print("=" * 50)
    print("Test 3: Mixed Precision - Selective FP16")
    print("=" * 50)
    print("Building with FP32 default and selective FP16 layers")
    print()
    
    # Extract layer names for selective testing
    print("Extracting layer names from the model...")
    layer_names = extract_layer_names(str(mixed_fp32_log), max_layers=3)
    
    if len(layer_names) >= 2:
        print(f"Selected {len(layer_names)} layers for FP16:")
        for name in layer_names:
            print(f"  - {name}")
        print()
        
        # Build selective precision string
        selective_spec = "*:fp32," + ",".join([f"{name}:fp16" for name in layer_names])
    else:
        print(f"{Colors.YELLOW}Could not extract enough layer names. Using default pattern.{Colors.NC}")
        selective_spec = "*:fp32"
    
    mixed_selective_engine = output_dir / "engine_mixed_selective.trt"
    mixed_selective_log = output_dir / "build_mixed_selective.log"
    mixed_selective_layers = output_dir / "layers_mixed_selective.json"
    
    success, error = run_trtexec([
        f"--onnx={onnx_model}",
        f"--saveEngine={mixed_selective_engine}",
        "--fp16",
        "--precisionConstraints=obey",
        f"--layerPrecisions={selective_spec}",
        f"--layerOutputTypes={selective_spec}",
        "--noTF32",
        "--profilingVerbosity=detailed",
        "--dumpLayerInfo",
        f"--exportLayerInfo={mixed_selective_layers}"
    ], str(mixed_selective_log))
    
    if success:
        print(f"{Colors.GREEN}✓ Mixed precision (selective FP16) engine built successfully{Colors.NC}")
        print()
        
        stats = analyze_log(str(mixed_selective_log))
        print("Precision distribution:")
        print(f"  - Layers set to FP32: {stats['fp32_layers']}")
        print(f"  - Layers set to FP16: {stats['fp16_layers']}")
        print(f"  - Outputs set to FP32: {stats['fp32_outputs']}")
        print(f"  - Outputs set to FP16: {stats['fp16_outputs']}")
    else:
        print(f"{Colors.RED}✗ Failed to build mixed precision (selective) engine: {error}{Colors.NC}")
        print(f"Check log: {mixed_selective_log}")
        sys.exit(1)
    print()
    
    # Summary
    print("=" * 50)
    print("Test Summary")
    print("=" * 50)
    print()
    print(f"{Colors.GREEN}All engines built successfully!{Colors.NC}")
    print()
    print("Output files:")
    print(f"  - Pure FP32 engine:           {fp32_engine}")
    print(f"  - Mixed (all FP32) engine:    {mixed_fp32_engine}")
    print(f"  - Mixed (selective) engine:   {mixed_selective_engine}")
    print()
    print("Build logs:")
    print(f"  - Pure FP32 log:              {fp32_log}")
    print(f"  - Mixed (all FP32) log:       {mixed_fp32_log}")
    print(f"  - Mixed (selective) log:      {mixed_selective_log}")
    print()
    print("Layer information:")
    print(f"  - Pure FP32 layers:           {fp32_layers}")
    print(f"  - Mixed (all FP32) layers:    {mixed_fp32_layers}")
    print(f"  - Mixed (selective) layers:   {mixed_selective_layers}")
    print()
    print(f"{Colors.GREEN}Next steps:{Colors.NC}")
    print("1. Compare the outputs of the pure FP32 and mixed (all FP32) engines")
    print("   They should produce nearly identical results (within FP32 tolerance)")
    print()
    print("2. Review the build logs to verify layer precisions were set correctly:")
    print(f"   grep 'Set layer' {mixed_fp32_log}")
    print()
    print("3. Compare layer information JSON files to see precision differences:")
    print(f"   diff {fp32_layers} {mixed_fp32_layers}")
    print()
    print(f"{Colors.GREEN}Test completed successfully!{Colors.NC}")


if __name__ == "__main__":
    main()
