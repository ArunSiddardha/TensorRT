#!/usr/bin/env python3
"""
Test script to verify LayerNorm plugin availability and ONNX model compatibility.

This script helps diagnose LayerNormalization issues by:
1. Checking TensorRT version
2. Verifying plugin availability
3. Testing ONNX model compatibility
4. Providing actionable recommendations

Usage:
    python test_layernorm_fix.py [--model path/to/model.onnx]
"""

import sys
import argparse


def check_tensorrt_version():
    """Check TensorRT version and plugin support."""
    print("="*60)
    print("1. Checking TensorRT Installation")
    print("="*60)
    
    try:
        import tensorrt as trt
        print(f"✓ TensorRT version: {trt.__version__}")
        
        # Parse version
        version_parts = trt.__version__.split('.')
        major = int(version_parts[0])
        minor = int(version_parts[1]) if len(version_parts) > 1 else 0
        
        if major > 8 or (major == 8 and minor >= 6):
            print("✓ TensorRT 8.6.0+: Native LayerNormalization support")
            return "native", trt
        elif major == 8 and minor == 5:
            print("⚠ TensorRT 8.5.x: Requires LayerNorm plugin")
            return "plugin", trt
        else:
            print("✗ TensorRT version may not support LayerNormalization")
            return "unsupported", trt
            
    except ImportError:
        print("✗ TensorRT Python package not found")
        print("  Install with: pip install tensorrt")
        return None, None


def check_plugin_availability(trt):
    """Check if LayerNorm plugin is available."""
    print("\n" + "="*60)
    print("2. Checking Plugin Availability")
    print("="*60)
    
    try:
        # Initialize plugins
        trt.init_libnvinfer_plugins(None, "")
        print("✓ Plugin library initialized")
        
        # Get plugin registry
        registry = trt.get_plugin_registry()
        
        # Look for LayerNorm plugin
        creator = registry.get_plugin_creator("LayerNorm", "1")
        
        if creator:
            print("✓ LayerNorm plugin (v1) is available")
            return True
        else:
            print("✗ LayerNorm plugin NOT found")
            
            # List available plugins
            print("\nAvailable plugins:")
            plugin_names = set()
            for i in range(registry.num_creators):
                c = registry.get_creator(i)
                plugin_names.add(c.name)
            
            for name in sorted(plugin_names):
                print(f"  - {name}")
            
            return False
            
    except Exception as e:
        print(f"✗ Error checking plugins: {e}")
        return False


def analyze_onnx_model(model_path):
    """Analyze ONNX model for LayerNormalization operators."""
    print("\n" + "="*60)
    print("3. Analyzing ONNX Model")
    print("="*60)
    
    try:
        import onnx
        
        print(f"Loading model: {model_path}")
        model = onnx.load(model_path)
        
        # Find LayerNormalization nodes
        layernorm_nodes = []
        layernorm_alt_nodes = []
        
        for node in model.graph.node:
            if node.op_type == "LayerNormalization":
                layernorm_nodes.append(node)
            elif node.op_type == "LayerNorm":
                layernorm_alt_nodes.append(node)
        
        print(f"\nModel analysis:")
        print(f"  - Total nodes: {len(model.graph.node)}")
        print(f"  - LayerNormalization nodes: {len(layernorm_nodes)}")
        print(f"  - LayerNorm nodes: {len(layernorm_alt_nodes)}")
        
        if layernorm_nodes:
            print(f"\n⚠ Found {len(layernorm_nodes)} LayerNormalization node(s):")
            for i, node in enumerate(layernorm_nodes[:5], 1):  # Show first 5
                node_name = node.name if node.name else "(unnamed)"
                print(f"  {i}. {node_name}")
            if len(layernorm_nodes) > 5:
                print(f"  ... and {len(layernorm_nodes) - 5} more")
            
            return "needs_fix", layernorm_nodes
        
        elif layernorm_alt_nodes:
            print(f"\n✓ Model uses LayerNorm (plugin-compatible)")
            return "compatible", layernorm_alt_nodes
        
        else:
            print("\n✓ No LayerNormalization/LayerNorm nodes found")
            return "no_layernorm", []
            
    except ImportError:
        print("✗ ONNX package not found")
        print("  Install with: pip install onnx")
        return None, []
    except Exception as e:
        print(f"✗ Error analyzing model: {e}")
        return None, []


def provide_recommendations(trt_support, plugin_available, model_status):
    """Provide actionable recommendations based on analysis."""
    print("\n" + "="*60)
    print("4. Recommendations")
    print("="*60)
    
    if trt_support == "native":
        print("\n✓ You have TensorRT 8.6.0+")
        print("  → Use your original ONNX model directly")
        print("  → No plugin or model modification needed")
        print("  → LayerNormalization is natively supported")
        
    elif trt_support == "plugin":
        if plugin_available:
            if model_status == "needs_fix":
                print("\n⚠ Action Required:")
                print("  1. Fix your ONNX model using the provided script:")
                print("     python fix_layernorm_onnx.py input.onnx output.onnx")
                print("  2. Use the fixed model with your application")
                print("  3. Ensure plugin initialization in your code:")
                print("     initLibNvInferPlugins(&logger, \"\");")
            elif model_status == "compatible":
                print("\n✓ Your setup is correct!")
                print("  → Model uses LayerNorm (compatible with plugin)")
                print("  → Plugin is available")
                print("  → Just ensure plugin initialization in your code:")
                print("     initLibNvInferPlugins(&logger, \"\");")
            else:
                print("\n✓ No LayerNormalization nodes in model")
                print("  → This issue doesn't affect your model")
        else:
            print("\n✗ LayerNorm plugin NOT available")
            print("  Possible solutions:")
            print("  1. RECOMMENDED: Upgrade to TensorRT 8.6.0+")
            print("  2. Verify TensorRT installation includes plugin library")
            print("  3. Check if libnvinfer_plugin.so is in library path")
            
    elif trt_support == "unsupported":
        print("\n⚠ Your TensorRT version may not support LayerNormalization")
        print("  → Upgrade to TensorRT 8.5.2+ or 8.6.0+")
        
    else:
        print("\n✗ TensorRT not properly installed")
        print("  → Install TensorRT: pip install tensorrt")
        print("  → Or follow NVIDIA's installation guide")


def main():
    parser = argparse.ArgumentParser(
        description="Test and diagnose LayerNormalization issues with TensorRT",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        "-m", "--model",
        help="Path to ONNX model to analyze (optional)"
    )
    
    args = parser.parse_args()
    
    print("\n" + "="*60)
    print("TensorRT LayerNormalization Diagnostic Tool")
    print("="*60)
    
    # Check TensorRT version
    trt_support, trt = check_tensorrt_version()
    
    # Check plugin availability
    plugin_available = False
    if trt is not None and trt_support in ["plugin", "native"]:
        plugin_available = check_plugin_availability(trt)
    
    # Analyze ONNX model if provided
    model_status = None
    if args.model:
        model_status, _ = analyze_onnx_model(args.model)
    else:
        print("\n" + "="*60)
        print("3. ONNX Model Analysis")
        print("="*60)
        print("No model provided (use --model to analyze)")
    
    # Provide recommendations
    provide_recommendations(trt_support, plugin_available, model_status)
    
    print("\n" + "="*60)
    print("Diagnostic Complete")
    print("="*60)
    
    # Return appropriate exit code
    if trt_support == "native":
        return 0
    elif trt_support == "plugin" and plugin_available:
        if model_status == "needs_fix":
            print("\nNext step: Run fix_layernorm_onnx.py on your model")
            return 1
        else:
            return 0
    else:
        return 1


if __name__ == "__main__":
    sys.exit(main())
