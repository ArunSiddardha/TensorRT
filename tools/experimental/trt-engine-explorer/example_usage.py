#!/usr/bin/env python3
"""
Example usage of the enhanced attention fusion and quantization detection in trex.

This script demonstrates how to use the new tooltip functionality to inspect
TensorRT engine layers for attention implementations and quantization modes.
"""

# Note: This is a demonstration script. To run it, you need:
# 1. A TensorRT engine plan exported to JSON format
# 2. The trex package installed with dependencies

def example_basic_usage():
    """Basic example of using the enhanced tooltip."""
    print("=" * 70)
    print("Example 1: Basic Usage - Inspecting a Single Layer")
    print("=" * 70)
    
    # This would normally load from a real engine plan JSON file
    print("""
    from trex import EnginePlan
    
    # Load engine plan
    plan = EnginePlan("path/to/your/engine.graph.json")
    
    # Get a specific layer
    layer = plan.layers[10]  # Example: layer at index 10
    
    # Get the enhanced tooltip
    tooltip = layer.tooltip()
    print(tooltip)
    
    # Example output:
    # === ATTENTION/FUSION INFO ===
    # Fusion: Myelin
    # Implementation: FlashAttention
    # Quantization: Implicit (FP8)
    # =============================
    # LayerType:Myelin
    # Name:fused_attention_layer_0
    # Origin:ONNX
    # TacticName:ampere_fmha_v2_fp16_256_64_kernel_sm80
    # ...
    """)


def example_programmatic_detection():
    """Example of programmatically detecting attention features."""
    print("\n" + "=" * 70)
    print("Example 2: Programmatic Detection")
    print("=" * 70)
    
    print("""
    from trex import EnginePlan
    
    # Load engine plan
    plan = EnginePlan("path/to/your/engine.graph.json")
    
    # Analyze all layers for attention implementations
    attention_layers = []
    quantized_layers = []
    myelin_fused_layers = []
    
    for i, layer in enumerate(plan.layers):
        info = layer._detect_attention_info()
        
        if 'attention_impl' in info:
            attention_layers.append({
                'index': i,
                'name': layer.name,
                'implementation': info['attention_impl']
            })
        
        if 'quantization' in info:
            quantized_layers.append({
                'index': i,
                'name': layer.name,
                'quantization': info['quantization']
            })
        
        if 'fusion_type' in info:
            myelin_fused_layers.append({
                'index': i,
                'name': layer.name,
                'fusion': info['fusion_type']
            })
    
    # Print summary
    print(f"Found {len(attention_layers)} attention layers:")
    for layer in attention_layers:
        print(f"  - Layer {layer['index']}: {layer['name']}")
        print(f"    Implementation: {layer['implementation']}")
    
    print(f"\\nFound {len(quantized_layers)} quantized layers:")
    for layer in quantized_layers:
        print(f"  - Layer {layer['index']}: {layer['name']}")
        print(f"    Quantization: {layer['quantization']}")
    
    print(f"\\nFound {len(myelin_fused_layers)} Myelin-fused layers:")
    for layer in myelin_fused_layers:
        print(f"  - Layer {layer['index']}: {layer['name']}")
    """)


def example_filtering_layers():
    """Example of filtering layers by attention implementation."""
    print("\n" + "=" * 70)
    print("Example 3: Filtering Layers by Features")
    print("=" * 70)
    
    print("""
    from trex import EnginePlan
    
    # Load engine plan
    plan = EnginePlan("path/to/your/engine.graph.json")
    
    # Find all layers using FlashAttention
    flash_attention_layers = []
    for layer in plan.layers:
        info = layer._detect_attention_info()
        if info.get('attention_impl') == 'FlashAttention':
            flash_attention_layers.append(layer)
    
    print(f"Found {len(flash_attention_layers)} FlashAttention layers")
    
    # Find all layers with implicit FP8 quantization
    fp8_layers = []
    for layer in plan.layers:
        info = layer._detect_attention_info()
        if 'FP8' in info.get('quantization', ''):
            fp8_layers.append(layer)
    
    print(f"Found {len(fp8_layers)} FP8 quantized layers")
    
    # Find layers that are both Myelin-fused AND use FlashAttention
    optimized_attention = []
    for layer in plan.layers:
        info = layer._detect_attention_info()
        if ('fusion_type' in info and 
            info.get('attention_impl') == 'FlashAttention'):
            optimized_attention.append(layer)
    
    print(f"Found {len(optimized_attention)} Myelin-fused FlashAttention layers")
    """)


def example_jupyter_notebook():
    """Example of using in Jupyter notebook with visualization."""
    print("\n" + "=" * 70)
    print("Example 4: Jupyter Notebook Visualization")
    print("=" * 70)
    
    print("""
    # In a Jupyter notebook cell:
    
    import trex
    from trex import EnginePlan
    from IPython.display import SVG, display
    
    # Load engine plan
    plan = EnginePlan("path/to/your/engine.graph.json")
    
    # Create graph visualization
    graph = plan.get_graph()
    
    # Render to SVG (tooltips will be interactive)
    graph.render("engine_graph", format='svg')
    
    # Display in notebook
    display(SVG("engine_graph.svg"))
    
    # Now hover over any layer node in the graph to see:
    # - Myelin fusion status
    # - FlashAttention implementation
    # - Quantization mode
    # - All other layer details
    """)


def example_performance_analysis():
    """Example of analyzing performance characteristics."""
    print("\n" + "=" * 70)
    print("Example 5: Performance Analysis")
    print("=" * 70)
    
    print("""
    from trex import EnginePlan
    import pandas as pd
    
    # Load engine plan
    plan = EnginePlan("path/to/your/engine.graph.json")
    
    # Create a summary dataframe
    summary_data = []
    
    for i, layer in enumerate(plan.layers):
        info = layer._detect_attention_info()
        
        summary_data.append({
            'Layer Index': i,
            'Layer Name': layer.name,
            'Layer Type': layer.type,
            'Precision': layer.precision,
            'Myelin Fused': 'fusion_type' in info,
            'Attention Impl': info.get('attention_impl', 'N/A'),
            'Quantization': info.get('quantization', 'None'),
            'Output Size (bytes)': layer.outputs_size_bytes
        })
    
    df = pd.DataFrame(summary_data)
    
    # Filter to attention layers only
    attention_df = df[df['Attention Impl'] != 'N/A']
    
    print("Attention Layers Summary:")
    print(attention_df)
    
    # Count by implementation type
    print("\\nAttention Implementation Distribution:")
    print(attention_df['Attention Impl'].value_counts())
    
    # Count quantized attention layers
    quantized_attention = attention_df[attention_df['Quantization'] != 'None']
    print(f"\\nQuantized attention layers: {len(quantized_attention)}")
    """)


def example_verification():
    """Example of verifying expected optimizations."""
    print("\n" + "=" * 70)
    print("Example 6: Verification of Expected Optimizations")
    print("=" * 70)
    
    print("""
    from trex import EnginePlan
    
    # Load engine plan
    plan = EnginePlan("path/to/your/engine.graph.json")
    
    # Verify that attention layers are using FlashAttention
    attention_layers = []
    for layer in plan.layers:
        info = layer._detect_attention_info()
        if 'attention_impl' in info:
            attention_layers.append({
                'name': layer.name,
                'impl': info['attention_impl'],
                'is_flash': info['attention_impl'] == 'FlashAttention'
            })
    
    flash_count = sum(1 for l in attention_layers if l['is_flash'])
    total_attention = len(attention_layers)
    
    print(f"Attention layers using FlashAttention: {flash_count}/{total_attention}")
    
    if flash_count == total_attention:
        print("✓ All attention layers are using FlashAttention!")
    else:
        print("⚠ Some attention layers are not using FlashAttention:")
        for layer in attention_layers:
            if not layer['is_flash']:
                print(f"  - {layer['name']}: {layer['impl']}")
    
    # Verify quantization is applied
    quantized_count = 0
    for layer in plan.layers:
        info = layer._detect_attention_info()
        if 'quantization' in info:
            quantized_count += 1
    
    print(f"\\nQuantized layers: {quantized_count}/{len(plan.layers)}")
    """)


def main():
    """Run all examples."""
    print("\\n")
    print("*" * 70)
    print("TensorRT Engine Explorer - Attention Fusion Detection Examples")
    print("*" * 70)
    
    example_basic_usage()
    example_programmatic_detection()
    example_filtering_layers()
    example_jupyter_notebook()
    example_performance_analysis()
    example_verification()
    
    print("\\n" + "*" * 70)
    print("For more information, see ATTENTION_FUSION_INFO.md")
    print("*" * 70)


if __name__ == '__main__':
    main()
