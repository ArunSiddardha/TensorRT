#!/usr/bin/env python3
"""
Test script to verify the fix for Issue #4404: DINO ONNX vs TRT Engine Output Inconsistency

This script compares outputs between ONNX Runtime and TensorRT engine for DINO model.

Usage:
    python ISSUE_4404_TEST.py --onnx dino.onnx --trt dino.plan --image test.jpg

Requirements:
    pip install numpy opencv-python onnxruntime tensorrt pillow
"""

import argparse
import numpy as np
import cv2
from typing import Tuple, Dict, List
import sys

try:
    import onnxruntime as ort
except ImportError:
    print("Error: onnxruntime not installed. Install with: pip install onnxruntime")
    sys.exit(1)

try:
    import tensorrt as trt
    import pycuda.driver as cuda
    import pycuda.autoinit
except ImportError:
    print("Error: tensorrt or pycuda not installed.")
    print("Install with: pip install tensorrt pycuda")
    sys.exit(1)


class ONNXInference:
    """ONNX Runtime inference wrapper"""
    
    def __init__(self, onnx_path: str):
        self.session = ort.InferenceSession(onnx_path)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [output.name for output in self.session.get_outputs()]
        
    def infer(self, input_data: np.ndarray) -> Dict[str, np.ndarray]:
        """Run inference and return outputs"""
        outputs = self.session.run(self.output_names, {self.input_name: input_data})
        return {name: output for name, output in zip(self.output_names, outputs)}


class TRTInference:
    """TensorRT inference wrapper"""
    
    def __init__(self, engine_path: str):
        # Load TRT engine
        self.logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, 'rb') as f:
            engine_data = f.read()
        
        runtime = trt.Runtime(self.logger)
        self.engine = runtime.deserialize_cuda_engine(engine_data)
        self.context = self.engine.create_execution_context()
        
        # Allocate buffers
        self.inputs = []
        self.outputs = []
        self.bindings = []
        self.stream = cuda.Stream()
        
        for i in range(self.engine.num_io_tensors):
            tensor_name = self.engine.get_tensor_name(i)
            dtype = trt.nptype(self.engine.get_tensor_dtype(tensor_name))
            shape = self.engine.get_tensor_shape(tensor_name)
            
            # Allocate host and device buffers
            size = trt.volume(shape)
            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)
            
            self.bindings.append(int(device_mem))
            
            if self.engine.get_tensor_mode(tensor_name) == trt.TensorIOMode.INPUT:
                self.inputs.append({'name': tensor_name, 'host': host_mem, 'device': device_mem, 'shape': shape})
            else:
                self.outputs.append({'name': tensor_name, 'host': host_mem, 'device': device_mem, 'shape': shape})
    
    def infer(self, input_data: np.ndarray) -> Dict[str, np.ndarray]:
        """Run inference and return outputs"""
        # Copy input data to device
        np.copyto(self.inputs[0]['host'], input_data.ravel())
        cuda.memcpy_htod_async(self.inputs[0]['device'], self.inputs[0]['host'], self.stream)
        
        # Set input shape if dynamic
        self.context.set_input_shape(self.inputs[0]['name'], input_data.shape)
        
        # Run inference
        self.context.execute_async_v3(stream_handle=self.stream.handle)
        
        # Copy outputs from device
        results = {}
        for output in self.outputs:
            cuda.memcpy_dtoh_async(output['host'], output['device'], self.stream)
            self.stream.synchronize()
            results[output['name']] = output['host'].reshape(output['shape'])
        
        return results


def preprocess_image(image_path: str, input_size: Tuple[int, int] = (240, 240)) -> np.ndarray:
    """Preprocess image for DINO model"""
    # Read image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Failed to load image: {image_path}")
    
    # Convert BGR to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Resize
    img = cv2.resize(img, input_size)
    
    # Normalize (ImageNet mean and std)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img = (img.astype(np.float32) / 255.0 - mean) / std
    
    # Transpose to NCHW format
    img = np.transpose(img, (2, 0, 1))
    
    # Add batch dimension
    img = np.expand_dims(img, axis=0)
    
    return img.astype(np.float32)


def compare_outputs(onnx_outputs: Dict[str, np.ndarray], 
                   trt_outputs: Dict[str, np.ndarray],
                   tolerance: float = 1e-3) -> Dict[str, Dict]:
    """Compare ONNX and TRT outputs"""
    results = {}
    
    for name in onnx_outputs.keys():
        if name not in trt_outputs:
            print(f"Warning: Output '{name}' not found in TRT results")
            continue
        
        onnx_out = onnx_outputs[name]
        trt_out = trt_outputs[name]
        
        # Compute metrics
        abs_diff = np.abs(onnx_out - trt_out)
        rel_diff = abs_diff / (np.abs(onnx_out) + 1e-8)
        
        results[name] = {
            'max_abs_diff': np.max(abs_diff),
            'mean_abs_diff': np.mean(abs_diff),
            'max_rel_diff': np.max(rel_diff),
            'mean_rel_diff': np.mean(rel_diff),
            'within_tolerance': np.allclose(onnx_out, trt_out, rtol=tolerance, atol=tolerance),
            'onnx_shape': onnx_out.shape,
            'trt_shape': trt_out.shape,
            'onnx_range': (np.min(onnx_out), np.max(onnx_out)),
            'trt_range': (np.min(trt_out), np.max(trt_out))
        }
    
    return results


def compute_bbox_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """Compute IoU between two bounding boxes [x1, y1, x2, y2]"""
    x1_inter = max(box1[0], box2[0])
    y1_inter = max(box1[1], box2[1])
    x2_inter = min(box1[2], box2[2])
    y2_inter = min(box1[3], box2[3])
    
    if x2_inter < x1_inter or y2_inter < y1_inter:
        return 0.0
    
    inter_area = (x2_inter - x1_inter) * (y2_inter - y1_inter)
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = box1_area + box2_area - inter_area
    
    return inter_area / union_area if union_area > 0 else 0.0


def print_comparison_results(results: Dict[str, Dict]):
    """Print comparison results in a formatted way"""
    print("\n" + "="*80)
    print("COMPARISON RESULTS")
    print("="*80)
    
    for name, metrics in results.items():
        print(f"\nOutput: {name}")
        print(f"  Shape: ONNX={metrics['onnx_shape']}, TRT={metrics['trt_shape']}")
        print(f"  Value Range: ONNX={metrics['onnx_range']}, TRT={metrics['trt_range']}")
        print(f"  Max Absolute Difference: {metrics['max_abs_diff']:.6e}")
        print(f"  Mean Absolute Difference: {metrics['mean_abs_diff']:.6e}")
        print(f"  Max Relative Difference: {metrics['max_rel_diff']:.6f}")
        print(f"  Mean Relative Difference: {metrics['mean_rel_diff']:.6f}")
        print(f"  Within Tolerance: {'✓ PASS' if metrics['within_tolerance'] else '✗ FAIL'}")
    
    print("\n" + "="*80)
    
    # Overall assessment
    all_pass = all(m['within_tolerance'] for m in results.values())
    if all_pass:
        print("✓ ALL TESTS PASSED - ONNX and TRT outputs are consistent!")
    else:
        print("✗ SOME TESTS FAILED - Outputs differ beyond tolerance")
    print("="*80 + "\n")


def main():
    parser = argparse.ArgumentParser(description='Test DINO ONNX vs TRT consistency')
    parser.add_argument('--onnx', required=True, help='Path to ONNX model')
    parser.add_argument('--trt', required=True, help='Path to TRT engine')
    parser.add_argument('--image', required=True, help='Path to test image')
    parser.add_argument('--tolerance', type=float, default=1e-3, help='Comparison tolerance')
    parser.add_argument('--size', type=int, nargs=2, default=[240, 240], help='Input size (H W)')
    
    args = parser.parse_args()
    
    print("Loading models...")
    onnx_model = ONNXInference(args.onnx)
    trt_model = TRTInference(args.trt)
    
    print(f"Preprocessing image: {args.image}")
    input_data = preprocess_image(args.image, tuple(args.size))
    print(f"Input shape: {input_data.shape}")
    
    print("\nRunning ONNX inference...")
    onnx_outputs = onnx_model.infer(input_data)
    print(f"ONNX outputs: {list(onnx_outputs.keys())}")
    
    print("\nRunning TRT inference...")
    trt_outputs = trt_model.infer(input_data)
    print(f"TRT outputs: {list(trt_outputs.keys())}")
    
    print("\nComparing outputs...")
    results = compare_outputs(onnx_outputs, trt_outputs, args.tolerance)
    print_comparison_results(results)
    
    # Return exit code based on results
    all_pass = all(m['within_tolerance'] for m in results.values())
    return 0 if all_pass else 1


if __name__ == '__main__':
    sys.exit(main())
