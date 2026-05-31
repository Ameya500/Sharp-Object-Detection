# FILE: models/export_onnx.py
# PATH: sharp_object_detection/models/export_onnx.py

"""
Export trained YOLOv8 model to ONNX format for optimized inference.

ONNX (Open Neural Network Exchange) allows running the model with
ONNXRuntime — which is often faster than PyTorch for inference-only
workloads and works without a CUDA GPU.

Why ONNX?
- No PyTorch dependency at inference
- Works on CPU without CUDA
- ONNXRuntime-GPU uses TensorRT/DirectML under the hood
- Easier to deploy to edge devices
"""

import sys
from pathlib import Path
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def export_to_onnx(model_path: str, imgsz: int = 640, simplify: bool = True):
    """Export YOLOv8 model to ONNX format."""
    model = YOLO(model_path)
    
    output_path = model.export(
        format="onnx",
        imgsz=imgsz,
        simplify=simplify,   # Simplify ONNX graph for faster inference
        dynamic=False,       # Static input shape — faster TensorRT optimization
        half=False           # FP16: set True if GPU supports it
    )
    
    print(f"ONNX model exported to: {output_path}")
    return output_path


def export_to_tensorrt(model_path: str, imgsz: int = 640):
    """
    Export to TensorRT engine for maximum GPU throughput.
    
    TensorRT is NVIDIA's inference optimizer. It:
    - Fuses layers (fewer GPU kernel launches)
    - Optimizes data layout for GPU memory
    - Supports INT8 quantization (2-4x speedup)
    - Requires NVIDIA GPU with TensorRT installed
    
    Speed improvement: 2-5x over standard PyTorch inference
    """
    model = YOLO(model_path)
    
    output_path = model.export(
        format="engine",    # TensorRT
        imgsz=imgsz,
        half=True,          # FP16 quantization (fastest, minimal accuracy loss)
        simplify=True,
        workspace=4         # GB of GPU workspace for TensorRT optimization
    )
    
    print(f"TensorRT engine exported to: {output_path}")
    return output_path


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/trained/sharp_object_v1/weights/best.pt")
    parser.add_argument("--format", choices=["onnx", "tensorrt"], default="onnx")
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()
    
    if args.format == "onnx":
        export_to_onnx(args.model, args.imgsz)
    elif args.format == "tensorrt":
        export_to_tensorrt(args.model, args.imgsz)