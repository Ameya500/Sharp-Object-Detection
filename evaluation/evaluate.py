"""
evaluation/evaluate.py
======================
Purpose: Evaluate trained model on test set.
Generates: mAP, precision-recall curves, confusion matrix, sample predictions.

How to run:
    python evaluation/evaluate.py
"""

import os
import sys
import yaml
from pathlib import Path
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def evaluate_model(
    model_path: str,
    dataset_yaml: str,
    config: dict,
    split: str = "test"
):
    """
    Run full evaluation on test dataset.
    
    Why separate evaluation?
    Training reports metrics on validation set. Test set evaluation
    gives you the "final exam" score — a realistic measure of how
    the model will perform in production on unseen data.
    """
    print("=" * 60)
    print("Sharp Object Detection — Model Evaluation")
    print("=" * 60)
    
    model = YOLO(model_path)
    
    results = model.val(
        data=dataset_yaml,
        split=split,                                    # "val" or "test"
        imgsz=config["model"]["input_size"],
        batch=config["training"]["batch_size"],
        conf=config["inference"]["confidence_threshold"],
        iou=config["inference"]["iou_threshold"],
        device=config["training"]["device"],
        save_json=True,                                 # COCO-format results
        save_conf=True,
        plots=True,                                     # Save confusion matrix, PR curves
        project="evaluation/results",
        name=f"eval_{split}",
        verbose=True
    )
    
    # Print summary
    metrics = results.results_dict
    print(f"\n{'='*60}")
    print("Evaluation Results:")
    print(f"  mAP@50:        {metrics.get('metrics/mAP50(B)', 0):.4f}")
    print(f"  mAP@50-95:     {metrics.get('metrics/mAP50-95(B)', 0):.4f}")
    print(f"  Precision:     {metrics.get('metrics/precision(B)', 0):.4f}")
    print(f"  Recall:        {metrics.get('metrics/recall(B)', 0):.4f}")
    print(f"  F1 Score:      {2 * metrics.get('metrics/precision(B)', 0) * metrics.get('metrics/recall(B)', 0) / max(metrics.get('metrics/precision(B)', 0) + metrics.get('metrics/recall(B)', 0), 1e-6):.4f}")
    
    print(f"\nPlots saved to: evaluation/results/eval_{split}/")
    print("  - confusion_matrix.png")
    print("  - PR_curve.png")
    print("  - P_curve.png")
    print("  - R_curve.png")
    print("  - F1_curve.png")
    
    return results


def benchmark_fps(model_path: str, config: dict, n_iterations: int = 200):
    """
    Measure inference speed (FPS and latency).
    
    Why benchmark separately?
    Training-time speed != inference-time speed. Benchmarking on
    your actual deployment hardware gives realistic expectations.
    """
    import time
    import numpy as np
    import cv2
    
    model = YOLO(model_path)
    img_size = config["model"]["input_size"]
    
    # Create dummy frame (same size as CCTV input)
    dummy_frame = np.random.randint(0, 255, (img_size, img_size, 3), dtype=np.uint8)
    
    print(f"\nBenchmarking {n_iterations} iterations at {img_size}x{img_size}...")
    
    # Warmup
    for _ in range(10):
        model.predict(dummy_frame, verbose=False)
    
    # Benchmark
    times = []
    for i in range(n_iterations):
        start = time.perf_counter()
        model.predict(dummy_frame, verbose=False)
        end = time.perf_counter()
        times.append(end - start)
    
    times = np.array(times) * 1000  # Convert to milliseconds
    
    print(f"\nFPS Benchmark Results:")
    print(f"  Mean latency:   {times.mean():.2f} ms")
    print(f"  Std latency:    {times.std():.2f} ms")
    print(f"  Min latency:    {times.min():.2f} ms")
    print(f"  Max latency:    {times.max():.2f} ms")
    print(f"  P95 latency:    {np.percentile(times, 95):.2f} ms")
    print(f"  Mean FPS:       {1000 / times.mean():.1f}")
    print(f"  Min FPS (P95):  {1000 / np.percentile(times, 95):.1f}")
    
    return {"mean_ms": times.mean(), "fps": 1000 / times.mean()}


if __name__ == "__main__":
    os.chdir(PROJECT_ROOT)
    
    with open("configs/config.yaml") as f:
        config = yaml.safe_load(f)
    
    model_path = "models/trained/sharp_object_v1/weights/best.pt"
    
    # Evaluate accuracy
    evaluate_model(model_path, "training/dataset.yaml", config, split="test")
    
    # Benchmark speed
    benchmark_fps(model_path, config)