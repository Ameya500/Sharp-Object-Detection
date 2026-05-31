"""
training/train.py
=================
Trains YOLOv8s on your knife/gun dataset.

How to run:
    python training/train.py

Outputs go to:
    models/trained/sharp_object_v1/weights/best.pt   <- use this for inference
    models/trained/sharp_object_v1/weights/last.pt   <- last epoch checkpoint
    models/trained/sharp_object_v1/results.png       <- training curves
"""

import os
import sys
import torch
from pathlib import Path

# Run from project root regardless of where script is called from
PROJECT_ROOT = Path(__file__).parent.parent
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics import YOLO


def check_gpu():
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"GPU : {name}  ({vram:.1f} GB VRAM)")
        return "0"
    else:
        print("GPU : Not found — training on CPU (will be slow)")
        return "cpu"


def train():
    print("=" * 55)
    print("  Sharp Object Detection — Training")
    print("=" * 55)

    device = check_gpu()

    # ── Load pretrained weights ──────────────────────────────────
    weights = "models/pretrained/rtdetr-x.pt"    # was rtdetr-l.pt or yolov8s.pt
    if not Path(weights).exists():
        print(f"\nWeights not found at {weights}")
        print("Downloading from Ultralytics...")
        weights = "yolov8s.pt"   # ultralytics auto-downloads this

    print(f"Weights : {weights}")
    print(f"Dataset : training/dataset.yaml")
    print()

    model = YOLO(weights)

    # ── Training ─────────────────────────────────────────────────
    results = model.train(
    data          = "training/dataset.yaml",  # unchanged
    imgsz         = 1280,    # CHANGE: larger input size — your GPU can handle it
                             # 1280 vs 640 dramatically improves small object detection
                             # knives at CCTV distance are tiny — this matters
    epochs        = 100,
    patience      = 30,
    batch         = 16,      # CHANGE: was 4 on your laptop, now 16 is safe with 48GB
    optimizer     = "AdamW",
    lr0           = 0.0001,  # unchanged from RT-DETR recommendation
    warmup_epochs = 5,
    device        = "0,1",   # CHANGE: use both GPUs
    workers       = 8,       # CHANGE: more CPU workers for data loading
    amp           = True,
    project       = str(PROJECT_ROOT / "models" / "trained"),
    name          = "rtdetr_x_sharp_v1",
    save_period   = 10,
    exist_ok      = True,
    pretrained    = True,
    hsv_v         = 0.4,
    degrees       = 10.0,
    scale         = 0.5,
    fliplr        = 0.5,
    mosaic        = 1.0,
    mixup         = 0.15,    # slightly more aggressive with better hardware
    verbose       = True,
)

    # ── Results ──────────────────────────────────────────────────
    print("\n" + "=" * 55)
    print("Training complete!")
    print(f"Best model : models/trained/sharp_object_v1/weights/best.pt")
    print()

    try:
        m = results.results_dict
        print(f"mAP@50     : {m.get('metrics/mAP50(B)', 0):.4f}")
        print(f"mAP@50-95  : {m.get('metrics/mAP50-95(B)', 0):.4f}")
        print(f"Precision  : {m.get('metrics/precision(B)', 0):.4f}")
        print(f"Recall     : {m.get('metrics/recall(B)', 0):.4f}")
    except Exception:
        print("(Metrics will be in models/trained/sharp_object_v1/results.csv)")

    print()
    print("Next step:")
    print("  python inference/detect_video.py --video your_video.mp4 --show")


if __name__ == "__main__":
    train()