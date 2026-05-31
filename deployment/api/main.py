"""
deployment/api/main.py
======================
Purpose: FastAPI REST API for remote detection queries.

Endpoints:
    POST /detect/image    — Send image, get detections back
    POST /detect/video    — Send video, get processed video back
    GET  /health          — Health check
    GET  /model/info      — Model information

Why FastAPI?
- Automatic OpenAPI docs at /docs
- Async support for high concurrency
- Type validation with Pydantic
- Much faster than Flask for I/O-bound workloads

How to run:
    uvicorn deployment.api.main:app --host 0.0.0.0 --port 8000
"""

import io
import os
import sys
import base64
import numpy as np
import cv2
from pathlib import Path
from typing import List, Optional
from datetime import datetime
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics import YOLO


# ─── Pydantic Schemas ────────────────────────────────────────────

class BoundingBox(BaseModel):
    x1: int
    y1: int
    x2: int
    y2: int


class Detection(BaseModel):
    class_id: int
    class_name: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox: BoundingBox


class DetectionResponse(BaseModel):
    timestamp: str
    n_detections: int
    detections: List[Detection]
    alert: bool
    processing_time_ms: float


class ModelInfo(BaseModel):
    model_name: str
    input_size: int
    classes: List[str]
    device: str


# ─── App Lifecycle ────────────────────────────────────────────────

model = None
config = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup, release on shutdown."""
    global model, config
    
    import yaml
    with open(PROJECT_ROOT / "configs" / "config.yaml") as f:
        config = yaml.safe_load(f)
    
    model_path = PROJECT_ROOT / "models/trained/sharp_object_v1/weights/best.pt"
    if not model_path.exists():
        raise RuntimeError(f"Model not found: {model_path}")
    
    print(f"Loading model: {model_path}")
    model = YOLO(str(model_path))
    print("Model loaded. API ready.")
    
    yield  # Application runs here
    
    print("Shutting down.")


# ─── FastAPI App ─────────────────────────────────────────────────

app = FastAPI(
    title="Sharp Object Detection API",
    description="Real-Time Sharp Object Detection for CCTV Surveillance",
    version="1.0.0",
    lifespan=lifespan
)


# ─── Endpoints ───────────────────────────────────────────────────

@app.get("/health")
async def health_check():
    """Simple health check — use for Docker/K8s liveness probes."""
    return {"status": "healthy", "model_loaded": model is not None}


@app.get("/model/info", response_model=ModelInfo)
async def get_model_info():
    """Return model metadata."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return ModelInfo(
        model_name=config["model"]["architecture"],
        input_size=config["model"]["input_size"],
        classes=config["classes"]["names"],
        device=str(next(model.model.parameters()).device)
    )


@app.post("/detect/image", response_model=DetectionResponse)
async def detect_image(
    file: UploadFile = File(..., description="Image file (JPEG, PNG)"),
    conf: float = 0.45,
    iou: float = 0.45
):
    """
    Detect sharp objects in an uploaded image.
    
    Args:
        file: Image file (JPEG or PNG)
        conf: Confidence threshold [0-1]
        iou: NMS IoU threshold [0-1]
    
    Returns:
        JSON with list of detections, each including class, confidence, bbox
    """
    import time
    
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    # Read image from upload
    try:
        content = await file.read()
        nparr = np.frombuffer(content, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if frame is None:
            raise HTTPException(status_code=400, detail="Invalid image file")
    
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to read image: {str(e)}")
    
    # Run inference
    start_time = time.perf_counter()
    
    results = model.predict(
        source=frame,
        conf=conf,
        iou=iou,
        verbose=False
    )
    
    processing_time = (time.perf_counter() - start_time) * 1000
    
    # Parse results
    class_names = config["classes"]["names"]
    detections = []
    
    result = results[0]
    if result.boxes is not None:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            cls_id = int(box.cls[0])
            confidence = float(box.conf[0])
            
            detections.append(Detection(
                class_id=cls_id,
                class_name=class_names[cls_id] if cls_id < len(class_names) else f"class_{cls_id}",
                confidence=round(confidence, 4),
                bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)
            ))
    
    min_conf = config["alert"]["min_confidence"]
    is_alert = any(d.confidence >= min_conf for d in detections)
    
    return DetectionResponse(
        timestamp=datetime.now().isoformat(),
        n_detections=len(detections),
        detections=detections,
        alert=is_alert,
        processing_time_ms=round(processing_time, 2)
    )


@app.post("/detect/image/annotated")
async def detect_image_annotated(
    file: UploadFile = File(...),
    conf: float = 0.45
):
    """
    Detect and return annotated image (with bounding boxes drawn).
    Returns JPEG bytes as base64.
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    content = await file.read()
    nparr = np.frombuffer(content, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid image")
    
    results = model.predict(source=frame, conf=conf, verbose=False)
    annotated = results[0].plot()  # YOLOv8 built-in annotation
    
    _, buffer = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])
    img_base64 = base64.b64encode(buffer).decode("utf-8")
    
    return JSONResponse(content={
        "image_base64": img_base64,
        "n_detections": len(results[0].boxes) if results[0].boxes else 0
    })