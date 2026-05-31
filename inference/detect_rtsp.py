"""
inference/detect_rtsp.py
========================
Purpose: Real-time inference on CCTV cameras via RTSP streams.

RTSP (Real-Time Streaming Protocol) is used by all professional
IP cameras. Common RTSP URL formats:
  - Hikvision: rtsp://username:password@ip:554/Streaming/Channels/101
  - Dahua:     rtsp://username:password@ip:554/cam/realmonitor?channel=1&subtype=0
  - Generic:   rtsp://username:password@ip:554/stream1

Phase 3 upgrade from prerecorded video — same inference logic
but with reconnection logic for network instability.

How to run:
    python inference/detect_rtsp.py --stream "rtsp://admin:pass@192.168.1.100:554/stream1"
    python inference/detect_rtsp.py --stream 0  # Webcam index 0
"""

import os
import sys
import cv2
import yaml
import time
import queue
import argparse
import threading
import numpy as np
from pathlib import Path
from datetime import datetime
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.fps_counter import FPSCounter
from utils.draw_utils import draw_detection_box, draw_hud, draw_timestamp, CLASS_NAMES
from utils.logger import DetectionLogger
from alerts.alert_manager import AlertManager


class BufferedStreamReader:
    """
    Read RTSP/webcam stream in a separate thread with frame buffering.
    
    Why threaded reading?
    OpenCV's cap.read() is blocking — it waits for a frame from the network.
    If inference is slow, frames queue up in the decoder buffer, causing
    increasing delay (you're watching 30s old footage).
    
    Solution: Read frames in a background thread at full camera speed.
    The inference thread always grabs the LATEST frame, discarding old ones.
    This keeps latency near-zero at the cost of some frame drops.
    
    This is the industry-standard approach for RTSP CCTV streams.
    """
    
    def __init__(self, source, buffer_size: int = 2):
        """
        Args:
            source: RTSP URL string or webcam index (int)
            buffer_size: Max frames to keep in buffer (1-2 recommended)
                        Larger = more memory, more latency
                        Smaller = more frame drops but lower latency
        """
        self.source = source
        self.buffer = queue.Queue(maxsize=buffer_size)
        self.cap = None
        self.running = False
        self.reconnect_delay = 5  # Seconds between reconnect attempts
        self.thread = None
    
    def _open_stream(self) -> bool:
        """Open the camera/stream."""
        if self.cap is not None:
            self.cap.release()
        
        if isinstance(self.source, str) and self.source.startswith("rtsp"):
            # RTSP-specific OpenCV backend and options
            # CAP_FFMPEG: Use FFmpeg backend (better RTSP support than GStreamer)
            # RTSP_TRANSPORT: TCP is more reliable than UDP for surveillance
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
            self.cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
        else:
            self.cap = cv2.VideoCapture(self.source)
        
        if not self.cap.isOpened():
            return False
        
        # Reduce internal buffer to minimize latency
        # Default OpenCV buffer is 3-30 frames — this causes lag
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        return True
    
    def _reader_thread(self):
        """Background thread: continuously reads and buffers frames."""
        print(f"[STREAM] Reader thread started for: {self.source}")
        
        while self.running:
            if self.cap is None or not self.cap.isOpened():
                print(f"[STREAM] Stream disconnected. Reconnecting in {self.reconnect_delay}s...")
                time.sleep(self.reconnect_delay)
                
                if not self._open_stream():
                    print(f"[STREAM] Reconnect failed. Retrying...")
                    continue
                else:
                    print(f"[STREAM] Reconnected successfully.")
            
            ret, frame = self.cap.read()
            
            if not ret:
                print("[STREAM] Frame read failed — stream may have dropped.")
                self.cap.release()
                self.cap = None
                continue
            
            # Drop old frames if buffer is full (keeps latency low)
            if self.buffer.full():
                try:
                    self.buffer.get_nowait()  # Discard oldest frame
                except queue.Empty:
                    pass
            
            try:
                self.buffer.put_nowait(frame)
            except queue.Full:
                pass  # Skip this frame
        
        print("[STREAM] Reader thread stopped.")
    
    def start(self) -> bool:
        """Start the stream reader thread."""
        if not self._open_stream():
            print(f"[STREAM] Failed to open: {self.source}")
            return False
        
        self.running = True
        self.thread = threading.Thread(target=self._reader_thread, daemon=True)
        self.thread.start()
        return True
    
    def read(self) -> tuple:
        """
        Get the latest frame from buffer.
        
        Returns: (True, frame) if frame available, (False, None) otherwise
        """
        try:
            frame = self.buffer.get(timeout=2.0)  # Wait max 2s for frame
            return True, frame
        except queue.Empty:
            return False, None
    
    def stop(self):
        """Stop the reader thread and release resources."""
        self.running = False
        if self.thread:
            self.thread.join(timeout=5)
        if self.cap:
            self.cap.release()
    
    def get_stream_info(self) -> dict:
        """Get stream resolution and FPS."""
        if self.cap is None:
            return {}
        return {
            "width": int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": self.cap.get(cv2.CAP_PROP_FPS)
        }


def run_rtsp_inference(stream_source, model_path: str, config: dict, show_window: bool = True):
    """
    Main RTSP/webcam inference loop.
    
    Identical to video inference but uses BufferedStreamReader
    for real-time frame delivery with automatic reconnection.
    """
    inf_cfg = config["inference"]
    alert_cfg = config["alert"]
    paths_cfg = config["paths"]
    
    conf_threshold = inf_cfg["confidence_threshold"]
    iou_threshold = inf_cfg["iou_threshold"]
    frame_skip = inf_cfg.get("frame_skip", 1)
    
    # Initialize model
    print(f"Loading model: {model_path}")
    model = YOLO(model_path)
    
    # Start stream reader
    reader = BufferedStreamReader(stream_source, buffer_size=2)
    print(f"Connecting to stream: {stream_source}")
    
    if not reader.start():
        print("Failed to open stream. Check URL and network connection.")
        sys.exit(1)
    
    # Wait for first frame
    time.sleep(1)
    stream_info = reader.get_stream_info()
    print(f"Stream connected: {stream_info.get('width')}x{stream_info.get('height')} @ {stream_info.get('fps'):.1f}fps")
    
    # Helpers
    fps_counter = FPSCounter()
    stream_name = str(stream_source).replace("/", "_").replace(":", "_")[:30]
    detection_logger = DetectionLogger(paths_cfg["logs"], stream_name)
    alert_manager = AlertManager(config, paths_cfg["screenshots"], detection_logger)
    
    frame_number = 0
    
    print("\n[LIVE] Inference running... Press Q to stop.")
    
    try:
        while True:
            ret, frame = reader.read()
            if not ret:
                print("[LIVE] Waiting for frames...")
                time.sleep(0.1)
                continue
            
            should_infer = (frame_number % frame_skip == 0)
            detections = []
            
            if should_infer:
                results = model.predict(
                    source=frame,
                    conf=conf_threshold,
                    iou=iou_threshold,
                    verbose=False
                )
                
                result = results[0]
                if result.boxes is not None and len(result.boxes) > 0:
                    for box in result.boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                        conf = float(box.conf[0])
                        cls_id = int(box.cls[0])
                        detections.append({
                            "bbox": (x1, y1, x2, y2),
                            "confidence": conf,
                            "class_id": cls_id,
                            "class_name": CLASS_NAMES.get(cls_id, f"class_{cls_id}")
                        })
                
                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                alert_manager.process_detections(frame, detections, frame_number, timestamp)
                fps_counter.update()
            
            # Draw and display
            annotated = frame.copy()
            for det in detections:
                draw_detection_box(annotated, *det["bbox"], det["class_id"], det["confidence"])
            
            is_alert = any(d["confidence"] >= alert_cfg["min_confidence"] for d in detections)
            draw_hud(annotated, fps_counter.get_fps(), len(detections), is_alert, frame_number)
            draw_timestamp(annotated, datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
            
            if show_window:
                cv2.imshow("CCTV Sharp Object Detection", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
            
            frame_number += 1
    
    except KeyboardInterrupt:
        print("\nStopped.")
    
    finally:
        reader.stop()
        cv2.destroyAllWindows()
        detection_logger.close()


def main():
    parser = argparse.ArgumentParser(description="RTSP/Live Camera Inference")
    parser.add_argument("--stream", required=True,
                        help="RTSP URL (e.g. rtsp://user:pass@ip:554/stream) or webcam index (0, 1, ...)")
    parser.add_argument("--model", default=None)
    parser.add_argument("--show", action="store_true", default=True)
    args = parser.parse_args()
    
    config_path = PROJECT_ROOT / "configs" / "config.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)
    
    model_path = args.model or (
        config["paths"]["models_trained"] + "/sharp_object_v1/weights/best.pt"
    )
    
    os.chdir(PROJECT_ROOT)
    
    # Convert numeric stream to int (webcam index)
    stream = args.stream
    try:
        stream = int(stream)
    except ValueError:
        pass  # Keep as string (RTSP URL)
    
    run_rtsp_inference(stream, model_path, config, args.show)


if __name__ == "__main__":
    main()