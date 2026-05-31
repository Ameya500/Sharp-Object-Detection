"""
utils/logger.py
===============
Purpose: Detection event logging to CSV and JSON files.

Why log? For audit trails, reviewing missed detections, and retraining
data collection. Every detection gets a timestamped record with
frame number, confidence, class, and bounding box coordinates.
"""

import os
import csv
import json
import logging
from datetime import datetime
from pathlib import Path


class DetectionLogger:
    """Logs detection events to CSV and JSON."""
    
    def __init__(self, log_dir: str, video_name: str = "unknown"):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = f"detections_{video_name}_{timestamp}"
        
        self.csv_path = os.path.join(log_dir, base_name + ".csv")
        self.json_path = os.path.join(log_dir, base_name + ".json")
        self.json_records = []
        
        # Initialize CSV
        with open(self.csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "timestamp", "frame_number", "class_id", "class_name",
                "confidence", "x1", "y1", "x2", "y2",
                "screenshot_saved", "alert_triggered"
            ])
        
        # Set up Python logger
        self.logger = logging.getLogger(f"Detection.{video_name}")
        if not self.logger.handlers:
            handler = logging.FileHandler(os.path.join(log_dir, f"system_{timestamp}.log"))
            handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.INFO)
    
    def log_detection(
        self,
        frame_number: int,
        class_id: int,
        class_name: str,
        confidence: float,
        bbox: tuple,
        screenshot_saved: bool = False,
        alert_triggered: bool = False
    ):
        """
        Log a single detection event.
        
        Args:
            frame_number: Frame index in video
            class_id: Integer class ID
            class_name: Human-readable class name
            confidence: Detection confidence [0, 1]
            bbox: (x1, y1, x2, y2) pixel coordinates
            screenshot_saved: Was a screenshot saved?
            alert_triggered: Was an alert fired?
        """
        timestamp = datetime.now().isoformat()
        x1, y1, x2, y2 = bbox
        
        # Write to CSV
        with open(self.csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                timestamp, frame_number, class_id, class_name,
                round(confidence, 4), x1, y1, x2, y2,
                screenshot_saved, alert_triggered
            ])
        
        # Accumulate JSON records (written on close)
        record = {
            "timestamp": timestamp,
            "frame_number": frame_number,
            "class_id": class_id,
            "class_name": class_name,
            "confidence": round(confidence, 4),
            "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
            "screenshot_saved": screenshot_saved,
            "alert_triggered": alert_triggered
        }
        self.json_records.append(record)
        
        self.logger.info(
            f"Detection | Frame {frame_number} | {class_name} | "
            f"Conf: {confidence:.3f} | Box: ({x1},{y1})-({x2},{y2})"
        )
    
    def log_info(self, message: str):
        """Log a general info message."""
        self.logger.info(message)
    
    def log_error(self, message: str):
        """Log an error message."""
        self.logger.error(message)
    
    def save_json(self):
        """Write accumulated records to JSON file."""
        with open(self.json_path, "w") as f:
            json.dump({
                "total_detections": len(self.json_records),
                "detections": self.json_records
            }, f, indent=2)
    
    def close(self):
        """Finalize logs on shutdown."""
        self.save_json()
        self.log_info(f"Session ended. Total detections logged: {len(self.json_records)}")
        self.log_info(f"CSV log: {self.csv_path}")
        self.log_info(f"JSON log: {self.json_path}")