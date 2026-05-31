"""
utils/draw_utils.py
===================
Purpose: Draw bounding boxes, labels, and overlays on frames.

Why separate? Keeps inference logic clean. All visual rendering
goes here so it can be easily modified or swapped.
"""

import cv2
import numpy as np
from typing import List, Tuple


# BGR colors for each class (matches configs/classes.yaml)
CLASS_COLORS = {
    0: (0, 0, 255),       # knife — Red
    1: (0, 165, 255),     # scissors — Orange
    2: (0, 255, 255),     # blade — Yellow
    3: (255, 0, 255),     # cutter — Magenta
    4: (0, 0, 180),       # sharp_weapon — Dark Red
}

CLASS_NAMES = {
    0: "KNIFE",
    1: "SCISSORS",
    2: "BLADE",
    3: "CUTTER",
    4: "WEAPON"
}

ALERT_COLOR = (0, 0, 255)      # Red for alert state
SAFE_COLOR = (0, 200, 0)       # Green for safe state
INFO_COLOR = (255, 255, 255)   # White for info text


def draw_detection_box(
    frame: np.ndarray,
    x1: int, y1: int, x2: int, y2: int,
    class_id: int,
    confidence: float,
    thickness: int = 2
) -> np.ndarray:
    """
    Draw a single bounding box with label on frame.
    
    Args:
        frame: BGR image
        x1, y1, x2, y2: Bounding box corners
        class_id: Integer class ID
        confidence: Detection confidence [0, 1]
        thickness: Box line thickness
    
    Returns:
        Frame with box drawn (in-place modification)
    """
    color = CLASS_COLORS.get(class_id, (0, 255, 0))
    class_name = CLASS_NAMES.get(class_id, f"CLASS_{class_id}")
    label = f"{class_name} {confidence:.2f}"
    
    # Draw bounding box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    
    # Draw label background
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    font_thickness = 2
    
    (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, font_thickness)
    label_y1 = max(y1 - text_h - baseline - 4, 0)
    label_y2 = y1
    
    cv2.rectangle(frame, (x1, label_y1), (x1 + text_w + 4, label_y2), color, -1)
    
    # Draw label text (white on colored background)
    cv2.putText(
        frame, label,
        (x1 + 2, y1 - baseline - 2),
        font, font_scale, (255, 255, 255), font_thickness
    )
    
    return frame


def draw_hud(
    frame: np.ndarray,
    fps: float,
    n_detections: int,
    is_alert: bool,
    frame_number: int
) -> np.ndarray:
    """
    Draw Heads-Up Display (HUD) overlay on frame.
    
    Shows: FPS, detection count, alert status, frame number.
    
    Args:
        frame: BGR image
        fps: Current FPS
        n_detections: Number of detected objects this frame
        is_alert: Whether an alert is active
        frame_number: Current frame number
    
    Returns:
        Frame with HUD drawn
    """
    h, w = frame.shape[:2]
    
    # Top-left: FPS and frame info
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    # Semi-transparent background for HUD
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (280, 80), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)
    
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 25), font, 0.7, INFO_COLOR, 2)
    cv2.putText(frame, f"Frame: {frame_number}", (10, 50), font, 0.6, INFO_COLOR, 1)
    cv2.putText(frame, f"Detections: {n_detections}", (10, 72), font, 0.6, INFO_COLOR, 1)
    
    # Alert banner at top center
    if is_alert and n_detections > 0:
        banner_text = "⚠ DANGEROUS OBJECT DETECTED"
        (tw, th), _ = cv2.getTextSize(banner_text, font, 0.8, 2)
        bx = (w - tw) // 2
        
        # Flashing effect (alternates with frame number)
        if (frame_number // 10) % 2 == 0:
            cv2.rectangle(frame, (bx - 10, 5), (bx + tw + 10, th + 20), ALERT_COLOR, -1)
            cv2.putText(frame, banner_text, (bx, th + 10), font, 0.8, (255, 255, 255), 2)
    
    # Bottom-right: Status indicator
    status_text = "ALERT" if is_alert and n_detections > 0 else "MONITORING"
    status_color = ALERT_COLOR if is_alert and n_detections > 0 else SAFE_COLOR
    
    (sw, sh), _ = cv2.getTextSize(status_text, font, 0.6, 2)
    cv2.putText(frame, f"● {status_text}", (w - sw - 50, h - 15), font, 0.6, status_color, 2)
    
    return frame


def draw_timestamp(frame: np.ndarray, timestamp: str) -> np.ndarray:
    """Draw timestamp in bottom-left corner."""
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, timestamp, (10, h - 10), font, 0.5, (200, 200, 200), 1)
    return frame