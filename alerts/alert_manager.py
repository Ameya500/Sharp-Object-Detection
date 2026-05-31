"""
alerts/alert_manager.py
=======================
Purpose: Centralized alert management for detection events.

The alert manager:
1. Receives detection results from the inference loop
2. Applies cooldown logic (don't spam alerts every frame)
3. Saves screenshot evidence
4. Calls appropriate alert channels (sound, Telegram, email)

Why cooldown? If a knife is visible for 30 frames, you don't want
30 emails. The cooldown_seconds setting prevents alert spam.
"""

import os
import cv2
import time
import numpy as np
from datetime import datetime
from typing import List, Optional


class AlertManager:
    """Manages all alert channels and evidence saving."""
    
    def __init__(self, config: dict, screenshots_dir: str, logger=None):
        self.config = config
        self.alert_cfg = config.get("alert", {})
        self.screenshots_dir = screenshots_dir
        self.logger = logger
        
        os.makedirs(screenshots_dir, exist_ok=True)
        
        self.min_confidence = self.alert_cfg.get("min_confidence", 0.60)
        self.cooldown_seconds = self.alert_cfg.get("cooldown_seconds", 5)
        self.last_alert_time = 0
        self.total_alerts = 0
        
        # Load optional alert modules
        self._init_sound()
        self._init_telegram()
        self._init_email()
    
    def _init_sound(self):
        """Initialize sound alert."""
        self.sound_enabled = self.alert_cfg.get("sound_enabled", False)
        if self.sound_enabled:
            try:
                import winsound  # Windows
                self._play_sound = lambda: winsound.Beep(1000, 500)
            except ImportError:
                try:
                    import subprocess
                    # Linux: use beep command or aplay
                    self._play_sound = lambda: subprocess.run(
                        ["paplay", "/usr/share/sounds/freedesktop/stereo/alarm-clock-elapsed.oga"],
                        capture_output=True
                    )
                except Exception:
                    self.sound_enabled = False
                    print("[ALERT] Sound not available on this system.")
    
    def _init_telegram(self):
        """Initialize Telegram bot alert (optional)."""
        self.telegram_enabled = self.alert_cfg.get("telegram_enabled", False)
        self.telegram_token = self.alert_cfg.get("telegram_token", "")
        self.telegram_chat_id = self.alert_cfg.get("telegram_chat_id", "")
        
        if self.telegram_enabled and self.telegram_token:
            try:
                import requests
                self._telegram_requests = requests
                print("[ALERT] Telegram alerts enabled.")
            except ImportError:
                self.telegram_enabled = False
                print("[ALERT] requests not installed, Telegram disabled.")
    
    def _init_email(self):
        """Initialize email alert (optional)."""
        self.email_enabled = self.alert_cfg.get("email_enabled", False)
    
    def _is_cooldown_active(self) -> bool:
        """Check if alert cooldown is still active."""
        return (time.time() - self.last_alert_time) < self.cooldown_seconds
    
    def _save_screenshot(
        self,
        frame: np.ndarray,
        detections: list,
        frame_number: int,
        timestamp: str
    ) -> Optional[str]:
        """
        Save annotated screenshot as evidence.
        
        The screenshot includes the drawn bounding boxes so
        the saved evidence shows what was detected.
        """
        if not self.alert_cfg.get("save_screenshots", True):
            return None
        
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"alert_{ts}_frame{frame_number}.jpg"
        filepath = os.path.join(self.screenshots_dir, filename)
        
        # Add evidence timestamp to frame
        evidence_frame = frame.copy()
        cv2.putText(
            evidence_frame,
            f"EVIDENCE | {timestamp} | Frame {frame_number}",
            (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2
        )
        
        cv2.imwrite(filepath, evidence_frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        return filepath
    
    def _send_telegram_alert(self, screenshot_path: str, detections: list, timestamp: str):
        """Send Telegram message with screenshot."""
        if not self.telegram_enabled:
            return
        
        try:
            det_summary = ", ".join([f"{d['class_name']}({d['confidence']:.2f})" for d in detections])
            message = f"🚨 ALERT: Sharp Object Detected!\nTime: {timestamp}\nObjects: {det_summary}"
            
            # Send text message
            self._telegram_requests.post(
                f"https://api.telegram.org/bot{self.telegram_token}/sendMessage",
                json={"chat_id": self.telegram_chat_id, "text": message}
            )
            
            # Send screenshot
            if screenshot_path and os.path.exists(screenshot_path):
                with open(screenshot_path, "rb") as img:
                    self._telegram_requests.post(
                        f"https://api.telegram.org/bot{self.telegram_token}/sendPhoto",
                        data={"chat_id": self.telegram_chat_id},
                        files={"photo": img}
                    )
        except Exception as e:
            print(f"[ALERT] Telegram send failed: {e}")
    
    def _send_email_alert(self, screenshot_path: str, detections: list, timestamp: str):
        """Send email alert with screenshot attachment."""
        if not self.email_enabled:
            return
        
        try:
            import smtplib
            from email.mime.multipart import MIMEMultipart
            from email.mime.text import MIMEText
            from email.mime.image import MIMEImage
            
            email_cfg = self.alert_cfg.get("email", {})
            
            msg = MIMEMultipart()
            msg["Subject"] = "ALERT: Sharp Object Detected"
            msg["From"] = email_cfg.get("sender", "")
            msg["To"] = email_cfg.get("recipient", "")
            
            det_summary = "\n".join([
                f"  - {d['class_name']}: {d['confidence']:.2f} confidence"
                for d in detections
            ])
            
            body = f"""
SECURITY ALERT
==============
Time: {timestamp}

Detected Objects:
{det_summary}

Please review the attached screenshot.
            """
            msg.attach(MIMEText(body))
            
            if screenshot_path and os.path.exists(screenshot_path):
                with open(screenshot_path, "rb") as f:
                    img_data = f.read()
                image = MIMEImage(img_data, name="alert_screenshot.jpg")
                msg.attach(image)
            
            with smtplib.SMTP_SSL(email_cfg.get("smtp_server", "smtp.gmail.com"), 465) as server:
                server.login(email_cfg.get("sender", ""), email_cfg.get("password", ""))
                server.sendmail(
                    email_cfg.get("sender", ""),
                    email_cfg.get("recipient", ""),
                    msg.as_string()
                )
        
        except Exception as e:
            print(f"[ALERT] Email send failed: {e}")
    
    def process_detections(
        self,
        frame: np.ndarray,
        detections: list,
        frame_number: int,
        timestamp: str
    ) -> Optional[str]:
        """
        Main entry point: process detections and trigger alerts.
        
        Args:
            frame: Current video frame
            detections: List of detection dicts [{bbox, confidence, class_id, class_name}]
            frame_number: Current frame number
            timestamp: Human-readable timestamp string
        
        Returns:
            Path to saved screenshot (if alert triggered), else None
        """
        if not self.alert_cfg.get("enabled", True):
            return None
        
        # Filter by minimum alert confidence
        high_conf_detections = [
            d for d in detections
            if d["confidence"] >= self.min_confidence
        ]
        
        if not high_conf_detections:
            return None
        
        # Check cooldown
        if self._is_cooldown_active():
            return None
        
        # Alert threshold passed!
        self.last_alert_time = time.time()
        self.total_alerts += 1
        
        print(f"\n[ALERT] ⚠ Sharp object detected! Frame {frame_number} | "
              f"{len(high_conf_detections)} object(s) | "
              f"Max conf: {max(d['confidence'] for d in high_conf_detections):.3f}")
        
        # Save screenshot
        screenshot_path = self._save_screenshot(frame, high_conf_detections, frame_number, timestamp)
        if screenshot_path:
            print(f"[ALERT] Screenshot saved: {screenshot_path}")
        
        # Sound alert
        if self.sound_enabled:
            try:
                self._play_sound()
            except Exception as e:
                print(f"[ALERT] Sound failed: {e}")
        
        # Telegram
        self._send_telegram_alert(screenshot_path, high_conf_detections, timestamp)
        
        # Email
        self._send_email_alert(screenshot_path, high_conf_detections, timestamp)
        
        # Log to detection logger
        if self.logger:
            for det in high_conf_detections:
                self.logger.log_detection(
                    frame_number=frame_number,
                    class_id=det["class_id"],
                    class_name=det["class_name"],
                    confidence=det["confidence"],
                    bbox=det["bbox"],
                    screenshot_saved=screenshot_path is not None,
                    alert_triggered=True
                )
        
        return screenshot_path