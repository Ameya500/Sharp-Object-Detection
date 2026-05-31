"""
inference/detect_video.py
=========================
Purpose: Frame-by-frame inference on prerecorded videos.

How to run:
    python inference/detect_video.py --video path/to/video.mp4
    python inference/detect_video.py --video path/to/video.mp4 --show
    python inference/detect_video.py --video path/to/video.mp4 --no-save

Arguments:
    --video    : Path to input video (required)
    --model    : Path to trained weights (default from config.yaml)
    --conf     : Confidence threshold (default from config.yaml)
    --show     : Display live window
    --no-save  : Don't save output video
    --skip     : Frame skip interval (default from config.yaml)
"""

import os
import sys
import cv2
import yaml
import argparse
import numpy as np
from pathlib import Path
from datetime import datetime
from ultralytics import YOLO

# Add project root to Python path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.fps_counter import FPSCounter
from utils.draw_utils import draw_detection_box, draw_hud, draw_timestamp, CLASS_NAMES
from utils.logger import DetectionLogger
from alerts.alert_manager import AlertManager


def load_config(config_path: str = "configs/config.yaml") -> dict:
    """Load master configuration file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def get_video_writer(cap: cv2.VideoCapture, output_path: str) -> cv2.VideoWriter:
    """
    Create OpenCV VideoWriter for saving annotated output.
    
    We preserve original FPS and resolution so output is watchable.
    Using MP4V codec for broad compatibility.
    """
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(output_path, fourcc, fps, (width, height))


def run_inference(
    video_path: str,
    model_path: str,
    config: dict,
    show_window: bool = True,
    save_video: bool = True,
    frame_skip: int = None
):
    """
    Main inference loop for video files.
    
    Architecture:
        for each frame:
            1. Read frame from video
            2. Skip if frame_skip interval (performance)
            3. Run YOLOv8 inference
            4. Filter by confidence
            5. Draw boxes and HUD
            6. Trigger alerts if needed
            7. Write to output video
            8. Display (optional)
            9. Log detections
    
    Frame skipping explanation:
        If frame_skip=2, we process frames 0, 2, 4, 6... and copy
        frame 1 from frame 0, frame 3 from frame 2, etc.
        This halves inference load while maintaining display smoothness.
        Tradeoff: You might miss a 1-frame event, but for CCTV objects
        (knives visible for seconds), this is acceptable.
    """
    inf_cfg = config["inference"]
    alert_cfg = config["alert"]
    paths_cfg = config["paths"]
    
    conf_threshold = inf_cfg["confidence_threshold"]
    iou_threshold = inf_cfg["iou_threshold"]
    
    if frame_skip is None:
        frame_skip = inf_cfg.get("frame_skip", 1)
    
    # Initialize model
    print(f"Loading model: {model_path}")
    model = YOLO(model_path)
    print("Model loaded successfully.")
    
    # Open video
    print(f"Opening video: {video_path}")
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"Video: {width}x{height} @ {video_fps:.1f}fps | {total_frames} frames")
    
    # Setup outputs
    video_name = Path(video_path).stem
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    writer = None
    if save_video:
        output_video_path = os.path.join(
            paths_cfg["videos_out"],
            f"{video_name}_detected_{timestamp_str}.mp4"
        )
        writer = get_video_writer(cap, output_video_path)
        print(f"Output video: {output_video_path}")
    
    # Initialize helpers
    fps_counter = FPSCounter(window_size=30)
    detection_logger = DetectionLogger(paths_cfg["logs"], video_name)
    alert_manager = AlertManager(config, paths_cfg["screenshots"], detection_logger)
    
    # Main loop
    frame_number = 0
    last_processed_frame = None  # For frame-skip display smoothness
    
    print("\nStarting inference... (Press 'Q' to quit, 'S' to save screenshot)")
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print(f"\nEnd of video reached at frame {frame_number}")
                break
            
            # Frame skipping logic
            # We still show every frame for smooth display, but only
            # run inference on every frame_skip-th frame
            should_infer = (frame_number % frame_skip == 0)
            
            if should_infer:
                # Run inference
                results = model.predict(
                    source=frame,
                    conf=conf_threshold,
                    iou=iou_threshold,
                    verbose=False,      # Suppress per-frame console output
                    device=config["training"]["device"]
                )
                
                # Process detections
                detections = []
                result = results[0]  # Single frame = single result
                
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
                        
                        # Log each detection
                        detection_logger.log_detection(
                            frame_number=frame_number,
                            class_id=cls_id,
                            class_name=CLASS_NAMES.get(cls_id, f"class_{cls_id}"),
                            confidence=conf,
                            bbox=(x1, y1, x2, y2)
                        )
                
                # Trigger alert if needed
                screenshot_path = alert_manager.process_detections(
                    frame=frame,
                    detections=detections,
                    frame_number=frame_number,
                    timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                )
                
                # Update FPS counter (count only inference frames)
                fps_counter.update()
                
                # Store for display on skipped frames
                last_processed_frame = (frame.copy(), detections)
            
            else:
                # Skipped frame — reuse last inference result for display
                if last_processed_frame is not None:
                    detections = last_processed_frame[1]
                else:
                    detections = []
            
            # Draw annotations on current frame
            annotated_frame = frame.copy()
            
            for det in detections:
                x1, y1, x2, y2 = det["bbox"]
                draw_detection_box(
                    annotated_frame, x1, y1, x2, y2,
                    det["class_id"], det["confidence"]
                )
            
            # Draw HUD
            current_fps = fps_counter.get_fps()
            is_alert = len(detections) > 0 and any(
                d["confidence"] >= alert_cfg["min_confidence"] for d in detections
            )
            
            draw_hud(
                annotated_frame,
                fps=current_fps,
                n_detections=len(detections),
                is_alert=is_alert,
                frame_number=frame_number
            )
            
            draw_timestamp(
                annotated_frame,
                datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            )
            
            # Write to output video
            if writer is not None:
                writer.write(annotated_frame)
            
            # Display window
            if show_window:
                # Resize for display if needed
                display_w = inf_cfg.get("display_width", 1280)
                display_h = inf_cfg.get("display_height", 720)
                
                if width != display_w or height != display_h:
                    display_frame = cv2.resize(annotated_frame, (display_w, display_h))
                else:
                    display_frame = annotated_frame
                
                cv2.imshow("Sharp Object Detection", display_frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == ord("Q"):
                    print("\nUser pressed Q — stopping.")
                    break
                elif key == ord("s") or key == ord("S"):
                    # Manual screenshot
                    ss_path = os.path.join(
                        paths_cfg["screenshots"],
                        f"manual_{timestamp_str}_{frame_number}.jpg"
                    )
                    os.makedirs(os.path.dirname(ss_path), exist_ok=True)
                    cv2.imwrite(ss_path, frame)
                    print(f"\nManual screenshot saved: {ss_path}")
            
            frame_number += 1
            
            # Progress indicator every 100 frames
            if frame_number % 100 == 0:
                progress = (frame_number / total_frames * 100) if total_frames > 0 else 0
                print(f"Frame {frame_number}/{total_frames} ({progress:.1f}%) | FPS: {current_fps:.1f}", end="\r")
    
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    
    finally:
        # Cleanup
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
        detection_logger.close()
        
        stats = fps_counter.get_stats()
        print(f"\n{'='*50}")
        print(f"Session Summary:")
        print(f"  Frames processed: {stats['total_frames']}")
        print(f"  Average FPS:      {stats['average_fps']}")
        print(f"  Total time:       {stats['elapsed_seconds']}s")


def main():
    """Parse CLI arguments and run inference."""
    parser = argparse.ArgumentParser(description="Sharp Object Detection — Video Inference")
    parser.add_argument("--video", required=True, help="Path to input video file")
    parser.add_argument("--model", default=None, help="Path to model weights (overrides config)")
    parser.add_argument("--conf", type=float, default=None, help="Confidence threshold")
    parser.add_argument("--show", action="store_true", help="Display live window")
    parser.add_argument("--no-save", action="store_true", help="Don't save output video")
    parser.add_argument("--skip", type=int, default=None, help="Frame skip interval")
    args = parser.parse_args()
    
    # Load config
    config = load_config(str(PROJECT_ROOT / "configs" / "config.yaml"))
    
    # Override with CLI args
    if args.conf:
        config["inference"]["confidence_threshold"] = args.conf
    
    model_path = args.model or config["paths"]["models_trained"] + "/sharp_object_v1/weights/best.pt"
    
    if not os.path.exists(model_path):
        print(f"[ERROR] Model not found: {model_path}")
        print("Please train the model first: python training/train.py")
        sys.exit(1)
    
    if not os.path.exists(args.video):
        print(f"[ERROR] Video not found: {args.video}")
        sys.exit(1)
    
    # Run
    os.chdir(PROJECT_ROOT)
    run_inference(
        video_path=args.video,
        model_path=model_path,
        config=config,
        show_window=args.show,
        save_video=not args.no_save,
        frame_skip=args.skip
    )


if __name__ == "__main__":
    main()