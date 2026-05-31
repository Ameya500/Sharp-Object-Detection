"""
utils/fps_counter.py
====================
Purpose: Track and display real-time FPS during inference.

Why a separate class? FPS calculation using time.time() needs to be
smoothed over multiple frames to avoid jitter. A simple counter gives
stable readings.
"""

import time
from collections import deque


class FPSCounter:
    """
    Smooth FPS counter using a sliding window average.
    
    More accurate than simple frame_count/elapsed because it
    shows current instantaneous FPS, not average over entire run.
    """
    
    def __init__(self, window_size: int = 30):
        """
        Args:
            window_size: Number of recent frames to average over.
                        30 frames = ~1 second at 30fps.
                        Larger = smoother but slower to react to changes.
        """
        self.window_size = window_size
        self.timestamps = deque(maxlen=window_size)
        self.start_time = time.time()
        self.total_frames = 0
    
    def update(self):
        """Call this once per processed frame."""
        self.timestamps.append(time.time())
        self.total_frames += 1
    
    def get_fps(self) -> float:
        """Get current smooth FPS."""
        if len(self.timestamps) < 2:
            return 0.0
        
        # Time span of the window
        elapsed = self.timestamps[-1] - self.timestamps[0]
        if elapsed <= 0:
            return 0.0
        
        return (len(self.timestamps) - 1) / elapsed
    
    def get_average_fps(self) -> float:
        """Get FPS averaged over entire run."""
        elapsed = time.time() - self.start_time
        if elapsed <= 0:
            return 0.0
        return self.total_frames / elapsed
    
    def get_stats(self) -> dict:
        """Return FPS statistics dictionary."""
        return {
            "current_fps": round(self.get_fps(), 1),
            "average_fps": round(self.get_average_fps(), 1),
            "total_frames": self.total_frames,
            "elapsed_seconds": round(time.time() - self.start_time, 1)
        }