"""
utils/augmentation.py
=====================
Purpose: Apply CCTV-specific augmentations to training images.

Why augmentation?
Your model will see clean training images but blurry, dark, noisy
CCTV footage at inference. Augmentation bridges this gap by artificially
creating CCTV-like training samples.

Key augmentations for CCTV:
- Low light: cameras in dark corridors or nighttime
- Motion blur: fast-moving objects or camera shake
- Gaussian noise: cheap camera sensors
- JPEG compression artifacts: low-bitrate CCTV encoding
- Perspective transform: angled overhead cameras
"""

import cv2
import numpy as np
import random
from pathlib import Path


def apply_low_light(image: np.ndarray, gamma: float = None) -> np.ndarray:
    """
    Simulate low-light CCTV conditions using gamma correction.
    
    Why gamma? Real low-light images aren't just dark — they lose detail
    in shadows differently than simple brightness reduction.
    
    gamma > 1.0 = darker (simulate night)
    gamma < 1.0 = brighter
    """
    if gamma is None:
        gamma = random.uniform(1.5, 3.0)  # Random darkness level
    
    inv_gamma = 1.0 / gamma
    # Build lookup table for fast pixel-wise transform
    lut = np.array([((i / 255.0) ** inv_gamma) * 255
                    for i in range(256)], dtype=np.uint8)
    return cv2.LUT(image, lut)


def apply_motion_blur(image: np.ndarray, kernel_size: int = None) -> np.ndarray:
    """
    Simulate motion blur from fast-moving subjects or camera shake.
    
    Why? In CCTV footage, someone running with a knife creates motion blur.
    If your model only sees sharp images, it will miss blurry ones.
    
    kernel_size: Larger = more blur (5-15 is realistic for CCTV)
    direction: Horizontal or diagonal (most common for running subjects)
    """
    if kernel_size is None:
        kernel_size = random.choice([5, 7, 9, 11])
    
    # Choose blur direction randomly
    angle = random.choice([0, 45, 90, 135])  # degrees
    kernel = np.zeros((kernel_size, kernel_size))
    center = kernel_size // 2
    
    if angle == 0:    # Horizontal blur
        kernel[center, :] = 1
    elif angle == 90: # Vertical blur
        kernel[:, center] = 1
    else:             # Diagonal blur
        for i in range(kernel_size):
            kernel[i, i] = 1
    
    kernel = kernel / kernel.sum()
    return cv2.filter2D(image, -1, kernel)


def apply_gaussian_noise(image: np.ndarray, intensity: float = None) -> np.ndarray:
    """
    Add Gaussian noise to simulate cheap camera sensor noise.
    
    Why? CCTV cameras, especially older or budget ones, produce noisy
    images, especially at night or in low light. The model must learn
    to detect despite this noise.
    """
    if intensity is None:
        intensity = random.uniform(10, 40)  # Standard deviation of noise
    
    noise = np.random.normal(0, intensity, image.shape).astype(np.float32)
    noisy = image.astype(np.float32) + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)


def apply_jpeg_compression(image: np.ndarray, quality: int = None) -> np.ndarray:
    """
    Simulate JPEG compression artifacts from low-bitrate CCTV encoding.
    
    Why? CCTV systems compress video heavily to save storage/bandwidth.
    This creates block artifacts. Your model must handle this.
    
    quality: 0 (worst) to 100 (best). 30-60 simulates typical CCTV.
    """
    if quality is None:
        quality = random.randint(30, 60)
    
    encode_param = [cv2.IMWRITE_JPEG_QUALITY, quality]
    _, buffer = cv2.imencode(".jpg", image, encode_param)
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR)


def apply_random_occlusion(image: np.ndarray, n_boxes: int = None) -> np.ndarray:
    """
    Add random black/gray rectangles to simulate occlusion.
    
    Why? In real CCTV scenes, objects are partially blocked by people,
    furniture, pillars, etc. The model must detect partial objects.
    
    We do NOT occlude the label (bounding box stays unchanged) —
    this teaches the model to predict from partial visibility.
    """
    result = image.copy()
    h, w = image.shape[:2]
    
    if n_boxes is None:
        n_boxes = random.randint(1, 3)
    
    for _ in range(n_boxes):
        # Random occlusion box (max 20% of image dimension)
        box_w = random.randint(20, int(w * 0.2))
        box_h = random.randint(20, int(h * 0.2))
        x1 = random.randint(0, w - box_w)
        y1 = random.randint(0, h - box_h)
        
        # Color: dark gray or black (like a shadow/occlusion)
        color = random.randint(0, 80)
        result[y1:y1+box_h, x1:x1+box_w] = color
    
    return result


def apply_perspective_transform(image: np.ndarray, labels: list) -> tuple:
    """
    Apply perspective warp to simulate different camera angles.
    
    Why? CCTV cameras are mounted at various angles — overhead, angled,
    corner-mounted. This simulates those viewpoints.
    
    IMPORTANT: When we warp the image, bounding boxes must be updated too.
    This function also transforms YOLO labels accordingly.
    
    Returns: (warped_image, updated_labels)
    """
    h, w = image.shape[:2]
    
    # Small random perspective shift (3-8% of image)
    delta = 0.05
    src = np.float32([
        [0, 0], [w, 0], [w, h], [0, h]
    ])
    
    dst = np.float32([
        [random.uniform(0, w * delta), random.uniform(0, h * delta)],
        [random.uniform(w * (1 - delta), w), random.uniform(0, h * delta)],
        [random.uniform(w * (1 - delta), w), random.uniform(h * (1 - delta), h)],
        [random.uniform(0, w * delta), random.uniform(h * (1 - delta), h)]
    ])
    
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(image, M, (w, h))
    
    # Transform bounding boxes (simplified — just apply center point transform)
    new_labels = []
    for label in labels:
        cls_id, cx, cy, bw, bh = label
        
        # Transform center point
        pt = np.array([[[cx * w, cy * h]]], dtype=np.float32)
        pt_transformed = cv2.perspectiveTransform(pt, M)[0][0]
        
        new_cx = pt_transformed[0] / w
        new_cy = pt_transformed[1] / h
        
        # Clamp to [0, 1]
        new_cx = max(0.01, min(0.99, new_cx))
        new_cy = max(0.01, min(0.99, new_cy))
        
        new_labels.append([cls_id, new_cx, new_cy, bw, bh])
    
    return warped, new_labels


def augment_image(
    image: np.ndarray,
    labels: list,
    augmentation_prob: float = 0.5
) -> tuple:
    """
    Apply a random combination of CCTV augmentations to an image.
    
    Each augmentation is applied independently with probability `augmentation_prob`.
    
    Args:
        image: Input BGR image (numpy array)
        labels: List of [class_id, cx, cy, w, h] (normalized YOLO format)
        augmentation_prob: Probability of applying each augmentation
    
    Returns:
        (augmented_image, updated_labels)
    """
    # Order matters: apply spatial transforms first, then appearance
    
    # 1. Perspective (spatial)
    if random.random() < augmentation_prob * 0.3:  # Less frequent
        image, labels = apply_perspective_transform(image, labels)
    
    # 2. Appearance augmentations (don't change labels)
    if random.random() < augmentation_prob:
        image = apply_low_light(image)
    
    if random.random() < augmentation_prob:
        image = apply_motion_blur(image)
    
    if random.random() < augmentation_prob:
        image = apply_gaussian_noise(image)
    
    if random.random() < augmentation_prob:
        image = apply_jpeg_compression(image)
    
    if random.random() < augmentation_prob * 0.4:  # Less frequent — don't over-occlude
        image = apply_random_occlusion(image)
    
    return image, labels