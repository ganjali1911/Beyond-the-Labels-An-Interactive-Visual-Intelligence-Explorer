"""Reusable image preprocessing utilities for Beyond the Labels.

Keeps preprocessing identical across Phase 3 (verification), Phase 4
(feature extraction), and Phase 8 (interactive apps) without modifying
original EuroSAT RGB images or inventing artificial augmentations.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
from PIL import Image

# Standard ImageNet normalization statistics used by pretrained ResNet50
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

GALLERY_SIZE: Tuple[int, int] = (64, 64)
HOG_SIZE: Tuple[int, int] = (64, 64)
RESNET_SIZE: Tuple[int, int] = (224, 224)


def load_rgb_image(image_path: str | Path) -> np.ndarray:
    """Load an image with Pillow, verify/convert to 3-channel RGB uint8 array.

    Raises:
        FileNotFoundError: If the path does not exist.
        ValueError: If the decoded array is empty or cannot be converted to HxWx3 RGB.
    """
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")

    with Image.open(path) as img:
        img.load()
        if img.mode != "RGB":
            img = img.convert("RGB")
        arr = np.asarray(img, dtype=np.uint8)

    if arr.ndim != 3 or arr.shape[2] != 3 or arr.size == 0:
        raise ValueError(f"Invalid RGB image shape {arr.shape} for {path}")
    return arr


def load_rgb_image_safe(image_path: str | Path) -> Tuple[np.ndarray | None, str]:
    """Safe wrapper around load_rgb_image returning (array_or_None, error_message)."""
    try:
        return load_rgb_image(image_path), ""
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def resize_only_if_needed(
    rgb_img: np.ndarray,
    target_size: Tuple[int, int],
    interpolation: int = cv2.INTER_LINEAR,
) -> np.ndarray:
    """Resize an HxWx3 or HxW image only when its current (W, H) differs from target_size.

    Note: Upscaling a 64x64 satellite patch to 224x224 interpolates existing pixels
    to match a pretrained CNN's input layer; it does NOT add new spatial information.
    """
    target_w, target_h = target_size
    cur_h, cur_w = rgb_img.shape[:2]
    if (cur_w, cur_h) == (target_w, target_h):
        return rgb_img
    return cv2.resize(rgb_img, (target_w, target_h), interpolation=interpolation)


def prepare_gallery_rgb(rgb_img: np.ndarray, target_size: Tuple[int, int] = GALLERY_SIZE) -> np.ndarray:
    """Prepare a 64x64 RGB uint8 image for gallery display."""
    return resize_only_if_needed(rgb_img, target_size, interpolation=cv2.INTER_AREA)


def prepare_hsv_image(rgb_img: np.ndarray) -> np.ndarray:
    """Convert an RGB uint8 image to OpenCV HSV uint8 (H: 0-179, S: 0-255, V: 0-255)."""
    return cv2.cvtColor(rgb_img, cv2.COLOR_RGB2HSV)


def prepare_hog_grayscale(rgb_img: np.ndarray, target_size: Tuple[int, int] = HOG_SIZE) -> np.ndarray:
    """Convert RGB uint8 image to 64x64 float32 grayscale in [0.0, 1.0] for HOG."""
    gray_u8 = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)
    gray_u8 = resize_only_if_needed(gray_u8, target_size, interpolation=cv2.INTER_AREA)
    return gray_u8.astype(np.float32) / 255.0


def prepare_resnet50_input(
    rgb_img: np.ndarray,
    target_size: Tuple[int, int] = RESNET_SIZE,
) -> np.ndarray:
    """Prepare RGB uint8 image for pretrained ImageNet ResNet50 (CHW float32).

    Steps:
      1. Resize to 224x224 using bilinear interpolation (no augmentation/crops).
      2. Scale pixel values from [0, 255] to [0.0, 1.0].
      3. Standardize each channel using ImageNet mean and std.
      4. Transpose HWC -> CHW (shape: (3, 224, 224)).
    """
    resized = resize_only_if_needed(rgb_img, target_size, interpolation=cv2.INTER_LINEAR)
    scaled = resized.astype(np.float32) / 255.0
    normalized = (scaled - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(normalized, (2, 0, 1)).astype(np.float32)


def denormalize_resnet50(chw_tensor: np.ndarray) -> np.ndarray:
    """Invert ImageNet normalization (CHW float32 -> HWC uint8) for visual inspection."""
    hwc = np.transpose(chw_tensor, (1, 2, 0))
    restored = hwc * IMAGENET_STD + IMAGENET_MEAN
    return np.clip(restored * 255.0, 0.0, 255.0).astype(np.uint8)


def get_preprocessing_config() -> Dict[str, object]:
    """Return a JSON-serializable summary of all preprocessing settings."""
    return {
        "gallery_rgb": {"size_wh": list(GALLERY_SIZE), "dtype": "uint8", "range": [0, 255]},
        "color_histogram_hsv": {
            "source_size_wh": list(GALLERY_SIZE),
            "library": "OpenCV (cv2.COLOR_RGB2HSV)",
            "channel_ranges": {"H": [0, 179], "S": [0, 255], "V": [0, 255]},
        },
        "hog_grayscale": {
            "size_wh": list(HOG_SIZE),
            "dtype": "float32",
            "range": [0.0, 1.0],
            "method": "cv2.COLOR_RGB2GRAY (0.299R + 0.587G + 0.114B)",
        },
        "resnet50_rgb": {
            "size_wh": list(RESNET_SIZE),
            "interpolation": "bilinear (cv2.INTER_LINEAR)",
            "layout": "CHW",
            "dtype": "float32",
            "imagenet_mean": IMAGENET_MEAN.tolist(),
            "imagenet_std": IMAGENET_STD.tolist(),
            "upscaling_note": "Resizing 64x64 to 224x224 interpolates pixels for ResNet50 input compatibility; it does not add new visual information.",
        },
        "augmentations_applied": "None (deliberately omitted to preserve true visual similarity relationships).",
    }
