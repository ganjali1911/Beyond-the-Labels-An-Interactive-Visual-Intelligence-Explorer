"""Reusable feature extraction utilities for Beyond the Labels.

Supports the three visual representations used across the project:
  1. HSV Colour Histograms (OpenCV, 96-D: 32 H + 32 S + 32 V, L2-normalized)
  2. HOG (Histogram of Oriented Gradients, scikit-image, 1,764-D, L2-Hys)
  3. Pretrained ResNet50 Embeddings (PyTorch/torchvision, 2,048-D pooled features)

Note: Features are extracted ONCE in Phase 4 and saved to data/processed/*.npy.
Downstream notebooks and interactive apps load those saved arrays directly.
"""
from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np
from skimage.feature import hog

from src.preprocessing import (
    prepare_hog_grayscale,
    prepare_hsv_image,
)

# --- Colour Histogram Parameters ---
HSV_H_BINS = 32
HSV_S_BINS = 32
HSV_V_BINS = 32
COLOR_HIST_DIM = HSV_H_BINS + HSV_S_BINS + HSV_V_BINS  # 96

# --- HOG Parameters (Dalal-Triggs style for 64x64 grayscale patches) ---
HOG_PARAMS = {
    "orientations": 9,
    "pixels_per_cell": (8, 8),
    "cells_per_block": (2, 2),
    "block_norm": "L2-Hys",
    "transform_sqrt": False,
    "feature_vector": True,
}
# For 64x64 input, cell=(8,8)->8x8 cells, block=(2,2)->7x7 blocks -> 7*7*2*2*9 = 1764
HOG_DIM = 1764

# --- ResNet50 Parameters ---
RESNET50_WEIGHTS_NAME = "IMAGENET1K_V2"
RESNET50_DIM = 2048


def l2_normalize_vector(vec: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2-normalize a 1-D vector to unit length safely."""
    norm = float(np.linalg.norm(vec))
    if norm < eps:
        return vec.astype(np.float32)
    return (vec / norm).astype(np.float32)


def extract_color_histogram(
    rgb_img: np.ndarray,
    h_bins: int = HSV_H_BINS,
    s_bins: int = HSV_S_BINS,
    v_bins: int = HSV_V_BINS,
) -> np.ndarray:
    """Extract a 96-D L2-normalized HSV colour histogram using OpenCV.

    Each channel histogram is first normalized to sum to 1 (probability density),
    then concatenated [H, S, V] and L2-normalized so cosine similarity compares
    colour profiles consistently across all images.
    """
    hsv = prepare_hsv_image(rgb_img)

    h_hist = cv2.calcHist([hsv], [0], None, [h_bins], [0, 180]).flatten().astype(np.float32)
    s_hist = cv2.calcHist([hsv], [1], None, [s_bins], [0, 256]).flatten().astype(np.float32)
    v_hist = cv2.calcHist([hsv], [2], None, [v_bins], [0, 256]).flatten().astype(np.float32)

    h_hist /= max(float(h_hist.sum()), 1e-12)
    s_hist /= max(float(s_hist.sum()), 1e-12)
    v_hist /= max(float(v_hist.sum()), 1e-12)

    combined = np.concatenate([h_hist, s_hist, v_hist], axis=0)
    return l2_normalize_vector(combined)


def extract_hog_feature(
    rgb_img: np.ndarray,
    visualize: bool = False,
) -> np.ndarray | Tuple[np.ndarray, np.ndarray]:
    """Extract a 1,764-D HOG feature vector from a 64x64 grayscale image.

    Returns (feature_vector, hog_image) when visualize=True, else feature_vector.
    """
    gray = prepare_hog_grayscale(rgb_img)
    if visualize:
        feat, vis = hog(gray, visualize=True, **HOG_PARAMS)
        return feat.astype(np.float32), vis
    feat = hog(gray, visualize=False, **HOG_PARAMS)
    return feat.astype(np.float32)


def build_resnet50_extractor(device: str = "cpu"):
    """Load pretrained ResNet50 with its final classification layer bypassed.

    Outputs 2,048-D global average-pooled feature embeddings in evaluation mode.
    """
    import os
    from pathlib import Path
    import torch
    import torch.nn as nn
    from torchvision import models

    local_cache = Path(__file__).resolve().parent.parent / ".cache" / "torch"
    if local_cache.is_dir() and "TORCH_HOME" not in os.environ:
        os.environ["TORCH_HOME"] = str(local_cache)

    weights = models.ResNet50_Weights.IMAGENET1K_V2
    model = models.resnet50(weights=weights)
    # Bypass the 1000-class classification head to expose the 2,048-D penultimate embedding
    model.fc = nn.Identity()
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    model.to(torch.device(device))
    return model


def get_feature_config() -> Dict[str, object]:
    """Return a JSON-serializable summary of all feature extraction parameters."""
    return {
        "color_histogram": {
            "library": "OpenCV (cv2.calcHist)",
            "color_space": "HSV",
            "bins": {"H": HSV_H_BINS, "S": HSV_S_BINS, "V": HSV_V_BINS},
            "ranges": {"H": [0, 180], "S": [0, 256], "V": [0, 256]},
            "normalization": "Per-channel L1 (sum=1), concatenated [H,S,V], then L2-normalized",
            "dim": COLOR_HIST_DIM,
            "dtype": "float32",
            "output_file": "data/processed/color_histograms.npy",
        },
        "hog": {
            "library": "scikit-image (skimage.feature.hog)",
            "input": "64x64 grayscale float32 [0,1]",
            "parameters": {
                "orientations": HOG_PARAMS["orientations"],
                "pixels_per_cell": list(HOG_PARAMS["pixels_per_cell"]),
                "cells_per_block": list(HOG_PARAMS["cells_per_block"]),
                "block_norm": HOG_PARAMS["block_norm"],
                "transform_sqrt": HOG_PARAMS["transform_sqrt"],
            },
            "dim": HOG_DIM,
            "dtype": "float32",
            "output_file": "data/processed/hog_features.npy",
        },
        "resnet50": {
            "library": "PyTorch / torchvision",
            "architecture": "resnet50",
            "weights": RESNET50_WEIGHTS_NAME,
            "head": "model.fc = nn.Identity() (2,048-D global avg pool embedding)",
            "input": "224x224 RGB CHW float32 ImageNet-normalized",
            "dim": RESNET50_DIM,
            "dtype": "float32",
            "output_file": "data/processed/resnet50_embeddings.npy",
        },
    }
