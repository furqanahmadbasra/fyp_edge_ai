"""Chest radiograph loading, CLAHE, letterbox resizing, mild augmentation and quality features."""

from __future__ import annotations

import math
import random
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

IMAGE_QUALITY_FEATURES = ("exposure", "contrast", "underexposed", "overexposed", "sharpness", "entropy")
PIXEL_MEAN, PIXEL_STD = 0.5, 0.25


def load_grayscale(path: str | Path) -> np.ndarray:
    """Any radiograph file -> uint8 array [H, W]; 16-bit images are rescaled by their own range."""
    with Image.open(path) as img:
        if img.mode in {"I;16", "I;16B", "I;16L", "I"}:
            arr = np.asarray(img, dtype=np.float32)
            lo, hi = float(arr.min()), float(arr.max())
            return ((arr - lo) / max(hi - lo, 1.0) * 255.0).astype(np.uint8)
        return np.asarray(img.convert("L"), dtype=np.uint8)


def apply_clahe(gray: np.ndarray, clip_limit: float = 2.0, tile_grid: int = 8) -> np.ndarray:
    """Contrast-limited adaptive histogram equalisation (OpenCV); falls back to global equalisation."""
    try:
        import cv2
    except ImportError:
        warnings.warn("OpenCV not available; using global histogram equalisation instead of CLAHE", stacklevel=2)
        return equalize_histogram(gray)
    return cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid)).apply(gray)


def equalize_histogram(gray: np.ndarray) -> np.ndarray:
    hist = np.bincount(gray.ravel(), minlength=256)
    cdf = hist.cumsum()
    cdf_min = cdf[np.nonzero(cdf)][0]
    lut = np.clip(np.round((cdf - cdf_min) / max(cdf[-1] - cdf_min, 1) * 255), 0, 255).astype(np.uint8)
    return lut[gray]


def letterbox(gray: np.ndarray, size: int) -> np.ndarray:
    """Resizes the longer side to `size` and pads the shorter side with black, keeping proportions."""
    h, w = gray.shape
    scale = size / max(h, w)
    new_h, new_w = max(1, round(h * scale)), max(1, round(w * scale))
    resized = np.asarray(Image.fromarray(gray).resize((new_w, new_h), Image.BILINEAR))
    canvas = np.zeros((size, size), dtype=np.uint8)
    top, left = (size - new_h) // 2, (size - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = resized
    return canvas


def preprocess_radiograph(gray: np.ndarray, size: int, clip_limit: float, tile_grid: int) -> np.ndarray:
    return letterbox(apply_clahe(gray, clip_limit, tile_grid), size)


def to_tensor(gray: np.ndarray) -> torch.Tensor:
    """uint8 [H, W] -> normalised float tensor [1, H, W]."""
    return (torch.from_numpy(gray.astype(np.float32) / 255.0).unsqueeze(0) - PIXEL_MEAN) / PIXEL_STD


class ImageAugment:
    """Small rotations, translations and contrast/brightness changes. No flips: anatomy is not symmetric."""

    def __init__(self, max_rotation_deg: float = 7.0, max_translate: float = 0.05, contrast: float = 0.1,
                 brightness: float = 0.1, p: float = 0.8) -> None:
        self.max_rotation = math.radians(max_rotation_deg)
        self.max_translate = max_translate
        self.contrast, self.brightness, self.p = contrast, brightness, p

    def __call__(self, image: torch.Tensor, rng: random.Random | None = None) -> torch.Tensor:
        """image [1, H, W] (normalised) -> augmented image of the same shape."""
        rng = rng or random
        if rng.random() >= self.p:
            return image
        angle = rng.uniform(-self.max_rotation, self.max_rotation)
        tx, ty = (rng.uniform(-self.max_translate, self.max_translate) * 2 for _ in range(2))
        cos, sin = math.cos(angle), math.sin(angle)
        theta = torch.tensor([[cos, -sin, tx], [sin, cos, ty]], dtype=image.dtype).unsqueeze(0)
        grid = F.affine_grid(theta, [1, *image.shape], align_corners=False)
        background = -PIXEL_MEAN / PIXEL_STD
        out = F.grid_sample(image.unsqueeze(0) - background, grid, align_corners=False, padding_mode="zeros")
        out = out.squeeze(0) + background
        gain = 1.0 + rng.uniform(-self.contrast, self.contrast)
        shift = rng.uniform(-self.brightness, self.brightness) / PIXEL_STD
        mean = out.mean()
        return (out - mean) * gain + mean + shift


def image_quality_features(gray: np.ndarray) -> np.ndarray:
    """Six measures in [0, 1] computed on the raw radiograph (before CLAHE)."""
    x = gray.astype(np.float32) / 255.0
    lap = x[1:-1, 1:-1] * 4 - x[:-2, 1:-1] - x[2:, 1:-1] - x[1:-1, :-2] - x[1:-1, 2:] if min(x.shape) > 2 else x
    sharpness = min(math.log10(1.0 + float(lap.var()) * 1e4) / 4.0, 1.0)
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    p = hist / max(hist.sum(), 1.0)
    entropy = float(-(p[p > 0] * np.log2(p[p > 0])).sum()) / 8.0
    return np.array([
        float(x.mean()),
        min(float(x.std()) * 2.0, 1.0),
        float(np.mean(gray < 10)),
        float(np.mean(gray > 245)),
        sharpness,
        entropy,
    ], dtype=np.float32)
