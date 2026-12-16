"""Mild random augmentation for TRAINING images only. NumPy and OpenCV.

Each time an image is drawn it gets a slightly different version:
  - random crop keeping 90 to 100% of each side
  - rotation of up to 5 degrees
  - brightness and contrast changed by up to 10%

No flips: flipping a chest X-ray swaps left and right lungs, which changes anatomy.
Validation and test images are never augmented.
"""
from __future__ import annotations

import cv2
import numpy as np

MAX_ROTATE_DEG = 5.0
CONTRAST = 0.10
BRIGHTNESS = 10.0
CROP_MIN = 0.90


def augment_gray(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if img.ndim != 2 or img.dtype != np.uint8:
        raise ValueError("Expected a 2-D uint8 greyscale array")
    h, w = img.shape
    s = rng.uniform(CROP_MIN, 1.0)
    ch, cw = max(1, int(round(h * s))), max(1, int(round(w * s)))
    y0 = int(rng.integers(0, h - ch + 1))
    x0 = int(rng.integers(0, w - cw + 1))
    out = np.ascontiguousarray(img[y0:y0 + ch, x0:x0 + cw])

    angle = float(rng.uniform(-MAX_ROTATE_DEG, MAX_ROTATE_DEG))
    M = cv2.getRotationMatrix2D((cw / 2.0, ch / 2.0), angle, 1.0)
    out = cv2.warpAffine(out, M, (cw, ch), borderMode=cv2.BORDER_REFLECT)

    alpha = float(rng.uniform(1 - CONTRAST, 1 + CONTRAST))
    beta = float(rng.uniform(-BRIGHTNESS, BRIGHTNESS))
    return np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
