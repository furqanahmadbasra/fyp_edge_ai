"""Step 3: contrast enhancement, resize, and scaling for the encoder.

Input:  greyscale uint8 array (Step 1)
Output: float32 array, shape (1, size, size), values in [-1, 1]

Note: the aspect ratio is not kept. Non-square images are squashed to a square.
"""
from __future__ import annotations

import cv2
import numpy as np


def preprocess(img: np.ndarray, size: int = 224, clahe_clip: float = 2.0) -> np.ndarray:
    if img.dtype != np.uint8 or img.ndim != 2:
        raise ValueError("Expected a 2-D uint8 greyscale array")
    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
    out = clahe.apply(img)
    out = cv2.resize(out, (size, size), interpolation=cv2.INTER_AREA)
    x = out.astype(np.float32) / 255.0
    x = (x - 0.5) / 0.5
    return x[None, ...]
