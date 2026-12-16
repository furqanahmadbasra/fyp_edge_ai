"""Step 1: read a chest X-ray file into an 8-bit greyscale array.

Input:  path to a PNG or JPEG file
Output: numpy array, dtype uint8, shape (height, width), values 0 to 255
"""
from __future__ import annotations

import os

import cv2
import numpy as np

SUPPORTED_EXTS = (".png", ".jpg", ".jpeg")


def load_gray(path: str) -> np.ndarray:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"No file at: {path}")
    if os.path.splitext(path)[1].lower() not in SUPPORTED_EXTS:
        raise ValueError(f"Unsupported file type (DICOM is not supported yet): {path}")

    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"File could not be decoded as an image: {path}")

    if img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    elif img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    if img.dtype == np.uint16:
        img = (img / 256).astype(np.uint8)
    elif img.dtype != np.uint8:
        raise ValueError(f"Unexpected pixel type {img.dtype}: {path}")

    return img
