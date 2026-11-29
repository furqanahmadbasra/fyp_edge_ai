"""Step 2: quality check. It only flags problems; it never drops an image silently.

Input:  greyscale uint8 array from Step 1
Output: dict of flags, e.g. {"too_small": False, "blank": False, "usable": True}
"""
from __future__ import annotations

import numpy as np

MIN_SIDE = 256     # pixels; smaller images are flagged
BLANK_STD = 5.0    # pixel-value standard deviation below which an image is flagged as blank


def quality_flags(img: np.ndarray, min_side: int = MIN_SIDE, blank_std: float = BLANK_STD) -> dict:
    if img.ndim != 2:
        raise ValueError("Expected a 2-D greyscale array")
    h, w = img.shape
    too_small = min(h, w) < min_side
    blank = float(img.std()) < blank_std
    return {
        "too_small": bool(too_small),
        "blank": bool(blank),
        "usable": not (too_small or blank),
    }
