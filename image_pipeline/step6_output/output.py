"""Step 6: the result object sent to the fusion step.

Input:  embedding, probabilities, OOD score, decision, reason, quality flags
Output: ImageResult (plain Python types, easy to save as JSON)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from common import CLASS_NAMES, EMB_DIM


@dataclass
class ImageResult:
    z_img: list
    probs: list
    ood_score: float
    decision: int
    decision_name: str
    reason: str
    quality: dict


def build_result(z, probs3, ood_score, decision, reason, quality) -> ImageResult:
    z = np.asarray(z, dtype=float).reshape(-1)
    if z.shape[0] != EMB_DIM:
        raise ValueError(f"Embedding must have {EMB_DIM} values, got {z.shape[0]}")
    probs3 = np.asarray(probs3, dtype=float)
    if probs3.shape != (3,):
        raise ValueError("probs must have 3 values")
    if not np.isclose(probs3.sum(), 1.0, atol=1e-3):
        raise ValueError("probs must sum to 1")
    return ImageResult(
        z_img=z.tolist(),
        probs=probs3.tolist(),
        ood_score=float(ood_score),
        decision=int(decision),
        decision_name=CLASS_NAMES[int(decision)],
        reason=reason,
        quality=dict(quality),
    )


def to_dict(result: ImageResult) -> dict:
    return asdict(result)
