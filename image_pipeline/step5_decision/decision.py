"""Step 5: decision.

Four-class mode (current): the decision is the class with the highest probability.
Others is a real class, so no referral threshold is needed.

Three-class mode (legacy): kept for old checkpoints only.
  - OOD score above its threshold -> Others
  - top probability below that class's threshold -> Others
"""
from __future__ import annotations

import numpy as np

from common import OTHERS


def decide_argmax(probs) -> tuple[int, str]:
    probs = np.asarray(probs, dtype=float)
    if probs.shape != (4,):
        raise ValueError("probs must contain exactly 4 probabilities")
    return int(np.argmax(probs)), "argmax"


def decide(probs3, ood_score: float, thresholds: dict) -> tuple[int, str]:
    probs3 = np.asarray(probs3, dtype=float)
    if probs3.shape != (3,):
        raise ValueError("probs3 must contain exactly 3 probabilities")

    ood_thr = thresholds.get("ood")
    if ood_thr is not None and ood_score > ood_thr:
        return OTHERS, "ood"

    k = int(np.argmax(probs3))
    if probs3[k] < thresholds["class"][k]:
        return OTHERS, "low_confidence"
    return k, "accepted"
