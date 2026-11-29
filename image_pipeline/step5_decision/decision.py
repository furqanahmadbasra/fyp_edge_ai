"""Step 5: dump-rule decision.

Input:  3 class probabilities [Healthy, COPD, Pneumonia], an OOD score, thresholds
Output: (class_id, reason)

Others (3) is returned when:
  - the OOD score is above its threshold (if the threshold is set), or
  - the top probability is below that class's threshold.
A Healthy result is only returned when Healthy clears its own, higher threshold.
"""
from __future__ import annotations

import numpy as np

from common import OTHERS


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
