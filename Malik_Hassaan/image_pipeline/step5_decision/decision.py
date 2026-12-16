"""Step 5: dump-rule decision.

Input:  3 class probabilities [Healthy, COPD, Pneumonia], an OOD score, thresholds
Output: (class_id, reason)

Others (3) is returned when:
  - the OOD score is above its threshold (if the threshold is set), or
  - the top probability is below that class's threshold.
A Healthy result is only returned when Healthy clears its own, higher threshold.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from common import OTHERS

# Written by threshold tuning on the validation split. When it exists it overrides the
# placeholder thresholds in configs/image_config.yaml.
TUNED_THRESHOLDS = Path(__file__).resolve().parents[1] / "results" / "tuned_thresholds.json"


def load_thresholds(cfg_thresholds: dict, tuned_path=TUNED_THRESHOLDS) -> tuple[dict, str]:
    """Return (thresholds, source). The tuned class thresholds win over the config placeholders;
    the OOD threshold always comes from the config. Pass tuned_path=None to force the config."""
    thresholds = {"ood": cfg_thresholds.get("ood"), "class": list(cfg_thresholds["class"])}
    if tuned_path is not None and Path(tuned_path).exists():
        tuned = json.loads(Path(tuned_path).read_text())
        if len(tuned["class"]) != 3:
            raise ValueError(f"{tuned_path}: expected 3 class thresholds")
        thresholds["class"] = [float(t) for t in tuned["class"]]
        return thresholds, str(tuned_path)
    return thresholds, "configs/image_config.yaml (placeholders)"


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
