"""Evaluation metrics. Needs NumPy and scikit-learn only.

Decisions can be 0 to 3. A referred case (decision 3 = Others) counts as a miss
for its true class, so the numbers are not flattered by referrals.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from common import OTHERS

DISEASE_CLASSES = [0, 1, 2]  # Healthy, COPD, Pneumonia


def per_class_sens_spec(y_true, decisions) -> dict:
    cm = confusion_matrix(y_true, decisions, labels=[0, 1, 2, 3])
    out = {}
    for c in range(4):
        tp = cm[c, c]
        fn = cm[c, :].sum() - tp
        fp = cm[:, c].sum() - tp
        tn = cm.sum() - tp - fn - fp
        out[c] = {
            "sensitivity": float(tp / (tp + fn)) if tp + fn > 0 else float("nan"),
            "specificity": float(tn / (tn + fp)) if tn + fp > 0 else float("nan"),
            "support": int(tp + fn),
        }
    return out


def report(y_true, decisions) -> dict:
    y_true = np.asarray(y_true)
    decisions = np.asarray(decisions)
    kept = decisions != OTHERS
    return {
        "per_class": per_class_sens_spec(y_true, decisions),
        "macro_f1_disease": float(f1_score(y_true, decisions, labels=DISEASE_CLASSES,
                                           average="macro", zero_division=0)),
        "referral_rate": float(np.mean(~kept)),
        "accuracy_on_kept": float((y_true[kept] == decisions[kept]).mean()) if kept.any()
                            else float("nan"),
    }
