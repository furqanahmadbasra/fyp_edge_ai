"""Evaluation metrics. Needs NumPy and scikit-learn only.

Decisions are 0..3 (Healthy, COPD, Pneumonia, Others). Others is a real class, so a
prediction of Others for a Healthy/COPD/Pneumonia image counts as a miss.

Two macro-F1 numbers are reported and must not be confused:
  macro_f1_4class   average F1 over all four classes (this is the headline number)
  macro_f1_disease  average F1 over Healthy, COPD, Pneumonia only (Others excluded)
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

from common import OTHERS

DISEASE_CLASSES = [0, 1, 2]  # Healthy, COPD, Pneumonia
ALL_CLASSES = [0, 1, 2, 3]


def per_class_sens_spec(y_true, decisions) -> dict:
    cm = confusion_matrix(y_true, decisions, labels=ALL_CLASSES)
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


def per_class_auroc(y_true, probs) -> dict:
    """One-vs-rest AUROC per class. NaN when a class is absent or is the only class."""
    y_true = np.asarray(y_true)
    probs = np.asarray(probs, dtype=float)
    out = {}
    for c in range(4):
        pos = (y_true == c)
        if pos.sum() == 0 or pos.all():
            out[c] = float("nan")
        else:
            out[c] = float(roc_auc_score(pos, probs[:, c]))
    return out


def report(y_true, decisions, probs=None) -> dict:
    y_true = np.asarray(y_true)
    decisions = np.asarray(decisions)
    kept = decisions != OTHERS
    out = {
        "per_class": per_class_sens_spec(y_true, decisions),
        "macro_f1_4class": float(f1_score(y_true, decisions, labels=ALL_CLASSES,
                                          average="macro", zero_division=0)),
        "macro_f1_disease": float(f1_score(y_true, decisions, labels=DISEASE_CLASSES,
                                           average="macro", zero_division=0)),
        "accuracy": float((y_true == decisions).mean()) if len(y_true) else float("nan"),
        "predicted_others_rate": float(np.mean(~kept)) if len(decisions) else float("nan"),
        "accuracy_on_kept": float((y_true[kept] == decisions[kept]).mean()) if kept.any()
                            else float("nan"),
    }
    out["referral_rate"] = out["predicted_others_rate"]  # old name, kept so old scripts still run
    if probs is not None:
        out["auroc"] = per_class_auroc(y_true, probs)
    return out
