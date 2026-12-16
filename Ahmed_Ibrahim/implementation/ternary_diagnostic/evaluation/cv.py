"""Pooled patient-level results of a cross-validation (NumPy only).

Inputs are the out-of-fold predictions of every fold: one row per window with its patient, label, dataset and class
probabilities. A patient's prediction is the mean probability over all of its windows (and over repeats), as in the ICBHI
disease-level protocol. Every patient is therefore scored exactly once, by models that never saw that patient.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import numpy as np

from ..constants import CLASS_NAMES
from .intervals import clopper_pearson
from .metrics import classification_metrics, macro_f1


def patient_predictions(probs: np.ndarray, labels: np.ndarray, patients: Sequence[str],
                        sources: Sequence[str]) -> dict[str, np.ndarray | list]:
    """Mean probability per patient. Returns arrays ordered by patient id."""
    index: dict[str, list[int]] = defaultdict(list)
    for i, patient in enumerate(patients):
        index[patient].append(i)
    order = sorted(index)
    return {
        "patients": order,
        "probs": np.stack([np.asarray(probs)[index[p]].mean(0) for p in order]),
        "labels": np.asarray([np.asarray(labels)[index[p][0]] for p in order], dtype=np.int64),
        "sources": [str(np.asarray(sources)[index[p][0]]) for p in order],
        "windows": np.asarray([len(index[p]) for p in order]),
    }


def per_class_recall(probs: np.ndarray, labels: np.ndarray, alpha: float = 0.05) -> dict[str, dict]:
    """Patient-level recall of each class with an exact interval; support is the number of patients."""
    preds = probs.argmax(1)
    out = {}
    for c, name in enumerate(CLASS_NAMES):
        n = int((labels == c).sum())
        if n == 0:
            continue
        k = int(((preds == c) & (labels == c)).sum())
        low, high = clopper_pearson(k, n, alpha)
        out[name] = {"patients": n, "correct": k, "recall": k / n, "ci_low": low, "ci_high": high}
    return out


def bootstrap_macro_f1(probs: np.ndarray, labels: np.ndarray, num_resamples: int = 2000, seed: int = 0,
                       alpha: float = 0.05) -> dict[str, float]:
    """Bootstrap over patients of the patient-level macro-F1 (one row per patient, so resampling rows is correct)."""
    rng = np.random.default_rng(seed)
    num_classes = probs.shape[1]
    values = []
    for _ in range(num_resamples):
        idx = rng.integers(0, len(labels), len(labels))
        value = macro_f1(labels[idx], probs[idx].argmax(1), num_classes)
        if not np.isnan(value):
            values.append(value)
    point = macro_f1(labels, probs.argmax(1), num_classes)
    low, high = np.percentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)]) if values else (np.nan, np.nan)
    return {"point": float(point), "low": float(low), "high": float(high)}


def summarize_cv(probs: np.ndarray, labels: np.ndarray, patients: Sequence[str], sources: Sequence[str],
                 seed: int = 0) -> dict:
    """Pooled patient-level report: overall, per class with exact intervals, and per dataset."""
    pooled = patient_predictions(probs, labels, patients, sources)
    p, y, src = pooled["probs"], pooled["labels"], np.asarray(pooled["sources"])
    metrics = classification_metrics(p, y)
    metrics.pop("confusion_matrix", None)
    report = {
        "patients": int(len(y)),
        "patients_per_class": {name: int((y == c).sum()) for c, name in enumerate(CLASS_NAMES)},
        "macro_f1_ci": bootstrap_macro_f1(p, y, seed=seed),
        "accuracy": float((p.argmax(1) == y).mean()),
        "per_class": per_class_recall(p, y),
        "overall": metrics,
        "per_dataset": {},
    }
    for name in sorted(set(src.tolist())):
        keep = src == name
        entry = {"patients": int(keep.sum()), "accuracy": float((p[keep].argmax(1) == y[keep]).mean()),
                 "per_class": per_class_recall(p[keep], y[keep])}
        report["per_dataset"][name] = entry
    return report
