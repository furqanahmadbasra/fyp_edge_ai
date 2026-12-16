"""Classification, benchmark and calibration metrics in plain NumPy (no scikit-learn dependency).

Macro averages are taken over the classes that occur in the labels, because some test sets do not
contain every class (for example, the paediatric radiographs have no COPD).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..constants import CLASS_NAMES


def confusion_matrix(labels: np.ndarray, preds: np.ndarray, num_classes: int) -> np.ndarray:
    """Rows are true classes, columns are predicted classes."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (np.asarray(labels, dtype=np.int64), np.asarray(preds, dtype=np.int64)), 1)
    return cm


def _safe_divide(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return np.divide(a, b, out=np.zeros_like(a), where=b > 0)


def sensitivity_specificity(cm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tp = np.diag(cm)
    fn = cm.sum(axis=1) - tp
    fp = cm.sum(axis=0) - tp
    tn = cm.sum() - tp - fn - fp
    return _safe_divide(tp, tp + fn), _safe_divide(tn, tn + fp)


def f1_per_class(cm: np.ndarray) -> np.ndarray:
    tp = np.diag(cm)
    precision = _safe_divide(tp, cm.sum(axis=0))
    recall = _safe_divide(tp, cm.sum(axis=1))
    return _safe_divide(2 * precision * recall, precision + recall)


def macro_f1(labels: np.ndarray, preds: np.ndarray, num_classes: int) -> float:
    cm = confusion_matrix(labels, preds, num_classes)
    present = cm.sum(axis=1) > 0
    return float(f1_per_class(cm)[present].mean()) if present.any() else float("nan")


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(len(values), dtype=np.float64)
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and sorted_values[j + 1] == sorted_values[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def binary_auroc(scores: np.ndarray, positives: np.ndarray) -> float:
    """Area under the ROC curve via the Mann-Whitney U statistic (ties get average ranks)."""
    positives = np.asarray(positives, dtype=bool)
    n_pos, n_neg = int(positives.sum()), int((~positives).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = _average_ranks(np.asarray(scores, dtype=np.float64))
    return float((ranks[positives].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def auroc_one_vs_rest(probs: np.ndarray, labels: np.ndarray) -> np.ndarray:
    return np.array([binary_auroc(probs[:, c], labels == c) for c in range(probs.shape[1])])


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, num_bins: int = 15) -> float:
    confidence = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        in_bin = (confidence > low) & (confidence <= high)
        if in_bin.any():
            ece += in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return float(ece)


def icbhi_score(cycle_labels: np.ndarray, cycle_preds: np.ndarray) -> dict[str, float]:
    """Official ICBHI metric on 4 cycle classes (0 normal, 1 crackle, 2 wheeze, 3 both).

    Se = correctly classified abnormal cycles / abnormal cycles; Sp = correct normal / normal cycles.
    """
    labels, preds = np.asarray(cycle_labels), np.asarray(cycle_preds)
    normal = labels == 0
    abnormal = ~normal
    sp = float((preds[normal] == 0).mean()) if normal.any() else float("nan")
    se = float((preds[abnormal] == labels[abnormal]).mean()) if abnormal.any() else float("nan")
    return {"sensitivity": se, "specificity": sp, "score": (se + sp) / 2}


def classification_metrics(probs: np.ndarray, labels: np.ndarray,
                           class_names: Sequence[str] = CLASS_NAMES) -> dict:
    """Full per-branch report: accuracy, macro-F1, per-class sensitivity/specificity/F1/AUROC and ECE."""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    num_classes = len(class_names)
    preds = probs.argmax(axis=1)
    cm = confusion_matrix(labels, preds, num_classes)
    present = cm.sum(axis=1) > 0
    sens, spec = sensitivity_specificity(cm)
    f1 = f1_per_class(cm)
    auroc = auroc_one_vs_rest(probs, labels)
    per_class = {
        name: {"support": int(cm[c].sum()), "sensitivity": float(sens[c]), "specificity": float(spec[c]),
               "f1": float(f1[c]), "auroc": float(auroc[c])}
        for c, name in enumerate(class_names) if present[c]
    }
    return {
        "n": int(len(labels)),
        "accuracy": float((preds == labels).mean()) if len(labels) else float("nan"),
        "macro_f1": float(f1[present].mean()) if present.any() else float("nan"),
        "macro_auroc": float(np.nanmean(auroc[present])) if present.any() and not np.isnan(auroc[present]).all()
        else float("nan"),
        "ece": expected_calibration_error(probs, labels) if len(labels) else float("nan"),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }
