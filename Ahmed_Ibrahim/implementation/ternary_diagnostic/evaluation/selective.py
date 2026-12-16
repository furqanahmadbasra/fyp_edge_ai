"""Selective prediction (risk-coverage): the model answers only when it is confident and refers the rest to a
clinician. The confidence threshold for each coverage level is fixed on validation data, so the test numbers are
honest. Always report the full-coverage row next to the others; accuracy on the answered visits is only meaningful
together with the share of visits that were answered."""

from __future__ import annotations

import numpy as np

from .metrics import macro_f1

PNEUMONIA = 1


def selective_report(val_probs: np.ndarray, val_labels: np.ndarray, test_probs: np.ndarray,
                     test_labels: np.ndarray, coverages: tuple[float, ...] = (1.0, 0.8, 0.6, 0.5, 0.4)) -> list[dict]:
    """One row per target coverage. Confidence is the largest class probability."""
    val_conf = np.asarray(val_probs).max(axis=1)
    test_conf = np.asarray(test_probs).max(axis=1)
    test_pred = np.asarray(test_probs).argmax(axis=1)
    test_labels = np.asarray(test_labels)
    num_classes = np.asarray(test_probs).shape[1]
    rows = []
    for coverage in coverages:
        threshold = -np.inf if coverage >= 1.0 else float(np.quantile(val_conf, 1.0 - coverage))
        answered = test_conf >= threshold
        referred = ~answered
        y, p = test_labels[answered], test_pred[answered]
        pneumonia = y == PNEUMONIA
        rows.append({
            "target_coverage": float(coverage),
            "threshold": None if coverage >= 1.0 else threshold,
            "test_coverage": float(answered.mean()),
            "answered": int(answered.sum()),
            "accuracy": float((y == p).mean()) if len(y) else float("nan"),
            "macro_f1": macro_f1(y, p, num_classes) if len(y) else float("nan"),
            "pneumonia_recall": float((p[pneumonia] == PNEUMONIA).mean()) if pneumonia.any() else float("nan"),
            "referred_accuracy": float((test_labels[referred] == test_pred[referred]).mean())
            if referred.any() else float("nan"),
        })
    return rows


def format_selective(rows: list[dict]) -> str:
    head = (f"{'target':>7}{'answered':>10}{'accuracy':>10}{'macro-F1':>10}{'pneum. recall':>15}"
            f"{'accuracy of referred':>22}")
    lines = [head, "-" * len(head)]
    for r in rows:
        lines.append(f"{r['target_coverage']:>7.0%}{r['test_coverage']:>10.1%}{r['accuracy']:>10.3f}"
                     f"{r['macro_f1']:>10.3f}{r['pneumonia_recall']:>15.3f}{r['referred_accuracy']:>22.3f}")
    lines.append("")
    lines.append("Thresholds come from validation data only. The 100% row is the usual, full-coverage result.")
    return "\n".join(lines)
