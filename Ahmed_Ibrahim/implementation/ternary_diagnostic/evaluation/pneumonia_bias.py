"""Validation-chosen pneumonia bias: a post-hoc decision rule, no retraining (NumPy only).

The decision becomes argmax(log p + b * e_pneumonia) for one scalar b >= 0. b is chosen on the VALIDATION split only:
the highest validation macro-F1 among the b values whose validation pneumonia recall reaches the target (for example
the FP32 teacher's validation recall minus 3 points). If no b reaches the target, the b with the highest validation
pneumonia recall is taken, and the report says the target was not reached. The test split is only scored afterwards.
"""

from __future__ import annotations

import numpy as np

PNEUMONIA = 1  # CLASS_NAMES = (normal, pneumonia, copd, other_respiratory)
DEFAULT_GRID = tuple(round(x, 2) for x in np.arange(0.0, 3.01, 0.05))


def biased_predictions(probs: np.ndarray, bias: float, cls: int = PNEUMONIA) -> np.ndarray:
    scores = np.log(np.clip(probs, 1e-12, 1.0))
    scores[:, cls] = scores[:, cls] + bias
    return scores.argmax(1)


def macro_f1(y: np.ndarray, pred: np.ndarray, num_classes: int) -> float:
    scores = []
    for c in range(num_classes):
        tp = np.sum((pred == c) & (y == c))
        fp = np.sum((pred == c) & (y != c))
        fn = np.sum((pred != c) & (y == c))
        scores.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(scores))


def recall(y: np.ndarray, pred: np.ndarray, cls: int = PNEUMONIA) -> float:
    mask = y == cls
    return float(np.mean(pred[mask] == cls)) if mask.any() else float("nan")


def summary(y: np.ndarray, pred: np.ndarray, num_classes: int) -> dict:
    out = {"accuracy": float(np.mean(pred == y)), "macro_f1": macro_f1(y, pred, num_classes)}
    for c in range(num_classes):
        out[f"recall_{c}"] = recall(y, pred, c)
    pneumonia_alarms = int(np.sum(pred == PNEUMONIA))
    out["pneumonia_caught"] = int(np.sum((pred == PNEUMONIA) & (y == PNEUMONIA)))
    out["pneumonia_total"] = int(np.sum(y == PNEUMONIA))
    out["pneumonia_precision"] = out["pneumonia_caught"] / pneumonia_alarms if pneumonia_alarms else float("nan")
    return out


def choose_bias(val_probs: np.ndarray, val_y: np.ndarray, target_recall: float,
                grid=DEFAULT_GRID) -> dict:
    """Return {'bias', 'target_reached', 'val': summary at that bias}. Uses validation data only."""
    num_classes = val_probs.shape[1]
    rows = []
    for b in grid:
        pred = biased_predictions(val_probs, b)
        rows.append((b, macro_f1(val_y, pred, num_classes), recall(val_y, pred)))
    reaching = [r for r in rows if r[2] >= target_recall - 1e-12]
    if reaching:
        best = max(reaching, key=lambda r: (r[1], -r[0]))   # best macro-F1; ties -> smaller bias
        reached = True
    else:
        best = max(rows, key=lambda r: (r[2], r[1]))
        reached = False
    bias = float(best[0])
    return {"bias": bias, "target_reached": reached, "target_recall": float(target_recall),
            "val": summary(val_y, biased_predictions(val_probs, bias), num_classes)}
