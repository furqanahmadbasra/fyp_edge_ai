"""Class weights for the loss, computed from the training split only. NumPy only."""
from __future__ import annotations

import numpy as np


def compute_class_weights(labels, n_classes: int) -> np.ndarray:
    """Inverse-frequency weights: weight_c = N / (n_classes * count_c).

    Rare classes (COPD) get larger weights, so the model cannot score well
    by predicting the most common class (Healthy) every time.
    """
    labels = np.asarray(labels)
    counts = np.bincount(labels, minlength=n_classes).astype(float)
    if np.any(counts == 0):
        missing = np.where(counts == 0)[0].tolist()
        raise ValueError(f"No training samples for class ids {missing}")
    return labels.size / (n_classes * counts)
