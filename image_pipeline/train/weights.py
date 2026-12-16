"""Class weights for the loss, computed from the training split only. NumPy only."""
from __future__ import annotations

import numpy as np


def compute_class_weights(labels, n_classes: int) -> np.ndarray:
    """Square root of inverse-frequency weights.

    Full inverse frequency (N / (K * count)) gave COPD a weight of about 9.7, which made
    the model over-call COPD. The square root keeps rare classes visible without dominating.
    """
    labels = np.asarray(labels)
    counts = np.bincount(labels, minlength=n_classes).astype(float)
    if np.any(counts == 0):
        missing = np.where(counts == 0)[0].tolist()
        raise ValueError(f"No training samples for class ids {missing}")
    return np.sqrt(labels.size / (n_classes * counts))
