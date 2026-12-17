"""Balanced sampling for four-class training. NumPy and pandas only."""
from __future__ import annotations

import numpy as np
import pandas as pd


def sampling_weights(labels, n_classes: int = 4) -> np.ndarray:
    """Per-row weight = 1 / class count. Sampling with these weights draws every class equally often."""
    labels = np.asarray(labels)
    counts = np.bincount(labels, minlength=n_classes).astype(float)
    if np.any(counts == 0):
        missing = np.where(counts == 0)[0].tolist()
        raise ValueError(f"No training samples for class ids {missing}")
    return 1.0 / counts[labels]


def balanced_val_subset(df: pd.DataFrame, per_class: int, seed: int = 0) -> pd.DataFrame:
    """Fixed validation subset with up to per_class rows from every class."""
    parts = []
    for c in sorted(df["label"].unique()):
        g = df[df["label"] == c]
        parts.append(g.sample(n=min(per_class, len(g)), random_state=seed))
    return pd.concat(parts).reset_index(drop=True)
