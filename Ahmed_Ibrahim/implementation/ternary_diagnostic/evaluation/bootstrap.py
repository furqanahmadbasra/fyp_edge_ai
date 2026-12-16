"""Bootstrap confidence intervals, optionally resampling whole patients instead of single samples."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np


def bootstrap_ci(metric: Callable[[np.ndarray, np.ndarray], float], probs: np.ndarray, labels: np.ndarray,
                 num_resamples: int = 1000, alpha: float = 0.05, seed: int = 0,
                 groups: Sequence[str] | None = None) -> dict[str, float]:
    """Percentile interval of metric(probs, labels). With `groups`, patients are resampled (cluster
    bootstrap), which respects the correlation between windows or images of the same patient."""
    probs, labels = np.asarray(probs), np.asarray(labels)
    rng = np.random.default_rng(seed)
    point = metric(probs, labels)
    if groups is not None:
        groups = np.asarray(groups)
        unique = np.unique(groups)
        members = {g: np.flatnonzero(groups == g) for g in unique}
    values = []
    for _ in range(num_resamples):
        if groups is None:
            idx = rng.integers(0, len(labels), len(labels))
        else:
            idx = np.concatenate([members[g] for g in rng.choice(unique, len(unique), replace=True)])
        value = metric(probs[idx], labels[idx])
        if not np.isnan(value):
            values.append(value)
    if not values:
        return {"point": float(point), "low": float("nan"), "high": float("nan")}
    low, high = np.percentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"point": float(point), "low": float(low), "high": float(high)}
