"""Paired comparison of two models on the same test samples, with patients as the resampling unit.

A target such as "the student loses at most 3 points of pneumonia sensitivity" cannot be judged from two point
estimates: with a few hundred positives a single recall has a standard error of about 3 points. Both models are scored
on the same bootstrap resamples, so the interval is for the difference itself.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from .metrics import macro_f1


def macro_f1_metric(num_classes: int) -> Callable[[np.ndarray, np.ndarray], float]:
    return lambda probs, labels: macro_f1(labels, probs.argmax(1), num_classes)


def recall_metric(cls: int) -> Callable[[np.ndarray, np.ndarray], float]:
    def metric(probs: np.ndarray, labels: np.ndarray) -> float:
        positives = labels == cls
        return float((probs[positives].argmax(1) == cls).mean()) if positives.any() else float("nan")
    return metric


def paired_bootstrap(metric: Callable[[np.ndarray, np.ndarray], float], probs_a: np.ndarray, probs_b: np.ndarray,
                     labels: np.ndarray, groups: Sequence[str] | None = None, num_resamples: int = 1000,
                     alpha: float = 0.05, seed: int = 0) -> dict[str, float]:
    """Distribution of metric(A) - metric(B) over patient-level resamples (sample-level without `groups`)."""
    probs_a, probs_b, labels = np.asarray(probs_a), np.asarray(probs_b), np.asarray(labels)
    if not (len(probs_a) == len(probs_b) == len(labels)):
        raise ValueError("both models and the labels must cover the same samples")
    rng = np.random.default_rng(seed)
    if groups is not None:
        groups = np.asarray(groups)
        unique = np.unique(groups)
        members = [np.flatnonzero(groups == g) for g in unique]
    diffs = []
    for _ in range(num_resamples):
        if groups is None:
            idx = rng.integers(0, len(labels), len(labels))
        else:
            idx = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        value = metric(probs_a[idx], labels[idx]) - metric(probs_b[idx], labels[idx])
        if not np.isnan(value):
            diffs.append(value)
    point = metric(probs_a, labels) - metric(probs_b, labels)
    if not diffs:
        return {"point": float(point), "low": float("nan"), "high": float("nan"), "resamples": 0}
    low, high = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"point": float(point), "low": float(low), "high": float(high), "resamples": len(diffs)}


def drop_verdict(drop: dict[str, float], allowed: float) -> str:
    """`drop` is the interval for (reference - model); the target is drop <= allowed."""
    if not np.isfinite(drop["low"]) or not np.isfinite(drop["high"]):
        return "undefined"
    if drop["high"] <= allowed:
        return "met"
    if drop["low"] > allowed:
        return "not met"
    return "inconclusive"
