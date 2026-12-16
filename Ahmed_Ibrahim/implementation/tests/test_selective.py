import numpy as np
import pytest

from ternary_diagnostic.evaluation.selective import format_selective, selective_report


def _calibrated(n, seed):
    """Probabilities that are right with the probability they claim (a calibrated model)."""
    rng = np.random.default_rng(seed)
    conf = rng.uniform(0.3, 0.95, n)
    labels = rng.integers(0, 4, n)
    pred = np.where(rng.random(n) < conf, labels, (labels + 1 + rng.integers(0, 3, n)) % 4)
    probs = np.full((n, 4), 0.0)
    probs[np.arange(n), pred] = conf
    probs += ((1 - conf) / 3)[:, None] * (probs == 0)
    return probs, labels


def test_accuracy_rises_as_coverage_falls():
    val_p, val_y = _calibrated(4000, 0)
    test_p, test_y = _calibrated(4000, 1)
    rows = selective_report(val_p, val_y, test_p, test_y)
    accuracy = [r["accuracy"] for r in rows]
    assert rows[0]["test_coverage"] == 1.0 and accuracy == sorted(accuracy)
    for r in rows[1:]:
        assert abs(r["test_coverage"] - r["target_coverage"]) < 0.03
    assert rows[-1]["referred_accuracy"] < rows[-1]["accuracy"]


def test_thresholds_come_from_validation_only():
    val_p, val_y = _calibrated(2000, 0)
    test_p, test_y = _calibrated(2000, 1)
    row = selective_report(val_p, val_y, test_p, test_y, coverages=(0.5,))[0]
    assert row["threshold"] == pytest.approx(np.quantile(val_p.max(axis=1), 0.5))
    shifted = selective_report(val_p, val_y, np.clip(test_p * 0.9, 0, 1), test_y, coverages=(0.5,))[0]
    assert shifted["threshold"] == row["threshold"]          # unchanged by the test probabilities
    assert "100%" in format_selective(selective_report(val_p, val_y, test_p, test_y))
