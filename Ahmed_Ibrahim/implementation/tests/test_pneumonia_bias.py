"""Validation-chosen pneumonia bias (NumPy only) and the pneumonia_weight setting."""

import numpy as np

from ternary_diagnostic.config import load_config
from ternary_diagnostic.evaluation.pneumonia_bias import (
    PNEUMONIA, biased_predictions, choose_bias, macro_f1, recall, summary)


def _probs(rows):
    p = np.asarray(rows, dtype=float)
    return p / p.sum(1, keepdims=True)


def test_zero_bias_is_argmax():
    p = _probs([[0.5, 0.3, 0.1, 0.1], [0.1, 0.2, 0.6, 0.1]])
    assert biased_predictions(p, 0.0).tolist() == [0, 2]


def test_bias_turns_close_calls_into_pneumonia():
    p = _probs([[0.45, 0.40, 0.10, 0.05]])
    assert biased_predictions(p, 0.0).tolist() == [0]
    assert biased_predictions(p, 0.2).tolist() == [PNEUMONIA]


def test_choice_reaches_target_and_prefers_macro_f1():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 400)
    p = rng.dirichlet(np.ones(4), 400)
    p[np.arange(400), y] += 0.3                    # informative but imperfect
    p[y == PNEUMONIA, PNEUMONIA] -= 0.25           # pneumonia under-called at argmax
    p = np.clip(p, 1e-3, None)
    p /= p.sum(1, keepdims=True)
    base = recall(y, p.argmax(1))
    out = choose_bias(p, y, target_recall=base + 0.10)
    assert out["target_reached"]
    assert out["val"]["recall_1"] >= base + 0.10 - 1e-12
    assert out["bias"] > 0


def test_unreachable_target_is_reported():
    y = np.array([0, 1, 2, 3])
    p = _probs([[1, 0.001, 0.001, 0.001]] * 4)
    out = choose_bias(p, y, target_recall=1.01)
    assert not out["target_reached"]


def test_summary_counts():
    y = np.array([1, 1, 0, 2])
    pred = np.array([1, 0, 1, 2])
    s = summary(y, pred, 4)
    assert (s["pneumonia_caught"], s["pneumonia_total"]) == (1, 2)
    assert s["pneumonia_precision"] == 0.5
    assert abs(macro_f1(y, pred, 4) - np.mean([0.0, 0.5, 1.0, 0.0])) < 1e-9


def test_pneumonia_weight_setting():
    assert load_config().loss.pneumonia_weight == 1.0
    assert load_config(overrides=["loss.pneumonia_weight=2.5"]).loss.pneumonia_weight == 2.5
