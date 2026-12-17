"""Temperature calibration on the validation split. NumPy only.

The model's probabilities are often too sharp or too flat. A single temperature T
rescales them: p_cal = softmax(log(p) / T). T is chosen to minimise the negative
log-likelihood on validation rows whose true class is Healthy, COPD or Pneumonia.
Argmax never changes, so calibration only changes confidence, which drives referral.

  python -m train.calibrate --val results/predictions_val.csv --out results
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROB_COLS = ["p_healthy", "p_copd", "p_pneumonia"]


def apply_temperature(P: np.ndarray, T: float) -> np.ndarray:
    logp = np.log(np.clip(P, 1e-12, 1.0)) / T
    logp = logp - logp.max(axis=1, keepdims=True)
    e = np.exp(logp)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(P: np.ndarray, y: np.ndarray) -> float:
    """Grid search over T in [0.05, 20] on a log scale. Returns the T with lowest NLL."""
    keep = np.isin(y, [0, 1, 2])
    P, y = P[keep], y[keep]
    grid = np.exp(np.linspace(np.log(0.05), np.log(20.0), 400))

    def nll(T: float) -> float:
        Q = apply_temperature(P, T)
        return float(-np.log(np.clip(Q[np.arange(len(y)), y], 1e-12, 1.0)).mean())

    return float(min(grid, key=nll))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    val = pd.read_csv(args.val)
    P = val[PROB_COLS].to_numpy()
    y = val["label"].to_numpy()
    T = fit_temperature(P, y)

    Out = Path(args.out)
    Out.mkdir(parents=True, exist_ok=True)
    (Out / "temperature.json").write_text(json.dumps({"temperature": T, "fitted_on": "validation"}, indent=2))
    print(f"Fitted temperature on validation: T = {T:.3f}  (saved to {Out}/temperature.json)")


if __name__ == "__main__":
    main()
