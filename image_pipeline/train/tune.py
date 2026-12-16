"""Threshold search on validation, then one test evaluation. NumPy, pandas, scikit-learn.

Rules:
  - Thresholds are chosen on the validation split only.
  - Among thresholds meeting both targets, pick the highest validation macro-F1.
  - The test split is used once, with the chosen thresholds.

  python -m train.tune --val results/predictions_val.csv --test results/predictions_test.csv \
      --temp results/temperature.json --out results
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from train.calibrate import apply_temperature  # noqa: E402
from train.metrics import report  # noqa: E402

PROB_COLS = ["p_healthy", "p_copd", "p_pneumonia"]
OTHERS = 3


def decide_all(P: np.ndarray, thr: np.ndarray) -> np.ndarray:
    k = P.argmax(axis=1)
    conf = P[np.arange(len(P)), k]
    return np.where(conf < thr[k], OTHERS, k)


def search(Pv: np.ndarray, yv: np.ndarray, max_referral: float, min_healthy_sens: float,
           grid: np.ndarray | None = None) -> tuple[pd.Series, bool]:
    if grid is None:
        grid = np.round(np.arange(0.30, 0.951, 0.05), 2)
    rows = []
    n_healthy = max((yv == 0).sum(), 1)
    for th, tc, tp in itertools.product(grid, repeat=3):
        thr = np.array([th, tc, tp])
        d = decide_all(Pv, thr)
        rows.append({
            "thr_healthy": th, "thr_copd": tc, "thr_pneumonia": tp,
            "referral": float((d == OTHERS).mean()),
            "healthy_sens": float(((d == 0) & (yv == 0)).sum() / n_healthy),
            "macro_f1": float(f1_score(yv, d, labels=[0, 1, 2], average="macro", zero_division=0)),
        })
    res = pd.DataFrame(rows)
    feasible = res[(res.referral <= max_referral) & (res.healthy_sens >= min_healthy_sens)]
    if len(feasible):
        return feasible.sort_values("macro_f1", ascending=False).iloc[0], True
    fallback = res[res.referral <= max_referral].sort_values("macro_f1", ascending=False).iloc[0]
    return fallback, False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--temp", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--max_referral", type=float, default=0.30)
    ap.add_argument("--min_healthy_sens", type=float, default=0.80)
    args = ap.parse_args()

    T = json.loads(Path(args.temp).read_text())["temperature"]
    val = pd.read_csv(args.val)
    test = pd.read_csv(args.test)

    Pv = apply_temperature(val[PROB_COLS].to_numpy(), T)
    yv = val["label"].to_numpy()
    best, met = search(Pv, yv, args.max_referral, args.min_healthy_sens)
    print("Targets met on validation." if met else
          "NO thresholds meet both targets. Showing the best within the referral cap.")
    print(best.to_string())

    thr = np.array([best.thr_healthy, best.thr_copd, best.thr_pneumonia])
    Pt = apply_temperature(test[PROB_COLS].to_numpy(), T)
    t = report(test["label"].to_numpy(), decide_all(Pt, thr))

    Out = Path(args.out)
    Out.mkdir(parents=True, exist_ok=True)
    summary = {
        "temperature": T,
        "targets": {"max_referral": args.max_referral, "min_healthy_sens": args.min_healthy_sens},
        "targets_met_on_validation": bool(met),
        "thresholds": {"healthy": float(thr[0]), "copd": float(thr[1]), "pneumonia": float(thr[2])},
        "validation": best.to_dict(),
        "test": t,
    }
    (Out / "tuned_thresholds.json").write_text(json.dumps(summary, indent=2, default=float))

    names = ["Healthy", "COPD", "Pneumonia", "Others"]
    print("\nTEST (thresholds fixed from validation):")
    print(f"macro-F1 (disease classes): {t['macro_f1_disease']:.4f}")
    print(f"referral rate:              {t["referral_rate"]:.4f}")
    for c, v in t["per_class"].items():
        print(f"  {names[int(c)]:<10} sensitivity {v['sensitivity']:.3f}  "
              f"specificity {v['specificity']:.3f}  support {v['support']}")
    print(f"Saved to {Out}/tuned_thresholds.json")


if __name__ == "__main__":
    main()
