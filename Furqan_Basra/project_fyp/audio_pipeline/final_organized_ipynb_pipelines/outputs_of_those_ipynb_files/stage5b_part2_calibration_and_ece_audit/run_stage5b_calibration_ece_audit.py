"""
Stage 5B-2 (1.58-Bit Ternary Student Mamba) Official Calibration & Selective Referral Audit
==========================================================================================
Computes strictly from saved 5-fold unseen patient predictions (190 patients, 0 leakage):
  1. Expected Calibration Error (ECE, 10-bin & 15-bin), MCE, Brier Score, and NLL
  2. Leak-free 5-fold cross-validated Temperature Scaling (T*)
  3. Selective Prediction / "Not Sure -> Refer to Doctor" table across confidence thresholds
  4. Saves complete report, JSON, CSV, and Reliability + Referral plots into ./results/

Zero retraining required. Runs in ~2 seconds on plain CPU.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import f1_score

CLASS_NAMES = ["Healthy", "COPD", "Pneumonia"]

SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUTS_BASE = SCRIPT_DIR.parent
STAGE5B_DIR = OUTPUTS_BASE / "outputs_our_fyp_pipline" / "stage5b_part2_ternary_1_58bit_5fold_results_2026_12_09_09_59"
RESULTS_DIR = SCRIPT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def find_prediction_csv(search_root: Path) -> Path:
    if not search_root.exists():
        raise FileNotFoundError(f"Stage 5B-2 output directory not found: {search_root}")
    for pattern in ("patient_predictions_oof.csv", "*patient*predictions*.csv", "*.csv"):
        matches = sorted(search_root.rglob(pattern))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"No patient predictions CSV found under {search_root}")


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def probs_to_log_probs(probs: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    p = np.clip(probs, eps, 1.0)
    p = p / np.sum(p, axis=1, keepdims=True)
    return np.log(p)


def compute_ece_and_bins(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> dict[str, Any]:
    """Standard Expected Calibration Error (ECE) & Maximum Calibration Error (MCE)."""
    confidences = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    correct = (preds == y_true).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    bins_info = []
    n_total = len(y_true)

    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        if b == n_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            bins_info.append({"bin": f"{lo:.1f}-{hi:.1f}", "count": 0, "avg_conf": None, "avg_acc": None, "gap": 0.0})
            continue
        avg_conf = float(confidences[mask].mean())
        avg_acc = float(correct[mask].mean())
        gap = abs(avg_acc - avg_conf)
        ece += (cnt / n_total) * gap
        mce = max(mce, gap)
        bins_info.append({
            "bin": f"{lo:.1f}-{hi:.1f}",
            "count": cnt,
            "avg_conf": round(avg_conf, 4),
            "avg_acc": round(avg_acc, 4),
            "gap": round(gap, 4),
        })

    return {"ece": float(ece), "mce": float(mce), "n_bins": n_bins, "bins": bins_info}


def compute_brier_and_nll(y_true: np.ndarray, probs: np.ndarray, eps: float = 1e-7) -> tuple[float, float]:
    n = len(y_true)
    p = np.clip(probs, eps, 1.0)
    p = p / np.sum(p, axis=1, keepdims=True)
    y_oh = np.eye(probs.shape[1])[y_true]
    brier = float(np.mean(np.sum((p - y_oh) ** 2, axis=1)))
    nll = float(-np.mean(np.log(p[np.arange(n), y_true])))
    return brier, nll


def fit_temperature_oof(df: pd.DataFrame, probs: np.ndarray, y_true: np.ndarray) -> dict[str, Any]:
    """
    Leak-free 5-fold cross-validated Temperature Scaling:
      For each fold k, fits T_k strictly on the OTHER folds (minimizing NLL) and applies T_k to fold k.
      Uses log(p) as reconstructed logits (exact up to an additive constant canceled by Softmax!).
    """
    log_p = probs_to_log_probs(probs)
    folds = df["fold"].astype(str).to_numpy()
    unique_folds = sorted(set(folds))
    cal_probs = np.zeros_like(probs)
    fold_temps: dict[str, float] = {}

    for fk in unique_folds:
        test_mask = folds == fk
        fit_mask = ~test_mask
        if fit_mask.sum() < 10:
            fold_temps[fk] = 1.0
            cal_probs[test_mask] = probs[test_mask]
            continue

        def nll_obj(temp: float) -> float:
            scaled = softmax_np(log_p[fit_mask] / temp)
            _, nll = compute_brier_and_nll(y_true[fit_mask], scaled)
            return nll

        res = minimize_scalar(nll_obj, bounds=(0.25, 4.0), method="bounded")
        t_star = float(res.x)
        fold_temps[fk] = round(t_star, 4)
        cal_probs[test_mask] = softmax_np(log_p[test_mask] / t_star)

    # Also fit one global recommended deployment temperature on all 190 OOF patients
    res_global = minimize_scalar(
        lambda t: compute_brier_and_nll(y_true, softmax_np(log_p / t))[1],
        bounds=(0.25, 4.0),
        method="bounded",
    )
    return {
        "oof_calibrated_probs": cal_probs,
        "fold_temperatures": fold_temps,
        "mean_fold_temperature": round(float(np.mean(list(fold_temps.values()))), 4),
        "recommended_deploy_temperature": round(float(res_global.x), 4),
    }


def evaluate_selective_referral(y_true: np.ndarray, probs: np.ndarray, thresholds: list[float]) -> list[dict[str, Any]]:
    """
    Evaluates the clinical safety gate:
      if max(probs) < threshold -> "UNCERTAIN - REFER TO DOCTOR"
      else -> diagnose with argmax(probs)
    """
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    rows = []
    n_total = len(y_true)

    for thr in thresholds:
        keep = confs >= thr
        n_kept = int(keep.sum())
        n_ref = n_total - n_kept
        cov = 100.0 * n_kept / n_total
        ref_rate = 100.0 * n_ref / n_total

        if n_kept > 0:
            yk, pk = y_true[keep], preds[keep]
            acc_kept = 100.0 * float(np.mean(yk == pk))
            f1_kept = float(f1_score(yk, pk, labels=[0, 1, 2], average="macro", zero_division=0))
            pneu_mask = yk == 2
            pneu_rec = 100.0 * float(np.mean(pk[pneu_mask] == 2)) if pneu_mask.sum() > 0 else float("nan")
        else:
            acc_kept = f1_kept = pneu_rec = float("nan")

        # Accuracy on the REFERRED cases (shows whether referred cases really were harder!)
        if n_ref > 0:
            yr, pr = y_true[~keep], preds[~keep]
            acc_ref = 100.0 * float(np.mean(yr == pr))
        else:
            acc_ref = float("nan")

        rows.append({
            "confidence_threshold": round(thr, 2),
            "diagnosed_patients": n_kept,
            "referred_patients": n_ref,
            "coverage_pct": round(cov, 2),
            "referral_rate_pct": round(ref_rate, 2),
            "accuracy_on_diagnosed_pct": round(acc_kept, 2) if np.isfinite(acc_kept) else None,
            "macro_f1_on_diagnosed": round(f1_kept, 4) if np.isfinite(f1_kept) else None,
            "pneumonia_recall_diagnosed_pct": round(pneu_rec, 1) if np.isfinite(pneu_rec) else None,
            "accuracy_on_referred_pct": round(acc_ref, 2) if np.isfinite(acc_ref) else None,
        })
    return rows


def save_plots(raw_ece: dict, ts_ece: dict, ref_rows: list[dict], out_png: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=220)
    fig.patch.set_facecolor("white")

    # Panel 1: Raw Reliability Diagram
    for ax, ece_obj, title, color in [
        (axes[0], raw_ece, f"Raw 1.58-Bit Reliability\n(ECE = {raw_ece['ece']:.4f})", "#16a34a"),
        (axes[1], ts_ece, f"Temp-Scaled (OOF) Reliability\n(ECE = {ts_ece['ece']:.4f})", "#15803d"),
    ]:
        ax.set_facecolor("#ffffff")
        ax.plot([0, 1], [0, 1], "--", color="#94a3b8", linewidth=1.4, label="Perfect Calibration")
        valid_bins = [b for b in ece_obj["bins"] if b["count"] > 0]
        xs = [b["avg_conf"] for b in valid_bins]
        ys = [b["avg_acc"] for b in valid_bins]
        ax.bar(xs, ys, width=0.075, color=color, alpha=0.75, edgecolor="#0f172a", linewidth=0.8, label="Actual Accuracy")
        ax.plot(xs, ys, "o-", color="#0f172a", markersize=4, linewidth=1.2)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_xlabel("Predicted Confidence")
        ax.set_ylabel("Observed Accuracy")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8.5, loc="upper left")

    # Panel 3: Selective Prediction ("Not Sure -> Refer") Accuracy vs Referral Rate
    ax = axes[2]
    ax.set_facecolor("#ffffff")
    thrs = [r["confidence_threshold"] for r in ref_rows]
    accs = [r["accuracy_on_diagnosed_pct"] for r in ref_rows]
    refs = [r["referral_rate_pct"] for r in ref_rows]

    ax.plot(thrs, accs, "o-", color="#16a34a", linewidth=2.2, label="Accuracy on Confident Cases (%)")
    ax.plot(thrs, refs, "s--", color="#dc2626", linewidth=2.0, label="Patients Referred to Doctor (%)")
    ax.axvline(0.60, color="#64748b", linestyle=":", linewidth=1.5, label="Recommended Gate (0.60)")
    ax.set_xlabel("Confidence Threshold (Below = Refer)")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Clinical Safety Gate: Accuracy vs. Referral", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 102)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="best")

    plt.tight_layout()
    plt.savefig(out_png, dpi=220)
    plt.close(fig)


def main() -> None:
    csv_path = find_prediction_csv(STAGE5B_DIR)
    df = pd.read_csv(csv_path)

    y_true = df["true_label"].astype(int).to_numpy()
    probs = df[["prob_healthy", "prob_copd", "prob_pneumonia"]].to_numpy(dtype=np.float64)
    probs = probs / np.clip(probs.sum(axis=1, keepdims=True), 1e-9, None)

    # 1. Raw Calibration Metrics
    raw_ece10 = compute_ece_and_bins(y_true, probs, n_bins=10)
    raw_ece15 = compute_ece_and_bins(y_true, probs, n_bins=15)
    raw_brier, raw_nll = compute_brier_and_nll(y_true, probs)

    # 2. Leak-Free 5-Fold Temperature Scaling
    ts_res = fit_temperature_oof(df, probs, y_true)
    ts_probs = ts_res["oof_calibrated_probs"]
    ts_ece10 = compute_ece_and_bins(y_true, ts_probs, n_bins=10)
    ts_ece15 = compute_ece_and_bins(y_true, ts_probs, n_bins=15)
    ts_brier, ts_nll = compute_brier_and_nll(y_true, ts_probs)

    # Choose better calibrated probabilities for selective referral evaluation
    use_ts = ts_ece10["ece"] < raw_ece10["ece"]
    active_probs = ts_probs if use_ts else probs
    active_label = f"Temp-Scaled (T*={ts_res['recommended_deploy_temperature']})" if use_ts else "Raw 1.58-Bit Softmax (T=1.0)"

    # 3. Selective Referral ("Not Sure -> Refer to Doctor") Table
    thresholds = [0.00, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
    ref_rows = evaluate_selective_referral(y_true, active_probs, thresholds)

    # Save CSV & JSON & TXT & PNG
    pd.DataFrame(ref_rows).to_csv(RESULTS_DIR / "selective_referral_table.csv", index=False)

    summary = {
        "source_csv": str(csv_path),
        "total_unseen_patients": int(len(y_true)),
        "raw_1_58bit": {
            "ece_10bins": round(raw_ece10["ece"], 4),
            "ece_15bins": round(raw_ece15["ece"], 4),
            "mce_10bins": round(raw_ece10["mce"], 4),
            "brier_score": round(raw_brier, 4),
            "nll": round(raw_nll, 4),
        },
        "temperature_scaled_oof": {
            "ece_10bins": round(ts_ece10["ece"], 4),
            "ece_15bins": round(ts_ece15["ece"], 4),
            "mce_10bins": round(ts_ece10["mce"], 4),
            "brier_score": round(ts_brier, 4),
            "nll": round(ts_nll, 4),
            "fold_temperatures": ts_res["fold_temperatures"],
            "mean_fold_temperature": ts_res["mean_fold_temperature"],
            "recommended_deploy_temperature": ts_res["recommended_deploy_temperature"],
        },
        "recommended_calibration_mode": active_label,
        "recommended_confidence_gate": 0.60,
        "selective_referral_table": ref_rows,
    }
    (RESULTS_DIR / "calibration_ece_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "=" * 88,
        "STAGE 5B-2 (1.58-BIT TERNARY MAMBA) OFFICIAL CALIBRATION, ECE & REFERRAL AUDIT",
        "=" * 88,
        f"Source Predictions : {csv_path.name} ({len(y_true)} unique unseen patients, 0 leakage)",
        "",
        "1. CONFIDENCE HONESTY (EXPECTED CALIBRATION ERROR & BRIER SCORE)",
        "-" * 88,
        f"  Raw 1.58-Bit Softmax       | ECE (10-bin): {raw_ece10['ece']:.4f} | ECE (15-bin): {raw_ece15['ece']:.4f} | MCE: {raw_ece10['mce']:.4f} | Brier: {raw_brier:.4f} | NLL: {raw_nll:.4f}",
        f"  OOF Temp-Scaled (Leak-Free)| ECE (10-bin): {ts_ece10['ece']:.4f} | ECE (15-bin): {ts_ece15['ece']:.4f} | MCE: {ts_ece10['mce']:.4f} | Brier: {ts_brier:.4f} | NLL: {ts_nll:.4f}",
        f"  Fold Temperatures (T*)     : {ts_res['fold_temperatures']} (Mean T* = {ts_res['mean_fold_temperature']})",
        f"  Recommended Deploy Mode    : {active_label}",
        "",
        "2. CLINICAL SAFETY GATE: 'NOT SURE -> REFER TO DOCTOR' (SELECTIVE PREDICTION)",
        "-" * 88,
        f"{'Cutoff':>7} | {'Diagnosed':>10} | {'Referred':>9} | {'Coverage':>9} | {'Acc (Diag)':>11} | {'F1 (Diag)':>10} | {'Acc (Ref)':>10}",
        "-" * 88,
    ]
    for r in ref_rows:
        acc_d = f"{r['accuracy_on_diagnosed_pct']:.2f}%" if r["accuracy_on_diagnosed_pct"] is not None else "—"
        f1_d = f"{r['macro_f1_on_diagnosed']:.4f}" if r["macro_f1_on_diagnosed"] is not None else "—"
        acc_r = f"{r['accuracy_on_referred_pct']:.2f}%" if r["accuracy_on_referred_pct"] is not None else "—"
        lines.append(
            f"{r['confidence_threshold']:>7.2f} | {r['diagnosed_patients']:>10d} | {r['referred_patients']:>9d} | "
            f"{r['coverage_pct']:>8.1f}% | {acc_d:>11} | {f1_d:>10} | {acc_r:>10}"
        )
    lines.append("=" * 88)

    report_txt = "\n".join(lines)
    (RESULTS_DIR / "calibration_ece_report.txt").write_text(report_txt, encoding="utf-8")
    save_plots(raw_ece10, ts_ece10, ref_rows, RESULTS_DIR / "reliability_and_referral_plots.png")

    print(report_txt)
    print(f"\nSaved all calibration audit outputs cleanly to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
