from __future__ import annotations

import csv
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from results_backend.config import MODELS_BY_ID


def _find_first_file(root: Path, filename: str) -> Path | None:
    if not root.exists():
        return None
    direct = root / filename
    if direct.exists():
        return direct
    for p in sorted(root.rglob(filename)):
        if p.is_file():
            return p
    return None


@lru_cache(maxsize=32)
def parse_training_curves(model_id: str) -> dict[str, Any]:
    """
    Parses real epoch-by-epoch Train/Val Loss, Val Macro-F1, Val AUROC, and Score
    from `training_results.txt` (supporting both pipe-table and `[fold_k] Ep ...` logs).
    """
    model = MODELS_BY_ID.get(model_id)
    if not model:
        return {"folds": {}, "available": False}

    out_dir: Path = model["output_dir"]
    log_path = _find_first_file(out_dir, "training_results.txt")
    if log_path is None:
        return {"folds": {}, "available": False}

    folds: dict[str, list[dict[str, Any]]] = {}
    text = log_path.read_text(encoding="utf-8", errors="ignore")

    # Pattern 1: `[fold_1] Ep 01/35 | TrLoss=1.6037 | VaLoss=0.8824 | F1=0.4861 | AUROC=0.7919 | Score=0.6390`
    pat_bracket = re.compile(
        r"\[(?P<fold>fold_\d+)\]\s+Ep\s+(?P<ep>\d+)/\d+.*?TrLoss=(?P<tr_loss>[0-9.]+)"
        r".*?VaLoss=(?P<va_loss>[0-9.]+).*?(?:ValF1|F1)=(?P<f1>[0-9.]+)"
        r".*?(?:ValAUROC|AUROC)=(?P<auroc>[0-9.]+).*?Score=(?P<score>[0-9.]+)"
    )

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        m = pat_bracket.search(line)
        if m:
            fk = m.group("fold")
            folds.setdefault(fk, []).append(
                {
                    "epoch": int(m.group("ep")),
                    "tr_loss": float(m.group("tr_loss")),
                    "va_loss": float(m.group("va_loss")),
                    "val_f1": float(m.group("f1")),
                    "val_auroc": float(m.group("auroc")),
                    "score": float(m.group("score")),
                }
            )
            continue

        # Pattern 2: `fold_1 | 01 | 1.2202 | 1.2176 | 0.1703 | 0.7101 | 0.4402 | ...`
        # or `01 | 1.2184 | 1.1738 | 0.3087 | 0.7714 | 0.5401 | ...`
        if "|" in line and not line.lower().startswith(("epoch", "fold", "=", "-")):
            parts = [p.strip() for p in line.split("|")]
            try:
                if parts[0].lower().startswith("fold_") and len(parts) >= 7:
                    fk = parts[0].lower()
                    ep = int(parts[1])
                    tr_loss = float(parts[2])
                    va_loss = float(parts[3])
                    val_f1 = float(parts[4])
                    val_auroc = float(parts[5])
                    score = float(parts[6])
                elif parts[0].isdigit() and len(parts) >= 6:
                    fk = "fold_1"
                    ep = int(parts[0])
                    tr_loss = float(parts[1])
                    va_loss = float(parts[2])
                    val_f1 = float(parts[3])
                    val_auroc = float(parts[4])
                    score = float(parts[5])
                else:
                    continue
                folds.setdefault(fk, []).append(
                    {
                        "epoch": ep,
                        "tr_loss": tr_loss,
                        "va_loss": va_loss,
                        "val_f1": val_f1,
                        "val_auroc": val_auroc,
                        "score": score,
                    }
                )
            except (ValueError, IndexError):
                continue

    # Deduplicate by epoch (keeping latest if resumed) and sort
    clean_folds: dict[str, list[dict[str, Any]]] = {}
    for fk, rows in sorted(folds.items()):
        by_ep = {r["epoch"]: r for r in rows}
        clean_folds[fk] = [by_ep[e] for e in sorted(by_ep.keys())]

    return {
        "available": len(clean_folds) > 0,
        "source_file": log_path.name,
        "folds": clean_folds,
    }


@lru_cache(maxsize=32)
def parse_patient_predictions(model_id: str) -> dict[str, Any]:
    """Reads `patient_predictions_oof.csv` (or any `*patient*predictions*.csv`) for live patient audit."""
    model = MODELS_BY_ID.get(model_id)
    if not model:
        return {"available": False, "rows": []}

    out_dir: Path = model["output_dir"]
    csv_path = _find_first_file(out_dir, "patient_predictions_oof.csv")
    if csv_path is None and out_dir.exists():
        matches = sorted(out_dir.rglob("*patient*predictions*.csv"))
        csv_path = matches[0] if matches else None

    if csv_path is None or not csv_path.exists():
        return {"available": False, "rows": []}

    rows: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", errors="ignore", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            try:
                p_h = float(r.get("prob_healthy", r.get("p_healthy", 0.0)) or 0.0)
                p_c = float(r.get("prob_copd", r.get("p_copd", 0.0)) or 0.0)
                p_p = float(r.get("prob_pneumonia", r.get("p_pneumonia", 0.0)) or 0.0)
                true_name = (r.get("true_name") or r.get("true_class") or "").strip()
                pred_name = (r.get("pred_argmax_name") or r.get("pred_name") or r.get("pred_class") or "").strip()
                correct_raw = str(r.get("correct_argmax", r.get("correct", ""))).strip().lower()
                is_correct = correct_raw in {"true", "1", "yes"} if correct_raw else (true_name == pred_name)
                rows.append(
                    {
                        "patient_id": str(r.get("patient_id", "")),
                        "fold": str(r.get("fold", "fold_1")),
                        "hospital": str(r.get("hospital", r.get("source_dataset", "Unknown"))),
                        "true_name": true_name,
                        "pred_name": pred_name,
                        "correct": is_correct,
                        "prob_healthy": round(p_h * 100.0, 1) if p_h <= 1.01 else round(p_h, 1),
                        "prob_copd": round(p_c * 100.0, 1) if p_c <= 1.01 else round(p_c, 1),
                        "prob_pneumonia": round(p_p * 100.0, 1) if p_p <= 1.01 else round(p_p, 1),
                        "confidence": round(max(p_h, p_c, p_p) * (100.0 if max(p_h, p_c, p_p) <= 1.01 else 1.0), 1),
                        "num_chunks": int(float(r.get("num_chunks", 0) or 0)),
                    }
                )
            except (ValueError, TypeError):
                continue

    return {
        "available": len(rows) > 0,
        "source_file": csv_path.name,
        "total": len(rows),
        "correct_count": sum(1 for x in rows if x["correct"]),
        "rows": rows,
    }


@lru_cache(maxsize=32)
def list_model_plots(model_id: str) -> list[dict[str, str]]:
    """Discovers real saved PNG plots (confusion matrices, ROC curves, training curves) on disk."""
    model = MODELS_BY_ID.get(model_id)
    if not model:
        return []
    out_dir: Path = model["output_dir"]
    if not out_dir.exists():
        return []

    plots: list[dict[str, str]] = []
    seen_rel: set[str] = set()
    for p in sorted(out_dir.rglob("*.png")):
        rel = p.relative_to(out_dir).as_posix()
        if rel in seen_rel:
            continue
        seen_rel.add(rel)
        label = p.stem.replace("_", " ").title()
        plots.append(
            {
                "filename": p.name,
                "rel_path": rel,
                "label": label,
                "url": f"/api/results/models/{model_id}/plot/{rel}",
            }
        )
    return plots


def serialize_model_summary(m: dict[str, Any]) -> dict[str, Any]:
    """Returns JSON-safe summary dictionary for a model (without raw Path objects)."""
    out = {k: v for k, v in m.items() if k != "output_dir"}
    out["has_output_dir"] = m["output_dir"].exists()
    out["plot_count"] = len(list_model_plots(m["id"]))
    out["has_training_curves"] = parse_training_curves(m["id"])["available"]
    out["has_patient_csv"] = parse_patient_predictions(m["id"])["available"]
    return out
