"""Compares training runs from their JSON reports. Needs no PyTorch.

Runs are ranked by **validation** macro-F1 only. The test scores are shown next to them for reporting, but a
run must never be chosen because of its test score; the test set is used once, for the chosen run.
"""

from __future__ import annotations

import json
from pathlib import Path

CLASS_ORDER = ("normal", "pneumonia", "copd", "other_respiratory")


def load_run(run_dir: str | Path, stage: str = "student", modality: str = "text") -> dict | None:
    """Summary of one run, or None when its report does not exist (the run did not finish)."""
    run_dir = Path(run_dir)
    path = run_dir / "reports" / f"{stage}_{modality}.json"
    if not path.exists():
        return None
    report = json.loads(path.read_text(encoding="utf-8"))
    history = report["fit"]["history"]
    test = report["test"]["all"]
    per_class = test.get("per_class", {})
    return {
        "name": run_dir.name,
        "epochs": len(history),
        "val_macro_f1": float(report["fit"]["best"]),
        "test_macro_f1": float(test["macro_f1"]),
        "test_accuracy": float(test["accuracy"]),
        "test_auroc": float(test["macro_auroc"]),
        "test_ece": float(test["ece"]),
        "recall": {name: float(per_class[name]["sensitivity"]) for name in CLASS_ORDER if name in per_class},
        "n_test": int(test["n"]),
    }


def compare_runs(run_dirs: list[str | Path], stage: str = "student", modality: str = "text") -> list[dict]:
    """Finished runs, best validation macro-F1 first; the first row is the selected run."""
    rows = [r for r in (load_run(d, stage, modality) for d in run_dirs) if r is not None]
    return sorted(rows, key=lambda r: r["val_macro_f1"], reverse=True)


def format_table(rows: list[dict]) -> str:
    if not rows:
        return "no finished runs found"
    head = (f"{'run':<26}{'epochs':>7}{'val F1':>9}{'test F1':>9}{'test acc':>10}{'AUROC':>8}{'ECE':>7}"
            f"{'pneum.':>8}{'copd':>7}")
    lines = [head, "-" * len(head)]
    for k, r in enumerate(rows):
        mark = "*" if k == 0 else " "
        lines.append(f"{mark}{r['name']:<25}{r['epochs']:>7}{r['val_macro_f1']:>9.4f}{r['test_macro_f1']:>9.4f}"
                     f"{r['test_accuracy']:>10.4f}{r['test_auroc']:>8.3f}{r['test_ece']:>7.3f}"
                     f"{r['recall'].get('pneumonia', float('nan')):>8.3f}{r['recall'].get('copd', float('nan')):>7.3f}")
    lines.append("")
    lines.append("* = best validation macro-F1. Choose by the 'val F1' column only; report the test columns of that "
                 "run.")
    return "\n".join(lines)
