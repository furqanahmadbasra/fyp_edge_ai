"""Finds the best text teacher and student settings, choosing only by validation macro-F1.

    python tools/text_sweep.py --cohort /content/nhamcs_cohort.csv --out /content/sweep

Step 1 trains each teacher variant and keeps the one with the best validation macro-F1.
Step 2 distils a student from that teacher with each student variant and keeps the best by validation.
The test set is only read to fill in the report; it never decides which run wins.
Run it where PyTorch works (Colab); it launches `python -m ternary_diagnostic train` for each variant.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ternary_diagnostic.reporting import compare_runs, format_table  # noqa: E402

TEACHERS = {
    "t_lr2e-5_4ep": [],                                                              # settings of the first run
    "t_lr4e-5_6ep": ["train.text_teacher_lr=4e-5", "train.text_teacher_epochs=6"],
}
STUDENTS = {
    "s_sum_w0.5": ["loss.layer_loss=sum", "loss.feature_weight=0.5"],                # settings of the first run
    "s_rel_w0.5": ["loss.layer_loss=relative", "loss.feature_weight=0.5"],
    "s_rel_w1.0": ["loss.layer_loss=relative", "loss.feature_weight=1.0"],
    "s_nolayer": ["loss.feature_weight=0"],
    "s_rel_w0.5_lr1e-3": ["loss.layer_loss=relative", "loss.feature_weight=0.5", "train.lr=1e-3"],
    "s_rel_w0.5_warm200": ["loss.layer_loss=relative", "loss.feature_weight=0.5", "quant.fp_warmup_steps=200"],
    # finer vital-sign bands: 50 tokens instead of 32 (trees: +3.3 macro-F1 points on validation data)
    "s_v2_sum_w0.5": ["text.token_scheme=v2", "text.vocab_size=50", "loss.layer_loss=sum", "loss.feature_weight=0.5"],
    "s_v2_nolayer": ["text.token_scheme=v2", "text.vocab_size=50", "loss.feature_weight=0"],
    # pneumonia recall (proposal: at most 3 points below the teacher): extra weight on pneumonia in the label loss
    "s_v2_nolayer_pw2": ["text.token_scheme=v2", "text.vocab_size=50", "loss.feature_weight=0", "loss.pneumonia_weight=2.0"],
    "s_v2_nolayer_pw3": ["text.token_scheme=v2", "text.vocab_size=50", "loss.feature_weight=0", "loss.pneumonia_weight=3.0"],
    # the selected setting with two more seeds: how much do the scores move between identical runs?
    "s_v2_nolayer_seed1": ["text.token_scheme=v2", "text.vocab_size=50", "loss.feature_weight=0", "train.seed=1"],
    "s_v2_nolayer_seed2": ["text.token_scheme=v2", "text.vocab_size=50", "loss.feature_weight=0", "train.seed=2"],
}
QUICK_STUDENTS = ("s_sum_w0.5", "s_v2_sum_w0.5", "s_v2_nolayer")   # first-run setting, finer bands, finer bands without layer matching


def run_phase(out: Path, name: str, phase: str, cohort: str, overrides: list[str], config: str | None) -> None:
    run_dir = out / name
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "reports" / ("teacher_text.json" if phase == "teachers" else "student_text.json")).exists():
        print(f"  {name:<24}{phase:<10}already finished, skipped", flush=True)  # lets an interrupted sweep resume
        return
    command = [sys.executable, "-m", "ternary_diagnostic", "train", "--phase", phase, "--modality", "text",
               "--set", f"paths.cohort_csv={cohort}", "--set", f"paths.output_dir={run_dir}"]
    for item in overrides:
        command += ["--set", item]
    if config:
        command += ["--config", config]
    started = time.time()
    with open(run_dir / "stdout.log", "w", encoding="utf-8") as log:
        code = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
    status = "done" if code == 0 else f"FAILED (exit {code}, see {run_dir / 'stdout.log'})"
    print(f"  {name:<24}{phase:<10}{time.time() - started:7.0f}s  {status}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cohort", required=True, help="cohort CSV built from NHAMCS and/or MIMIC-IV-ED")
    parser.add_argument("--out", required=True, help="folder for all runs and the summary")
    parser.add_argument("--config", default=None, help="optional YAML configuration")
    parser.add_argument("--quick", action="store_true", help="three student variants instead of six (about 40 minutes)")
    parser.add_argument("--skip-teachers", metavar="RUN_DIR", default=None,
                        help="reuse the teacher in this run directory instead of training teachers")
    parser.add_argument("--students", nargs="+", default=None, choices=sorted(STUDENTS),
                        help="train only these student variants (overrides --quick)")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.skip_teachers:
        best_teacher = Path(args.skip_teachers)
        print(f"using the teacher in {best_teacher}")
    else:
        print("Step 1: teachers")
        for name, overrides in TEACHERS.items():
            run_phase(out, name, "teachers", args.cohort, overrides, args.config)
        ranked = compare_runs([out / n for n in TEACHERS], stage="teacher")
        print(format_table(ranked))
        if not ranked:
            sys.exit("no teacher finished")
        best_teacher = out / ranked[0]["name"]
        print(f"selected teacher: {best_teacher.name}")

    print("\nStep 2: students")
    names = tuple(args.students) if args.students else (QUICK_STUDENTS if args.quick else tuple(STUDENTS))
    for name in names:
        run_dir = out / name
        (run_dir / "checkpoints" / "teachers").mkdir(parents=True, exist_ok=True)
        (run_dir / "splits").mkdir(parents=True, exist_ok=True)
        shutil.copy(best_teacher / "checkpoints" / "teachers" / "text.pt", run_dir / "checkpoints" / "teachers" / "text.pt")
        shutil.copy(best_teacher / "splits" / "text.json", run_dir / "splits" / "text.json")
        run_phase(out, name, "students", args.cohort, STUDENTS[name], args.config)

    ranked = compare_runs([out / n for n in names], stage="student")
    table = format_table(ranked)
    print("\n" + table)
    (out / "summary.txt").write_text(table, encoding="utf-8")
    (out / "summary.json").write_text(json.dumps({"selected_teacher": best_teacher.name, "students": ranked}, indent=2),
                                      encoding="utf-8")
    if ranked:
        best = out / ranked[0]["name"] / "checkpoints" / "students" / "text.pt"
        if best.exists():
            shutil.copy(best, out / "best_student_text.pt")
        print(f"\nselected student: {ranked[0]['name']} (best_student_text.pt)")


if __name__ == "__main__":
    main()
