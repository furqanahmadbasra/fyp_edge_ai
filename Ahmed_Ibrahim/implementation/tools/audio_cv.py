"""Patient-level cross-validation of the audio branch.

    python tools/audio_cv.py --config configs/audio_colab.yaml --set paths.audio_chunks_csv=... --mode kfold --folds 5
    python tools/audio_cv.py --config configs/audio_colab.yaml --set ... --mode loso      # leave one dataset out

Prints, for the teacher and the ternary student, the pooled patient-level macro-F1 with a bootstrap interval, the recall of
each class with an exact interval and its patient count, the result per dataset, and the dataset-probe score.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ternary_diagnostic.config import load_config  # noqa: E402
from ternary_diagnostic.pipelines import RunContext  # noqa: E402
from ternary_diagnostic.pipelines.audio_cv import run_audio_cv  # noqa: E402


def show(stage: str, r: dict) -> None:
    ci = r["macro_f1_ci"]
    print(f"\n{stage}: {r['patients']} patients {r['patients_per_class']}")
    print(f"  patient-level macro-F1 {ci['point']:.3f} (95% bootstrap {ci['low']:.3f}-{ci['high']:.3f}), accuracy {r['accuracy']:.3f}")
    for name, c in r["per_class"].items():
        print(f"  {name:<18} recall {c['correct']}/{c['patients']} = {c['recall']:.2f} (exact 95% CI {c['ci_low']:.2f}-{c['ci_high']:.2f})")
    for name, d in r["per_dataset"].items():
        print(f"  dataset {name:<8} {d['patients']:>3} patients, accuracy {d['accuracy']:.2f}")
    probe = r.get("dataset_probe")
    if probe:
        print(f"  dataset probe: balanced accuracy {probe['balanced_accuracy']:.2f} (chance {probe['chance']:.2f})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
    parser.add_argument("--mode", choices=["kfold", "loso"], default="kfold")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--stages", nargs="+", choices=["teacher", "student"], default=["teacher", "student"])
    parser.add_argument("--only-folds", type=int, default=None, help="run only the first N folds (a quick trial)")
    args = parser.parse_args()
    ctx = RunContext.create(load_config(args.config, args.set))
    report = run_audio_cv(ctx, args.mode, args.folds, args.repeats, tuple(args.stages), args.only_folds)
    for stage in args.stages:
        if stage in report:
            show(stage, report[stage])


if __name__ == "__main__":
    main()
