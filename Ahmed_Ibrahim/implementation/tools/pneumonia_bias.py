"""Pneumonia recall of a trained text student: validation-chosen bias, plus saved probabilities (run where PyTorch works).

    python tools/pneumonia_bias.py --run-dir /content/drive/MyDrive/fyp_runs/text_clean/s_v2_nolayer \\
        --cohort /content/data/nhamcs_cohort_2016_2022.csv

--run-dir is a finished student run: checkpoints/students/text.pt, checkpoints/teachers/text.pt (the teacher it was
distilled from) and splits/text.json. The tool
  1. computes validation and test probabilities of the ternary student and of its FP32 teacher,
  2. sets the target: the teacher's validation pneumonia recall minus --margin (default 0.03, the proposal's limit),
  3. chooses the pneumonia bias on VALIDATION only (evaluation/pneumonia_bias.py) and then scores the test split,
  4. writes reports/pneumonia_bias.json and reports/probabilities.npz (labels and probabilities of both models, so
     intervals and paired tests can be computed later without PyTorch).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from ternary_diagnostic.config import config_from_dict  # noqa: E402
from ternary_diagnostic.evaluation.pneumonia_bias import (  # noqa: E402
    PNEUMONIA, biased_predictions, choose_bias, recall, summary)
from ternary_diagnostic.models.unimodal import build_unimodal  # noqa: E402
from ternary_diagnostic.pipelines.context import RunContext  # noqa: E402
from ternary_diagnostic.pipelines.data import build_datasets, make_loader  # noqa: E402
from ternary_diagnostic.pipelines.teachers import build_text_teacher  # noqa: E402
from ternary_diagnostic.quantization import set_quantization  # noqa: E402
from ternary_diagnostic.utils import get_logger, load_checkpoint, resolve_device  # noqa: E402


@torch.no_grad()
def probabilities(forward, loader) -> tuple[np.ndarray, np.ndarray]:
    probs, labels = [], []
    for batch in loader:
        probs.append(forward(batch).float().softmax(-1).cpu())
        labels.append(batch["label"])
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--cohort", required=True)
    parser.add_argument("--checkpoint", default=None, help="default: <run-dir>/checkpoints/students/text.pt")
    parser.add_argument("--margin", type=float, default=0.03, help="allowed pneumonia-recall drop vs the teacher")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    ckpt_path = Path(args.checkpoint) if args.checkpoint else run_dir / "checkpoints" / "students" / "text.pt"
    checkpoint = load_checkpoint(ckpt_path)
    cfg = config_from_dict(checkpoint["config"])
    cfg.paths.cohort_csv, cfg.paths.output_dir = args.cohort, str(run_dir)
    device = resolve_device(cfg.train.device)
    ctx = RunContext(cfg, run_dir, device, get_logger())

    student = build_unimodal("text", cfg)
    student.load_state_dict(checkpoint["model"])
    set_quantization(student, cfg.quant.enabled)          # the ternary model, as deployed
    student.to(device).eval()
    teacher = build_text_teacher(ctx)
    teacher.load_state_dict(ctx.load_state("teachers", "text"))
    teacher.to(device).eval()

    def student_forward(batch):
        return student({k: v.to(device) for k, v in batch.items() if torch.is_tensor(v)})["logits"]

    def teacher_forward(batch):
        return teacher(batch["text"])

    datasets = build_datasets("text", ctx)
    loaders = {s: make_loader(datasets[s], "text", cfg.train, train=False) for s in ("val", "test")}
    probs = {}
    for split, loader in loaders.items():
        probs[f"{split}_student"], probs[f"{split}_y"] = probabilities(student_forward, loader)
        probs[f"{split}_teacher"], y_check = probabilities(teacher_forward, loader)
        assert np.array_equal(y_check, probs[f"{split}_y"]), "loader order changed between models"

    num_classes = probs["val_student"].shape[1]
    teacher_val_recall = recall(probs["val_y"], probs["val_teacher"].argmax(1), PNEUMONIA)
    choice = choose_bias(probs["val_student"], probs["val_y"], teacher_val_recall - args.margin)
    b = choice["bias"]
    report = {
        "run_dir": str(run_dir), "margin": args.margin, "teacher_val_pneumonia_recall": teacher_val_recall,
        "choice": choice,
        "test": {
            "teacher": summary(probs["test_y"], probs["test_teacher"].argmax(1), num_classes),
            "student_argmax": summary(probs["test_y"], probs["test_student"].argmax(1), num_classes),
            "student_biased": summary(probs["test_y"], biased_predictions(probs["test_student"], b), num_classes),
        },
    }
    out_dir = run_dir / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "probabilities.npz", **probs)
    (out_dir / "pneumonia_bias.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    t = report["test"]
    print(f"run: {run_dir.name} | teacher val pneumonia recall {teacher_val_recall:.3f} -> target {choice['target_recall']:.3f}")
    print(f"chosen on validation: bias {b:.2f} (target reached on validation: {choice['target_reached']})")
    print(f"{'test (' + str(len(probs['test_y'])) + ' visits)':<26}{'macro-F1':>9}{'accuracy':>10}{'pneumonia':>16}{'pneu. precision':>17}")
    for name in ("teacher", "student_argmax", "student_biased"):
        r = t[name]
        print(f"{name:<26}{r['macro_f1']:>9.4f}{r['accuracy']:>10.4f}"
              f"{r['pneumonia_caught']:>9}/{r['pneumonia_total']:<6}{r['pneumonia_precision']:>17.3f}")
    print("written:", out_dir / "pneumonia_bias.json", "and probabilities.npz")


if __name__ == "__main__":
    main()
