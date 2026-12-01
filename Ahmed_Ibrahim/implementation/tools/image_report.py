"""Report for the chest-radiograph branch, run after `train --phase teachers students --modality image`.

    python tools/image_report.py --config configs/image_colab.yaml --set paths.output_dir=/content/runs/image ...

It answers the questions an examiner will ask, on the held-out test split:
  * how good are the FP32 teacher and the ternary student, per dataset (paediatric vs adult) and overall, with
    patient-level bootstrap intervals;
  * does the student stay within the targets of Table 3 (macro-F1 drop <= 5 points, pneumonia sensitivity drop <= 3
    points)? A paired bootstrap gives "met", "not met" or "inconclusive" instead of two point estimates;
  * does the frozen integer model that would be deployed agree with the model that was trained;
  * could the network be recognising the dataset instead of the disease (source probe, per-source AUROC);
  * model size and CPU latency of the image branch.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ternary_diagnostic.config import load_config  # noqa: E402
from ternary_diagnostic.constants import CLASS_NAMES, NUM_CLASSES  # noqa: E402
from ternary_diagnostic.evaluation import (  # noqa: E402
    binary_auroc,
    bootstrap_ci,
    classification_metrics,
    drop_verdict,
    macro_f1_metric,
    measure_latency,
    paired_bootstrap,
    recall_metric,
    source_probe,
)
from ternary_diagnostic.models.unimodal import build_unimodal  # noqa: E402
from ternary_diagnostic.pipelines import RunContext  # noqa: E402
from ternary_diagnostic.pipelines.data import build_datasets, make_loader  # noqa: E402
from ternary_diagnostic.quantization import freeze_ternary, set_quantization, size_report  # noqa: E402

PNEUMONIA = CLASS_NAMES.index("pneumonia")
MAX_F1_DROP, MAX_PNEUMONIA_DROP = 0.05, 0.03


@torch.no_grad()
def run_model(model, loader, device) -> dict:
    model.eval()
    probs, labels, embeddings = [], [], []
    for batch in loader:
        out = model({k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()})
        probs.append(out["logits"].float().softmax(-1).cpu())
        embeddings.append(out["embedding"].float().cpu())
        labels.append(batch["label"])
    return {"probs": torch.cat(probs).numpy(), "labels": torch.cat(labels).numpy(),
            "embeddings": torch.cat(embeddings).numpy()}


def per_source(probs, labels, sources) -> dict:
    sources = np.asarray(sources)
    out = {}
    for name in sorted(set(sources.tolist())):
        keep = sources == name
        metrics = classification_metrics(probs[keep], labels[keep])
        metrics.pop("confusion_matrix", None)
        out[name] = metrics
    return out


def pneumonia_vs_normal_auroc(probs, labels, sources) -> dict:
    """Within each dataset, how well does P(pneumonia) separate pneumonia from normal images?"""
    sources = np.asarray(sources)
    out = {}
    for name in sorted(set(sources.tolist())):
        keep = (sources == name) & np.isin(labels, (0, PNEUMONIA))
        if keep.sum() and len(set(labels[keep].tolist())) == 2:
            out[name] = {"n": int(keep.sum()), "auroc": float(binary_auroc(probs[keep, PNEUMONIA],
                                                                           labels[keep] == PNEUMONIA))}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--latency-runs", type=int, default=50)
    args = parser.parse_args()

    cfg = load_config(args.config, args.set)
    ctx = RunContext.create(cfg)
    datasets = build_datasets("image", ctx)
    test = datasets["test"]
    loader = make_loader(test, "image", cfg.train, train=False)
    sources, patients = test.sources(), test.patient_ids()

    teacher = build_unimodal("image", cfg)
    teacher.load_state_dict(ctx.load_state("teachers", "image"))
    set_quantization(teacher, False)
    student = build_unimodal("image", cfg)
    student.load_state_dict(ctx.load_state("students", "image"))
    set_quantization(student, cfg.quant.enabled)
    teacher.to(ctx.device)
    student.to(ctx.device)

    t = run_model(teacher, loader, ctx.device)
    s = run_model(student, loader, ctx.device)
    labels = t["labels"]

    frozen = copy.deepcopy(student)
    freeze_ternary(frozen)
    f = run_model(frozen, loader, ctx.device)

    f1 = macro_f1_metric(NUM_CLASSES)
    pneumonia_recall = recall_metric(PNEUMONIA)
    f1_drop = paired_bootstrap(f1, t["probs"], s["probs"], labels, patients, args.resamples, seed=cfg.train.seed)
    recall_drop = paired_bootstrap(pneumonia_recall, t["probs"], s["probs"], labels, patients, args.resamples,
                                   seed=cfg.train.seed)

    cpu_model = copy.deepcopy(student).cpu().eval()
    freeze_ternary(cpu_model)
    sample = torch.randn(1, cfg.image.in_channels, cfg.image.image_size, cfg.image.image_size)
    latency = measure_latency(lambda: cpu_model.embed({"image": sample}), runs=args.latency_runs, warmup=5)
    size = size_report(student, lambda qualified: "image branch").total()

    report = {
        "n_test": int(len(labels)),
        "test_images_per_dataset": {k: int(v) for k, v in zip(*np.unique(sources, return_counts=True))},
        "label_counts": {name: int((labels == i).sum()) for i, name in enumerate(CLASS_NAMES)},
        "teacher": {"metrics": classification_metrics(t["probs"], labels),
                    "macro_f1_ci": bootstrap_ci(f1, t["probs"], labels, args.resamples, groups=patients),
                    "per_dataset": per_source(t["probs"], labels, sources)},
        "student": {"metrics": classification_metrics(s["probs"], labels),
                    "macro_f1_ci": bootstrap_ci(f1, s["probs"], labels, args.resamples, groups=patients),
                    "per_dataset": per_source(s["probs"], labels, sources)},
        "targets": {
            "macro_f1_drop": {**f1_drop, "allowed": MAX_F1_DROP, "verdict": drop_verdict(f1_drop, MAX_F1_DROP)},
            "pneumonia_sensitivity_drop": {**recall_drop, "allowed": MAX_PNEUMONIA_DROP,
                                           "verdict": drop_verdict(recall_drop, MAX_PNEUMONIA_DROP)},
        },
        "frozen_integer_model": {"agreement_with_trained_student": float((f["probs"].argmax(1) == s["probs"].argmax(1)).mean()),
                                 "macro_f1": float(f1(f["probs"], labels))},
        "dataset_shortcut_check": {"source_probe": source_probe(s["embeddings"], sources, patients),
                                   "pneumonia_vs_normal_auroc_by_dataset": pneumonia_vs_normal_auroc(
                                       s["probs"], labels, sources)},
        "size": {"parameters": size.parameters, "ternary_share": size.ternary_share,
                 "deployed_mb": size.deployed_bytes / 1e6, "fp32_mb": size.fp32_bytes / 1e6,
                 "compression": size.fp32_bytes / size.deployed_bytes},
        "cpu_latency_ms_one_image": latency.as_dict(),
        "cpu_threads": torch.get_num_threads(),
    }
    path = ctx.report("image_report")
    path.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")

    print(f"\nimage branch, {report['n_test']} test images {report['test_images_per_dataset']}")
    for name in ("teacher", "student"):
        m, ci = report[name]["metrics"], report[name]["macro_f1_ci"]
        print(f"  {name:<8} macro-F1 {m['macro_f1']:.3f} (95% CI {ci['low']:.3f}-{ci['high']:.3f})  "
              f"accuracy {m['accuracy']:.3f}  AUROC {m['macro_auroc']:.3f}  ECE {m['ece']:.3f}")
    for key, label in (("macro_f1_drop", "macro-F1 drop"), ("pneumonia_sensitivity_drop", "pneumonia sens. drop")):
        r = report["targets"][key]
        print(f"  {label:<22} {100 * r['point']:+.1f} pts (95% CI {100 * r['low']:+.1f} to {100 * r['high']:+.1f}), "
              f"allowed {100 * r['allowed']:.0f}: {r['verdict']}")
    print(f"  frozen integer model agrees with the student on {100 * report['frozen_integer_model']['agreement_with_trained_student']:.1f}% of images")
    probe = report["dataset_shortcut_check"]["source_probe"]
    if probe:
        print(f"  dataset probe: balanced accuracy {probe['balanced_accuracy']:.2f} (chance {probe['chance']:.2f})")
    print(f"  size {report['size']['deployed_mb']:.2f} MB vs {report['size']['fp32_mb']:.2f} MB FP32 "
          f"({report['size']['compression']:.1f}x); CPU {report['cpu_latency_ms_one_image']['median_ms']:.0f} ms/image")
    print(f"report written to {path}")


if __name__ == "__main__":
    main()
