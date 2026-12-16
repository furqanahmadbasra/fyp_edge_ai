"""Patient-level cross-validation of the audio branch (teacher and ternary student), pooled into one honest report.

One split of ~150 patients gives a test set of ~24 patients with 2 pneumonia patients, so no metric on it means much. Here
every patient is tested once per repeat by models that never saw it. Two designs:

  kfold   repeated, label-stratified, patient-grouped K folds (the main result);
  loso    leave one dataset out: train on the others, test on the unseen dataset (the check against dataset shortcuts).

Each fold trains in its own run folder (<run>/cv/<mode>_NN/), so an interrupted run resumes from the finished folds.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import torch

from ..data import leave_one_source_out, repeated_group_kfold, save_splits, scan_audio_chunks, scan_icbhi, scan_kauh
from ..evaluation import source_probe, summarize_cv
from ..models.unimodal import build_unimodal
from ..quantization import set_quantization
from .context import RunContext
from .data import build_datasets, make_loader
from .students import train_student
from .teachers import train_teacher

STAGES = {"teacher": "teachers", "student": "students"}


def all_audio_records(ctx: RunContext) -> list:
    """Every recording or chunk of the configured audio datasets, before any split."""
    paths = ctx.cfg.paths
    if paths.audio_chunks_csv:
        return scan_audio_chunks(paths.audio_chunks_csv, paths.audio_chunks_dir or Path(paths.audio_chunks_csv).parent)
    records = (scan_icbhi(paths.icbhi_root) if paths.icbhi_root else []) + (scan_kauh(paths.kauh_root) if paths.kauh_root else [])
    if not records:
        raise ValueError("set paths.audio_chunks_csv, or paths.icbhi_root and/or paths.kauh_root")
    return records


def make_folds(records: list, mode: str, folds: int, repeats: int, seed: int) -> list[dict]:
    patients = [r.patient_id for r in records]
    labels = [r.label for r in records]
    if mode == "kfold":
        return repeated_group_kfold(patients, labels, folds, repeats, seed=seed)
    if mode == "loso":
        return leave_one_source_out(patients, labels, [r.source for r in records], seed=seed)
    raise ValueError("mode must be 'kfold' or 'loso'")


@torch.no_grad()
def predict_test(fctx: RunContext, stage: str) -> dict:
    """Window-level probabilities and embeddings of the fold's test patients with the stage's checkpoint."""
    cfg = fctx.cfg
    test = build_datasets("audio", fctx)["test"]
    model = build_unimodal("audio", cfg)
    model.load_state_dict(fctx.load_state(STAGES[stage], "audio"))
    set_quantization(model, cfg.quant.enabled if stage == "student" else False)
    model.to(fctx.device).eval()
    probs, labels, embeddings = [], [], []
    for batch in make_loader(test, "audio", cfg.train, train=False):
        out = model({"waveform": batch["waveform"].to(fctx.device)})
        probs.append(out["logits"].float().softmax(-1).cpu())
        embeddings.append(out["embedding"].float().cpu())
        labels.append(batch["label"])
    return {"probs": torch.cat(probs).numpy(), "labels": torch.cat(labels).numpy(),
            "embeddings": torch.cat(embeddings).numpy(), "patients": np.asarray(test.patient_ids()),
            "sources": np.asarray(test.sources())}


def run_audio_cv(ctx: RunContext, mode: str = "kfold", folds: int = 5, repeats: int = 1,
                 stages: tuple[str, ...] = ("teacher", "student"), only_folds: int | None = None) -> dict:
    cfg = ctx.cfg
    records = all_audio_records(ctx)
    plan = make_folds(records, mode, folds, repeats, cfg.train.seed)
    ctx.logger.info("audio cross-validation (%s): %d folds over %d patients", mode, len(plan),
                    len({r.patient_id for r in records}))
    results: dict[str, list[dict]] = {stage: [] for stage in stages}
    for number, fold in enumerate(plan[:only_folds] if only_folds else plan):
        fold = dict(fold)
        held_out = fold.pop("held_out_source", None)
        fold_cfg = copy.deepcopy(cfg)
        fold_cfg.paths.output_dir = str(ctx.root / "cv" / f"{mode}_{number:02d}")
        fold_cfg.train.seed = cfg.train.seed + number
        fctx = RunContext.create(fold_cfg)
        save_splits(fctx.splits_file("audio"), fold)
        for stage in stages:
            saved = fctx.root / f"cv_predictions_{stage}.npz"
            if not saved.exists():
                (train_teacher if stage == "teacher" else train_student)("audio", fctx)
                np.savez(saved, **predict_test(fctx, stage))
            with np.load(saved, allow_pickle=False) as data:
                results[stage].append({k: data[k] for k in data.files} | {"fold": number, "held_out": held_out})
    report = {"mode": mode, "folds": len(plan), "repeats": repeats}
    for stage, rows in results.items():
        if not rows:
            continue
        cat = {k: np.concatenate([r[k] for r in rows]) for k in ("probs", "labels", "patients", "sources", "embeddings")}
        summary = summarize_cv(cat["probs"], cat["labels"], list(cat["patients"]), list(cat["sources"]), cfg.train.seed)
        summary["dataset_probe"] = source_probe(cat["embeddings"], list(cat["sources"]), list(cat["patients"]))
        report[stage] = summary
    path = ctx.report(f"audio_cv_{mode}")
    path.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    ctx.logger.info("cross-validation report written to %s", path)
    return report
