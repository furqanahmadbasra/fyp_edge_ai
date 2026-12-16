"""Baselines of Table 2, trained and tested on the same patient-level splits as the proposed model.

The FP32 teachers (and fine-tuned Bio_ClinicalBERT) are produced by phase 1 and reported there.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..baselines import (
    ConcatFusionBaseline,
    ConcatFusionTask,
    LogMelResNet,
    TabularBaseline,
    build_cnn_baseline,
    post_training_int8,
    triage_features,
)
from ..constants import MODALITIES
from ..data import PseudoSetDataset, make_cached_collate
from ..evaluation import ALL_SUBSETS, classification_metrics, subset_name
from ..models.unimodal import build_unimodal, encoder_dim
from ..quantization import set_quantization
from .common import cached_banks, load_system, make_trainer, per_source_metrics, predict_loader, write_report
from .context import RunContext
from .data import build_datasets, configured_modalities, make_loader
from .evaluation import EVAL_SEED_OFFSET, EVAL_SETS_PER_SUBSET
from .tasks import LogitsTask
from .teachers import build_text_teacher

BASELINES = ("ptq", "logmel", "cnn", "tabular", "concat")


def run_ptq_baseline(modality: str, ctx: RunContext) -> dict:
    """INT8 post-training quantization of the FP32 teacher, evaluated on CPU."""
    datasets = build_datasets(modality, ctx)
    test_loader = make_loader(datasets["test"], modality, ctx.cfg.train, train=False)
    if modality == "text":
        teacher = build_text_teacher(ctx)
        teacher.load_state_dict(ctx.load_state("teachers", "text"))
        quantized = post_training_int8(teacher)

        def forward(batch):
            return quantized(batch["text"])
    else:
        teacher = build_unimodal(modality, ctx.cfg)
        teacher.load_state_dict(ctx.load_state("teachers", modality))
        set_quantization(teacher, False)
        quantized = post_training_int8(teacher)

        def forward(batch):
            return quantized(batch)["logits"]
    probs, labels = predict_loader(forward, test_loader, torch.device("cpu"))
    return per_source_metrics(probs, labels, datasets["test"].sources())


def _train_logits_baseline(model: torch.nn.Module, modality: str, input_key: str, ctx: RunContext,
                           epochs: int) -> dict:
    cfg = ctx.cfg
    datasets = build_datasets(modality, ctx)
    train_loader = make_loader(datasets["train"], modality, cfg.train, train=True)
    val_loader = make_loader(datasets["val"], modality, cfg.train, train=False)
    test_loader = make_loader(datasets["test"], modality, cfg.train, train=False)
    model = model.to(ctx.device)
    task = LogitsTask(model, input_key, cfg.loss.label_smoothing)
    trainer = make_trainer(model, task, ctx, cfg.train.lr, epochs, len(train_loader))
    fit = trainer.fit(train_loader, val_loader, epochs, patience=cfg.train.patience)
    probs, labels = trainer.predict(test_loader)
    return {"fit": fit, "test": per_source_metrics(probs, labels, datasets["test"].sources())}


def run_logmel_baseline(ctx: RunContext) -> dict:
    model = LogMelResNet(ctx.cfg.audio.sample_rate)
    return _train_logits_baseline(model, "audio", "waveform", ctx, ctx.cfg.train.epochs_teacher)


def run_cnn_baselines(ctx: RunContext) -> dict:
    pretrained = bool(ctx.cfg.image.pretrained)  # ImageNet start for the CNNs too, so the comparison is fair
    return {arch: _train_logits_baseline(build_cnn_baseline(arch, in_channels=ctx.cfg.image.in_channels,
                                                            pretrained=pretrained),
                                         "image", "image", ctx, ctx.cfg.train.epochs_teacher)
            for arch in ("resnet18", "densenet121")}


def run_tabular_baseline(ctx: RunContext) -> dict:
    datasets = build_datasets("text", ctx)
    features = {split: triage_features(datasets[split].records) for split in ("train", "val", "test")}
    labels = {split: np.asarray(datasets[split].labels) for split in ("train", "val", "test")}
    model = TabularBaseline(seed=ctx.cfg.train.seed).fit(features["train"], labels["train"],
                                                         features["val"], labels["val"])
    return {"backend": model.backend,
            "test": classification_metrics(model.predict_proba(features["test"]), labels["test"])}


def run_concat_fusion_baseline(ctx: RunContext, checkpoint: str = "final") -> dict:
    """Zero-imputation concatenation on the same branch embeddings and the same test pseudo-sets."""
    cfg = ctx.cfg
    modalities = configured_modalities(ctx)
    datasets = {m: build_datasets(m, ctx) for m in modalities}
    system = load_system(ctx, checkpoint)
    banks = {split: cached_banks(system, datasets, split, ctx, tag=checkpoint)
             for split in ("train_eval", "val", "test")}
    dims = {m: encoder_dim(m, cfg) for m in modalities}
    collate = make_cached_collate({m: encoder_dim(m, cfg) for m in MODALITIES})

    def loader(split: str, num_sets: int, seed: int, dropout: float, subset=None) -> DataLoader:
        sets = PseudoSetDataset({m: e["bank"] for m, e in banks[split].items()}, num_sets, dropout, 0.0, seed,
                                subset=subset)
        return DataLoader(sets, batch_size=cfg.train.batch_size * 4, collate_fn=collate)

    model = ConcatFusionBaseline(dims).to(ctx.device)
    task = ConcatFusionTask(model, cfg.loss.label_smoothing)
    train_loader = loader("train_eval", cfg.train.pseudo_sets_per_epoch, cfg.train.seed, cfg.fusion.modality_dropout)
    val_loader = loader("val", max(1000, cfg.train.pseudo_sets_per_epoch // 4), cfg.train.seed + 1,
                        cfg.fusion.modality_dropout)
    trainer = make_trainer(model, task, ctx, cfg.train.lr, cfg.train.epochs_fusion, len(train_loader))
    fit = trainer.fit(train_loader, val_loader, cfg.train.epochs_fusion, patience=cfg.train.patience)
    subsets = {}
    for subset in ALL_SUBSETS:
        if set(subset) <= set(modalities):
            test_loader = loader("test", EVAL_SETS_PER_SUBSET, cfg.train.seed + EVAL_SEED_OFFSET, 0.0, subset)
            subsets[subset_name(subset)] = trainer.evaluate(test_loader)
    return {"fit": fit, "subsets": subsets}


def run_baselines(ctx: RunContext, names: tuple[str, ...] = BASELINES) -> dict:
    modalities = configured_modalities(ctx)
    report = {}
    if "ptq" in names:
        report["ptq_int8"] = {m: run_ptq_baseline(m, ctx) for m in modalities}
    if "logmel" in names and "audio" in modalities:
        report["logmel_resnet18"] = run_logmel_baseline(ctx)
    if "cnn" in names and "image" in modalities:
        report["cnn"] = run_cnn_baselines(ctx)
    if "tabular" in names and "text" in modalities:
        report["tabular"] = run_tabular_baseline(ctx)
    if "concat" in names and len(modalities) > 1:
        report["concat_zero_imputation"] = run_concat_fusion_baseline(ctx)
    write_report(ctx, "baselines", report)
    return report
