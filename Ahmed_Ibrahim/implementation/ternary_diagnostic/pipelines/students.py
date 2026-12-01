"""Phase 2: ternary students trained with quantization-aware training and distillation."""

from __future__ import annotations

from torch import nn

from ..losses import LayerMatching
from ..models.unimodal import build_unimodal
from ..quantization import set_quantization
from ..training import QuantizationWarmup, freeze
from ..utils import save_checkpoint
from .common import dataset_sources, make_trainer, per_source_metrics, write_report
from .context import RunContext
from .data import build_datasets, make_loader
from .tasks import TextDistillationTask, UnimodalTask
from .teachers import build_text_teacher


def train_student(modality: str, ctx: RunContext) -> dict:
    if modality == "text":
        return train_text_student(ctx)
    cfg = ctx.cfg
    datasets = build_datasets(modality, ctx)
    train_loader = make_loader(datasets["train"], modality, cfg.train, train=True)
    val_loader = make_loader(datasets["val"], modality, cfg.train, train=False)
    test_loader = make_loader(datasets["test"], modality, cfg.train, train=False)

    teacher_state = ctx.load_state("teachers", modality)
    teacher = build_unimodal(modality, cfg).to(ctx.device)
    teacher.load_state_dict(teacher_state)
    set_quantization(teacher, False)
    freeze(teacher)
    teacher.eval()

    # Same architecture: the student starts from the teacher's weights, trains briefly in full
    # precision and then switches to ternary weights.
    student = build_unimodal(modality, cfg).to(ctx.device)
    student.load_state_dict(teacher_state)
    warmup = QuantizationWarmup(student, cfg.quant.fp_warmup_steps, cfg.quant.enabled)
    task = UnimodalTask(student, cfg.loss, cfg.train, teacher=teacher, eval_quantized=cfg.quant.enabled)
    trainer = make_trainer(student, task, ctx, cfg.train.lr, cfg.train.epochs_student, len(train_loader), [warmup])
    ctx.logger.info("phase 2: %s student (QAT + distillation)", modality)
    result = trainer.fit(train_loader, val_loader, cfg.train.epochs_student, patience=cfg.train.patience)
    set_quantization(student, cfg.quant.enabled)
    save_checkpoint(ctx.checkpoint("students", modality), ctx.checkpoint_state(student, modality=modality,
                                                                                quantized=cfg.quant.enabled))
    probs, labels = trainer.predict(test_loader)
    report = {"fit": result, "test": per_source_metrics(probs, labels, dataset_sources(datasets["test"]))}
    write_report(ctx, f"student_{modality}", report)
    return report


def train_text_student(ctx: RunContext) -> dict:
    cfg = ctx.cfg
    datasets = build_datasets("text", ctx)
    train_loader = make_loader(datasets["train"], "text", cfg.train, train=True)
    val_loader = make_loader(datasets["val"], "text", cfg.train, train=False)
    test_loader = make_loader(datasets["test"], "text", cfg.train, train=False)

    teacher = build_text_teacher(ctx).to(ctx.device)
    teacher.load_state_dict(ctx.load_state("teachers", "text"))
    freeze(teacher)
    teacher.eval()

    student = build_unimodal("text", cfg).to(ctx.device)
    layer_matching = LayerMatching(cfg.text.dim, teacher.hidden_size, cfg.text.depth, cfg.text.layer_ratio,
                                   cfg.loss.layer_loss)
    container = nn.ModuleDict({"student": student, "layer_matching": layer_matching}).to(ctx.device)
    warmup = QuantizationWarmup(student, cfg.quant.fp_warmup_steps, cfg.quant.enabled)
    task = TextDistillationTask(student, teacher, layer_matching, cfg.loss, eval_quantized=cfg.quant.enabled)
    trainer = make_trainer(container, task, ctx, cfg.train.lr, cfg.train.epochs_student, len(train_loader), [warmup])
    ctx.logger.info("phase 2: text student distilled from %s", cfg.text.teacher_name)
    result = trainer.fit(train_loader, val_loader, cfg.train.epochs_student, patience=cfg.train.patience)
    set_quantization(student, cfg.quant.enabled)
    # The layer-matching projections are only needed for training and are not kept.
    save_checkpoint(ctx.checkpoint("students", "text"), ctx.checkpoint_state(student, modality="text",
                                                                              quantized=cfg.quant.enabled))
    probs, labels = trainer.predict(test_loader)
    report = {"fit": result, "test": per_source_metrics(probs, labels, dataset_sources(datasets["test"]))}
    write_report(ctx, "student_text", report)
    return report
