"""Phase 1: full-precision teachers (same architecture in FP32 for audio and images; Bio_ClinicalBERT for text)."""

from __future__ import annotations

from ..models.image.pretrained import load_pretrained_encoder
from ..models.text.teacher import ClinicalBertTeacher
from ..models.unimodal import build_unimodal
from ..quantization import set_quantization
from ..utils import save_checkpoint
from .common import dataset_sources, make_trainer, per_source_metrics, write_report
from .context import RunContext
from .data import build_datasets, make_loader
from .tasks import TextTeacherTask, UnimodalTask


def train_teacher(modality: str, ctx: RunContext) -> dict:
    if modality == "text":
        return train_text_teacher(ctx)
    cfg = ctx.cfg
    datasets = build_datasets(modality, ctx)
    train_loader = make_loader(datasets["train"], modality, cfg.train, train=True)
    val_loader = make_loader(datasets["val"], modality, cfg.train, train=False)
    test_loader = make_loader(datasets["test"], modality, cfg.train, train=False)

    model = build_unimodal(modality, cfg).to(ctx.device)
    set_quantization(model, False)  # the teacher is the same network in full precision
    if modality == "image" and cfg.image.pretrain_epochs > 0:
        pretrained_encoder = ctx.checkpoint("teachers", "image_pretrain")
        if not pretrained_encoder.exists():
            raise FileNotFoundError("image.pretrain_epochs > 0 but the ChestX-ray14 pre-training has not run; "
                                    "run `--phase pretrain --modality image` first")
        model.encoder.load_state_dict(ctx.load_state("teachers", "image_pretrain"))
        ctx.logger.info("image teacher starts from the ChestX-ray14 pre-trained encoder")
    elif modality == "image" and cfg.image.pretrained:
        info = load_pretrained_encoder(model.encoder, cfg.image.pretrained)
        ctx.logger.info("image teacher starts from %s (%d tensors loaded, random: %s)", cfg.image.pretrained,
                        info["loaded"], ", ".join(info["random_init"]))
    task = UnimodalTask(model, cfg.loss, cfg.train)
    trainer = make_trainer(model, task, ctx, cfg.train.lr, cfg.train.epochs_teacher, len(train_loader))
    ctx.logger.info("phase 1: %s teacher, %d training samples", modality, len(datasets["train"]))
    result = trainer.fit(train_loader, val_loader, cfg.train.epochs_teacher, patience=cfg.train.patience)
    save_checkpoint(ctx.checkpoint("teachers", modality), ctx.checkpoint_state(model, modality=modality,
                                                                                quantized=False))
    probs, labels = trainer.predict(test_loader)
    report = {"fit": result, "test": per_source_metrics(probs, labels, dataset_sources(datasets["test"]))}
    write_report(ctx, f"teacher_{modality}", report)
    return report


def build_text_teacher(ctx: RunContext, local_files_only: bool = False) -> ClinicalBertTeacher:
    return ClinicalBertTeacher(ctx.cfg.text.teacher_name, max_length=ctx.cfg.text.teacher_max_length,
                               local_files_only=local_files_only)


def train_text_teacher(ctx: RunContext) -> dict:
    """Fine-tunes Bio_ClinicalBERT; this model is also the large-language-model baseline for text."""
    cfg = ctx.cfg
    datasets = build_datasets("text", ctx)
    train_loader = make_loader(datasets["train"], "text", cfg.train, train=True)
    val_loader = make_loader(datasets["val"], "text", cfg.train, train=False)
    test_loader = make_loader(datasets["test"], "text", cfg.train, train=False)

    teacher = build_text_teacher(ctx).to(ctx.device)
    task = TextTeacherTask(teacher, cfg.loss.label_smoothing)
    trainer = make_trainer(teacher, task, ctx, cfg.train.text_teacher_lr, cfg.train.text_teacher_epochs,
                           len(train_loader))
    ctx.logger.info("phase 1: text teacher (%s), %d visits", cfg.text.teacher_name, len(datasets["train"]))
    result = trainer.fit(train_loader, val_loader, cfg.train.text_teacher_epochs, patience=cfg.train.patience)
    save_checkpoint(ctx.checkpoint("teachers", "text"), ctx.checkpoint_state(teacher, modality="text"))
    probs, labels = trainer.predict(test_loader)
    report = {"fit": result, "test": per_source_metrics(probs, labels, dataset_sources(datasets["test"]))}
    write_report(ctx, "teacher_text", report)
    return report
