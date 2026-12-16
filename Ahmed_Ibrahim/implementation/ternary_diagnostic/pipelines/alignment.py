"""Phase 3: shared semantic alignment on alternating single-modality batches."""

from __future__ import annotations

from ..models.system import TernaryDiagnostic
from ..quantization import set_quantization
from ..training import freeze
from ..utils import save_checkpoint
from .common import make_trainer, write_report
from .context import RunContext
from .data import build_datasets, configured_modalities, make_loader
from .tasks import AlignmentTask, RoundRobinLoader, TaggedLoader


def system_from_students(ctx: RunContext, modalities: tuple[str, ...]) -> TernaryDiagnostic:
    system = TernaryDiagnostic(ctx.cfg)
    for modality in modalities:
        system.branches[modality].load_state_dict(ctx.load_state("students", modality))
    set_quantization(system, ctx.cfg.quant.enabled)
    return system.to(ctx.device)


def train_alignment(ctx: RunContext, freeze_encoders: bool = True) -> dict:
    """Each batch updates its own projector together with the shared adapter, the prototypes and the
    shared classifier (and the unimodal heads). The encoders stay frozen by default."""
    cfg = ctx.cfg
    modalities = configured_modalities(ctx)
    datasets = {m: build_datasets(m, ctx) for m in modalities}
    system = system_from_students(ctx, modalities)
    if freeze_encoders:
        for branch in system.branches.values():
            freeze(branch.encoder)

    train_loader = RoundRobinLoader({m: make_loader(datasets[m]["train"], m, cfg.train, train=True)
                                     for m in modalities})
    val_loaders = {m: TaggedLoader(m, make_loader(datasets[m]["val"], m, cfg.train, train=False))
                   for m in modalities}
    task = AlignmentTask(system, cfg.loss, freeze_encoders)
    trainer = make_trainer(system, task, ctx, cfg.train.lr, cfg.train.epochs_alignment, len(train_loader))
    ctx.logger.info("phase 3: alignment over %s", ", ".join(modalities))
    result = trainer.fit(train_loader, val_loaders, cfg.train.epochs_alignment, patience=cfg.train.patience)
    save_checkpoint(ctx.checkpoint("system", "aligned"), ctx.checkpoint_state(system, modalities=modalities))
    write_report(ctx, "alignment", result)
    return result
