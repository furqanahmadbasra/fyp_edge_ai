"""Phase 5: availability-aware fusion on pseudo-sets, choice of beta, and the final QAT fine-tune."""

from __future__ import annotations

import numpy as np
from torch.utils.data import DataLoader

from ..constants import MODALITIES
from ..data import PseudoSetDataset, collate_pseudo_sets, make_cached_collate
from ..models.unimodal import encoder_dim
from ..quantization import set_quantization
from ..training import Trainer, freeze, unfreeze
from ..utils import save_checkpoint
from .calibration import calibrate
from .common import cached_banks, load_system, make_trainer, write_report
from .context import RunContext
from .data import build_datasets, configured_modalities
from .tasks import FinetuneTask, FusionTask

BETA_GRID = tuple(np.round(np.linspace(0.0, 1.0, 11), 2))


def _cached_set_loader(ctx: RunContext, banks: dict[str, dict], num_sets: int, seed: int,
                       conflict_prob: float) -> DataLoader:
    cfg = ctx.cfg
    sets = PseudoSetDataset({m: entry["bank"] for m, entry in banks.items()}, num_sets,
                            cfg.fusion.modality_dropout, conflict_prob, seed=seed)
    collate = make_cached_collate({m: encoder_dim(m, cfg) for m in MODALITIES})
    return DataLoader(sets, batch_size=cfg.train.batch_size * 4, collate_fn=collate)


def select_beta(trainer: Trainer, system, val_loader, grid=BETA_GRID) -> dict:
    """Chooses the weight of the fused-embedding classifier in Equation 7 by validation macro-F1."""
    scores = {}
    for beta in grid:
        system.fusion.set_beta(beta)
        scores[float(beta)] = trainer.evaluate(val_loader)["macro_f1"]
    best = max(scores, key=lambda b: (scores[b], -abs(b - 0.5)))
    system.fusion.set_beta(best)
    return {"beta": best, "val_macro_f1": scores}


def train_fusion(ctx: RunContext) -> dict:
    """Trains the shared classifier on training pseudo-sets. The reliability heads keep the weights
    learned on validation data, because branch predictions on the training split are over-confident."""
    cfg = ctx.cfg
    modalities = configured_modalities(ctx)
    datasets = {m: build_datasets(m, ctx) for m in modalities}
    system = load_system(ctx, "calibrated")
    train_banks = cached_banks(system, datasets, "train_eval", ctx, tag="calibrated", refresh=True)
    val_banks = cached_banks(system, datasets, "val", ctx, tag="calibrated")

    freeze(system)
    unfreeze(system.shared_head)
    frozen = [system.branches, system.projectors, system.adapter, system.reliability]
    seed = cfg.train.seed
    train_loader = _cached_set_loader(ctx, train_banks, cfg.train.pseudo_sets_per_epoch, seed,
                                      cfg.fusion.conflict_set_prob)
    val_loader = _cached_set_loader(ctx, val_banks, max(1000, cfg.train.pseudo_sets_per_epoch // 4), seed + 1, 0.0)
    task = FusionTask(system, cfg.loss, frozen)
    trainer = make_trainer(system, task, ctx, cfg.train.lr, cfg.train.epochs_fusion, len(train_loader),
                           trainable=system.shared_head)
    ctx.logger.info("phase 5: fusion on %d pseudo-sets per epoch", cfg.train.pseudo_sets_per_epoch)
    result = trainer.fit(train_loader, val_loader, cfg.train.epochs_fusion, patience=cfg.train.patience)
    result["beta"] = select_beta(trainer, system, val_loader)
    unfreeze(system)
    save_checkpoint(ctx.checkpoint("system", "fused"), ctx.checkpoint_state(system, modalities=modalities))
    write_report(ctx, "fusion", result)
    return result


def finetune_system(ctx: RunContext) -> dict:
    """Short end-to-end quantization-aware fine-tune on raw pseudo-sets, then recalibration on
    validation data (temperatures, reliability heads and beta) because the encoders have changed."""
    cfg = ctx.cfg
    modalities = configured_modalities(ctx)
    datasets = {m: build_datasets(m, ctx) for m in modalities}
    system = load_system(ctx, "fused")
    set_quantization(system, cfg.quant.enabled)
    unfreeze(system)
    freeze(system.reliability)

    seed = cfg.train.seed + 10
    train_sets = PseudoSetDataset({m: datasets[m]["train"] for m in modalities},
                                  max(1, cfg.train.pseudo_sets_per_epoch // 4), cfg.fusion.modality_dropout,
                                  cfg.fusion.conflict_set_prob, seed=seed)
    val_sets = PseudoSetDataset({m: datasets[m]["val"] for m in modalities},
                                max(500, cfg.train.pseudo_sets_per_epoch // 20), cfg.fusion.modality_dropout,
                                0.0, seed=seed + 1)
    loader_args = {"batch_size": cfg.train.batch_size, "collate_fn": collate_pseudo_sets,
                   "num_workers": cfg.train.num_workers, "persistent_workers": cfg.train.num_workers > 0}
    train_loader = DataLoader(train_sets, **loader_args)
    val_loader = DataLoader(val_sets, **loader_args)
    task = FinetuneTask(system, cfg.loss)
    trainer = make_trainer(system, task, ctx, cfg.train.lr_finetune, cfg.train.epochs_finetune, len(train_loader))
    ctx.logger.info("phase 5b: final quantization-aware fine-tune")
    result = trainer.fit(train_loader, val_loader, cfg.train.epochs_finetune, patience=cfg.train.patience)
    unfreeze(system)

    val_banks = cached_banks(system, datasets, "val", ctx, tag="final", refresh=True)
    result["recalibration"] = calibrate(system, val_banks, ctx.device)
    fusion_trainer = Trainer(system, FusionTask(system, cfg.loss, []), trainer.optimizer, device=ctx.device,
                             amp=cfg.train.amp, logger=ctx.logger)
    result["beta"] = select_beta(fusion_trainer, system,
                                 _cached_set_loader(ctx, val_banks, max(1000, cfg.train.pseudo_sets_per_epoch // 4),
                                                    seed + 2, 0.0))
    save_checkpoint(ctx.checkpoint("system", "final"), ctx.checkpoint_state(system, modalities=modalities))
    write_report(ctx, "finetune", result)
    return result
