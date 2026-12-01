"""Phase 0 (radiograph branch): pre-train the FP32 teacher's encoder on ChestX-ray14's 14 findings.

The proposal trains the ternary vision transformer by distillation from a full-precision teacher pre-trained on
ChestX-ray14 (following BitMedViT). This phase does that: the encoder starts from ImageNet DeiT-Tiny weights, learns the
14 findings of every ChestX-ray14 image (multi-label, binary cross-entropy), and is then fine-tuned on the 4-class task by
phase 1 (`teachers`). Patients are split exactly as in the 4-class pipeline (`cxr14_assignment`), and the official test
patients are only used for the final report, so the test images of the later 4-class evaluation were never seen.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from ..data import CXR14_FINDINGS, FindingsRadiographDataset, scan_chestxray14, select
from ..evaluation import binary_auroc
from ..models.image import ImageEncoder, load_pretrained_encoder
from ..preprocessing import ImageAugment
from ..quantization import set_quantization
from ..training import EarlyStopping
from ..utils import save_checkpoint
from .common import make_trainer, write_report
from .context import RunContext
from .data import cxr14_assignment

SPLITS = ("train", "val", "test")


class FindingsModel(nn.Module):
    """Encoder followed by a linear layer with one output per finding."""

    def __init__(self, cfg) -> None:
        super().__init__()
        self.encoder = ImageEncoder(cfg.image, cfg.quant)
        self.head = nn.Linear(cfg.image.embed_dim, len(CXR14_FINDINGS))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(images))


class FindingsTask:
    def __init__(self, model: FindingsModel) -> None:
        self.model = model

    def training_step(self, batch: dict) -> tuple[torch.Tensor, dict[str, float]]:
        loss = F.binary_cross_entropy_with_logits(self.model(batch["image"]).float(), batch["findings"])
        return loss, {"bce": loss.item()}


def collate_findings(items: list[dict]) -> dict:
    return {"image": torch.stack([i["image"] for i in items]), "findings": torch.stack([i["findings"] for i in items]),
            "label": torch.tensor([int(i["label"]) for i in items]),  # 4-class label (or -100); only used for counting
            "quality": torch.stack([i["quality"] for i in items])}


@torch.no_grad()
def findings_auroc(model: FindingsModel, loader: DataLoader, device: torch.device) -> dict:
    """Per-finding AUROC and their mean (findings with no positive or no negative image are skipped)."""
    model.eval()
    scores, targets = [], []
    for batch in loader:
        scores.append(torch.sigmoid(model(batch["image"].to(device)).float()).cpu())
        targets.append(batch["findings"])
    scores, targets = torch.cat(scores).numpy(), torch.cat(targets).numpy()
    per = {name: float(binary_auroc(scores[:, i], targets[:, i] > 0.5)) for i, name in enumerate(CXR14_FINDINGS)}
    valid = [v for v in per.values() if not np.isnan(v)]
    return {"mean_auroc": float(np.mean(valid)) if valid else float("nan"), "per_finding": per,
            "n": int(len(targets)), "positives": {n: int(targets[:, i].sum()) for i, n in enumerate(CXR14_FINDINGS)}}


def pretrain_image(ctx: RunContext) -> dict:
    cfg = ctx.cfg
    if cfg.image.pretrain_epochs <= 0 or not cfg.paths.cxr14_root:
        ctx.logger.info("phase 0 skipped (image.pretrain_epochs=%d, cxr14_root %s)", cfg.image.pretrain_epochs,
                        "set" if cfg.paths.cxr14_root else "not set")
        return {}
    records = scan_chestxray14(cfg.paths.cxr14_root, keep_unmapped=True)
    if not records:
        raise ValueError(f"no ChestX-ray14 images found under {cfg.paths.cxr14_root}")
    assignment = cxr14_assignment(records, cfg.train.seed)
    parts = {name: select(records, assignment[name]) for name in SPLITS}
    cache = ctx.cache_dir("images")
    datasets = {
        name: FindingsRadiographDataset(parts[name], cfg.image, train=name == "train",
                                        augment=ImageAugment() if name == "train" else None, cache_dir=cache,
                                        seed=cfg.train.seed)
        for name in SPLITS
    }
    workers = cfg.train.num_workers

    def loader(name: str, train: bool) -> DataLoader:
        return DataLoader(datasets[name], batch_size=cfg.train.batch_size if train else 2 * cfg.train.batch_size,
                          shuffle=train, num_workers=workers, collate_fn=collate_findings, drop_last=train,
                          persistent_workers=workers > 0)

    train_loader, val_loader, test_loader = loader("train", True), loader("val", False), loader("test", False)
    ctx.logger.info("phase 0: ChestX-ray14 pre-training on %d / %d / %d images (train / val / test)",
                    *(len(datasets[n]) for n in SPLITS))

    model = FindingsModel(cfg).to(ctx.device)
    set_quantization(model, False)  # FP32 teacher
    if cfg.image.pretrained:
        info = load_pretrained_encoder(model.encoder, cfg.image.pretrained)
        ctx.logger.info("encoder starts from %s (%d tensors loaded)", cfg.image.pretrained, info["loaded"])
    trainer = make_trainer(model, FindingsTask(model), ctx, cfg.train.lr, cfg.image.pretrain_epochs, len(train_loader))
    stopper, best, history = EarlyStopping(cfg.train.patience, "max"), None, []
    for epoch in range(1, cfg.image.pretrain_epochs + 1):
        logs = trainer.train_epoch(train_loader, epoch)
        val = findings_auroc(model, val_loader, ctx.device)
        improved = stopper.step(val["mean_auroc"])
        history.append({"epoch": epoch, "train_bce": logs.get("bce"), "val_mean_auroc": val["mean_auroc"]})
        ctx.logger.info("pretrain epoch %d  bce=%.4f  val mean AUROC=%.4f%s", epoch, logs.get("bce", float("nan")),
                        val["mean_auroc"], "  (best)" if improved else "")
        if improved:
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if stopper.should_stop:
            break
    model.load_state_dict(best)
    save_checkpoint(ctx.checkpoint("teachers", "image_pretrain"), ctx.checkpoint_state(model.encoder, modality="image"))
    report = {"history": history, "val": findings_auroc(model, val_loader, ctx.device),
              "test": findings_auroc(model, test_loader, ctx.device),  # the official test patients, read once
              "images": {name: len(datasets[name]) for name in SPLITS}}
    write_report(ctx, "pretrain_image", report)
    ctx.logger.info("ChestX-ray14 test mean AUROC over %d findings: %.4f", len(CXR14_FINDINGS),
                    report["test"]["mean_auroc"])
    return report
