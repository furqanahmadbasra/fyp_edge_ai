"""Helpers shared by the phase pipelines: trainer construction, reporting and embedding banks."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ..constants import MODALITIES
from ..data import EmbeddingBank
from ..evaluation import classification_metrics
from ..models.system import TernaryDiagnostic
from ..quantization import set_quantization
from ..training import Trainer, build_optimizer, warmup_cosine
from ..utils import save_json
from .context import RunContext
from .data import make_loader


def make_trainer(model: nn.Module, task, ctx: RunContext, lr: float, epochs: int, steps_per_epoch: int,
                 callbacks: Sequence = (), trainable: nn.Module | None = None) -> Trainer:
    """AdamW + warm-up cosine schedule over the whole run. `trainable` defaults to `model`."""
    t = ctx.cfg.train
    optimizer = build_optimizer(trainable or model, lr, t.weight_decay)
    scheduler = warmup_cosine(optimizer, t.warmup_steps, max(1, epochs * steps_per_epoch))
    return Trainer(model, task, optimizer, scheduler, ctx.device, t.amp, t.grad_clip, t.log_every,
                   callbacks, ctx.logger)


def per_source_metrics(probs: np.ndarray, labels: np.ndarray, sources: Sequence[str]) -> dict:
    """Metrics for the whole split and separately for every dataset it contains."""
    sources = np.asarray(sources)
    out = {"all": classification_metrics(probs, labels)}
    for source in sorted(set(sources.tolist())):
        keep = sources == source
        if keep.sum() and len(set(sources.tolist())) > 1:
            out[source] = classification_metrics(probs[keep], labels[keep])
    return out


def dataset_sources(dataset: Dataset) -> list[str]:
    return dataset.sources()


def write_report(ctx: RunContext, name: str, report: dict) -> None:
    path = ctx.report(name)
    save_json(path, report)
    ctx.logger.info("report written to %s", path)


def load_system(ctx: RunContext, checkpoint: str) -> TernaryDiagnostic:
    """Rebuilds the system from a checkpoint; the quantization mode is not part of the state dict."""
    system = TernaryDiagnostic(ctx.cfg)
    system.load_state_dict(ctx.load_state("system", checkpoint))
    set_quantization(system, ctx.cfg.quant.enabled)
    return system.to(ctx.device)


@torch.no_grad()
def compute_bank(system: TernaryDiagnostic, modality: str, dataset: Dataset, ctx: RunContext) -> dict:
    """Runs one encoder over a dataset: branch embeddings, quality features, labels and raw logits."""
    system.eval()
    loader = make_loader(dataset, modality, ctx.cfg.train, train=False, batch_size=ctx.cfg.train.batch_size)
    branch = system.branches[modality]
    embeddings, quality, labels, logits = [], [], [], []
    for batch in loader:
        inputs = {k: v.to(ctx.device) if torch.is_tensor(v) else v for k, v in batch.items()}
        z = branch.embed(inputs)
        embeddings.append(z.float().cpu())
        logits.append(branch.head(z).float().cpu())
        quality.append(batch["quality"].float())
        labels.append(batch["label"])
    bank = EmbeddingBank(torch.cat(embeddings), torch.cat(quality), torch.cat(labels))
    return {"bank": bank, "logits": torch.cat(logits)}


def cached_banks(system: TernaryDiagnostic, datasets: dict[str, dict[str, Dataset]], split: str,
                 ctx: RunContext, tag: str, refresh: bool = False) -> dict[str, dict]:
    """Embedding banks for every modality on one split, stored under cache/banks/<tag>_<modality>_<split>.pt."""
    out = {}
    for modality in MODALITIES:
        if modality not in datasets or split not in datasets[modality]:
            continue
        path = ctx.cache_dir("banks") / f"{tag}_{modality}_{split}.pt"
        if path.exists() and not refresh:
            state = torch.load(path, weights_only=False)
            out[modality] = {"bank": EmbeddingBank.from_state(state["bank"]), "logits": state["logits"]}
            continue
        result = compute_bank(system, modality, datasets[modality][split], ctx)
        torch.save({"bank": result["bank"].state(), "logits": result["logits"]}, path)
        out[modality] = result
    return out


def predict_loader(model_fn, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Collects softmax probabilities of `model_fn(batch)` (which returns logits) and labels."""
    probs, labels = [], []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            probs.append(model_fn(batch).float().softmax(-1).cpu())
            labels.append(batch["label"].cpu())
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()
