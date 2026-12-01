"""Fusion baselines: concatenation with zero imputation, and averaging of the available probabilities."""

import torch
from torch import nn

from ..constants import MODALITIES, NUM_CLASSES


def mean_probability_fusion(unimodal_probs: torch.Tensor, available: torch.Tensor) -> torch.Tensor:
    """Average of the calibrated probabilities of the available branches: [B, M, C], [B, M] -> [B, C]."""
    weights = available.float().unsqueeze(-1)
    return (unimodal_probs * weights).sum(1) / weights.sum(1).clamp_min(1.0)


def product_of_experts_fusion(unimodal_probs: torch.Tensor, available: torch.Tensor,
                              class_prior: torch.Tensor | None = None, eps: float = 1e-6) -> torch.Tensor:
    """Naive-Bayes combination of the available branches, with no trained parameters.

    p(y | x_1..x_M) is proportional to p(y)^(1-M) * prod_m p(y | x_m), valid when the modalities are conditionally
    independent given the class. Missing branches are left out (M counts the available ones). This is exactly the
    assumption the class-consistent pseudo-sets build in, so a learned fusion has to beat this baseline on them to show
    that it learned anything beyond it. [B, M, C], [B, M] -> [B, C].
    """
    available = available.float()
    count = available.sum(1, keepdim=True)
    log_p = unimodal_probs.clamp_min(eps).log()
    num_classes = unimodal_probs.shape[-1]
    prior = (torch.full((num_classes,), 1.0 / num_classes, device=unimodal_probs.device)
             if class_prior is None else class_prior.to(unimodal_probs.device).clamp_min(eps))
    score = (log_p * available.unsqueeze(-1)).sum(1) + (1.0 - count) * prior.log().unsqueeze(0)
    return score.softmax(-1)


class ConcatFusionBaseline(nn.Module):
    """Concatenates the branch embeddings, replacing missing ones with zeros, followed by an MLP."""

    def __init__(self, dims: dict[str, int], hidden: int = 256, num_classes: int = NUM_CLASSES,
                 dropout: float = 0.1) -> None:
        super().__init__()
        self.modalities = tuple(m for m in MODALITIES if m in dims)
        total = sum(dims[m] for m in self.modalities)
        self.net = nn.Sequential(nn.LayerNorm(total), nn.Linear(total, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, num_classes))

    def forward(self, embeddings: dict[str, torch.Tensor], available: torch.Tensor) -> torch.Tensor:
        parts = [embeddings[m] * available[:, MODALITIES.index(m)].unsqueeze(-1).to(embeddings[m].dtype)
                 for m in self.modalities]
        return self.net(torch.cat(parts, dim=-1))


class ConcatFusionTask:
    def __init__(self, model: ConcatFusionBaseline, label_smoothing: float = 0.0) -> None:
        self.model = model
        self.label_smoothing = label_smoothing

    def training_step(self, batch):
        logits = self.model(batch.embeddings, batch.available)
        return nn.functional.cross_entropy(logits, batch.labels, label_smoothing=self.label_smoothing), {}

    def predict(self, batch):
        return self.model(batch.embeddings, batch.available).softmax(-1), batch.labels
