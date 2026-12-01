"""Availability-aware set fusion (Equations 6 and 7 of the design document)."""

import torch
from torch import nn


def availability_weights(scores: torch.Tensor, available: torch.Tensor) -> torch.Tensor:
    """Softmax of the reliability scores [B, M] over the available modalities only.

    Missing modalities get weight 0; a row with nothing available gets all-zero weights.
    """
    available = available.bool()
    # A finite fill value keeps both the forward pass and the gradients free of NaN for empty rows.
    masked = scores.float().masked_fill(~available, torch.finfo(torch.float32).min)
    weights = torch.softmax(masked, dim=-1)
    return torch.where(available, weights, torch.zeros_like(weights)).to(scores.dtype)


class AvailabilityAwareFusion(nn.Module):
    """e_fused = sum_m alpha_m e_m;  logits = beta C(e_fused) + (1 - beta) sum_m alpha_m l_m."""

    def __init__(self, beta: float = 0.5) -> None:
        super().__init__()
        self.register_buffer("beta", torch.tensor(float(beta)))

    def forward(self, embeddings: torch.Tensor, scores: torch.Tensor,
                available: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """embeddings [B, M, D], scores/available [B, M] -> fused [B, D], weights [B, M]."""
        weights = availability_weights(scores, available)
        return (weights.unsqueeze(-1) * embeddings).sum(dim=1), weights

    def combine(self, shared_logits: torch.Tensor, unimodal_logits: torch.Tensor,
                weights: torch.Tensor) -> torch.Tensor:
        """shared [B, C], calibrated unimodal [B, M, C], weights [B, M] -> final logits [B, C]."""
        evidence = (weights.unsqueeze(-1) * unimodal_logits).sum(dim=1)
        beta = self.beta.to(shared_logits.dtype)
        return beta * shared_logits + (1.0 - beta) * evidence

    @torch.no_grad()
    def set_beta(self, value: float) -> None:
        self.beta.fill_(float(value))


def detect_conflict(unimodal_probs: torch.Tensor, available: torch.Tensor,
                    threshold: float = 0.7) -> torch.Tensor:
    """True where at least two available branches are confident (top probability >= threshold)
    and predict different classes. unimodal_probs [B, M, C], available [B, M] -> [B]."""
    top_prob, top_class = unimodal_probs.max(dim=-1)
    confident = available.bool() & (top_prob >= threshold)
    num_classes = unimodal_probs.shape[-1]
    votes = torch.zeros(top_class.shape[0], num_classes, device=top_class.device)
    votes.scatter_add_(1, top_class, confident.float())
    return (votes > 0).sum(dim=-1) >= 2
