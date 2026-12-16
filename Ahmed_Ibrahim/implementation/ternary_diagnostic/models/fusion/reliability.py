"""Reliability heads: estimate how far each available modality can be trusted for this patient."""

import math

import torch
from torch import nn

PREDICTION_FEATURES = 2


def prediction_features(logits: torch.Tensor) -> torch.Tensor:
    """[B, C] logits -> [B, 2]: normalised entropy and top probability of the prediction."""
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    probs = log_probs.exp()
    entropy = -(probs * log_probs).sum(-1) / math.log(logits.shape[-1])
    return torch.stack([entropy, probs.max(-1).values], dim=-1)


class ReliabilityHead(nn.Module):
    """[embedding, quality features, entropy, top probability] -> hidden -> reliability logit r_m."""

    def __init__(self, dim: int, quality_features: int, hidden: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim + quality_features + PREDICTION_FEATURES, hidden), nn.GELU(), nn.Linear(hidden, 1)
        )

    def forward(self, embedding: torch.Tensor, quality: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        features = torch.cat([embedding, quality.to(embedding.dtype),
                              prediction_features(logits).to(embedding.dtype)], dim=-1)
        return self.net(features).squeeze(-1)
