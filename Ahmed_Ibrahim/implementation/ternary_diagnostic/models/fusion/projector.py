"""Shared semantic space: per-modality projectors, one shared adapter and learnable class prototypes."""

import torch
from torch import nn

from ..common import l2_normalize


class ModalityProjector(nn.Module):
    """Linear -> GELU -> LayerNorm -> Linear -> L2 normalisation (one per modality)."""

    def __init__(self, in_dim: int, dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, dim), nn.GELU(), nn.LayerNorm(dim), nn.Linear(dim, dim))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return l2_normalize(self.net(z))


class SharedAdapter(nn.Module):
    """u -> LayerNorm(u + MLP(u)); the same weights are applied to every modality."""

    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        self.norm = nn.LayerNorm(dim)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        return self.norm(u + self.mlp(u))


class ClassPrototypes(nn.Module):
    """One learnable prototype per class; logits are cosine similarities divided by a temperature."""

    def __init__(self, num_classes: int, dim: int, temperature: float = 0.1) -> None:
        super().__init__()
        self.prototypes = nn.Parameter(torch.randn(num_classes, dim) / dim ** 0.5)
        self.temperature = temperature

    def forward(self, e: torch.Tensor) -> torch.Tensor:
        return l2_normalize(e) @ l2_normalize(self.prototypes).t() / self.temperature
