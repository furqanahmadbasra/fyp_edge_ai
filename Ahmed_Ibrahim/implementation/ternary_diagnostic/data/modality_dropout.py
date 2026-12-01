"""Modality dropout: randomly hides inputs so fusion learns to work with any subset."""

from __future__ import annotations

import random
from collections.abc import Sequence

import torch


def sample_available(candidates: Sequence[str], p_drop: float, rng: random.Random) -> list[str]:
    """Drops each candidate modality with probability `p_drop`, always keeping at least one."""
    kept = [m for m in candidates if rng.random() >= p_drop]
    return kept or [rng.choice(list(candidates))]


def drop_modalities(available: torch.Tensor, p_drop: float, generator: torch.Generator | None = None) -> torch.Tensor:
    """Batch version on an availability mask [B, M]; a row never loses its last modality."""
    available = available.bool()
    keep = torch.rand(available.shape, generator=generator, device="cpu").to(available.device) >= p_drop
    dropped = available & keep
    empty = ~dropped.any(dim=1) & available.any(dim=1)
    if empty.any():
        # Restore one random originally-available modality for each emptied row.
        scores = torch.rand(available.shape, generator=generator, device="cpu").to(available.device)
        choice = scores.masked_fill(~available, -1.0).argmax(dim=1)
        restore = torch.zeros_like(available)
        restore[torch.arange(available.shape[0], device=available.device), choice] = True
        dropped = dropped | (restore & empty.unsqueeze(1))
    return dropped
