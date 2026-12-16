"""Learning-rate schedule. NumPy-free, no PyTorch needed.

Cosine decay from base_lr at epoch 1 down to min_lr_frac * base_lr at the last epoch.
The rate is computed from the epoch number, so resuming from last.pt gives the same schedule.
"""
from __future__ import annotations

import math


def cosine_lr(base_lr: float, epoch: int, total_epochs: int, min_lr_frac: float = 0.05) -> float:
    if total_epochs <= 1:
        return base_lr
    progress = (epoch - 1) / (total_epochs - 1)
    return base_lr * (min_lr_frac + (1 - min_lr_frac) * 0.5 * (1 + math.cos(math.pi * progress)))
