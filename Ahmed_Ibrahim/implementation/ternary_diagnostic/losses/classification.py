"""Classification losses that accept hard labels or the soft labels produced by waveform mixing."""

import torch
import torch.nn.functional as F

from ..constants import IGNORE_INDEX


def soft_cross_entropy(logits: torch.Tensor, targets: torch.Tensor, label_smoothing: float = 0.0) -> torch.Tensor:
    """Cross-entropy against a target distribution [B, C]."""
    if label_smoothing > 0:
        targets = targets * (1.0 - label_smoothing) + label_smoothing / targets.shape[-1]
    return -(targets * torch.log_softmax(logits.float(), dim=-1)).sum(-1).mean()


def classification_loss(logits: torch.Tensor, targets: torch.Tensor, label_smoothing: float = 0.0,
                        class_weights: torch.Tensor | None = None) -> torch.Tensor:
    """Hard labels [B] (IGNORE_INDEX skipped) or soft labels [B, C]."""
    if targets.dim() == 2:
        return soft_cross_entropy(logits, targets, label_smoothing)
    if (targets != IGNORE_INDEX).sum() == 0:
        return logits.sum() * 0.0
    return F.cross_entropy(logits.float(), targets, weight=class_weights, ignore_index=IGNORE_INDEX,
                           label_smoothing=label_smoothing)


def one_hot(labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    return F.one_hot(labels.clamp_min(0), num_classes).float()
