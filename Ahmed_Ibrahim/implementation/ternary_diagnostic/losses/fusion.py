"""Losses for the reliability heads and the fused prediction."""

import torch
import torch.nn.functional as F

from ..config import LossConfig
from ..constants import IGNORE_INDEX
from .classification import classification_loss


def reliability_targets(unimodal_logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """1 where a branch's own prediction is correct: [B, M, C], [B] -> [B, M]."""
    return (unimodal_logits.argmax(-1) == labels.unsqueeze(1)).float()


def reliability_loss(reliability: torch.Tensor, unimodal_logits: torch.Tensor, labels: torch.Tensor,
                     available: torch.Tensor) -> torch.Tensor:
    """Binary cross-entropy of r_m against branch correctness, over available modalities only."""
    mask = available.bool()
    if not mask.any():
        return reliability.sum() * 0.0
    targets = reliability_targets(unimodal_logits.detach(), labels)
    return F.binary_cross_entropy_with_logits(reliability.float()[mask], targets[mask])


def fusion_loss(output, labels: torch.Tensor, cfg: LossConfig,
                reliability_weight: float = 0.5) -> tuple[torch.Tensor, dict[str, float]]:
    """CE on the final logits, auxiliary CE on the fused-embedding classifier and the reliability BCE."""
    final = classification_loss(output.logits, labels, cfg.label_smoothing)
    shared = classification_loss(output.shared_logits, labels, cfg.label_smoothing)
    reliability = reliability_loss(output.reliability, output.unimodal_logits, labels, output.available)
    total = final + cfg.aux_weight * shared + reliability_weight * reliability
    return total, {"final": final.item(), "shared": shared.item(), "reliability": reliability.item()}


def member_loss(unimodal_logits: torch.Tensor, member_labels: torch.Tensor,
                label_smoothing: float = 0.0) -> torch.Tensor:
    """Cross-entropy of each available branch against its own member's label: [B, M, C], [B, M]."""
    flat_labels = member_labels.reshape(-1)
    if (flat_labels != IGNORE_INDEX).sum() == 0:
        return unimodal_logits.sum() * 0.0
    return F.cross_entropy(unimodal_logits.reshape(-1, unimodal_logits.shape[-1]).float(), flat_labels,
                           ignore_index=IGNORE_INDEX, label_smoothing=label_smoothing)
