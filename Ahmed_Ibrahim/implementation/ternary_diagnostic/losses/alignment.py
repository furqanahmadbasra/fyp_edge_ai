"""Shared-space alignment objective (Equations 4 and 5) with VICReg variance and covariance terms."""

import torch
import torch.nn.functional as F

from ..config import LossConfig
from ..constants import IGNORE_INDEX
from .classification import classification_loss


def prototype_loss(prototype_logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """-log softmax of the cosine similarity to the correct prototype (logits already divided by tau)."""
    return F.cross_entropy(prototype_logits.float(), labels, ignore_index=IGNORE_INDEX)


def variance_loss(e: torch.Tensor, target: float = 1.0, eps: float = 1e-4) -> torch.Tensor:
    """Hinge on the per-dimension standard deviation, which prevents collapse to a constant."""
    if e.shape[0] < 2:
        return e.sum() * 0.0
    std = torch.sqrt(e.float().var(dim=0) + eps)
    return F.relu(target - std).mean()


def covariance_loss(e: torch.Tensor) -> torch.Tensor:
    """Sum of squared off-diagonal covariances divided by the dimension (decorrelates the features)."""
    n, d = e.shape
    if n < 2:
        return e.sum() * 0.0
    x = e.float() - e.float().mean(dim=0)
    cov = (x.t() @ x) / (n - 1)
    off_diagonal = cov - torch.diag(torch.diag(cov))
    return off_diagonal.pow(2).sum() / d


def alignment_loss(outputs: dict[str, torch.Tensor], labels: torch.Tensor,
                   cfg: LossConfig) -> tuple[torch.Tensor, dict[str, float]]:
    """L = L_shared + lambda_p L_proto + lambda_u L_unimodal + lambda_v (L_var + L_cov)."""
    shared = classification_loss(outputs["shared_logits"], labels, cfg.label_smoothing)
    proto = prototype_loss(outputs["prototype_logits"], labels)
    unimodal = classification_loss(outputs["logits"], labels, cfg.label_smoothing)
    e = outputs["shared_embedding"]
    var, cov = variance_loss(e), covariance_loss(e)
    total = (shared + cfg.proto_weight * proto + cfg.aux_weight * unimodal
             + cfg.var_weight * var + cfg.cov_weight * cov)
    parts = {"shared": shared.item(), "proto": proto.item(), "unimodal": unimodal.item(),
             "var": var.item(), "cov": cov.item()}
    return total, parts
