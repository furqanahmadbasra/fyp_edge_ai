"""Six-layer ternary transformer for structured triage tokens (the distilled student)."""

import torch
from torch import nn

from ...config import QuantConfig, TextConfig
from ..common import masked_mean
from ..transformer import TernaryTransformerBlock


class TextEncoder(nn.Module):
    """No positional embeddings: each token already names its field, so the record is an unordered set."""

    def __init__(self, cfg: TextConfig, quant: QuantConfig | None = None) -> None:
        super().__init__()
        quant = quant or QuantConfig()
        self.cfg = cfg
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.dim, padding_idx=0)
        self.blocks = nn.ModuleList([
            TernaryTransformerBlock(cfg.dim, cfg.heads, cfg.ffn_dim, cfg.dropout, quant.activation_bits, quant.eps)
            for _ in range(cfg.depth)
        ])
        self.norm = nn.LayerNorm(cfg.dim)
        self.out = nn.Identity() if cfg.embed_dim == cfg.dim else nn.Linear(cfg.dim, cfg.embed_dim)

    def forward(self, ids: torch.Tensor, mask: torch.Tensor, return_hidden: bool = False):
        """ids, mask [B, L] -> z_t [B, embed_dim] (and pooled per-layer states for distillation)."""
        mask = mask.bool()
        # A record with no tokens attends to its pad token so attention stays finite; fusion ignores it.
        mask = mask.clone()
        mask[:, 0] |= ~mask.any(dim=1)
        x = self.embedding(ids)
        hidden = []
        for block in self.blocks:
            x = block(x, mask)
            if return_hidden:
                hidden.append(masked_mean(x, mask))
        z = self.out(masked_mean(self.norm(x), mask))
        return (z, hidden) if return_hidden else z
