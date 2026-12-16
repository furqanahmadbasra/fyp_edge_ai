"""Chest radiograph encoder: a compact ViT with ternary attention and MLP weights (ViT-1.58b style)."""

import torch
from torch import nn

from ...config import ImageConfig, QuantConfig
from ..transformer import TernaryTransformerBlock


class PatchEmbedding(nn.Module):
    """Non-overlapping patch projection; kept at INT8 as a sensitive input boundary layer."""

    def __init__(self, in_channels: int, dim: int, patch_size: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_channels, dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.proj(images).flatten(2).transpose(1, 2)


class ImageEncoder(nn.Module):
    def __init__(self, cfg: ImageConfig, quant: QuantConfig | None = None) -> None:
        super().__init__()
        quant = quant or QuantConfig()
        if cfg.image_size % cfg.patch_size:
            raise ValueError("image_size must be divisible by patch_size")
        self.cfg = cfg
        num_patches = (cfg.image_size // cfg.patch_size) ** 2
        self.patch_embed = PatchEmbedding(cfg.in_channels, cfg.dim, cfg.patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, cfg.dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, cfg.dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        hidden = int(cfg.dim * cfg.mlp_ratio)
        self.blocks = nn.ModuleList([
            TernaryTransformerBlock(cfg.dim, cfg.heads, hidden, cfg.dropout, quant.activation_bits, quant.eps, cfg.bias)
            for _ in range(cfg.depth)
        ])
        self.norm = nn.LayerNorm(cfg.dim)
        self.out = nn.Linear(cfg.dim, cfg.embed_dim)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """images [B, C, H, W] -> image embedding z_i [B, embed_dim]."""
        x = self.patch_embed(images)
        x = torch.cat([self.cls_token.expand(x.shape[0], -1, -1), x], dim=1) + self.pos_embed
        for block in self.blocks:
            x = block(x)
        return self.out(self.norm(x[:, 0]))
