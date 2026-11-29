"""Step 4: ternary ViT encoder (BitNet b1.58-style linear layers).

Input:  tensor (batch, 1, size, size)
Output: z_img (batch, emb_dim) and logits (batch, num_classes)

Requires PyTorch. Ternary (absmean) weights and 8-bit absmax activations use
straight-through estimators. Patch embedding, LayerNorms, positional embedding,
the output projection and the classifier stay in full precision.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BitLinear(nn.Linear):
    def __init__(self, in_features: int, out_features: int, bias: bool = True, act_bits: int = 8):
        super().__init__(in_features, out_features, bias=bias)
        self.act_bits = act_bits

    def _quant_weight(self, w: torch.Tensor) -> torch.Tensor:
        scale = w.abs().mean().clamp(min=1e-5)
        w_q = (w / scale).round().clamp(-1, 1)
        return w + (w_q * scale - w).detach()  # straight-through estimator

    def _quant_act(self, x: torch.Tensor) -> torch.Tensor:
        qmax = 2 ** (self.act_bits - 1) - 1
        scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / qmax
        x_q = (x / scale).round().clamp(-qmax, qmax)
        return x + (x_q * scale - x).detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(self._quant_act(x), self._quant_weight(self.weight), self.bias)


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: int, act_bits: int):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = BitLinear(dim, 3 * dim, act_bits=act_bits)
        self.attn_out = BitLinear(dim, dim, act_bits=act_bits)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp1 = BitLinear(dim, mlp_ratio * dim, act_bits=act_bits)
        self.mlp2 = BitLinear(mlp_ratio * dim, dim, act_bits=act_bits)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(b, n, 3, self.heads, c // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        attn = F.scaled_dot_product_attention(q, k, v)
        x = x + self.attn_out(attn.transpose(1, 2).reshape(b, n, c))
        x = x + self.mlp2(F.gelu(self.mlp1(self.norm2(x))))
        return x


class TernaryViTEncoder(nn.Module):
    def __init__(self, img_size: int = 224, patch: int = 16, in_chans: int = 1,
                 dim: int = 192, depth: int = 8, heads: int = 3, mlp_ratio: int = 4,
                 emb_dim: int = 256, act_bits: int = 8):
        super().__init__()
        n_patches = (img_size // patch) ** 2
        self.patch_embed = nn.Conv2d(in_chans, dim, kernel_size=patch, stride=patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches + 1, dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.blocks = nn.ModuleList([Block(dim, heads, mlp_ratio, act_bits) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, emb_dim)  # projects into the shared embedding space

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls_token.expand(x.size(0), -1, -1), x], dim=1) + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        return self.proj(self.norm(x)[:, 0])


class ImageBranch(nn.Module):
    """Returns (z_img, logits). num_classes=3 in dump mode, 4 in trained mode."""

    def __init__(self, num_classes: int = 3, emb_dim: int = 256, **encoder_kwargs):
        super().__init__()
        self.encoder = TernaryViTEncoder(emb_dim=emb_dim, **encoder_kwargs)
        self.classifier = nn.Linear(emb_dim, num_classes)

    def forward(self, x: torch.Tensor):
        z = self.encoder(x)
        return z, self.classifier(z)
