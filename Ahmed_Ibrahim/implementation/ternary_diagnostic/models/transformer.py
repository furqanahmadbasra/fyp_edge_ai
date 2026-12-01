"""Pre-norm transformer block whose projections are ternary BitLinear layers (ViT-1.58b / text student)."""

import torch
import torch.nn.functional as F
from torch import nn

from ..quantization import BitLinear


class TernaryAttention(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float = 0.0, activation_bits: int = 8, eps: float = 1e-5,
                 bias: bool = False):
        super().__init__()
        if dim % heads:
            raise ValueError(f"dim={dim} must be divisible by heads={heads}")
        self.heads = heads
        self.head_dim = dim // heads
        self.dropout = dropout
        self.q = BitLinear(dim, dim, bias=bias, activation_bits=activation_bits, eps=eps)
        self.k = BitLinear(dim, dim, bias=bias, activation_bits=activation_bits, eps=eps)
        self.v = BitLinear(dim, dim, bias=bias, activation_bits=activation_bits, eps=eps)
        self.o = BitLinear(dim, dim, bias=bias, activation_bits=activation_bits, eps=eps)

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        return x.view(b, t, self.heads, self.head_dim).transpose(1, 2)

    def forward(self, x: torch.Tensor, key_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, t, d = x.shape
        attn_mask = key_mask[:, None, None, :] if key_mask is not None else None
        out = F.scaled_dot_product_attention(
            self._split(self.q(x)), self._split(self.k(x)), self._split(self.v(x)),
            attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0,
        )
        return self.o(out.transpose(1, 2).reshape(b, t, d))


class TernaryMLP(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float = 0.0, activation_bits: int = 8, eps: float = 1e-5,
                 bias: bool = False):
        super().__init__()
        self.fc1 = BitLinear(dim, hidden, bias=bias, activation_bits=activation_bits, eps=eps)
        self.fc2 = BitLinear(hidden, dim, bias=bias, activation_bits=activation_bits, eps=eps)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.drop(F.gelu(self.fc1(x))))


class TernaryTransformerBlock(nn.Module):
    """x + Attn(LN(x)); x + MLP(LN(x)). Softmax, LayerNorm and residuals stay at higher precision."""

    def __init__(self, dim: int, heads: int, mlp_hidden: int, dropout: float = 0.0,
                 activation_bits: int = 8, eps: float = 1e-5, bias: bool = False) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = TernaryAttention(dim, heads, dropout, activation_bits, eps, bias)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = TernaryMLP(dim, mlp_hidden, dropout, activation_bits, eps, bias)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, key_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.drop(self.attn(self.norm1(x), key_mask))
        return x + self.drop(self.mlp(self.norm2(x)))
