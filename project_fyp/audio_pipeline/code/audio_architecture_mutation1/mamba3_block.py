import torch
import torch.nn as nn

try:
    import audio.mamba3  # Patches mamba3_ssm with fast vectorized scan
except ImportError:
    pass

from mamba3_ssm import Mamba3


class Mamba3ResidualBlock(nn.Module):
    """Residual wrapper around the official Mamba3 mixer in MIMO mode."""

    def __init__(
        self,
        d_model: int = 256,
        d_state: int = 16,
        expand: int = 2,
        headdim: int = 64,
        mimo_rank: int = 1,
        rope_fraction: float = 0.5,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if mimo_rank <= 0 or 32 % mimo_rank != 0:
            raise ValueError("For the FP32 starter, choose mimo_rank dividing 32.")
        self.norm = nn.RMSNorm(d_model)
        self.mixer = Mamba3(
            d_model=d_model,
            d_state=d_state,
            expand=expand,
            headdim=headdim,
            is_mimo=True,
            mimo_rank=mimo_rank,
            rope_fraction=rope_fraction,
            dtype=torch.float32,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.dropout(self.mixer(self.norm(x)))
