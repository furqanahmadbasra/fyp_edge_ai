"""Raw-waveform audio encoder: SincNet -> ternary residual 1D CNN -> state-space layers -> attentive pooling."""

import torch
from torch import nn

from ...config import AudioConfig, QuantConfig
from ...quantization import BitLinear
from ..common import AttentiveStatsPool, RMSNorm
from .cnn import TernaryCNN1d
from .sincnet import SincConv1d
from .ssm import SSMLayer


class AudioEncoder(nn.Module):
    def __init__(self, cfg: AudioConfig, quant: QuantConfig | None = None) -> None:
        super().__init__()
        quant = quant or QuantConfig()
        bits, eps = quant.activation_bits, quant.eps
        self.cfg = cfg
        self.sinc = SincConv1d(cfg.sinc_filters, cfg.sinc_kernel, cfg.sample_rate, cfg.sinc_stride,
                               cfg.sinc_min_low_hz, cfg.sinc_min_band_hz)
        self.sinc_norm = nn.BatchNorm1d(cfg.sinc_filters)
        self.sinc_act = nn.LeakyReLU(0.2)
        self.cnn = TernaryCNN1d(cfg.sinc_filters, cfg.cnn_channels, cfg.cnn_kernels, bits, eps)
        self.token_proj = BitLinear(self.cnn.out_channels, cfg.d_model, activation_bits=bits, eps=eps)
        self.layers = nn.ModuleList([
            SSMLayer(cfg.d_model, cfg.ssm_variant, cfg.bidirectional, cfg.d_state, cfg.expand, cfg.head_dim,
                     cfg.d_conv, cfg.chunk_size, bits, eps, cfg.dt_bc_precision)
            for _ in range(cfg.ssm_blocks)
        ])
        self.final_norm = RMSNorm(cfg.d_model)
        self.pool = AttentiveStatsPool(cfg.d_model, cfg.pool_hidden)
        self.out = nn.Linear(2 * cfg.d_model, cfg.embed_dim)

    def tokens(self, waveform: torch.Tensor) -> torch.Tensor:
        """waveform [B, S] -> token sequence [B, T, d_model]."""
        x = self.sinc_act(self.sinc_norm(self.sinc(waveform.unsqueeze(1)).abs()))
        x = self.token_proj(self.cnn(x).transpose(1, 2))
        for layer in self.layers:
            x = layer(x)
        return self.final_norm(x)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """waveform [B, S] -> audio embedding z_a [B, embed_dim]."""
        return self.out(self.pool(self.tokens(waveform)))

    def num_tokens(self, num_samples: int) -> int:
        length = -(-num_samples // self.cfg.sinc_stride)
        for _ in self.cfg.cnn_channels:
            length = (length - 1) // 2 + 1
        return length
