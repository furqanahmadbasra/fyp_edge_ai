"""
Self-Contained 1.58-Bit Ternary Student Mamba + Exact 2-Bit Unpacker (CPU/GPU)
==============================================================================
Zero Colab / HuggingFace / Teacher dependencies.
Reloads your real 0.438 MB 2-bit packed file (`best_ternary_1_58bit_audio_encoder_packed.pt`)
bit-for-bit identically to Stage 5B-2.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio


def ste_ternary_weight(w: torch.Tensor, q_lambda: float = 1.0) -> torch.Tensor:
    gamma = w.abs().mean().clamp(min=1e-5)
    w_tern = torch.clamp(torch.round(w / gamma), -1.0, 1.0)
    w_q = w_tern * gamma
    if q_lambda >= 1.0:
        return w + (w_q - w).detach()
    if q_lambda <= 0.0:
        return w
    return (1.0 - q_lambda) * w + q_lambda * (w + (w_q - w).detach())


def ste_int8_activation(x: torch.Tensor, q_lambda: float = 1.0, dim: int = -1) -> torch.Tensor:
    if q_lambda <= 0.0:
        return x
    scale = x.abs().amax(dim=dim, keepdim=True).clamp(min=1e-5)
    x_q = torch.clamp(torch.round(x * (127.0 / scale)), -128.0, 127.0) * (scale / 127.0)
    if q_lambda >= 1.0:
        return x + (x_q - x).detach()
    return (1.0 - q_lambda) * x + q_lambda * (x + (x_q - x).detach())


class BitLinear(nn.Linear):
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__(in_features, out_features, bias=bias)
        self.q_lambda = 1.0
        self.is_unpacked_ternary = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_q = ste_int8_activation(x, q_lambda=self.q_lambda, dim=-1)
        w_q = self.weight if self.is_unpacked_ternary else ste_ternary_weight(self.weight, q_lambda=self.q_lambda)
        return F.linear(x_q, w_q, self.bias)


class BitConv1d(nn.Conv1d):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.q_lambda = 1.0
        self.is_unpacked_ternary = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_q = ste_int8_activation(x, q_lambda=self.q_lambda, dim=1)
        w_q = self.weight if self.is_unpacked_ternary else ste_ternary_weight(self.weight, q_lambda=self.q_lambda)
        return F.conv1d(x_q, w_q, self.bias, self.stride, self.padding, self.dilation, self.groups)


class StudentLogMelFrontend(nn.Module):
    def __init__(
        self,
        sample_rate: int = 4000,
        n_fft: int = 256,
        hop_length: int = 128,
        n_mels: int = 64,
        f_min: float = 50.0,
        f_max: float = 2000.0,
    ):
        super().__init__()
        self.mel_spec = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            win_length=n_fft,
            hop_length=hop_length,
            f_min=f_min,
            f_max=f_max,
            n_mels=n_mels,
            power=2.0,
            norm="slaney",
            mel_scale="slaney",
            center=True,
            pad_mode="reflect",
        )

    @torch.no_grad()
    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        if wav.ndim == 3:
            wav = wav.squeeze(1)
        S = self.mel_spec(wav.float())
        S_db = 10.0 * torch.log10(S.clamp(min=1e-10))
        mean = S_db.mean(dim=(1, 2), keepdim=True)
        std = S_db.std(dim=(1, 2), keepdim=True).clamp(min=1e-6)
        return (S_db - mean) / std


class TernaryMambaBlock(nn.Module):
    def __init__(
        self,
        d_model: int = 192,
        d_state: int = 16,
        expand: int = 2,
        d_conv: int = 4,
        reverse: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = int(d_model * expand)
        self.dt_rank = max(12, math.ceil(d_model / 16))
        self.reverse = bool(reverse)

        self.norm = nn.LayerNorm(d_model)
        self.in_proj = BitLinear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
            bias=True,
        )
        self.x_proj = BitLinear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = BitLinear(self.dt_rank, self.d_inner, bias=True)
        A = torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner, dtype=torch.float32))
        self.out_proj = BitLinear(self.d_inner, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.norm(x)
        if self.reverse:
            h = torch.flip(h, dims=[1])
        B_sz, T, _ = h.shape
        x_in, z = self.in_proj(h).chunk(2, dim=-1)
        u = F.silu(self.conv1d(x_in.transpose(1, 2))[:, :, :T])
        u_td = u.transpose(1, 2)
        dt_raw, B_ssm, C_ssm = torch.split(self.x_proj(u_td), [self.dt_rank, self.d_state, self.d_state], dim=-1)
        delta = F.softplus(self.dt_proj(dt_raw))
        A = -torch.exp(self.A_log.float())

        dA_btdn = torch.exp(delta.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0))
        dBu_btdn = (delta * u_td).unsqueeze(-1) * B_ssm.unsqueeze(2)

        state = torch.zeros(B_sz, self.d_inner, self.d_state, device=x.device, dtype=x.dtype)
        ys = []
        for t in range(T):
            state = dA_btdn[:, t] * state + dBu_btdn[:, t]
            ys.append((state * C_ssm[:, t].unsqueeze(1)).sum(dim=-1))
        y = torch.stack(ys, dim=1)

        y = (y + u_td * self.D.unsqueeze(0).unsqueeze(0)) * F.silu(z)
        out = self.out_proj(y)
        if self.reverse:
            out = torch.flip(out, dims=[1])
        return residual + self.drop(out)


class TernaryStudentMamba(nn.Module):
    """Exact Stage 5B-2 Deployable 1.58-Bit Ternary Student Mamba (1.21M params, 0.438 MB packed)."""

    def __init__(
        self,
        num_classes: int = 3,
        d_model: int = 192,
        d_state: int = 16,
        n_layers: int = 4,
        emb_dim: int = 256,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.emb_dim = emb_dim
        self.frontend = StudentLogMelFrontend(4000, 256, 128, 64, 50.0, 2000.0)
        self.stem = nn.Sequential(
            nn.Conv1d(64, d_model, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(8, d_model),
            nn.GELU(),
            BitConv1d(d_model, d_model, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, d_model),
            nn.GELU(),
        )
        self.layers = nn.ModuleList(
            [
                TernaryMambaBlock(d_model=d_model, d_state=d_state, expand=2, d_conv=4, reverse=(i % 2 == 1), dropout=0.0)
                for i in range(n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.emb_proj = nn.Sequential(
            BitLinear(d_model, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.GELU(),
        )
        self.head_drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(emb_dim, num_classes)

    def _masked_mean_topk_pool(self, x: torch.Tensor, valid_samples: torch.Tensor | None = None) -> torch.Tensor:
        B_sz, T, _ = x.shape
        if valid_samples is None:
            return 0.7 * x.mean(dim=1) + 0.3 * torch.topk(x, k=min(8, T), dim=1).values.mean(dim=1)
        valid_frames = torch.clamp((valid_samples.long() + 255) // 256, min=1, max=T)
        idx = torch.arange(T, device=x.device).unsqueeze(0)
        mask = (idx < valid_frames.unsqueeze(1)).unsqueeze(-1)
        mask_f = mask.to(x.dtype)
        mean_p = (x * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp_min(1.0)
        topk_p = torch.topk(x.masked_fill(~mask, -1e4), k=min(8, T), dim=1).values.clamp_min(-1e3).mean(dim=1)
        return 0.7 * mean_p + 0.3 * topk_p

    @torch.no_grad()
    def forward(self, wav: torch.Tensor, valid_samples: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        mel = self.frontend(wav)
        h = self.stem(mel).transpose(1, 2)
        for blk in self.layers:
            h = blk(h)
        h = self.final_norm(h)
        emb = self.emb_proj(self._masked_mean_topk_pool(h, valid_samples))  # (B, 256)
        logits = self.classifier(self.head_drop(emb))  # (B, 3)
        return logits, emb


def _unpack_ternary_2bit(packed_u8: torch.Tensor, shape: list[int]) -> torch.Tensor:
    n = int(np.prod(shape))
    c0 = packed_u8 & 0x03
    c1 = (packed_u8 >> 2) & 0x03
    c2 = (packed_u8 >> 4) & 0x03
    c3 = (packed_u8 >> 6) & 0x03
    vals = torch.stack([c0, c1, c2, c3], dim=1).reshape(-1)[:n]
    return (vals.to(torch.float32) - 1.0).reshape(shape)


@torch.no_grad()
def load_unpacked_ternary_student(packed_path: str | Path, map_device: str = "cpu") -> TernaryStudentMamba:
    """Reloads real 0.438 MB 2-bit packed ternary checkpoint into an eval-ready model."""
    payload = torch.load(str(packed_path), map_location="cpu", weights_only=False)
    model = TernaryStudentMamba(num_classes=3, d_model=192, d_state=16, n_layers=4, emb_dim=256)
    sd = model.state_dict()
    for k, info in payload["packed_ternary"].items():
        if k in sd:
            w_tern = _unpack_ternary_2bit(info["packed"], info["shape"])
            sd[k] = w_tern * info["gamma"].float()
    for k, v in payload["fp16_tensors"].items():
        if k in sd:
            sd[k] = v.float() if v.is_floating_point() else v
    model.load_state_dict(sd, strict=True)
    for m in model.modules():
        if isinstance(m, (BitLinear, BitConv1d)):
            m.q_lambda = 1.0
            m.is_unpacked_ternary = True
    return model.to(map_device).eval()
