"""Selective state-space layers written in plain PyTorch, so they run on Windows and CPUs without custom kernels.

variant="mamba2": selective SSD mixer with a scalar decay per head (Mamba-2 formulation).
variant="mamba3": adds exponential-trapezoidal discretization and rotary (complex-valued) state updates
                  from Mamba-3 (Lahoti et al., ICLR 2026); the MIMO formulation is not implemented.
variant="mamba":  original Mamba selective scan (Gu and Dao, 2023), kept as the fallback block.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

from ...quantization import BitLinear
from ..common import RMSNorm


def segsum(x: torch.Tensor) -> torch.Tensor:
    """out[..., i, j] = sum(x[..., j+1 : i+1]) for j <= i and -inf above the diagonal."""
    length = x.size(-1)
    expanded = x.unsqueeze(-1).expand(*x.shape, length)
    strict = torch.tril(torch.ones(length, length, dtype=torch.bool, device=x.device), diagonal=-1)
    sums = torch.cumsum(expanded.masked_fill(~strict, 0.0), dim=-2)
    lower = torch.tril(torch.ones(length, length, dtype=torch.bool, device=x.device), diagonal=0)
    return sums.masked_fill(~lower, float("-inf"))


def ssd_scan(x: torch.Tensor, log_decay: torch.Tensor, B: torch.Tensor, C: torch.Tensor, chunk_size: int,
             initial_state: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunked scan of h_t = exp(a_t) h_{t-1} + x_t B_t^T, y_t = h_t C_t.

    Shapes: x [b, l, h, p] (already scaled), log_decay [b, l, h] (<= 0), B and C [b, l, h, n].
    Returns y [b, l, h, p] and the final state [b, h, p, n]. Every exponent is <= 0, so it cannot overflow.
    """
    b, length, heads, p = x.shape
    n = B.shape[-1]
    pad = (-length) % chunk_size
    if pad:
        x = F.pad(x, (0, 0, 0, 0, 0, pad))
        B = F.pad(B, (0, 0, 0, 0, 0, pad))
        C = F.pad(C, (0, 0, 0, 0, 0, pad))
        log_decay = F.pad(log_decay, (0, 0, 0, pad))
    chunks = x.shape[1] // chunk_size
    x = x.reshape(b, chunks, chunk_size, heads, p)
    B = B.reshape(b, chunks, chunk_size, heads, n)
    C = C.reshape(b, chunks, chunk_size, heads, n)
    a = log_decay.reshape(b, chunks, chunk_size, heads).permute(0, 3, 1, 2)
    a_cum = torch.cumsum(a, dim=-1)

    scores = torch.einsum("bclhn,bcshn->bhcls", C, B) * torch.exp(segsum(a))
    y_intra = torch.einsum("bhcls,bcshp->bclhp", scores, x)

    decay_to_end = torch.exp(a_cum[..., -1:] - a_cum)
    chunk_states = torch.einsum("bclhn,bhcl,bclhp->bchpn", B, decay_to_end, x)
    if initial_state is None:
        initial_state = torch.zeros_like(chunk_states[:, 0])
    chunk_states = torch.cat([initial_state.unsqueeze(1), chunk_states], dim=1)
    chunk_decay = torch.exp(segsum(F.pad(a_cum[..., -1], (1, 0))))
    states = torch.einsum("bhzc,bchpn->bzhpn", chunk_decay, chunk_states)
    final_state, entering = states[:, -1], states[:, :-1]
    y_inter = torch.einsum("bclhn,bchpn,bhcl->bclhp", C, entering, torch.exp(a_cum))

    y = (y_intra + y_inter).reshape(b, chunks * chunk_size, heads, p)[:, :length]
    return y, final_state


def ssd_scan_reference(x: torch.Tensor, log_decay: torch.Tensor, B: torch.Tensor, C: torch.Tensor) -> torch.Tensor:
    """Step-by-step version of `ssd_scan`, used to verify it."""
    b, length, heads, p = x.shape
    state = x.new_zeros(b, heads, p, B.shape[-1])
    outputs = []
    for t in range(length):
        state = state * torch.exp(log_decay[:, t])[..., None, None] + x[:, t, :, :, None] * B[:, t, :, None, :]
        outputs.append((state * C[:, t, :, None, :]).sum(-1))
    return torch.stack(outputs, dim=1)


def rotate_pairs(v: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Rotates consecutive pairs of the last dimension of `v` by `angle` (shape [..., n/2])."""
    even, odd = v[..., 0::2], v[..., 1::2]
    cos, sin = angle.cos(), angle.sin()
    return torch.stack([even * cos - odd * sin, even * sin + odd * cos], dim=-1).flatten(-2)


def selective_mix(x: torch.Tensor, dt: torch.Tensor, A: torch.Tensor, B: torch.Tensor, C: torch.Tensor,
                  lam: torch.Tensor | None = None, omega: torch.Tensor | None = None, chunk_size: int = 64) -> torch.Tensor:
    """State-space mixing for x [b, l, h, p], dt [b, l, h] > 0, A [h] < 0, B and C [b, l, h, n].

    `lam` [b, l, h] in (0, 1) turns on the trapezoidal rule
        h_t = a_t R_t h_{t-1} + (1 - lam_t) dt_t a_t R_t B_{t-1} x_{t-1} + lam_t dt_t B_t x_t,
    and `omega` [h, n/2] turns on rotary states R_t = rotation(dt_t * omega), i.e. complex eigenvalues.
    """
    log_decay = dt * A
    if omega is not None:
        phase = torch.cumsum(dt.unsqueeze(-1) * omega, dim=1)
        B, C = rotate_pairs(B, -phase), rotate_pairs(C, -phase)
    if lam is None:
        y, _ = ssd_scan(x * dt.unsqueeze(-1), log_decay, B, C, chunk_size)
        return y
    # The previous-input term of step t+1 is folded into the input scale of step t,
    # then removed again from y_t, where it does not belong yet.
    carry = F.pad(((1.0 - lam) * dt)[:, 1:], (0, 0, 0, 1))
    y, _ = ssd_scan(x * (lam * dt + carry).unsqueeze(-1), log_decay, B, C, chunk_size)
    return y - ((C * B).sum(-1) * carry).unsqueeze(-1) * x


def selective_mix_reference(x: torch.Tensor, dt: torch.Tensor, A: torch.Tensor, B: torch.Tensor, C: torch.Tensor,
                            lam: torch.Tensor | None = None, omega: torch.Tensor | None = None) -> torch.Tensor:
    """Direct recurrence with an explicitly rotating state; the definition `selective_mix` must match."""
    b, length, heads, p = x.shape
    state = x.new_zeros(b, heads, p, B.shape[-1])
    previous = torch.zeros_like(state)
    outputs = []
    for t in range(length):
        alpha = torch.exp(dt[:, t] * A)[..., None, None]
        dt_t = dt[:, t][..., None, None]
        current = x[:, t, :, :, None] * B[:, t, :, None, :]

        def transition(s: torch.Tensor) -> torch.Tensor:
            return rotate_pairs(s, (dt[:, t, :, None] * omega)[:, :, None, :]) if omega is not None else s

        if lam is None:
            state = alpha * transition(state) + dt_t * current
        else:
            lam_t = lam[:, t][..., None, None]
            state = alpha * transition(state + (1.0 - lam_t) * dt_t * previous) + lam_t * dt_t * current
        previous = current
        outputs.append((state * C[:, t, :, None, :]).sum(-1))
    return torch.stack(outputs, dim=1)


def _inverse_softplus(y: torch.Tensor) -> torch.Tensor:
    return y + torch.log(-torch.expm1(-y))


def _init_dt(size: int, dt_min: float, dt_max: float) -> torch.Tensor:
    log_dt = torch.rand(size) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
    return torch.exp(log_dt).clamp(min=1e-4)


class SSDMixer(nn.Module):
    """Mamba-2/3 style mixer: ternary in/out projections, FP16 recurrence parameters, INT8 short convolution."""

    def __init__(self, d_model: int, d_state: int = 16, expand: int = 2, head_dim: int = 64, d_conv: int = 4,
                 chunk_size: int = 64, variant: str = "mamba3", activation_bits: int = 8, eps: float = 1e-5,
                 dt_min: float = 1e-3, dt_max: float = 1e-1, dt_bc_precision: str = "ternary") -> None:
        super().__init__()
        if dt_bc_precision not in ("ternary", "int8"):
            raise ValueError("dt_bc_precision must be 'ternary' or 'int8'")
        if variant not in ("mamba2", "mamba3"):
            raise ValueError(f"unsupported SSD variant {variant!r}")
        self.d_inner = expand * d_model
        if self.d_inner % head_dim:
            raise ValueError("expand * d_model must be divisible by head_dim")
        self.heads = self.d_inner // head_dim
        self.head_dim = head_dim
        self.d_state = d_state
        self.chunk_size = chunk_size
        self.mamba3 = variant == "mamba3"
        if self.mamba3 and d_state % 2:
            raise ValueError("rotary states need an even d_state")

        # With dt_bc_precision="int8" the projections that set the step size, B and C (and the trapezoid weight) are a
        # separate INT8 layer: they steer the recurrence, which is the part of a state-space model that low-bit
        # quantization hurts most. The gate and the value path stay ternary.
        self.side_proj = None
        if dt_bc_precision == "int8":
            self._splits = [self.d_inner, self.d_inner]
            self._side_splits = [2 * d_state, self.heads] + ([self.heads] if self.mamba3 else [])
            self.side_proj = nn.Linear(d_model, sum(self._side_splits), bias=False)
        else:
            self._splits = [self.d_inner, self.d_inner + 2 * d_state, self.heads] + ([self.heads] if self.mamba3 else [])
        self.in_proj = BitLinear(d_model, sum(self._splits), activation_bits=activation_bits, eps=eps)
        conv_dim = self.d_inner + 2 * d_state
        self.conv1d = nn.Conv1d(conv_dim, conv_dim, d_conv, groups=conv_dim, padding=d_conv - 1)
        self.dt_bias = nn.Parameter(_inverse_softplus(_init_dt(self.heads, dt_min, dt_max)))
        self.A_log = nn.Parameter(torch.log(torch.empty(self.heads).uniform_(1.0, 16.0)))
        self.D = nn.Parameter(torch.ones(self.heads))
        if self.mamba3:
            self.omega = nn.Parameter(torch.empty(self.heads, d_state // 2).uniform_(0.0, math.pi / 4))
        self.norm = RMSNorm(self.d_inner)
        self.out_proj = BitLinear(self.d_inner, d_model, activation_bits=activation_bits, eps=eps)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        b, length, _ = u.shape
        parts = torch.split(self.in_proj(u), self._splits, dim=-1)
        if self.side_proj is not None:
            side = torch.split(self.side_proj(u), self._side_splits, dim=-1)
            parts = (parts[0], torch.cat([parts[1], side[0]], dim=-1), *side[1:])
        z, xbc, dt_raw = parts[0], parts[1], parts[2]
        xbc = F.silu(self.conv1d(xbc.transpose(1, 2))[..., :length].transpose(1, 2))
        x, B, C = torch.split(xbc, [self.d_inner, self.d_state, self.d_state], dim=-1)

        dt = F.softplus(dt_raw.float() + self.dt_bias.float())
        A = -torch.exp(self.A_log.float())
        heads_x = x.float().reshape(b, length, self.heads, self.head_dim)
        B = B.float().unsqueeze(2).expand(b, length, self.heads, self.d_state)
        C = C.float().unsqueeze(2).expand(b, length, self.heads, self.d_state)
        lam = torch.sigmoid(parts[3].float()) if self.mamba3 else None
        omega = self.omega.float() if self.mamba3 else None

        y = selective_mix(heads_x, dt, A, B, C, lam, omega, self.chunk_size)
        y = y + heads_x * self.D.float().view(1, 1, -1, 1)
        y = y.reshape(b, length, self.d_inner).to(u.dtype)
        return self.out_proj(self.norm(y * F.silu(z)))


class SelectiveScanMixer(nn.Module):
    """Original Mamba (S6) mixer with a per-channel diagonal state and a straightforward sequential scan."""

    def __init__(self, d_model: int, d_state: int = 16, expand: int = 2, d_conv: int = 4, dt_rank: int | None = None,
                 activation_bits: int = 8, eps: float = 1e-5, dt_min: float = 1e-3, dt_max: float = 1e-1) -> None:
        super().__init__()
        self.d_inner = expand * d_model
        self.d_state = d_state
        self.dt_rank = dt_rank or math.ceil(d_model / 16)
        self.in_proj = BitLinear(d_model, 2 * self.d_inner, activation_bits=activation_bits, eps=eps)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, d_conv, groups=self.d_inner, padding=d_conv - 1)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner)
        with torch.no_grad():
            self.dt_proj.bias.copy_(_inverse_softplus(_init_dt(self.d_inner, dt_min, dt_max)))
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = BitLinear(self.d_inner, d_model, activation_bits=activation_bits, eps=eps)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        b, length, _ = u.shape
        x, z = self.in_proj(u).chunk(2, dim=-1)
        x = F.silu(self.conv1d(x.transpose(1, 2))[..., :length].transpose(1, 2)).float()
        dt, B, C = torch.split(self.x_proj(x.to(u.dtype)).float(), [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt.to(u.dtype)).float())
        A = -torch.exp(self.A_log.float())
        state = x.new_zeros(b, self.d_inner, self.d_state)
        outputs = []
        for t in range(length):
            state = torch.exp(dt[:, t, :, None] * A) * state + (dt[:, t] * x[:, t])[:, :, None] * B[:, t, None, :]
            outputs.append((state * C[:, t, None, :]).sum(-1))
        y = torch.stack(outputs, dim=1) + x * self.D.float()
        return self.out_proj((y * F.silu(z.float())).to(u.dtype))


def build_mixer(variant: str, d_model: int, d_state: int, expand: int, head_dim: int, d_conv: int,
                chunk_size: int, activation_bits: int = 8, eps: float = 1e-5,
                dt_bc_precision: str = "ternary") -> nn.Module:
    if variant == "mamba":
        return SelectiveScanMixer(d_model, d_state, expand, d_conv, activation_bits=activation_bits, eps=eps)
    return SSDMixer(d_model, d_state, expand, head_dim, d_conv, chunk_size, variant, activation_bits, eps,
                    dt_bc_precision=dt_bc_precision)


class SSMLayer(nn.Module):
    """RMSNorm -> mixer (optionally run forwards and on the time-reversed sequence with shared weights) -> residual."""

    def __init__(self, d_model: int, variant: str = "mamba3", bidirectional: bool = True, d_state: int = 16,
                 expand: int = 2, head_dim: int = 64, d_conv: int = 4, chunk_size: int = 64,
                 activation_bits: int = 8, eps: float = 1e-5, dt_bc_precision: str = "ternary") -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.mixer = build_mixer(variant, d_model, d_state, expand, head_dim, d_conv, chunk_size, activation_bits, eps,
                                 dt_bc_precision)
        self.bidirectional = bidirectional

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        y = self.mixer(h)
        if self.bidirectional:
            y = 0.5 * (y + self.mixer(h.flip(1)).flip(1))
        return x + y
