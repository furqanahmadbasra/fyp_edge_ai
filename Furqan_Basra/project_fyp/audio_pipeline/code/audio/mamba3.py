import os
import torch
import torch.nn as nn
import torch.nn.functional as F

# ==============================================================================
# GPU-PARALLEL ASSOCIATIVE MAMBA-3 SCAN ACCELERATOR
# Replaces both slow PyTorch autograd unrolling and the 997-step sequential
# Python loop with a 2-level chunked parallel prefix scan in O(log2 L) GPU
# parallel steps (~10 steps instead of 997) across both forward and backward.
# ==============================================================================
def _parallel_scan_hs(decay: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Hillis-Steele parallel associative prefix scan in O(log2 L) GPU steps."""
    L = u.shape[1]
    if L <= 1:
        return u.clone()
    a, b = decay, u
    step = 1
    while step < L:
        a_hi = a[:, step:]
        a_next = torch.cat([a[:, :step], a_hi * a[:, :-step]], dim=1)
        b_next = torch.cat([b[:, :step], a_hi * b[:, :-step] + b[:, step:]], dim=1)
        a, b = a_next, b_next
        step <<= 1
    return b


def _parallel_linear_scan(decay: torch.Tensor, u: torch.Tensor, chunk_size: int = 32) -> torch.Tensor:
    """2-level GPU-parallel associative scan for h_t = decay_t * h_{t-1} + u_t."""
    B, L, H, Ds = u.shape
    D_dec = decay.shape[-1]
    if L <= chunk_size:
        return _parallel_scan_hs(decay, u)
    rem = L % chunk_size
    pad = (chunk_size - rem) if rem != 0 else 0
    if pad > 0:
        a_pad = torch.ones((B, pad, H, D_dec), device=u.device, dtype=u.dtype)
        u_pad = torch.zeros((B, pad, H, Ds), device=u.device, dtype=u.dtype)
        a_full = torch.cat([decay, a_pad], dim=1)
        u_full = torch.cat([u, u_pad], dim=1)
    else:
        a_full, u_full = decay, u

    N = (L + pad) // chunk_size
    ac = a_full.reshape(B * N, chunk_size, H, D_dec)
    uc = u_full.reshape(B * N, chunk_size, H, Ds)

    step = 1
    while step < chunk_size:
        ac_hi = ac[:, step:]
        ac_next = torch.cat([ac[:, :step], ac_hi * ac[:, :-step]], dim=1)
        uc_next = torch.cat([uc[:, :step], ac_hi * uc[:, :-step] + uc[:, step:]], dim=1)
        ac, uc = ac_next, uc_next
        step <<= 1

    ac = ac.reshape(B, N, chunk_size, H, D_dec)
    uc = uc.reshape(B, N, chunk_size, H, Ds)
    u_last = _parallel_scan_hs(ac[:, :, -1], uc[:, :, -1])
    prev_state = torch.cat([torch.zeros_like(u_last[:, :1]), u_last[:, :-1]], dim=1)
    h_full = uc + ac * prev_state.unsqueeze(2)
    return h_full.reshape(B, N * chunk_size, H, Ds)[:, :L]


class FastLinearRecurrence(torch.autograd.Function):
    @staticmethod
    def forward(ctx, decay, u):
        h_all = _parallel_linear_scan(decay, u)
        ctx.save_for_backward(decay, h_all)
        return h_all

    @staticmethod
    def backward(ctx, grad_h):
        decay, h_all = ctx.saved_tensors
        L = grad_h.shape[1]
        if L == 0:
            return torch.zeros_like(decay), torch.zeros_like(grad_h)
        decay_shift = torch.cat([decay[:, 1:], torch.zeros_like(decay[:, :1])], dim=1)
        a_rev = torch.flip(decay_shift, dims=[1])
        r_rev = torch.flip(grad_h, dims=[1])
        gh_rev = _parallel_linear_scan(a_rev, r_rev)
        grad_u = torch.flip(gh_rev, dims=[1])
        grad_decay = torch.zeros_like(decay)
        if L > 1:
            gd = grad_u[:, 1:] * h_all[:, :-1]
            grad_decay[:, 1:] = gd if decay.shape[-1] == grad_h.shape[-1] else gd.sum(dim=-1, keepdim=True)
        return grad_decay, grad_u

def fast_ssm_scan_mimo(x, B_proj, C_proj, ADT, DT, trap, D, mimo_x, mimo_o):
    decay = torch.exp(ADT.float())
    dt = DT.float()
    tr = torch.sigmoid(trap.float())

    # 1. Batched pre-mix across all L in ONE tensor operation
    x_r = torch.einsum('blhp,hrp->blhr', x.float(), mimo_x.float())

    # 2. Batched Bx and trapezoidal blend across all L
    Bx_all = torch.einsum('blhr,blrhd->blhd', x_r, B_proj.float())
    Bx_prev_all = torch.cat([torch.zeros_like(Bx_all[:, :1]), Bx_all[:, :-1]], dim=1)
    tr_exp = tr.unsqueeze(-1)
    blend_all = (1.0 - tr_exp) * Bx_all + tr_exp * 0.5 * (Bx_all + Bx_prev_all)
    u_all = dt.unsqueeze(-1) * blend_all

    # 3. GPU-parallel associative recurrence (broadcast scalar decay over Ds)
    h_all = FastLinearRecurrence.apply(decay.unsqueeze(-1), u_all)

    # 4. Batched C projection and skip connection
    y_r = torch.einsum('blrhd,blhd->blrh', C_proj.float(), h_all)
    skip = D.unsqueeze(0).unsqueeze(0).unsqueeze(0) * x_r.permute(0, 1, 3, 2)
    y_pre = y_r + skip
    y_out = torch.einsum('blrh,hrp->blhp', y_pre, mimo_o.float())
    return y_out.to(x.dtype)

# Patch official Mamba-3 library to route through fast scan
try:
    import mamba3_ssm
    import mamba3_ssm.layer as m3_layer
    import mamba3_ssm.ops as m3_ops
    mamba3_ssm.ssm_scan_mimo = fast_ssm_scan_mimo
    m3_layer.ssm_scan_mimo = fast_ssm_scan_mimo
    m3_ops.ssm_scan_mimo = fast_ssm_scan_mimo
except Exception:
    pass

from mamba3_ssm import Mamba3

class Mamba3ResidualBlock(nn.Module):
    """Residual wrapper around the official Mamba3 mixer in MIMO mode."""

    def __init__(self, d_model: int = 256, d_state: int = 16, expand: int = 2,
                 headdim: int = 64, mimo_rank: int = 1, rope_fraction: float = 0.5,
                 dropout: float = 0.0) -> None:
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
