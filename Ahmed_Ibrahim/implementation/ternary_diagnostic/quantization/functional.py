"""BitNet b1.58 quantizers: absmean ternary weights and per-token absmax activations."""

import torch


def ternary_quantize(weight: torch.Tensor, eps: float = 1e-5) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns integer-valued weights in {-1, 0, +1} and the absmean scale gamma."""
    scale = weight.abs().mean().clamp(min=eps)
    quantized = (weight / scale).round().clamp(-1, 1)
    return quantized, scale


def ternary_fake_quant(weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Ternary weights in the forward pass with a straight-through gradient to the latent weights."""
    quantized, scale = ternary_quantize(weight, eps)
    return weight + (quantized * scale - weight).detach()


def activation_quantize(
    x: torch.Tensor, bits: int = 8, dim: int = -1, eps: float = 1e-5
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric absmax quantization along `dim`; returns integer values and the step size."""
    qmax = 2 ** (bits - 1) - 1
    step = x.abs().amax(dim=dim, keepdim=True).clamp(min=eps) / qmax
    quantized = (x / step).round().clamp(-qmax - 1, qmax)
    return quantized, step


def activation_fake_quant(x: torch.Tensor, bits: int = 8, dim: int = -1, eps: float = 1e-5) -> torch.Tensor:
    quantized, step = activation_quantize(x, bits, dim, eps)
    return x + (quantized * step - x).detach()


def int8_quantize_per_channel(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-output-channel INT8 weight quantization used for the higher-precision layers."""
    flat = weight.reshape(weight.shape[0], -1)
    scale = flat.abs().amax(dim=1).clamp(min=1e-8) / 127.0
    shape = (weight.shape[0],) + (1,) * (weight.dim() - 1)
    quantized = (weight / scale.view(shape)).round().clamp(-127, 127).to(torch.int8)
    return quantized, scale.view(shape)
