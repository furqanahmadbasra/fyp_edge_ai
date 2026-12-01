"""Ternary-weight layers (W1.58A8) with three execution modes: full precision, fake-quant and frozen."""

from collections.abc import Iterator

import torch
import torch.nn.functional as F
from torch import nn

from .functional import activation_fake_quant, activation_quantize, ternary_fake_quant, ternary_quantize


class _TernaryMixin:
    """Shared state for ternary layers; `quantize=False` runs the layer as a plain FP32 teacher."""

    def _init_ternary(self, activation_bits: int, eps: float) -> None:
        self.activation_bits = activation_bits
        self.eps = eps
        self.quantize = True
        self.frozen = False

    @torch.no_grad()
    def freeze(self) -> None:
        quantized, scale = ternary_quantize(self.weight.float(), self.eps)
        self.load_ternary(quantized, scale)

    @torch.no_grad()
    def load_ternary(self, quantized: torch.Tensor, scale: torch.Tensor | float) -> None:
        """Installs exact ternary weights for integer inference (used by the deployment runtime)."""
        weight = quantized.to(device=self.weight.device, dtype=torch.float32)
        self.register_buffer("ternary_weight", weight, persistent=False)
        self.register_buffer(
            "ternary_scale", torch.as_tensor(scale, dtype=torch.float32, device=self.weight.device), persistent=False
        )
        self.weight.copy_(weight * self.ternary_scale)
        self.frozen = True

    def unfreeze(self) -> None:
        self.frozen = False

    def extra_repr(self) -> str:
        return f"{super().extra_repr()}, w=ternary, a=int{self.activation_bits}"


class BitLinear(_TernaryMixin, nn.Linear):
    """Linear layer with absmean ternary weights and per-token absmax INT8 activations."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False,
                 activation_bits: int = 8, eps: float = 1e-5) -> None:
        super().__init__(in_features, out_features, bias=bias)
        self._init_ternary(activation_bits, eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.frozen:
            x_int, step = activation_quantize(x.float(), self.activation_bits, -1, self.eps)
            out = F.linear(x_int, self.ternary_weight) * (step * self.ternary_scale)
            if self.bias is not None:
                out = out + self.bias.float()
            return out.to(x.dtype)
        if not self.quantize:
            return F.linear(x, self.weight, self.bias)
        x_q = activation_fake_quant(x, self.activation_bits, -1, self.eps)
        return F.linear(x_q, ternary_fake_quant(self.weight, self.eps), self.bias)


class BitConv1d(_TernaryMixin, nn.Conv1d):
    """1D convolution with ternary weights; activations are quantized per time step across channels."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1,
                 padding: int = 0, bias: bool = False, activation_bits: int = 8, eps: float = 1e-5) -> None:
        super().__init__(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
        self._init_ternary(activation_bits, eps)

    def _conv(self, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        return F.conv1d(x, weight, bias, self.stride, self.padding, self.dilation, self.groups)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.frozen:
            x_int, step = activation_quantize(x.float(), self.activation_bits, 1, self.eps)
            # Per-step scales differ inside a kernel window, so the scale cannot be factored out of the sum.
            out = self._conv(x_int * step, self.ternary_weight, None) * self.ternary_scale
            if self.bias is not None:
                out = out + self.bias.float().view(1, -1, 1)
            return out.to(x.dtype)
        if not self.quantize:
            return self._conv(x, self.weight, self.bias)
        x_q = activation_fake_quant(x, self.activation_bits, 1, self.eps)
        return self._conv(x_q, ternary_fake_quant(self.weight, self.eps), self.bias)


TERNARY_LAYER_TYPES = (BitLinear, BitConv1d)


def ternary_layers(model: nn.Module) -> Iterator[tuple[str, nn.Module]]:
    for name, module in model.named_modules():
        if isinstance(module, TERNARY_LAYER_TYPES):
            yield name, module


def set_quantization(model: nn.Module, enabled: bool) -> int:
    """Switches every ternary layer between full precision and ternary; returns the layer count."""
    count = 0
    for _, module in ternary_layers(model):
        module.quantize = enabled
        count += 1
    return count


def freeze_ternary(model: nn.Module) -> int:
    count = 0
    for _, module in ternary_layers(model):
        module.freeze()
        count += 1
    return count


def unfreeze_ternary(model: nn.Module) -> None:
    for _, module in ternary_layers(model):
        module.unfreeze()
