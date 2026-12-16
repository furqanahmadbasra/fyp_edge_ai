"""8-bit post-training quantization of a full-precision model, the standard compression baseline."""

from __future__ import annotations

import copy
import warnings

import torch
from torch import nn

from ..quantization import BitConv1d, BitLinear, int8_quantize_per_channel


def to_float_model(model: nn.Module) -> nn.Module:
    """Deep copy in which every BitLinear / BitConv1d is replaced by a plain nn.Linear / nn.Conv1d."""
    model = copy.deepcopy(model)

    def replace(parent: nn.Module) -> None:
        for name, child in parent.named_children():
            if isinstance(child, BitLinear):
                plain = nn.Linear(child.in_features, child.out_features, bias=child.bias is not None)
            elif isinstance(child, BitConv1d):
                plain = nn.Conv1d(child.in_channels, child.out_channels, child.kernel_size, child.stride,
                                  child.padding, child.dilation, child.groups, bias=child.bias is not None)
            else:
                replace(child)
                continue
            plain.load_state_dict(child.state_dict(), strict=False)
            setattr(parent, name, plain.to(child.weight.device))

    replace(model)
    return model


@torch.no_grad()
def simulate_int8_weights(model: nn.Module) -> nn.Module:
    """Rounds every weight matrix and kernel to per-channel INT8 in place (quantize, then dequantize)."""
    for module in model.modules():
        if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d)):
            q, scale = int8_quantize_per_channel(module.weight.float())
            module.weight.copy_((q.float() * scale).to(module.weight.dtype))
    return model


def post_training_int8(model: nn.Module, mode: str = "dynamic") -> nn.Module:
    """mode="simulated": INT8 weights only. mode="dynamic": INT8 weights, and INT8 kernels with dynamic
    activation quantization for linear layers on CPU (falls back to simulation if unavailable)."""
    model = simulate_int8_weights(to_float_model(model)).cpu().eval()
    if mode == "simulated":
        return model
    if mode != "dynamic":
        raise ValueError("mode must be 'simulated' or 'dynamic'")
    try:
        from torch.ao.quantization import quantize_dynamic
    except ImportError:
        warnings.warn("dynamic quantization is unavailable; using simulated INT8 weights", stacklevel=2)
        return model
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
