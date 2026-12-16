"""Precision-aware parameter and storage accounting shared by the size report and the exporter."""

from collections.abc import Callable
from dataclasses import dataclass, field

import torch
from torch import nn

from .layers import TERNARY_LAYER_TYPES

BYTES_PER_VALUE = {"ternary": 0.25, "int8": 1.0, "fp16": 2.0}

# Recurrence and rotation parameters of the state-space blocks stay at 16-bit precision.
FP16_PARAMETER_NAMES = frozenset({"A_log", "D", "dt_bias", "omega"})


def parameter_precision(module: nn.Module, name: str, param: torch.Tensor) -> str:
    """Storage precision of one parameter: ternary weights, INT8 matrices, FP16 for everything 1-D."""
    if isinstance(module, TERNARY_LAYER_TYPES) and name == "weight":
        return "ternary"
    if getattr(module, "precision", None) == "fp16" or name in FP16_PARAMETER_NAMES or param.dim() < 2:
        return "fp16"
    return "int8"


def iter_parameters_with_precision(model: nn.Module):
    """Yields (qualified name, module, local name, parameter, precision) for every parameter."""
    for module_name, module in model.named_modules():
        for local_name, param in module.named_parameters(recurse=False):
            qualified = f"{module_name}.{local_name}" if module_name else local_name
            yield qualified, module, local_name, param, parameter_precision(module, local_name, param)


@dataclass
class GroupSize:
    counts: dict[str, int] = field(default_factory=lambda: {"ternary": 0, "int8": 0, "fp16": 0})
    scales: int = 0
    buffers: int = 0

    @property
    def parameters(self) -> int:
        return sum(self.counts.values())

    @property
    def deployed_bytes(self) -> float:
        body = sum(BYTES_PER_VALUE[p] * n for p, n in self.counts.items())
        return body + 2.0 * (self.scales + self.buffers)

    @property
    def fp32_bytes(self) -> float:
        return 4.0 * (self.parameters + self.buffers)

    @property
    def ternary_share(self) -> float:
        return self.counts["ternary"] / max(self.parameters, 1)


@dataclass
class SizeReport:
    groups: dict[str, GroupSize]

    def total(self) -> GroupSize:
        out = GroupSize()
        for group in self.groups.values():
            for precision, n in group.counts.items():
                out.counts[precision] += n
            out.scales += group.scales
            out.buffers += group.buffers
        return out

    def as_rows(self) -> list[dict[str, float | str]]:
        rows = []
        for name, group in list(self.groups.items()) + [("Total", self.total())]:
            rows.append({
                "component": name,
                "parameters": group.parameters,
                "ternary_share": group.ternary_share,
                "fp32_mb": group.fp32_bytes / 1e6,
                "deployed_mb": group.deployed_bytes / 1e6,
            })
        return rows

    def to_table(self) -> str:
        lines = [f"{'Component':<32}{'Params':>12}{'Ternary':>10}{'FP32 MB':>10}{'Deployed MB':>13}"]
        for row in self.as_rows():
            lines.append(
                f"{row['component']:<32}{row['parameters']:>12,}{row['ternary_share'] * 100:>9.1f}%"
                f"{row['fp32_mb']:>10.2f}{row['deployed_mb']:>13.2f}"
            )
        return "\n".join(lines)


def size_report(model: nn.Module, group_of: Callable[[str], str] | None = None) -> SizeReport:
    """Counts parameters by precision; `group_of` maps a qualified parameter name to a component."""
    group_of = group_of or (lambda qualified: qualified.split(".")[0])
    groups: dict[str, GroupSize] = {}
    for qualified, module, local, param, precision in iter_parameters_with_precision(model):
        group = groups.setdefault(group_of(qualified), GroupSize())
        group.counts[precision] += param.numel()
        if precision == "ternary":
            group.scales += 1
    for qualified, buffer in model.named_buffers():
        if buffer.is_floating_point() and "ternary" not in qualified:
            groups.setdefault(group_of(qualified), GroupSize()).buffers += buffer.numel()
    return SizeReport(groups)
