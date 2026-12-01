"""Deployable package: ternary weights packed at 2 bits, INT8 matrices with per-channel scales, FP16 rest.

The storage precision of every parameter is decided by `quantization.accounting.parameter_precision`,
so the file size matches the size report.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path

import torch
from torch import nn

from .. import __version__
from ..config import ExperimentConfig, config_from_dict, config_to_dict
from ..constants import CLASS_NAMES, MODALITIES
from ..quantization import int8_quantize_per_channel, pack_ternary, ternary_quantize, unpack_ternary
from ..quantization.accounting import iter_parameters_with_precision

FORMAT_VERSION = 1


def _persistent_buffers(model: nn.Module) -> dict[str, torch.Tensor]:
    parameters = {name for name, _ in model.named_parameters()}
    return {name: value for name, value in model.state_dict().items() if name not in parameters}


@torch.no_grad()
def pack_model(model: nn.Module) -> tuple[dict, dict]:
    """Returns (parameters, buffers) in their storage formats."""
    tensors = {}
    for qualified, module, _, param, precision in iter_parameters_with_precision(model):
        weight = param.detach().cpu().float()
        if precision == "ternary":
            quantized, scale = ternary_quantize(weight, module.eps)
            tensors[qualified] = {"kind": "ternary", "packed": pack_ternary(quantized), "shape": tuple(weight.shape),
                                  "scale": scale.to(torch.float16)}
        elif precision == "int8":
            quantized, scale = int8_quantize_per_channel(weight)
            tensors[qualified] = {"kind": "int8", "values": quantized, "scale": scale.to(torch.float16)}
        else:
            tensors[qualified] = {"kind": "fp16", "values": weight.to(torch.float16)}
    buffers = {name: value.detach().cpu().to(torch.float16) if value.is_floating_point() else value.detach().cpu()
               for name, value in _persistent_buffers(model).items()}
    return tensors, buffers


def unpack_tensor(entry: dict) -> torch.Tensor:
    if entry["kind"] == "ternary":
        return unpack_ternary(entry["packed"], entry["shape"]).float() * entry["scale"].float()
    if entry["kind"] == "int8":
        return entry["values"].float() * entry["scale"].float()
    return entry["values"].float()


def export_package(model: nn.Module, cfg: ExperimentConfig, path: str | Path) -> dict:
    tensors, buffers = pack_model(model)
    # The dataset-adversarial head is only used in training; it is not deployed.
    tensors = {k: v for k, v in tensors.items() if ".source_head." not in k}
    cfg = copy.deepcopy(cfg)
    cfg.audio.adversarial_source_weight = 0.0
    package = {
        "format_version": FORMAT_VERSION,
        "package_version": __version__,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": config_to_dict(cfg),
        "class_names": list(CLASS_NAMES),
        "modalities": list(MODALITIES),
        "tensors": tensors,
        "buffers": buffers,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(package, path)
    kinds = {}
    for entry in tensors.values():
        kinds[entry["kind"]] = kinds.get(entry["kind"], 0) + 1
    return {"path": str(path), "file_bytes": path.stat().st_size, "tensors": kinds, "buffers": len(buffers)}


def read_package(path: str | Path) -> dict:
    package = torch.load(Path(path), map_location="cpu", weights_only=False)
    if package.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"unsupported package format {package.get('format_version')}")
    return package


def package_config(package: dict) -> ExperimentConfig:
    return config_from_dict(package["config"])
