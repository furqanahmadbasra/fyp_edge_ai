"""CPU latency, memory and arithmetic-operation counts for the system measurements."""

from __future__ import annotations

import gc
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from ..quantization import TERNARY_LAYER_TYPES, ternary_quantize


@dataclass
class LatencyStats:
    runs: int
    median_ms: float
    p95_ms: float
    mean_ms: float
    min_ms: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


@torch.no_grad()
def measure_latency(fn: Callable[[], object], runs: int = 1000, warmup: int = 20) -> LatencyStats:
    """Wall-clock time of `fn()` over `runs` calls after `warmup` calls."""
    for _ in range(warmup):
        fn()
    gc.collect()
    times = np.empty(runs)
    for i in range(runs):
        start = time.perf_counter()
        fn()
        times[i] = (time.perf_counter() - start) * 1000.0
    return LatencyStats(runs, float(np.median(times)), float(np.percentile(times, 95)),
                        float(times.mean()), float(times.min()))


def process_memory_mb() -> float | None:
    """Resident memory of this process (needs psutil; returns None without it)."""
    try:
        import psutil
    except ImportError:
        return None
    return psutil.Process().memory_info().rss / 1e6


# Energy per operation in picojoules at 45 nm (Horowitz, ISSCC 2014), as used in the BitNet papers.
ENERGY_PJ = {"int8_add": 0.03, "int8_mult": 0.2, "int32_add": 0.1, "fp32_add": 0.9, "fp32_mult": 3.7}


def _positions(module: nn.Module, output: torch.Tensor) -> int:
    if isinstance(module, nn.Linear):
        return output.numel() // module.out_features
    return output.numel() // output.shape[1]  # conv: batch x spatial positions


@torch.no_grad()
def operation_counts(model: nn.Module, run: Callable[[], object]) -> dict[str, float]:
    """Counts the matrix operations of one call of `run`.

    Ternary layers need one INT8 addition per non-zero weight and position; other linear and convolution
    layers need one multiply-accumulate per weight and position. Element-wise work (normalisation,
    activations, the state-space scan) is not included.
    """
    counts = {"ternary_adds": 0, "int8_macs": 0, "fp32_equivalent_macs": 0}
    hooks = []

    def hook(module, _inputs, output):
        positions = _positions(module, output)
        dense = module.weight.numel() * positions
        counts["fp32_equivalent_macs"] += dense
        if isinstance(module, TERNARY_LAYER_TYPES):
            weight = module.ternary_weight if module.frozen else ternary_quantize(module.weight.float(), module.eps)[0]
            counts["ternary_adds"] += int((weight != 0).sum()) * positions
        else:
            counts["int8_macs"] += dense

    for module in model.modules():
        if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d)):
            hooks.append(module.register_forward_hook(hook))
    try:
        run()
    finally:
        for h in hooks:
            h.remove()
    return counts


def estimate_energy_mj(counts: dict[str, float]) -> dict[str, float]:
    """Arithmetic energy of the deployed model and of the same computation in FP32, in millijoules."""
    deployed = (counts["ternary_adds"] * ENERGY_PJ["int8_add"]
                + counts["int8_macs"] * (ENERGY_PJ["int8_mult"] + ENERGY_PJ["int32_add"]))
    fp32 = counts["fp32_equivalent_macs"] * (ENERGY_PJ["fp32_mult"] + ENERGY_PJ["fp32_add"])
    return {"deployed_mj": deployed * 1e-9, "fp32_mj": fp32 * 1e-9, "ratio": fp32 / max(deployed, 1e-12)}
