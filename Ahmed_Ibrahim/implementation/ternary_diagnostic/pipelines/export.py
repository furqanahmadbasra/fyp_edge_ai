"""Export of the final system as a deployable package, with a round-trip check."""

from __future__ import annotations

import copy

import torch

from ..export import export_package, load_package
from ..models.system import system_size_report
from ..quantization import freeze_ternary
from .common import load_system, write_report
from .context import RunContext
from .evaluation import example_batch


@torch.no_grad()
def export_system(ctx: RunContext, checkpoint: str = "final") -> dict:
    system = load_system(ctx, checkpoint).cpu().eval()
    path = ctx.root / "export" / "ternary_diagnostic.pt"
    info = export_package(system, ctx.cfg, path)

    # The reloaded package must reproduce the frozen integer model up to INT8/FP16 rounding.
    reference = copy.deepcopy(system)
    freeze_ternary(reference)
    loaded = load_package(path)
    batch = example_batch(ctx.cfg, batch_size=2)
    info["max_probability_difference"] = float((loaded(batch).probs - reference(batch).probs).abs().max())
    info["estimated_deployed_mb"] = system_size_report(system).total().deployed_bytes / 1e6
    info["file_mb"] = info["file_bytes"] / 1e6
    write_report(ctx, "export", info)
    ctx.logger.info("package %s: %.2f MB on disk (estimated %.2f MB)", path, info["file_mb"],
                    info["estimated_deployed_mb"])
    return info
