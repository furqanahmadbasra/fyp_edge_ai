"""Runs the training workflow of Figure 2 phase by phase."""

from __future__ import annotations

from collections.abc import Sequence

from .alignment import train_alignment
from .baselines import run_baselines
from .calibration import run_calibration
from .context import RunContext
from .data import configured_modalities
from .evaluation import evaluate_system
from .export import export_system
from .fusion import finetune_system, train_fusion
from .pretrain import pretrain_image
from .students import train_student
from .teachers import train_teacher

PHASES = ("pretrain", "teachers", "students", "alignment", "calibration", "fusion", "finetune", "evaluate", "export",
          "baselines")


def run_phase(ctx: RunContext, phase: str, modalities: Sequence[str] | None = None) -> dict:
    modalities = tuple(modalities or configured_modalities(ctx))
    if phase == "pretrain":
        return pretrain_image(ctx)
    if phase == "teachers":
        return {m: train_teacher(m, ctx) for m in modalities}
    if phase == "students":
        return {m: train_student(m, ctx) for m in modalities}
    if phase == "alignment":
        return train_alignment(ctx)
    if phase == "calibration":
        return run_calibration(ctx)
    if phase == "fusion":
        return train_fusion(ctx)
    if phase == "finetune":
        return finetune_system(ctx)
    if phase == "evaluate":
        return evaluate_system(ctx)
    if phase == "export":
        return export_system(ctx)
    if phase == "baselines":
        return run_baselines(ctx)
    raise ValueError(f"unknown phase {phase!r}; expected one of {PHASES}")


def run_pipeline(ctx: RunContext, phases: Sequence[str] = PHASES,
                 modalities: Sequence[str] | None = None) -> dict:
    results = {}
    for phase in phases:
        ctx.logger.info("===== phase: %s =====", phase)
        results[phase] = run_phase(ctx, phase, modalities)
    return results
