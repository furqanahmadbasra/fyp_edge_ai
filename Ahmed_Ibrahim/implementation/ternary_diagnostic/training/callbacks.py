"""Training callbacks: gradual quantization and early stopping."""

import math

from torch import nn

from ..quantization import set_quantization


class QuantizationWarmup:
    """Trains in full precision for the first `fp_steps` optimiser steps, then switches to ternary weights."""

    def __init__(self, model: nn.Module, fp_steps: int, enabled: bool = True) -> None:
        self.model = model
        self.fp_steps = fp_steps if enabled else 0
        self.enabled = enabled
        self.quantized: bool | None = None

    def on_step(self, step: int) -> None:
        target = self.enabled and step >= self.fp_steps
        if target != self.quantized:
            set_quantization(self.model, target)
            self.quantized = target

    def state(self) -> dict[str, bool]:
        return {"quantized": bool(self.quantized)}


class EarlyStopping:
    def __init__(self, patience: int, mode: str = "max", min_delta: float = 0.0) -> None:
        if mode not in {"max", "min"}:
            raise ValueError("mode must be 'max' or 'min'")
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.best = -math.inf if mode == "max" else math.inf
        self.bad_epochs = 0

    def step(self, value: float) -> bool:
        """Records one epoch; returns True when `value` is a new best."""
        if value != value:  # NaN never improves
            improved = False
        elif self.mode == "max":
            improved = value > self.best + self.min_delta
        else:
            improved = value < self.best - self.min_delta
        if improved:
            self.best = value
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        return improved

    @property
    def should_stop(self) -> bool:
        return self.bad_epochs >= self.patience
