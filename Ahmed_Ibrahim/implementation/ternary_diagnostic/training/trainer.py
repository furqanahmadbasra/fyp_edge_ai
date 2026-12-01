"""A small, generic training loop. Each phase supplies a Task that knows how to compute its loss."""

from __future__ import annotations

import contextlib
import logging
import math
import time
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
from torch import nn

from ..constants import CLASS_NAMES
from ..evaluation.metrics import classification_metrics
from ..utils import MetricTracker, get_logger, save_checkpoint
from .callbacks import EarlyStopping


class Task(Protocol):
    def training_step(self, batch: Any) -> tuple[torch.Tensor, dict[str, float]]:
        """Returns the loss and scalar values to log."""

    def predict(self, batch: Any) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns class probabilities [B, C] and labels [B] for evaluation."""


def move_to_device(batch: Any, device: torch.device) -> Any:
    """Moves tensors inside dicts, lists, tuples and batch dataclasses (anything with `.to`)."""
    if torch.is_tensor(batch):
        return batch.to(device, non_blocking=True)
    if isinstance(batch, dict):
        return {k: move_to_device(v, device) for k, v in batch.items()}
    if isinstance(batch, (list, tuple)):
        return type(batch)(move_to_device(v, device) for v in batch)
    if hasattr(batch, "to"):
        return batch.to(device)
    return batch


def _batch_size(batch: Any) -> int:
    if isinstance(batch, tuple) and len(batch) == 2 and isinstance(batch[0], str):
        batch = batch[1]  # (modality, batch) pairs from a round-robin loader
    if hasattr(batch, "labels"):
        return len(batch.labels)
    if isinstance(batch, dict) and "label" in batch:
        return len(batch["label"])
    return 1


def _call_hook(task: Any, name: str) -> None:
    hook = getattr(task, name, None)
    if callable(hook):
        hook()


class Trainer:
    def __init__(self, model: nn.Module, task: Task, optimizer: torch.optim.Optimizer,
                 scheduler: torch.optim.lr_scheduler.LRScheduler | None = None, device: torch.device | str = "cpu",
                 amp: bool = True, grad_clip: float = 1.0, log_every: int = 50, callbacks: Sequence = (),
                 logger: logging.Logger | None = None, class_names: Sequence[str] = CLASS_NAMES) -> None:
        self.model = model
        self.task = task
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = torch.device(device)
        self.use_amp = amp and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.grad_clip = grad_clip
        self.log_every = log_every
        self.callbacks = list(callbacks)
        self.logger = logger or get_logger()
        self.class_names = class_names
        self.global_step = 0

    def autocast(self):
        if self.use_amp:
            return torch.autocast(device_type="cuda", dtype=torch.float16)
        return contextlib.nullcontext()

    def _trainable(self) -> list[torch.nn.Parameter]:
        return [p for group in self.optimizer.param_groups for p in group["params"]]

    def train_epoch(self, loader: Iterable, epoch: int) -> dict[str, float]:
        self.model.train()
        _call_hook(self.task, "on_train_epoch_start")
        dataset = getattr(loader, "dataset", None)
        if hasattr(dataset, "set_epoch"):
            dataset.set_epoch(epoch)
        tracker = MetricTracker()
        start = time.time()
        for i, batch in enumerate(loader):
            for callback in self.callbacks:
                callback.on_step(self.global_step)
            batch = move_to_device(batch, self.device)
            with self.autocast():
                loss, logs = self.task.training_step(batch)
            if not torch.isfinite(loss):
                self.logger.warning("non-finite loss at step %d; batch skipped", self.global_step)
                self.optimizer.zero_grad(set_to_none=True)
                continue
            self.optimizer.zero_grad(set_to_none=True)
            self.scaler.scale(loss).backward()
            if self.grad_clip and self.grad_clip > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self._trainable(), self.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            if self.scheduler is not None:
                self.scheduler.step()
            self.global_step += 1
            tracker.update({"loss": loss.item(), **logs}, _batch_size(batch))
            if self.log_every and (i + 1) % self.log_every == 0:
                self.logger.info("epoch %d step %d  %s", epoch, i + 1, tracker.format())
        averages = tracker.averages()
        averages["seconds"] = time.time() - start
        return averages

    @torch.no_grad()
    def predict(self, loader: Iterable) -> tuple[np.ndarray, np.ndarray]:
        self.model.eval()
        _call_hook(self.task, "on_eval_start")
        probs, labels = [], []
        try:
            for batch in loader:
                batch = move_to_device(batch, self.device)
                with self.autocast():
                    p, y = self.task.predict(batch)
                probs.append(p.float().cpu())
                labels.append(y.cpu())
        finally:
            _call_hook(self.task, "on_eval_end")
        if not probs:
            return np.zeros((0, len(self.class_names))), np.zeros(0, dtype=np.int64)
        return torch.cat(probs).numpy(), torch.cat(labels).numpy()

    def evaluate(self, loader: Iterable | dict[str, Iterable]) -> dict:
        """Metrics for one loader, or for each loader of a dict plus the mean of their macro-F1."""
        if isinstance(loader, dict):
            results = {name: self.evaluate(sub) for name, sub in loader.items()}
            scores = [r["macro_f1"] for r in results.values() if r["macro_f1"] == r["macro_f1"]]
            return {"macro_f1": float(np.mean(scores)) if scores else float("nan"), "per_loader": results}
        probs, labels = self.predict(loader)
        return classification_metrics(probs, labels, self.class_names)

    def fit(self, train_loader: Iterable, val_loader: Iterable | dict[str, Iterable] | None, epochs: int,
            checkpoint_path: str | Path | None = None, patience: int = 6, monitor: str = "macro_f1",
            extra_state: dict | None = None) -> dict:
        """Trains with early stopping on the validation metric and keeps the best weights."""
        stopper = EarlyStopping(patience, mode="max")
        history, best_state = [], None
        for epoch in range(1, epochs + 1):
            train_logs = self.train_epoch(train_loader, epoch)
            record = {"epoch": epoch, "train": train_logs}
            value = -train_logs.get("loss", math.inf)
            if val_loader is not None:
                metrics = self.evaluate(val_loader)
                record["val"] = _summary(metrics)
                value = metrics[monitor]
            history.append(record)
            improved = stopper.step(value)
            self.logger.info("epoch %d  loss=%.4f  %s=%.4f%s", epoch, train_logs.get("loss", float("nan")),
                             monitor if val_loader is not None else "-loss", value, "  (best)" if improved else "")
            if improved:
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                if checkpoint_path is not None:
                    save_checkpoint(checkpoint_path, {"model": best_state, "epoch": epoch, monitor: value,
                                                      **(extra_state or {})})
            if stopper.should_stop:
                self.logger.info("early stopping after %d epochs without improvement", stopper.bad_epochs)
                break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        return {"history": history, "best": stopper.best}


def _summary(metrics: dict) -> dict:
    """Drops the bulky entries (confusion matrices, per-class tables) from a metrics dict for the history."""
    out = {}
    for key, value in metrics.items():
        if key in {"confusion_matrix", "per_class"}:
            continue
        out[key] = {k: _summary(v) for k, v in value.items()} if key == "per_loader" else value
    return out
