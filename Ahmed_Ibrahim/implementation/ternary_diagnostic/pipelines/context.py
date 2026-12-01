"""Run directory layout and shared objects (device, logger) for all pipeline phases."""

from __future__ import annotations

from dataclasses import dataclass
from logging import Logger
from pathlib import Path

import torch

from ..config import ExperimentConfig, config_to_dict, save_config
from ..utils import get_logger, load_checkpoint, resolve_device, set_seed

STAGES = ("teachers", "students", "system")
SYSTEM_CHECKPOINTS = ("aligned", "calibrated", "fused", "final")


@dataclass
class RunContext:
    """runs/<name>/
         config.yaml, train.log
         splits/<modality>.json          patient ids per split, fixed once
         checkpoints/<stage>/<name>.pt   teachers, students, system states
         cache/                          preprocessed images and embedding banks
         reports/<name>.json             metrics of every phase
    """

    cfg: ExperimentConfig
    root: Path
    device: torch.device
    logger: Logger

    @classmethod
    def create(cls, cfg: ExperimentConfig, seed_everything: bool = True) -> RunContext:
        root = Path(cfg.paths.output_dir)
        root.mkdir(parents=True, exist_ok=True)
        if seed_everything:
            set_seed(cfg.train.seed)
        save_config(cfg, root / "config.yaml")
        return cls(cfg, root, resolve_device(cfg.train.device), get_logger(log_file=root / "train.log"))

    def _file(self, *parts: str) -> Path:
        path = self.root.joinpath(*parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def checkpoint(self, stage: str, name: str) -> Path:
        return self._file("checkpoints", stage, f"{name}.pt")

    def splits_file(self, modality: str) -> Path:
        return self._file("splits", f"{modality}.json")

    def cache_dir(self, name: str) -> Path:
        path = self.root / "cache" / name
        path.mkdir(parents=True, exist_ok=True)
        return path

    def report(self, name: str) -> Path:
        return self._file("reports", f"{name}.json")

    def load_state(self, stage: str, name: str) -> dict:
        path = self.checkpoint(stage, name)
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; run the phase that produces it first")
        return load_checkpoint(path)["model"]

    def checkpoint_state(self, model: torch.nn.Module, **extra) -> dict:
        return {"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "config": config_to_dict(self.cfg), **extra}
