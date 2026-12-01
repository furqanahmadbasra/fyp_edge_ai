"""Phase 4: per-modality temperature scaling and reliability heads, both fitted on validation data."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader, TensorDataset

from ..constants import MODALITY_INDEX
from ..evaluation import binary_auroc, expected_calibration_error
from ..losses import reliability_targets
from ..models.fusion import fit_temperature
from ..models.system import TernaryDiagnostic
from ..training import freeze, unfreeze
from ..utils import save_checkpoint
from .common import cached_banks, load_system, write_report
from .context import RunContext
from .data import build_datasets, configured_modalities


def fit_temperatures(system: TernaryDiagnostic, val_banks: dict[str, dict]) -> dict:
    report = {}
    for modality, entry in val_banks.items():
        logits, labels = entry["logits"], entry["bank"].label_tensor
        temperature = fit_temperature(logits, labels)
        system.calibration.set_temperature(MODALITY_INDEX[modality], temperature)
        report[modality] = {
            "temperature": temperature,
            "ece_before": expected_calibration_error(logits.softmax(-1).numpy(), labels.numpy()),
            "ece_after": expected_calibration_error((logits / temperature).softmax(-1).numpy(), labels.numpy()),
        }
    return report


def train_reliability_heads(system: TernaryDiagnostic, val_banks: dict[str, dict], device: torch.device,
                            epochs: int = 30, lr: float = 1e-3, batch_size: int = 256) -> dict:
    """Each head learns to predict whether its branch's calibrated prediction is correct (BCE)."""
    freeze(system)
    unfreeze(system.reliability)
    system.eval()
    system.reliability.train()
    report = {}
    for modality, entry in val_banks.items():
        index = MODALITY_INDEX[modality]
        bank = entry["bank"]
        head = system.reliability[modality]
        with torch.no_grad():
            z = bank.embeddings.to(device)
            e = system.shared_embedding(modality, z)
            logits = system.calibration.scale(index, system.branches[modality].head(z))
            targets = reliability_targets(logits.unsqueeze(1), bank.label_tensor.to(device)).squeeze(1)
        loader = DataLoader(TensorDataset(e.cpu(), bank.quality, logits.cpu(), targets.cpu()),
                            batch_size=batch_size, shuffle=True)
        optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.01)
        for _ in range(epochs):
            for e_b, q_b, l_b, t_b in loader:
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    head(e_b.to(device), q_b.to(device), l_b.to(device)), t_b.to(device))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        with torch.no_grad():
            scores = head(e, bank.quality.to(device), logits).cpu().numpy()
        report[modality] = {"branch_accuracy": float(targets.mean()),
                            "reliability_auroc_in_sample": binary_auroc(scores, targets.cpu().numpy() > 0.5)}
    system.eval()
    unfreeze(system)
    return report


def calibrate(system: TernaryDiagnostic, val_banks: dict[str, dict], device: torch.device) -> dict:
    return {"temperature": fit_temperatures(system, val_banks),
            "reliability": train_reliability_heads(system, val_banks, device)}


def run_calibration(ctx: RunContext, source: str = "aligned", target: str = "calibrated") -> dict:
    modalities = configured_modalities(ctx)
    datasets = {m: build_datasets(m, ctx) for m in modalities}
    system = load_system(ctx, source)
    val_banks = cached_banks(system, datasets, "val", ctx, tag=source, refresh=True)
    ctx.logger.info("phase 4: calibration and reliability heads on validation data")
    report = calibrate(system, val_banks, ctx.device)
    save_checkpoint(ctx.checkpoint("system", target), ctx.checkpoint_state(system, modalities=modalities))
    write_report(ctx, "calibration", report)
    return report
