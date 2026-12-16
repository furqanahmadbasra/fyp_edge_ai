"""Final evaluation (Section 5.10): branches, ICBHI score, the seven input combinations, calibration,
bootstrap intervals, model size, CPU latency and arithmetic energy."""

from __future__ import annotations

import copy
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..baselines.fusion import mean_probability_fusion, product_of_experts_fusion
from ..config import ExperimentConfig
from ..constants import MODALITIES, MODALITY_INDEX, NUM_CLASSES
from ..data import PseudoSetDataset, make_cached_collate
from ..evaluation import (
    ALL_SUBSETS,
    bootstrap_ci,
    classification_metrics,
    estimate_energy_mj,
    expected_calibration_error,
    icbhi_score,
    macro_f1,
    measure_latency,
    operation_counts,
    subset_name,
)
from ..models.system import MultimodalBatch, TernaryDiagnostic, system_size_report
from ..models.unimodal import encoder_dim
from ..quantization import freeze_ternary
from .common import cached_banks, load_system, per_source_metrics, write_report
from .context import RunContext
from .data import build_datasets, configured_modalities, make_loader

EVAL_SETS_PER_SUBSET = 4000
EVAL_SEED_OFFSET = 1000


def _macro_f1(probs: np.ndarray, labels: np.ndarray) -> float:
    return macro_f1(labels, probs.argmax(1), NUM_CLASSES)


def patient_level(probs: np.ndarray, labels: np.ndarray, patients: list[str]) -> dict:
    """Averages window probabilities per patient (each patient has one diagnosis)."""
    grouped: dict[str, list[int]] = defaultdict(list)
    for i, patient in enumerate(patients):
        grouped[patient].append(i)
    order = sorted(grouped)
    p = np.stack([probs[grouped[k]].mean(0) for k in order])
    y = np.array([labels[grouped[k][0]] for k in order])
    return classification_metrics(p, y)


def evaluate_branches(system: TernaryDiagnostic, datasets: dict, banks: dict, ctx: RunContext) -> dict:
    report = {}
    for modality, entry in banks.items():
        test = datasets[modality]["test"]
        raw = entry["logits"]
        labels = entry["bank"].label_tensor.numpy()
        temperature = float(system.calibration.temperature[MODALITY_INDEX[modality]])
        probs = (raw / temperature).softmax(-1).numpy()
        result = {
            "metrics": per_source_metrics(probs, labels, test.sources()),
            "ece_uncalibrated": expected_calibration_error(raw.softmax(-1).numpy(), labels),
            "ece_calibrated": expected_calibration_error(probs, labels),
            "macro_f1_ci": bootstrap_ci(_macro_f1, probs, labels, seed=ctx.cfg.train.seed,
                                        groups=test.patient_ids()),
        }
        if modality == "audio":
            result["patient_level"] = patient_level(probs, labels, test.patient_ids())
        report[modality] = result
    return report


@torch.no_grad()
def evaluate_icbhi(system: TernaryDiagnostic, datasets: dict, ctx: RunContext) -> dict | None:
    cycles = datasets.get("audio", {}).get("icbhi_cycles")
    if cycles is None:
        return None
    branch = system.branches["audio"]
    loader = make_loader(cycles, "audio", ctx.cfg.train, train=False)
    labels, preds = [], []
    for batch in loader:
        z = branch.embed({"waveform": batch["waveform"].to(ctx.device)})
        preds.append(branch.cycle_head(z).argmax(-1).cpu())
        labels.append(batch["cycle_label"])
    return icbhi_score(torch.cat(labels).numpy(), torch.cat(preds).numpy())


@torch.no_grad()
def evaluate_subsets(system: TernaryDiagnostic, banks: dict, ctx: RunContext) -> dict:
    """Fused prediction versus averaging and versus each single available branch, on test pseudo-sets."""
    cfg = ctx.cfg
    collate = make_cached_collate({m: encoder_dim(m, cfg) for m in MODALITIES})
    sources = {m: entry["bank"] for m, entry in banks.items()}
    report = {}
    for subset in ALL_SUBSETS:
        if not set(subset) <= set(sources):
            continue
        sets = PseudoSetDataset(sources, EVAL_SETS_PER_SUBSET, 0.0, 0.0,
                                seed=cfg.train.seed + EVAL_SEED_OFFSET, subset=subset)
        fused, averaged, poe, single, labels = [], [], [], defaultdict(list), []
        for batch in DataLoader(sets, batch_size=512, collate_fn=collate):
            batch = batch.to(ctx.device)
            out = system.integrate(batch.embeddings, batch.available, batch.quality)
            fused.append(out.probs.cpu())
            averaged.append(mean_probability_fusion(out.unimodal_probs, out.available).cpu())
            poe.append(product_of_experts_fusion(out.unimodal_probs, out.available).cpu())
            for m in subset:
                single[m].append(out.unimodal_probs[:, MODALITY_INDEX[m]].cpu())
            labels.append(batch.labels.cpu())
        y = torch.cat(labels).numpy()
        single_f1 = {m: _macro_f1(torch.cat(v).numpy(), y) for m, v in single.items()}
        fused_probs = torch.cat(fused).numpy()
        report[subset_name(subset)] = {
            "fused": classification_metrics(fused_probs, y),
            "fused_macro_f1_ci": bootstrap_ci(_macro_f1, fused_probs, y, seed=cfg.train.seed),
            "mean_probability": classification_metrics(torch.cat(averaged).numpy(), y),
            # Naive-Bayes combination with no trained parameters. The pseudo-sets assume conditionally independent
            # modalities, which is exactly what this rule assumes, so the learned fusion must beat it to show it learned more.
            "product_of_experts": classification_metrics(torch.cat(poe).numpy(), y),
            "single_branch_macro_f1": single_f1,
            "best_single_branch_macro_f1": max(single_f1.values()),
        }
    return report


@torch.no_grad()
def evaluate_conflict_warning(system: TernaryDiagnostic, banks: dict, ctx: RunContext) -> dict:
    """Share of warnings on pseudo-sets with one conflicting member versus on consistent sets."""
    cfg = ctx.cfg
    if len(banks) < 2:
        return {}
    collate = make_cached_collate({m: encoder_dim(m, cfg) for m in MODALITIES})
    sources = {m: entry["bank"] for m, entry in banks.items()}
    subset = tuple(m for m in MODALITIES if m in sources)
    rates = {}
    for name, prob in (("consistent", 0.0), ("conflicting", 1.0)):
        sets = PseudoSetDataset(sources, EVAL_SETS_PER_SUBSET, 0.0, prob, seed=cfg.train.seed + 2 * EVAL_SEED_OFFSET,
                                subset=subset)
        flags = []
        for batch in DataLoader(sets, batch_size=512, collate_fn=collate):
            batch = batch.to(ctx.device)
            flags.append(system.integrate(batch.embeddings, batch.available, batch.quality).conflict.cpu())
        rates[f"warning_rate_{name}"] = float(torch.cat(flags).float().mean())
    return rates


def example_batch(cfg: ExperimentConfig, batch_size: int = 1) -> MultimodalBatch:
    """Random inputs with the deployment shapes (one patient with all three inputs) for timing."""
    return MultimodalBatch(
        available=torch.ones(batch_size, len(MODALITIES), dtype=torch.bool),
        quality=torch.rand(batch_size, len(MODALITIES), cfg.fusion.quality_features),
        waveform=torch.randn(batch_size, cfg.audio.window_samples) * 0.1,
        image=torch.randn(batch_size, cfg.image.in_channels, cfg.image.image_size, cfg.image.image_size),
        ids=torch.randint(1, cfg.text.vocab_size, (batch_size, cfg.text.max_tokens)),
        mask=torch.ones(batch_size, cfg.text.max_tokens, dtype=torch.bool),
    )


def system_measurements(system: TernaryDiagnostic, ctx: RunContext, latency_runs: int = 1000) -> dict:
    """Size, CPU latency (median and 95th percentile) and operation counts of the frozen integer model."""
    deployed = copy.deepcopy(system).cpu().eval()
    freeze_ternary(deployed)
    batch = example_batch(ctx.cfg)
    latency = measure_latency(lambda: deployed(batch), runs=latency_runs, warmup=min(20, latency_runs))
    counts = operation_counts(deployed, lambda: deployed(batch))
    size = system_size_report(system)
    return {
        "size": size.as_rows(),
        "size_table": size.to_table(),
        "latency_cpu_ms": latency.as_dict(),
        "cpu_threads": torch.get_num_threads(),
        "operations": counts,
        "energy": estimate_energy_mj(counts),
    }


def evaluate_system(ctx: RunContext, checkpoint: str = "final", latency_runs: int = 1000) -> dict:
    modalities = configured_modalities(ctx)
    datasets = {m: build_datasets(m, ctx) for m in modalities}
    system = load_system(ctx, checkpoint).eval()
    banks = cached_banks(system, datasets, "test", ctx, tag=checkpoint, refresh=True)
    ctx.logger.info("evaluation of checkpoint '%s' on %s", checkpoint, ", ".join(modalities))
    report = {
        "checkpoint": checkpoint,
        "modalities": list(modalities),
        "beta": float(system.fusion.beta),
        "temperatures": {m: float(system.calibration.temperature[MODALITY_INDEX[m]]) for m in MODALITIES},
        "branches": evaluate_branches(system, datasets, banks, ctx),
        "icbhi": evaluate_icbhi(system, datasets, ctx),
        "subsets": evaluate_subsets(system, banks, ctx),
        "conflict_warning": evaluate_conflict_warning(system, banks, ctx),
        "system": system_measurements(system, ctx, latency_runs),
    }
    write_report(ctx, f"evaluation_{checkpoint}", report)
    ctx.logger.info("\n%s", report["system"]["size_table"])
    return report
