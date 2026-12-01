"""The complete Ternary-Diagnostic model: three branches, the shared space and availability-aware fusion."""

from __future__ import annotations

from dataclasses import dataclass, fields

import torch
from torch import nn

from ..config import ExperimentConfig
from ..constants import MODALITIES, NUM_CLASSES, NUM_MODALITIES
from ..quantization import SizeReport, size_report
from .common import ClassifierHead
from .fusion import (
    AvailabilityAwareFusion,
    ClassPrototypes,
    ModalityProjector,
    ReliabilityHead,
    SharedAdapter,
    TemperatureScaler,
    detect_conflict,
)
from .unimodal import INPUT_KEYS, build_unimodal, encoder_dim


@dataclass
class MultimodalBatch:
    """A batch of patients; any modality may be missing for any patient, as recorded in `available`."""

    available: torch.Tensor                    # [B, 3] bool, order given by constants.MODALITIES
    quality: torch.Tensor                      # [B, 3, Q] input-quality features (zeros when missing)
    labels: torch.Tensor | None = None         # [B]
    waveform: torch.Tensor | None = None       # [B, S]
    image: torch.Tensor | None = None          # [B, 1, H, W]
    ids: torch.Tensor | None = None            # [B, L]
    mask: torch.Tensor | None = None           # [B, L]
    conflict: torch.Tensor | None = None       # [B] bool, pseudo-sets built with conflicting evidence
    member_labels: torch.Tensor | None = None  # [B, 3] label of each member (IGNORE_INDEX when missing)

    @property
    def batch_size(self) -> int:
        return self.available.shape[0]

    def inputs(self, modality: str) -> dict[str, torch.Tensor]:
        return {key: getattr(self, key) for key in INPUT_KEYS[modality]}

    def to(self, device: torch.device | str) -> MultimodalBatch:
        moved = {f.name: getattr(self, f.name) for f in fields(self)}
        return MultimodalBatch(**{k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
                                  for k, v in moved.items()})


@dataclass
class DiagnosisOutput:
    logits: torch.Tensor            # [B, C] final logits (Equation 7)
    probs: torch.Tensor             # [B, C]
    shared_logits: torch.Tensor     # [B, C] classifier on the fused embedding
    unimodal_logits: torch.Tensor   # [B, M, C] temperature-calibrated branch logits
    unimodal_probs: torch.Tensor    # [B, M, C]
    reliability: torch.Tensor       # [B, M] reliability logits r_m
    weights: torch.Tensor           # [B, M] fusion weights alpha_m (0 for missing modalities)
    available: torch.Tensor         # [B, M]
    conflict: torch.Tensor          # [B] bool conflict warning
    embeddings: torch.Tensor        # [B, M, D] shared-space embeddings e_m
    fused: torch.Tensor             # [B, D]


class TernaryDiagnostic(nn.Module):
    def __init__(self, cfg: ExperimentConfig) -> None:
        super().__init__()
        f = cfg.fusion
        self.cfg = cfg
        self.branches = nn.ModuleDict({m: build_unimodal(m, cfg) for m in MODALITIES})
        self.projectors = nn.ModuleDict({m: ModalityProjector(encoder_dim(m, cfg), f.dim) for m in MODALITIES})
        self.adapter = SharedAdapter(f.dim, f.adapter_hidden)
        self.prototypes = ClassPrototypes(NUM_CLASSES, f.dim, f.prototype_temperature)
        self.shared_head = ClassifierHead(f.dim, f.head_hidden, NUM_CLASSES, f.head_dropout)
        self.reliability = nn.ModuleDict({
            m: ReliabilityHead(f.dim, f.quality_features, f.reliability_hidden) for m in MODALITIES
        })
        self.calibration = TemperatureScaler(NUM_MODALITIES)
        self.fusion = AvailabilityAwareFusion(f.beta)
        self.conflict_threshold = f.conflict_threshold

    # ----- single-modality path (alignment training) -----

    def shared_embedding(self, modality: str, z: torch.Tensor) -> torch.Tensor:
        return self.adapter(self.projectors[modality](z))

    def modality_forward(self, modality: str, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Branch outputs plus the shared-space embedding, shared logits and prototype logits."""
        out = self.branches[modality](inputs)
        e = self.shared_embedding(modality, out["embedding"])
        out.update(shared_embedding=e, shared_logits=self.shared_head(e), prototype_logits=self.prototypes(e))
        return out

    # ----- multimodal path -----

    def encode(self, batch: MultimodalBatch) -> dict[str, torch.Tensor]:
        """Runs each encoder only on the patients for whom that modality is available."""
        z = {}
        device = batch.available.device
        for index, modality in enumerate(MODALITIES):
            rows = batch.available[:, index].nonzero(as_tuple=True)[0]
            dim = encoder_dim(modality, self.cfg)
            if rows.numel() == 0:
                z[modality] = torch.zeros(batch.batch_size, dim, device=device)
                continue
            inputs = {key: value[rows] for key, value in batch.inputs(modality).items()}
            emb = self.branches[modality].embed(inputs)
            z[modality] = torch.zeros(batch.batch_size, dim, device=device, dtype=emb.dtype).index_copy(0, rows, emb)
        return z

    def integrate(self, z: dict[str, torch.Tensor], available: torch.Tensor,
                  quality: torch.Tensor) -> DiagnosisOutput:
        """Fuses precomputed branch embeddings z_m; also used with cached embeddings and by the runtime."""
        available = available.bool()
        logits, embeddings, scores = [], [], []
        for index, modality in enumerate(MODALITIES):
            calibrated = self.calibration.scale(index, self.branches[modality].head(z[modality]))
            e = self.shared_embedding(modality, z[modality])
            logits.append(calibrated)
            embeddings.append(e)
            scores.append(self.reliability[modality](e, quality[:, index], calibrated))
        unimodal = torch.stack(logits, dim=1)
        embeddings = torch.stack(embeddings, dim=1)
        reliability = torch.stack(scores, dim=1)
        fused, weights = self.fusion(embeddings, reliability, available)
        shared = self.shared_head(fused)
        final = self.fusion.combine(shared, unimodal, weights)
        unimodal_probs = unimodal.float().softmax(-1)
        return DiagnosisOutput(
            logits=final, probs=final.float().softmax(-1), shared_logits=shared, unimodal_logits=unimodal,
            unimodal_probs=unimodal_probs, reliability=reliability, weights=weights, available=available,
            conflict=detect_conflict(unimodal_probs, available, self.conflict_threshold),
            embeddings=embeddings, fused=fused,
        )

    def forward(self, batch: MultimodalBatch) -> DiagnosisOutput:
        return self.integrate(self.encode(batch), batch.available, batch.quality)

    def encoder_parameters(self):
        for branch in self.branches.values():
            yield from branch.encoder.parameters()

    def integration_parameters(self):
        encoder_ids = {id(p) for p in self.encoder_parameters()}
        return [p for p in self.parameters() if id(p) not in encoder_ids]


COMPONENT_NAMES = {"audio": "Audio encoder", "image": "Chest radiograph encoder", "text": "Clinical text encoder"}
INTEGRATION_NAME = "Integration layer and heads"


def _component_of(qualified: str) -> str:
    if ".source_head." in qualified:
        return "training only"  # not deployed, not counted in the size report
    parts = qualified.split(".")
    if len(parts) > 2 and parts[0] == "branches" and parts[2] == "encoder":
        return COMPONENT_NAMES[parts[1]]
    return INTEGRATION_NAME


def system_size_report(model: TernaryDiagnostic) -> SizeReport:
    report = size_report(model, _component_of)
    order = list(COMPONENT_NAMES.values()) + [INTEGRATION_NAME]
    return SizeReport({name: report.groups[name] for name in order if name in report.groups})
