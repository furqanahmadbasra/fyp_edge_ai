"""One modality branch: encoder plus its auxiliary heads. Used on its own in phases 1-2 and inside the system."""

import torch
from torch import nn

from ..config import ExperimentConfig
from ..constants import MODALITIES, NUM_CLASSES, NUM_CYCLE_CLASSES
from .audio import AudioEncoder
from ..losses.adversarial import grad_reverse
from .common import ClassifierHead
from .image import ImageEncoder
from .text import TextEncoder

# Keys that each modality reads from a batch dictionary.
INPUT_KEYS = {"audio": ("waveform",), "image": ("image",), "text": ("ids", "mask")}


def build_encoder(modality: str, cfg: ExperimentConfig) -> nn.Module:
    if modality == "audio":
        return AudioEncoder(cfg.audio, cfg.quant)
    if modality == "image":
        return ImageEncoder(cfg.image, cfg.quant)
    if modality == "text":
        return TextEncoder(cfg.text, cfg.quant)
    raise ValueError(f"unknown modality {modality!r}; expected one of {MODALITIES}")


def encoder_dim(modality: str, cfg: ExperimentConfig) -> int:
    return {"audio": cfg.audio.embed_dim, "image": cfg.image.embed_dim, "text": cfg.text.embed_dim}[modality]


class UnimodalModel(nn.Module):
    """encoder -> z_m -> diagnosis head (and, for audio, a crackle/wheeze cycle head)."""

    def __init__(self, modality: str, encoder: nn.Module, embed_dim: int, head_hidden: int,
                 dropout: float = 0.1, num_classes: int = NUM_CLASSES, cycle_classes: int = 0,
                 source_classes: int = 0, grl_strength: float = 0.0) -> None:
        super().__init__()
        self.modality = modality
        self.encoder = encoder
        self.head = ClassifierHead(embed_dim, head_hidden, num_classes, dropout)
        self.cycle_head = ClassifierHead(embed_dim, head_hidden, cycle_classes, dropout) if cycle_classes else None
        # Training-only head that predicts the dataset through a gradient-reversal layer (see losses/adversarial.py).
        self.source_head = ClassifierHead(embed_dim, head_hidden, source_classes, dropout) if source_classes else None
        self.grl_strength = grl_strength

    def embed(self, inputs: dict[str, torch.Tensor], return_hidden: bool = False):
        if self.modality == "audio":
            return self.encoder(inputs["waveform"])
        if self.modality == "image":
            return self.encoder(inputs["image"])
        return self.encoder(inputs["ids"], inputs["mask"], return_hidden=return_hidden)

    def forward(self, inputs: dict[str, torch.Tensor], return_hidden: bool = False) -> dict[str, torch.Tensor]:
        hidden = None
        z = self.embed(inputs, return_hidden)
        if isinstance(z, tuple):
            z, hidden = z
        out = {"embedding": z, "logits": self.head(z)}
        if self.cycle_head is not None:
            out["cycle_logits"] = self.cycle_head(z)
        if self.source_head is not None and self.training:
            out["source_logits"] = self.source_head(grad_reverse(z, self.grl_strength))
        if hidden is not None:
            out["hidden"] = hidden
        return out


def build_unimodal(modality: str, cfg: ExperimentConfig) -> UnimodalModel:
    cycle = NUM_CYCLE_CLASSES if modality == "audio" else 0
    adversarial = modality == "audio" and cfg.audio.adversarial_source_weight > 0
    return UnimodalModel(modality, build_encoder(modality, cfg), encoder_dim(modality, cfg),
                         cfg.fusion.head_hidden, cfg.fusion.head_dropout, NUM_CLASSES, cycle,
                         cfg.audio.num_sources if adversarial else 0,
                         cfg.audio.adversarial_source_weight if adversarial else 0.0)
