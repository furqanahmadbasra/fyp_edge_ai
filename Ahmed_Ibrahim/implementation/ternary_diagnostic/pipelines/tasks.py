"""The loss computation of every training phase, written as Tasks for the generic Trainer."""

from __future__ import annotations

import torch
from torch import nn

from ..config import LossConfig, TrainConfig
from ..constants import CLASS_NAMES, MODALITIES, NUM_CLASSES
from ..losses import (
    LayerMatching,
    alignment_loss,
    classification_loss,
    feature_loss,
    fusion_loss,
    kd_loss,
    member_loss,
    one_hot,
)
from ..models.system import TernaryDiagnostic
from ..models.unimodal import UnimodalModel
from ..preprocessing.audio import mix_batch
from ..quantization import set_quantization, ternary_layers


def _is_quantized(model: nn.Module) -> bool:
    return any(layer.quantize for _, layer in ternary_layers(model))


class _QuantizedEvaluation:
    """Evaluates in ternary mode even during the full-precision warm-up, then restores the mode."""

    def __init__(self, model: nn.Module, enabled: bool) -> None:
        self._model = model
        self._enabled = enabled
        self._previous: bool | None = None

    def on_eval_start(self) -> None:
        if self._enabled:
            self._previous = _is_quantized(self._model)
            set_quantization(self._model, True)

    def on_eval_end(self) -> None:
        if self._enabled and self._previous is not None:
            set_quantization(self._model, self._previous)


class UnimodalTask(_QuantizedEvaluation):
    """Phases 1 and 2 for audio and radiographs: cross-entropy, the audio cycle head, waveform mixing
    and, when a teacher is given, distillation of logits and embeddings."""

    def __init__(self, model: UnimodalModel, loss_cfg: LossConfig, train_cfg: TrainConfig,
                 teacher: UnimodalModel | None = None, eval_quantized: bool = False) -> None:
        super().__init__(model, eval_quantized)
        self.model = model
        self.teacher = teacher
        self.loss_cfg = loss_cfg
        self.train_cfg = train_cfg
        self.mixup = model.modality == "audio" and train_cfg.mixup_alpha > 0 and train_cfg.mixup_prob > 0

    def on_train_epoch_start(self) -> None:
        if self.teacher is not None:
            self.teacher.eval()

    def training_step(self, batch: dict) -> tuple[torch.Tensor, dict[str, float]]:
        labels = batch["label"]
        targets: torch.Tensor = labels
        inputs = batch
        mixed = self.mixup and torch.rand(()) < self.train_cfg.mixup_prob
        if mixed:
            waveform, targets = mix_batch(batch["waveform"], one_hot(labels, NUM_CLASSES), self.train_cfg.mixup_alpha)
            inputs = {**batch, "waveform": waveform}
        out = self.model(inputs)
        loss = classification_loss(out["logits"], targets, self.loss_cfg.label_smoothing)
        logs = {"ce": loss.item()}
        if "cycle_logits" in out and not mixed:  # cycle labels are not mixed, so mixed batches skip this term
            cycle = classification_loss(out["cycle_logits"], batch["cycle_label"])
            loss = loss + self.loss_cfg.cycle_weight * cycle
            logs["cycle"] = cycle.item()
        if "source_logits" in out and not mixed and "source_id" in batch:
            source = classification_loss(out["source_logits"], batch["source_id"])
            loss = loss + source  # its gradient is reversed inside the encoder (strength = adversarial_source_weight)
            logs["source_ce"] = source.item()
        if self.teacher is not None:
            with torch.no_grad():
                teacher_out = self.teacher(inputs)
            kd = kd_loss(out["logits"], teacher_out["logits"], self.loss_cfg.kd_temperature)
            feat = feature_loss(out["embedding"], teacher_out["embedding"])
            loss = loss + self.loss_cfg.kd_weight * kd + self.loss_cfg.feature_weight * feat
            logs.update(kd=kd.item(), feature=feat.item())
        return loss, logs

    def predict(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model(batch)["logits"].float().softmax(-1), batch["label"]


class LogitsTask:
    """Plain supervised training of a baseline model that maps one input tensor to logits."""

    def __init__(self, model: nn.Module, input_key: str, label_smoothing: float = 0.0) -> None:
        self.model = model
        self.input_key = input_key
        self.label_smoothing = label_smoothing

    def training_step(self, batch: dict) -> tuple[torch.Tensor, dict[str, float]]:
        loss = classification_loss(self.model(batch[self.input_key]), batch["label"], self.label_smoothing)
        return loss, {}

    def predict(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model(batch[self.input_key]).float().softmax(-1), batch["label"]


class TextTeacherTask:
    """Phase 1 for text: fine-tunes Bio_ClinicalBERT on the text version of each triage record."""

    def __init__(self, teacher: nn.Module, label_smoothing: float = 0.0) -> None:
        self.teacher = teacher
        self.label_smoothing = label_smoothing

    def training_step(self, batch: dict) -> tuple[torch.Tensor, dict[str, float]]:
        return classification_loss(self.teacher(batch["text"]), batch["label"], self.label_smoothing), {}

    def predict(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        return self.teacher(batch["text"]).float().softmax(-1), batch["label"]


class TextDistillationTask(_QuantizedEvaluation):
    """Phase 2 for text (Equation 3): CE + T^2 KL to the teacher + pooled layer matching."""

    def __init__(self, student: UnimodalModel, teacher: nn.Module, layer_matching: LayerMatching,
                 loss_cfg: LossConfig, eval_quantized: bool = False) -> None:
        super().__init__(student, eval_quantized)
        self.student = student
        self.teacher = teacher
        self.layer_matching = layer_matching
        self.loss_cfg = loss_cfg
        # Optional extra weight on pneumonia in the label loss (loss.pneumonia_weight); 1.0 keeps plain cross-entropy.
        self.class_weights = None
        if loss_cfg.pneumonia_weight != 1.0:
            weights = torch.ones(NUM_CLASSES)
            weights[CLASS_NAMES.index("pneumonia")] = loss_cfg.pneumonia_weight
            self.class_weights = weights

    def on_train_epoch_start(self) -> None:
        self.teacher.eval()

    def training_step(self, batch: dict) -> tuple[torch.Tensor, dict[str, float]]:
        out = self.student(batch, return_hidden=True)
        with torch.no_grad():
            teacher_logits, teacher_hidden = self.teacher(batch["text"], return_hidden=True)
        weights = None if self.class_weights is None else self.class_weights.to(out["logits"].device)
        ce = classification_loss(out["logits"], batch["label"], self.loss_cfg.label_smoothing, weights)
        kd = kd_loss(out["logits"], teacher_logits, self.loss_cfg.kd_temperature)
        loss = ce + self.loss_cfg.kd_weight * kd
        logs = {"ce": ce.item(), "kd": kd.item()}
        if self.loss_cfg.feature_weight > 0:
            layers = self.layer_matching(out["hidden"], teacher_hidden)
            loss = loss + self.loss_cfg.feature_weight * layers
            logs["layers"] = layers.item()
        return loss, logs

    def predict(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        return self.student(batch)["logits"].float().softmax(-1), batch["label"]


class AlignmentTask:
    """Phase 3 (Equation 4) on alternating single-modality batches given as (modality, batch) pairs."""

    def __init__(self, system: TernaryDiagnostic, loss_cfg: LossConfig, freeze_encoders: bool = True) -> None:
        self.system = system
        self.loss_cfg = loss_cfg
        self.freeze_encoders = freeze_encoders

    def on_train_epoch_start(self) -> None:
        if self.freeze_encoders:  # frozen encoders must not update their batch-norm statistics
            for branch in self.system.branches.values():
                branch.encoder.eval()

    def training_step(self, item: tuple[str, dict]) -> tuple[torch.Tensor, dict[str, float]]:
        modality, batch = item
        out = self.system.modality_forward(modality, batch)
        loss, logs = alignment_loss(out, batch["label"], self.loss_cfg)
        if "cycle_logits" in out:
            cycle = classification_loss(out["cycle_logits"], batch["cycle_label"])
            loss = loss + self.loss_cfg.cycle_weight * cycle
            logs["cycle"] = cycle.item()
        return loss, {f"{modality}/{k}": v for k, v in logs.items()}

    def predict(self, item: tuple[str, dict]) -> tuple[torch.Tensor, torch.Tensor]:
        modality, batch = item
        return self.system.modality_forward(modality, batch)["shared_logits"].float().softmax(-1), batch["label"]


class FusionTask:
    """Phase 5 on cached embeddings: trains the reliability heads and the shared classifier."""

    def __init__(self, system: TernaryDiagnostic, loss_cfg: LossConfig, frozen: list[nn.Module]) -> None:
        self.system = system
        self.loss_cfg = loss_cfg
        self.frozen = frozen

    def on_train_epoch_start(self) -> None:
        for module in self.frozen:
            module.eval()

    def training_step(self, batch) -> tuple[torch.Tensor, dict[str, float]]:
        out = self.system.integrate(batch.embeddings, batch.available, batch.quality)
        return fusion_loss(out, batch.labels, self.loss_cfg)

    def predict(self, batch) -> tuple[torch.Tensor, torch.Tensor]:
        return self.system.integrate(batch.embeddings, batch.available, batch.quality).probs, batch.labels


class FinetuneTask:
    """Final quantization-aware fine-tuning of the whole system on raw pseudo-sets."""

    def __init__(self, system: TernaryDiagnostic, loss_cfg: LossConfig) -> None:
        self.system = system
        self.loss_cfg = loss_cfg

    def training_step(self, batch) -> tuple[torch.Tensor, dict[str, float]]:
        out = self.system(batch)
        loss, logs = fusion_loss(out, batch.labels, self.loss_cfg)
        branches = member_loss(out.unimodal_logits, batch.member_labels, self.loss_cfg.label_smoothing)
        logs["branches"] = branches.item()
        return loss + self.loss_cfg.aux_weight * branches, logs

    def predict(self, batch) -> tuple[torch.Tensor, torch.Tensor]:
        return self.system(batch).probs, batch.labels


class RoundRobinLoader:
    """Alternates batches from several single-modality loaders: audio, image, text, audio, ...

    One epoch visits the largest loader once; smaller loaders restart when they run out.
    """

    def __init__(self, loaders: dict[str, torch.utils.data.DataLoader]) -> None:
        self.loaders = {m: loaders[m] for m in MODALITIES if m in loaders}
        if not self.loaders:
            raise ValueError("at least one loader is required")

    def __len__(self) -> int:
        return len(self.loaders) * max(len(loader) for loader in self.loaders.values())

    def __iter__(self):
        iterators = {m: iter(loader) for m, loader in self.loaders.items()}
        for _ in range(max(len(loader) for loader in self.loaders.values())):
            for modality, loader in self.loaders.items():
                try:
                    batch = next(iterators[modality])
                except StopIteration:
                    iterators[modality] = iter(loader)
                    batch = next(iterators[modality])
                yield modality, batch


class TaggedLoader:
    """Wraps a single-modality loader so that it yields (modality, batch) pairs."""

    def __init__(self, modality: str, loader: torch.utils.data.DataLoader) -> None:
        self.modality = modality
        self.loader = loader

    def __len__(self) -> int:
        return len(self.loader)

    def __iter__(self):
        for batch in self.loader:
            yield self.modality, batch
