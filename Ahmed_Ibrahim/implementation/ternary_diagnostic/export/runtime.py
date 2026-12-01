"""Offline inference: load a package into integer (frozen ternary) mode and diagnose one patient."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from ..constants import CLASS_NAMES, MODALITIES, MODALITY_INDEX
from ..models.system import TernaryDiagnostic
from ..models.text.tokenizer import ClinicalTokenizer, TriageRecord
from ..preprocessing.audio import (
    audio_quality_features,
    bandpass,
    load_waveform,
    normalize_waveform,
    resample,
    split_windows,
)
from ..preprocessing.image import image_quality_features, load_grayscale, preprocess_radiograph, to_tensor
from ..quantization import TERNARY_LAYER_TYPES, unpack_ternary
from .package import package_config, read_package, unpack_tensor


def band_of(cfg) -> tuple[float, float] | None:
    return (cfg.bandpass_low_hz, cfg.bandpass_high_hz) if cfg.bandpass_high_hz > 0 else None


def select_windows(windows: np.ndarray, max_windows: int) -> np.ndarray:
    """At most `max_windows` windows, evenly spaced over the recording (0 keeps all). The audio cost of a diagnosis is
    proportional to the number of windows, so this bounds the latency of a long recording."""
    if max_windows <= 0 or len(windows) <= max_windows:
        return windows
    return windows[np.linspace(0, len(windows) - 1, max_windows).round().astype(int)]


def load_package(path: str | Path, device: str | torch.device = "cpu") -> TernaryDiagnostic:
    """Rebuilds the model and installs the exact ternary weights, so inference uses the integer path."""
    package = read_package(path)
    model = TernaryDiagnostic(package_config(package))
    state = {name: unpack_tensor(entry) for name, entry in package["tensors"].items()}
    for name, value in package["buffers"].items():
        state[name] = value.float() if value.is_floating_point() else value
    model.load_state_dict(state)
    modules = dict(model.named_modules())
    for name, entry in package["tensors"].items():
        if entry["kind"] == "ternary":
            module = modules[name.rsplit(".", 1)[0]]
            if not isinstance(module, TERNARY_LAYER_TYPES):
                raise TypeError(f"{name} is packed as ternary but belongs to {type(module).__name__}")
            module.load_ternary(unpack_ternary(entry["packed"], entry["shape"]).float(), entry["scale"].float())
    return model.to(device).eval()


@dataclass
class DiagnosisResult:
    prediction: str
    confidence: float
    probabilities: dict[str, float]
    modalities_used: list[str]
    branch_probabilities: dict[str, dict[str, float]]
    fusion_weights: dict[str, float]
    conflict_warning: bool
    latency_ms: float

    def as_dict(self) -> dict:
        return asdict(self)


class DiagnosisEngine:
    """Accepts any combination of a lung-sound recording, a radiograph and a triage record."""

    def __init__(self, model: TernaryDiagnostic, device: str | torch.device = "cpu") -> None:
        self.model = model.to(device).eval()
        self.device = torch.device(device)
        self.cfg = model.cfg
        self.tokenizer = ClinicalTokenizer(self.cfg.text.max_tokens, self.cfg.text.token_scheme)

    @classmethod
    def from_package(cls, path: str | Path, device: str | torch.device = "cpu") -> DiagnosisEngine:
        return cls(load_package(path, device), device)

    # ----- input preparation -----

    def prepare_audio(self, audio: str | Path | tuple[np.ndarray, int]) -> tuple[torch.Tensor, np.ndarray]:
        """Recording -> overlapping 5-second windows [W, S] and the mean quality features."""
        sr = self.cfg.audio.sample_rate
        if isinstance(audio, (str, Path)):
            signal = load_waveform(audio, sr, band_of(self.cfg.audio))
        else:
            data, rate = audio
            data = np.asarray(data, dtype=np.float32)
            signal = resample(data.mean(axis=1) if data.ndim == 2 else data, int(rate), sr)
            if band_of(self.cfg.audio) is not None:
                signal = bandpass(signal, sr, *band_of(self.cfg.audio))
            signal = normalize_waveform(signal)
        duration = len(signal) / sr
        windows = split_windows(signal, self.cfg.audio.window_samples, self.cfg.audio.window_overlap)
        windows = select_windows(windows, self.cfg.audio.max_windows)
        quality = np.mean([audio_quality_features(w, sr, duration) for w in windows], axis=0)
        return torch.from_numpy(windows), quality.astype(np.float32)

    def prepare_image(self, image: str | Path | np.ndarray) -> tuple[torch.Tensor, np.ndarray]:
        gray = load_grayscale(image) if isinstance(image, (str, Path)) else np.asarray(image)
        if gray.ndim == 3:
            gray = gray.mean(axis=2)
        gray = gray.astype(np.uint8)
        cfg = self.cfg.image
        tensor = to_tensor(preprocess_radiograph(gray, cfg.image_size, cfg.clahe_clip_limit, cfg.clahe_tile_grid))
        if cfg.in_channels > 1:
            tensor = tensor.expand(cfg.in_channels, -1, -1)
        return tensor.unsqueeze(0), image_quality_features(gray)

    def prepare_text(self, record: TriageRecord) -> tuple[torch.Tensor, torch.Tensor, np.ndarray] | None:
        ids = self.tokenizer.encode(record)
        if not ids:
            return None  # an empty record carries no information and is treated as missing
        return (torch.tensor([ids]), torch.ones(1, len(ids), dtype=torch.bool),
                np.asarray(self.tokenizer.quality_features(record), dtype=np.float32))

    # ----- inference -----

    @torch.no_grad()
    def diagnose(self, audio=None, image=None, record: TriageRecord | None = None) -> DiagnosisResult:
        start = time.perf_counter()
        z = {}
        available = torch.zeros(1, len(MODALITIES), dtype=torch.bool)
        quality = torch.zeros(1, len(MODALITIES), self.cfg.fusion.quality_features)
        branches = self.model.branches

        if audio is not None:
            windows, q = self.prepare_audio(audio)
            # Embeddings of all windows of the recording are averaged into one audio embedding.
            z["audio"] = branches["audio"].embed({"waveform": windows.to(self.device)}).mean(0, keepdim=True)
            self._mark(available, quality, "audio", q)
        if image is not None:
            tensor, q = self.prepare_image(image)
            z["image"] = branches["image"].embed({"image": tensor.to(self.device)})
            self._mark(available, quality, "image", q)
        if record is not None:
            prepared = self.prepare_text(record)
            if prepared is not None:
                ids, mask, q = prepared
                z["text"] = branches["text"].embed({"ids": ids.to(self.device), "mask": mask.to(self.device)})
                self._mark(available, quality, "text", q)
        if not available.any():
            raise ValueError("at least one input (audio, image or triage record) is required")
        for modality in MODALITIES:
            if modality not in z:
                z[modality] = torch.zeros(1, self._dim(modality), device=self.device)

        out = self.model.integrate(z, available.to(self.device), quality.to(self.device))
        probs = out.probs[0].cpu()
        used = [m for m in MODALITIES if available[0, MODALITY_INDEX[m]]]
        top = int(probs.argmax())
        return DiagnosisResult(
            prediction=CLASS_NAMES[top],
            confidence=float(probs[top]),
            probabilities={c: float(p) for c, p in zip(CLASS_NAMES, probs)},
            modalities_used=used,
            branch_probabilities={m: {c: float(p) for c, p in zip(CLASS_NAMES, out.unimodal_probs[0, MODALITY_INDEX[m]])}
                                  for m in used},
            fusion_weights={m: float(out.weights[0, MODALITY_INDEX[m]]) for m in used},
            conflict_warning=bool(out.conflict[0]),
            latency_ms=(time.perf_counter() - start) * 1000.0,
        )

    def _dim(self, modality: str) -> int:
        return {"audio": self.cfg.audio.embed_dim, "image": self.cfg.image.embed_dim,
                "text": self.cfg.text.embed_dim}[modality]

    @staticmethod
    def _mark(available: torch.Tensor, quality: torch.Tensor, modality: str, q: np.ndarray) -> None:
        index = MODALITY_INDEX[modality]
        available[0, index] = True
        quality[0, index, :len(q)] = torch.from_numpy(np.asarray(q, dtype=np.float32))
