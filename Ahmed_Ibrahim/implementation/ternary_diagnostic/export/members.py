"""Minimum viable system on the team members' own pipelines.

`MemberPipelineEngine` runs each input through the code its owner wrote, unchanged, and combines the results with
the MVS rule of the proposal (average the class probabilities of the available branches):

* lung sound -> Furqan's `TernaryAudioPredictor` (audio_inference.py: 4 kHz resampling, 100-1,950 Hz band-pass,
  5 s chunks, log-mel front end, 1.58-bit Mamba student, temperature scaling, his "refer to doctor" gate);
* radiograph -> Hassaan's `ImagePipeline` (pipeline.py: steps 1-6, quality flags, CLAHE, ternary ViT, his
  validation-tuned class thresholds, "Others" when unsure);
* triage record -> the text branch of an engine package (`DiagnosisEngine`, trained clinical text student).

It returns the same `DiagnosisResult` as `DiagnosisEngine`, so the command line and the local interface use either.
Class names are mapped into the engine order (normal, pneumonia, copd, other_respiratory, FR-18): the audio and
radiograph branches predict three classes and give 0 to other_respiratory.

A case is referred (FR-14) when any branch's own safety rule refers it, when an input fails the engine's quality
check (FR-15), or when two confident branches disagree (conflict rule, as in models/fusion/set_fusion.py).
"""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from ..constants import CLASS_NAMES, MODALITIES
from ..models.text.tokenizer import TriageRecord
from .input_quality import POOR, InputQuality, check_audio, check_image, colour_spread, to_float_audio
from .runtime import ANSWER, REFER, DiagnosisEngine, DiagnosisResult

REPO_ROOT = Path(__file__).resolve().parents[4]
AUDIO_DIR = (REPO_ROOT / "Furqan_Basra/project_fyp/audio_pipeline/final_organized_ipynb_pipelines/"
             "outputs_of_those_ipynb_files/actual_usage_plug_and_play")
IMAGE_DIR = REPO_ROOT / "Malik_Hassaan" / "image_pipeline"

# Members' class names -> engine class names
MEMBER_TO_ENGINE = {"Healthy": "normal", "COPD": "copd", "Pneumonia": "pneumonia", "Others": "other_respiratory"}
IMAGE_CLASSES = ("Healthy", "COPD", "Pneumonia")   # order of Hassaan's three probabilities
CONFLICT_THRESHOLD = 0.7                            # FusionConfig.conflict_threshold
MAJORITY = 0.5                                      # averaged inputs: refer when no class reaches half
MIN_AUDIO_SECONDS = 5.0                             # one chunk of Furqan's pipeline


def add_member_paths(audio_dir: Path = AUDIO_DIR, image_dir: Path = IMAGE_DIR) -> None:
    """The members' modules import each other by bare name (`from common import ...`), so their folders go on
    sys.path."""
    for folder in (audio_dir, image_dir):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))


def install_torchaudio_stand_in() -> bool:
    """Furqan's front end uses torchaudio.transforms.MelSpectrogram only. torchaudio stopped at 2.11 and cannot be
    installed next to PyTorch 2.14, so this stand-in performs the same operations (Hann-window STFT with reflect
    padding, power 2, Slaney mel filter bank with Slaney normalisation). Returns True if it was installed."""
    try:
        import torchaudio  # noqa: F401
        return False
    except ImportError:
        pass
    import types

    import torch

    def hz_to_mel(f):
        f = np.asarray(f, dtype=np.float64)
        mel = f / (200.0 / 3)
        log = f >= 1000.0
        return np.where(log, 15.0 + np.log(np.maximum(f, 1e-10) / 1000.0) / (np.log(6.4) / 27.0), mel)

    def mel_to_hz(m):
        m = np.asarray(m, dtype=np.float64)
        f = m * (200.0 / 3)
        return np.where(m >= 15.0, 1000.0 * np.exp((np.log(6.4) / 27.0) * (m - 15.0)), f)

    class MelSpectrogram(torch.nn.Module):
        def __init__(self, sample_rate, n_fft, win_length, hop_length, f_min, f_max, n_mels, power=2.0,
                     norm="slaney", mel_scale="slaney", center=True, pad_mode="reflect"):
            super().__init__()
            self.n_fft, self.hop, self.center, self.pad_mode, self.power = n_fft, hop_length, center, pad_mode, power
            self.register_buffer("window", torch.hann_window(win_length))
            fft_hz = np.linspace(0, sample_rate / 2, n_fft // 2 + 1)
            hz = mel_to_hz(np.linspace(hz_to_mel(f_min), hz_to_mel(f_max), n_mels + 2))
            fb = np.zeros((n_fft // 2 + 1, n_mels))
            for i in range(n_mels):
                lo, c, hi = hz[i], hz[i + 1], hz[i + 2]
                fb[:, i] = np.maximum(0, np.minimum((fft_hz - lo) / (c - lo), (hi - fft_hz) / (hi - c)))
                fb[:, i] *= 2.0 / (hi - lo)
            self.register_buffer("fb", torch.tensor(fb, dtype=torch.float32))

        def forward(self, wav):
            spec = torch.stft(wav, self.n_fft, self.hop, window=self.window, center=self.center,
                              pad_mode=self.pad_mode, return_complex=True).abs() ** self.power
            return torch.matmul(spec.transpose(-1, -2), self.fb).transpose(-1, -2)

    module = types.ModuleType("torchaudio")
    module.transforms = types.SimpleNamespace(MelSpectrogram=MelSpectrogram)
    sys.modules["torchaudio"] = module
    return True


def to_engine_order(probs: dict[str, float]) -> dict[str, float]:
    """Member class names -> engine class names, in engine order; classes a branch does not predict get 0."""
    mapped = {MEMBER_TO_ENGINE[name]: float(p) for name, p in probs.items()}
    return {c: mapped.get(c, 0.0) for c in CLASS_NAMES}


def conflict(branch_probs: dict[str, dict[str, float]], threshold: float = CONFLICT_THRESHOLD) -> bool:
    """True when at least two branches are confident (top probability >= threshold) and predict different classes."""
    tops = {max(p, key=p.get) for p in branch_probs.values() if max(p.values()) >= threshold}
    return len(tops) >= 2


def no_majority(fused: dict[str, float], n_inputs: int, majority: float = MAJORITY) -> bool:
    """True when two or more inputs were averaged and no class reaches `majority` of the probability.

    A single input is judged by its owner's own gate (audio 0.60, radiograph tuned thresholds, text package). Averaging
    inputs that point to different classes can give a weak top class that no member gate sees; with no patients that
    have several inputs to tune a threshold on, the rule asks for a plain majority."""
    return n_inputs >= 2 and max(fused.values()) < majority


def _to_gray(arr: np.ndarray) -> np.ndarray:
    """An in-memory image (RGB, RGBA or greyscale) -> 8-bit greyscale, as Hassaan's step 1 does for a file."""
    import cv2

    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGBA2GRAY)
    elif arr.ndim == 3:
        arr = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    if arr.dtype == np.uint16:
        arr = (arr / 256).astype(np.uint8)
    return arr.astype(np.uint8)


def _hassaan_gray(path) -> np.ndarray:
    from step1_input.input import load_gray

    return load_gray(str(path))


def _run_from_step2(pipe, gray: np.ndarray) -> dict:
    """Hassaan's ImagePipeline.run from step 2 onwards, for an image already in memory (the local interface passes
    arrays). Same functions in the same order; only step 1 (reading the file) is skipped."""
    import torch
    from common import OTHERS
    from step2_quality.quality import quality_flags
    from step3_preprocess.preprocess import preprocess
    from step5_decision.decision import decide
    from step6_output.output import build_result, to_dict

    quality = quality_flags(gray)
    if not quality["usable"]:
        return to_dict(build_result(z=[0.0] * pipe.model.encoder.proj.out_features, probs3=[1 / 3, 1 / 3, 1 / 3],
                                    ood_score=0.0, decision=OTHERS, reason="poor_quality", quality=quality))
    with torch.no_grad():
        x = torch.from_numpy(preprocess(gray)).unsqueeze(0).to(pipe.device)
        z, logits = pipe.model(x)
        probs3 = torch.softmax(logits, dim=1)[0].cpu().numpy()
    decision, reason = decide(probs3, 0.0, pipe.thresholds)
    return to_dict(build_result(z[0].cpu().numpy(), probs3, 0.0, decision, reason, quality))


class MemberPipelineEngine:
    """Accepts any combination of a lung-sound recording, a radiograph and a triage record (FR-01 to FR-03)."""

    def __init__(self, audio_predictor=None, image_pipeline=None, text_engine: DiagnosisEngine | None = None,
                 conflict_threshold: float = CONFLICT_THRESHOLD) -> None:
        self.audio = audio_predictor
        self.image = image_pipeline
        self.text = text_engine
        self.conflict_threshold = conflict_threshold

    @classmethod
    def from_checkpoints(cls, audio_checkpoint: str | Path | None = None, image_checkpoint: str | Path | None = None,
                         text_package: str | Path | None = None, device: str = "cpu",
                         audio_temperature: float | None = None) -> MemberPipelineEngine:
        """audio_checkpoint: Furqan's packed ternary file (best_ternary_1_58bit_audio_encoder_packed.pt).
        image_checkpoint: Hassaan's checkpoint (dict with num_classes, emb_dim, encoder_kwargs, state_dict).
        text_package: an engine package whose text branch is the trained student (tools/build_demo_package.py)."""
        add_member_paths()
        audio = image = text = None
        if audio_checkpoint is not None:
            install_torchaudio_stand_in()
            from audio_inference import TernaryAudioPredictor

            audio = TernaryAudioPredictor(audio_checkpoint, device=device, temperature=audio_temperature)
        if image_checkpoint is not None:
            import yaml
            from pipeline import ImagePipeline
            from step5_decision.decision import load_thresholds

            cfg = yaml.safe_load((IMAGE_DIR / "configs" / "image_config.yaml").read_text())
            thresholds, _ = load_thresholds(cfg["thresholds"])   # his validation-tuned thresholds when present
            image = ImagePipeline(str(image_checkpoint), thresholds, device=device)
        if text_package is not None:
            text = DiagnosisEngine.from_package(text_package, device)
        if audio is None and image is None and text is None:
            raise ValueError("give at least one of audio_checkpoint, image_checkpoint, text_package")
        return cls(audio, image, text)

    # ----- one branch each -----

    def _audio(self, audio) -> tuple[dict[str, float], list[str], InputQuality]:
        import soundfile as sf

        if isinstance(audio, (str, Path)):
            data, rate = sf.read(str(audio), always_2d=False)
            out = self.audio.predict_patient(Path(audio), return_embedding=False)
        else:
            # Furqan's reader takes a file path only, so an in-memory recording (Python API; the interface and the
            # command line pass files) goes through a temporary file that is deleted at once.
            data, rate = audio
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "recording.wav"
                sf.write(str(path), np.asarray(data), int(rate))
                out = self.audio.predict_patient(path, return_embedding=False)
        data = to_float_audio(np.asarray(data))
        data = data.mean(axis=1) if data.ndim == 2 else data
        report = check_audio(data, int(rate), MIN_AUDIO_SECONDS)
        reasons = [f"audio pipeline: {out['referral_reason']}"] if out["refer_to_doctor"] else []
        return to_engine_order(out["probabilities"]), reasons, report

    def _image(self, image) -> tuple[dict[str, float], list[str], InputQuality]:
        from PIL import Image

        if isinstance(image, (str, Path)):
            with Image.open(image) as img:
                spread = 0.0 if img.mode in {"L", "I", "I;16", "F", "1"} else colour_spread(np.asarray(img.convert("RGB")))
            out = self.image.run(str(image))                  # Hassaan's steps 1-6, unchanged
            gray = _hassaan_gray(image)
        else:
            arr = np.asarray(image)
            spread = colour_spread(arr) if arr.ndim == 3 else 0.0
            gray = _to_gray(arr)
            out = _run_from_step2(self.image, gray)           # same steps 2-6 on an array: nothing written to disk
        report = check_image(gray, spread)
        probs = dict(zip(IMAGE_CLASSES, out["probs"]))
        reasons = []
        if out["decision_name"] == "Others":
            why = {"poor_quality": "the radiograph failed its quality flags",
                   "low_confidence": "the top probability is below its tuned class threshold",
                   "ood": "the radiograph is out of distribution"}.get(out["reason"], out["reason"])
            reasons.append(f"radiograph pipeline: {why}")
        return to_engine_order(probs), reasons, report

    def _text(self, record: TriageRecord) -> tuple[dict[str, float], list[str], InputQuality] | None:
        if self.text.prepare_text(record) is None:
            return None   # an empty record carries no information and is treated as missing
        result = self.text.diagnose(record=record)
        report = InputQuality(**result.input_quality["text"])
        reasons = [f"triage record: {r}" for r in result.referral_reasons
                   if not r.startswith("text input failed the quality check")]
        return result.branch_probabilities["text"], reasons, report

    # ----- inference -----

    def diagnose(self, audio=None, image=None, record: TriageRecord | None = None) -> DiagnosisResult:
        start = time.perf_counter()
        branch, branch_reasons, reports = {}, [], {}
        if audio is not None:
            if self.audio is None:
                raise ValueError("no audio checkpoint was loaded")
            branch["audio"], reasons, reports["audio"] = self._audio(audio)
            branch_reasons += reasons
        if image is not None:
            if self.image is None:
                raise ValueError("no radiograph checkpoint was loaded")
            branch["image"], reasons, reports["image"] = self._image(image)
            branch_reasons += reasons
        if record is not None:
            if self.text is None:
                raise ValueError("no text package was loaded")
            out = self._text(record)
            if out is not None:
                branch["text"], reasons, reports["text"] = out
                branch_reasons += reasons
        if not branch:
            raise ValueError("at least one input (audio, image or triage record) is required")

        used = [m for m in MODALITIES if m in branch]
        fused = {c: float(np.mean([branch[m][c] for m in used])) for c in CLASS_NAMES}
        top = max(fused, key=fused.get)
        disagree = conflict({m: branch[m] for m in used}, self.conflict_threshold)
        reasons = [f"{m} input failed the quality check: " + "; ".join(reports[m].issues)
                   for m in used if reports[m].status == POOR]
        reasons += branch_reasons
        if disagree:
            reasons.append("the inputs disagree with high confidence")
        if no_majority(fused, len(used)):
            reasons.append(f"after averaging the inputs no class reaches {MAJORITY:.2f} (top: {top} {fused[top]:.2f})")
        return DiagnosisResult(
            prediction=top,
            confidence=fused[top],
            probabilities=fused,
            modalities_used=used,
            branch_probabilities={m: branch[m] for m in used},
            fusion_weights={m: 1.0 / len(used) for m in used},
            conflict_warning=disagree,
            latency_ms=(time.perf_counter() - start) * 1000.0,
            decision=REFER if reasons else ANSWER,
            referral_reasons=reasons,
            input_quality={m: reports[m].as_dict() for m in used},
        )
