"""Waveform loading, normalisation, windowing, augmentation and quality features for lung sounds."""

from __future__ import annotations

import math
import random
import wave
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

try:  # soundfile handles every WAV sub-format; the scipy reader is the fallback.
    import soundfile as _soundfile
except ImportError:  # pragma: no cover - depends on the environment
    _soundfile = None

AUDIO_QUALITY_FEATURES = ("snr", "clipping", "duration", "level", "silence", "flatness")
REFERENCE_DURATION_S = 20.0  # ICBHI recordings last about 20 s


def _pcm_to_float(data: np.ndarray) -> np.ndarray:
    if data.dtype == np.uint8:
        return (data.astype(np.float32) - 128.0) / 128.0
    if np.issubdtype(data.dtype, np.integer):
        return data.astype(np.float32) / float(np.iinfo(data.dtype).max)
    return data.astype(np.float32)


def read_audio(path: str | Path) -> tuple[np.ndarray, int]:
    """Returns a mono float32 signal in [-1, 1] and its sample rate."""
    if _soundfile is not None:
        data, sr = _soundfile.read(str(path), dtype="float32", always_2d=True)
        return data.mean(axis=1), int(sr)
    from scipy.io import wavfile

    sr, data = wavfile.read(str(path))
    data = _pcm_to_float(np.asarray(data))
    if data.ndim == 2:
        data = data.mean(axis=1)
    return data.astype(np.float32), int(sr)


def audio_duration(path: str | Path) -> float:
    """Duration in seconds, read from the file header when possible."""
    if _soundfile is not None:
        return float(_soundfile.info(str(path)).duration)
    try:
        with wave.open(str(path), "rb") as handle:
            return handle.getnframes() / float(handle.getframerate())
    except (wave.Error, EOFError):
        data, sr = read_audio(path)
        return len(data) / float(sr)


def resample(signal: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return signal.astype(np.float32)
    from scipy.signal import resample_poly

    ratio = Fraction(target_sr, orig_sr).limit_denominator(1000)
    return resample_poly(signal, ratio.numerator, ratio.denominator).astype(np.float32)


def normalize_waveform(signal: np.ndarray, peak: float = 0.95, eps: float = 1e-8) -> np.ndarray:
    """Removes the DC offset and scales the peak amplitude to `peak`."""
    signal = signal - signal.mean()
    return (signal * (peak / max(float(np.abs(signal).max()), eps))).astype(np.float32)


def bandpass(signal: np.ndarray, sample_rate: int, low_hz: float, high_hz: float, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth band-pass. Applying the same band to every dataset removes differences in bandwidth
    (a 4 kHz vest, a 50-500 Hz extended-range mode, a 44.1 kHz recorder) that a raw-waveform model could use to
    recognise the dataset instead of the disease."""
    from scipy.signal import butter, sosfilt, sosfiltfilt

    nyquist = sample_rate / 2.0
    high = min(high_hz, 0.99 * nyquist) if high_hz > 0 else 0.99 * nyquist
    if low_hz <= 0 and high >= 0.99 * nyquist:
        return signal
    wn = [max(low_hz, 1.0) / nyquist, high / nyquist] if low_hz > 0 else high / nyquist
    sos = butter(order, wn, btype="bandpass" if low_hz > 0 else "lowpass", output="sos")
    filt = sosfiltfilt if len(signal) > 3 * (2 * order + 1) * 2 else sosfilt
    return np.asarray(filt(sos, signal), dtype=np.float32)


def load_waveform(path: str | Path, sample_rate: int, band: tuple[float, float] | None = None) -> np.ndarray:
    """Mono, resampled, optionally band-limited to `band` = (low_hz, high_hz), then DC-free and peak-normalised."""
    signal, sr = read_audio(path)
    signal = resample(signal, sr, sample_rate)
    if band is not None and band[1] > 0:
        signal = bandpass(signal, sample_rate, band[0], band[1])
    return normalize_waveform(signal)


def fit_length(signal: np.ndarray, length: int, mode: str = "repeat") -> np.ndarray:
    """Crops or pads to exactly `length` samples; short signals are repeated (or zero-padded)."""
    if len(signal) >= length:
        return signal[:length]
    if mode == "repeat" and len(signal) > 0:
        return np.tile(signal, math.ceil(length / len(signal)))[:length]
    return np.pad(signal, (0, length - len(signal)))


def window_starts(num_samples: int, window: int, overlap: float) -> list[int]:
    """Start positions of overlapping windows; the last window is aligned to the end of the signal."""
    if num_samples <= window:
        return [0]
    hop = max(1, int(round(window * (1.0 - overlap))))
    starts = list(range(0, num_samples - window + 1, hop))
    if starts[-1] + window < num_samples:
        starts.append(num_samples - window)
    return starts


def split_windows(signal: np.ndarray, window: int, overlap: float) -> np.ndarray:
    """[S] -> [num_windows, window]."""
    return np.stack([fit_length(signal[s:s + window], window) for s in window_starts(len(signal), window, overlap)])


class AudioAugment:
    """Mild waveform augmentation that keeps short adventitious sounds intact."""

    def __init__(self, sample_rate: int, max_shift_s: float = 0.25, gain_db: float = 6.0,
                 snr_db: tuple[float, float] = (15.0, 35.0), p_shift: float = 0.5, p_gain: float = 0.5,
                 p_noise: float = 0.3, noise_bank: list[np.ndarray] | None = None) -> None:
        self.max_shift = int(max_shift_s * sample_rate)
        self.gain_db = gain_db
        self.snr_db = snr_db
        self.p_shift, self.p_gain, self.p_noise = p_shift, p_gain, p_noise
        self.noise_bank = noise_bank or []

    def __call__(self, x: np.ndarray, rng: random.Random | None = None) -> np.ndarray:
        rng = rng or random
        x = x.copy()
        if self.max_shift and rng.random() < self.p_shift:
            x = np.roll(x, rng.randint(-self.max_shift, self.max_shift))
        if rng.random() < self.p_gain:
            x = x * 10 ** (rng.uniform(-self.gain_db, self.gain_db) / 20)
        if rng.random() < self.p_noise:
            x = self._add_noise(x, rng)
        return np.clip(x, -1.0, 1.0).astype(np.float32)

    def _add_noise(self, x: np.ndarray, rng: random.Random) -> np.ndarray:
        if self.noise_bank:
            noise = fit_length(self.noise_bank[rng.randrange(len(self.noise_bank))], len(x))
        else:
            noise = np.random.default_rng(rng.randrange(2 ** 31)).standard_normal(len(x)).astype(np.float32)
        signal_power = float(np.mean(x ** 2)) + 1e-10
        noise_power = float(np.mean(noise ** 2)) + 1e-10
        snr = rng.uniform(*self.snr_db)
        return x + noise * math.sqrt(signal_power / (noise_power * 10 ** (snr / 10)))


def mix_batch(x: torch.Tensor, targets: torch.Tensor, alpha: float,
              generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Waveform-level mixing of pairs in a batch together with their soft labels [B, C]."""
    lam = float(torch.distributions.Beta(alpha, alpha).sample()) if alpha > 0 else 1.0
    lam = max(lam, 1.0 - lam)  # keep the original sample dominant
    perm = torch.randperm(x.shape[0], generator=generator, device="cpu").to(x.device)
    return lam * x + (1 - lam) * x[perm], lam * targets + (1 - lam) * targets[perm]


def _frame_energies(x: np.ndarray, frame: int) -> np.ndarray:
    usable = (len(x) // frame) * frame
    if usable == 0:
        return np.array([float(np.mean(x ** 2)) + 1e-12])
    return (x[:usable].reshape(-1, frame) ** 2).mean(axis=1) + 1e-12


def audio_quality_features(x: np.ndarray, sample_rate: int, duration_s: float) -> np.ndarray:
    """Six measures in [0, 1]: SNR estimate, clipping, duration, level, silence and spectral flatness."""
    energies = _frame_energies(x, max(1, int(0.025 * sample_rate)))
    energies_db = 10 * np.log10(energies)
    snr_db = float(np.percentile(energies_db, 90) - np.percentile(energies_db, 10))
    peak = float(np.abs(x).max()) + 1e-12
    clipping = float(np.mean(np.abs(x) >= 0.999 * peak)) if peak > 1e-6 else 0.0
    level_db = 10 * math.log10(float(np.mean(x ** 2)) + 1e-12)
    silence = float(np.mean(energies_db < energies_db.max() - 50.0))
    spectrum = np.abs(np.fft.rfft(x[: min(len(x), 8 * sample_rate)])) ** 2 + 1e-12
    flatness = float(np.exp(np.mean(np.log(spectrum))) / np.mean(spectrum))
    return np.array([
        min(max(snr_db / 40.0, 0.0), 1.0),
        min(clipping * 100.0, 1.0),
        min(duration_s / REFERENCE_DURATION_S, 1.0),
        min(max((level_db + 60.0) / 60.0, 0.0), 1.0),
        silence,
        flatness,
    ], dtype=np.float32)
