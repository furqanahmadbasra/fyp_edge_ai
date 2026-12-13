from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt, stft, welch

from backend.services.audio_extractor import _read_float_mono
from backend.services.dataset_index import RawAudioEntry

TARGET_SR = 4000
CLIP_SAMPLES = 20000  # 5.0 seconds @ 4,000 Hz
BANDPASS_LOW_HZ = 100.0
BANDPASS_HIGH_HZ = 1950.0


def resample_to_4khz(samples: np.ndarray, sr: int) -> np.ndarray:
    """Zero-aliasing polyphase resample to unified 4,000 Hz after DC removal."""
    if samples.size == 0 or sr <= 0:
        return np.zeros(0, dtype=np.float32)
    centered = (samples - float(np.mean(samples))).astype(np.float32)
    if sr == TARGET_SR:
        return centered
    g = math.gcd(TARGET_SR, int(sr))
    up = TARGET_SR // g
    down = int(sr) // g
    return resample_poly(centered, up, down).astype(np.float32)


def apply_clinical_bandpass(samples_4k: np.ndarray) -> np.ndarray:
    """5th-order zero-phase Butterworth bandpass (100 Hz – 1,950 Hz @ 4,000 Hz)."""
    if samples_4k.size < 36:
        return samples_4k.copy()
    sos = butter(5, [BANDPASS_LOW_HZ, BANDPASS_HIGH_HZ], btype="bandpass", fs=TARGET_SR, output="sos")
    return sosfiltfilt(sos, samples_4k).astype(np.float32)


def _envelope_bins(samples: np.ndarray, num_bins: int = 360) -> tuple[list[float], list[float]]:
    n = samples.shape[0]
    if n == 0:
        return [0.0], [0.0]
    bins = min(num_bins, n)
    edges = np.linspace(0, n, bins + 1, dtype=np.int64)
    mins, maxs = [], []
    for b in range(bins):
        seg = samples[edges[b] : edges[b + 1]]
        if seg.size == 0:
            mins.append(0.0)
            maxs.append(0.0)
        else:
            mins.append(round(float(np.min(seg)), 5))
            maxs.append(round(float(np.max(seg)), 5))
    return mins, maxs


def extract_bandpass_comparison(entry: RawAudioEntry, num_bins: int = 360) -> dict[str, Any]:
    """Compare signal BEFORE vs AFTER 5th-order Butterworth (100–1,950 Hz) bandpass filter."""
    raw_samples, orig_sr, channels, subtype = _read_float_mono(entry.abs_path)
    before = resample_to_4khz(raw_samples, orig_sr)
    after = apply_clinical_bandpass(before)

    # Cap visual time window to 10s max so waveform rhythms stay legible
    vis_n = min(before.shape[0], TARGET_SR * 10)
    before_vis = before[:vis_n]
    after_vis = after[:vis_n]

    b_mins, b_maxs = _envelope_bins(before_vis, num_bins=num_bins)
    a_mins, a_maxs = _envelope_bins(after_vis, num_bins=num_bins)
    shared_peak = float(max(np.max(np.abs(before_vis)) if vis_n else 1e-5, np.max(np.abs(after_vis)) if vis_n else 1e-5, 1e-5))

    # Welch PSD before vs after (0..2,000 Hz)
    nperseg = min(512, max(64, before.shape[0]))
    freqs, psd_before = welch(before, fs=TARGET_SR, nperseg=nperseg)
    _, psd_after = welch(after, fs=TARGET_SR, nperseg=nperseg)

    ref_power = float(np.max(psd_before)) + 1e-18
    psd_before_db = [round(float(10.0 * np.log10(max(v / ref_power, 1e-9))), 2) for v in psd_before]
    psd_after_db = [round(float(10.0 * np.log10(max(v / ref_power, 1e-9))), 2) for v in psd_after]

    low_mask = freqs < BANDPASS_LOW_HZ
    lung_mask = (freqs >= BANDPASS_LOW_HZ) & (freqs <= BANDPASS_HIGH_HZ)
    high_mask = freqs > BANDPASS_HIGH_HZ

    low_before = float(np.sum(psd_before[low_mask])) + 1e-18
    low_after = float(np.sum(psd_after[low_mask]))
    low_removed_pct = max(0.0, min(100.0, (1.0 - low_after / low_before) * 100.0))

    lung_before = float(np.sum(psd_before[lung_mask])) + 1e-18
    lung_after = float(np.sum(psd_after[lung_mask]))
    lung_retained_pct = max(0.0, min(100.0, (lung_after / lung_before) * 100.0))

    high_before = float(np.sum(psd_before[high_mask])) + 1e-18
    high_after = float(np.sum(psd_after[high_mask]))
    high_removed_pct = max(0.0, min(100.0, (1.0 - high_after / high_before) * 100.0))

    return {
        "dataset_id": entry.dataset_id,
        "index": entry.index,
        "filename": entry.filename,
        "orig_sample_rate": orig_sr,
        "analysis_sample_rate": TARGET_SR,
        "channels": channels,
        "subtype": subtype,
        "duration_shown_sec": round(vis_n / TARGET_SR, 3),
        "bandpass_hz": [BANDPASS_LOW_HZ, BANDPASS_HIGH_HZ],
        "shared_peak": round(shared_peak, 6),
        "rms_before": round(float(np.sqrt(np.mean(np.square(before)))), 5) if before.size else 0.0,
        "rms_after": round(float(np.sqrt(np.mean(np.square(after)))), 5) if after.size else 0.0,
        "low_removed_pct": round(low_removed_pct, 2),
        "lung_retained_pct": round(lung_retained_pct, 2),
        "high_removed_pct": round(high_removed_pct, 2),
        "before_mins": b_mins,
        "before_maxs": b_maxs,
        "after_mins": a_mins,
        "after_maxs": a_maxs,
        "psd_freqs_hz": [round(float(f), 1) for f in freqs],
        "psd_before_db": psd_before_db,
        "psd_after_db": psd_after_db,
    }


def extract_stft_spectrogram(entry: RawAudioEntry, n_fft: int = 256, max_frames: int = 220) -> dict[str, Any]:
    """Compute linear-Hz STFT spectrogram (0–2,000 Hz @ 4,000 Hz) for crackle/wheeze inspection."""
    raw_samples, orig_sr, channels, subtype = _read_float_mono(entry.abs_path)
    samples = resample_to_4khz(raw_samples, orig_sr)
    if samples.size < n_fft:
        samples = np.pad(samples, (0, n_fft - samples.size))

    hop = n_fft // 4  # 64 samples (16 ms) for sharp vertical crackles & horizontal wheezes
    freqs, times, zxx = stft(
        samples,
        fs=TARGET_SR,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop,
        boundary="zeros",
        padded=True,
    )
    mag = np.abs(zxx)
    max_mag = float(np.max(mag)) + 1e-10
    db = 20.0 * np.log10(np.maximum(mag / max_mag, 1e-4))  # [-80, 0] dB

    # Downsample time axis if recording is long (peak-preserving across columns)
    n_freqs, n_frames = db.shape
    if n_frames > max_frames:
        edges = np.linspace(0, n_frames, max_frames + 1, dtype=np.int64)
        ds_db = np.empty((n_freqs, max_frames), dtype=np.float32)
        ds_times = np.empty(max_frames, dtype=np.float32)
        for i in range(max_frames):
            lo, hi = int(edges[i]), max(int(edges[i]) + 1, int(edges[i + 1]))
            ds_db[:, i] = np.max(db[:, lo:hi], axis=1)
            ds_times[i] = float(np.mean(times[lo:hi]))
        db = ds_db
        times = ds_times

    return {
        "dataset_id": entry.dataset_id,
        "index": entry.index,
        "filename": entry.filename,
        "orig_sample_rate": orig_sr,
        "sample_rate": TARGET_SR,
        "n_fft": n_fft,
        "hop_length": hop,
        "freq_bins": int(db.shape[0]),
        "time_frames": int(db.shape[1]),
        "f_min_hz": round(float(freqs[0]), 1),
        "f_max_hz": round(float(freqs[-1]), 1),
        "duration_sec": round(float(times[-1]) if times.size else 0.0, 3),
        "v_min": -80.0,
        "v_max": 0.0,
        "unit": "dB",
        "matrix": np.round(db, 1).tolist(),
    }


def _hz_to_mel_slaney(freqs: np.ndarray) -> np.ndarray:
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = math.log(6.4) / 27.0
    freqs = np.asarray(freqs, dtype=np.float64)
    mels = (freqs - f_min) / f_sp
    log_mask = freqs >= min_log_hz
    mels[log_mask] = min_log_mel + np.log(freqs[log_mask] / min_log_hz) / logstep
    return mels


def _mel_to_hz_slaney(mels: np.ndarray) -> np.ndarray:
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = math.log(6.4) / 27.0
    mels = np.asarray(mels, dtype=np.float64)
    freqs = f_min + f_sp * mels
    log_mask = mels >= min_log_mel
    freqs[log_mask] = min_log_hz * np.exp(logstep * (mels[log_mask] - min_log_mel))
    return freqs


@lru_cache(maxsize=8)
def build_slaney_mel_filterbank(
    sr: int = TARGET_SR,
    n_fft: int = 256,
    n_mels: int = 64,
    f_min: float = 50.0,
    f_max: float = 2000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Slaney mel filterbank (matching torchaudio/librosa mel_scale='slaney', norm='slaney')."""
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sr / 2.0, n_freqs, dtype=np.float64)

    mel_min = _hz_to_mel_slaney(np.array([f_min]))[0]
    mel_max = _hz_to_mel_slaney(np.array([f_max]))[0]
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2, dtype=np.float64)
    hz_points = _mel_to_hz_slaney(mel_points)

    fb = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for m in range(n_mels):
        f_left, f_center, f_right = hz_points[m], hz_points[m + 1], hz_points[m + 2]
        lower = (fft_freqs - f_left) / max(f_center - f_left, 1e-12)
        upper = (f_right - fft_freqs) / max(f_right - f_center, 1e-12)
        fb[m] = np.maximum(0.0, np.minimum(lower, upper))
        # Slaney area normalization
        enorm = 2.0 / max(f_right - f_left, 1e-12)
        fb[m] *= enorm

    center_freqs = hz_points[1:-1]
    return fb.astype(np.float32), center_freqs.astype(np.float32)


def compute_slaney_logmel_matrix(
    samples_4k: np.ndarray,
    n_fft: int = 256,
    hop_length: int = 128,
    n_mels: int = 64,
    f_min: float = 50.0,
    f_max: float = 2000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact CompactStudentMamba StudentLogMelFrontend math on a 5.0s (20,000-sample) 4 kHz clip:
      - Reflect-padded centered STFT (Hann window, n_fft=256)
      - Power spectrum |X|^2 -> 64 Slaney Mel bins (50–2,000 Hz)
      - 10 * log10(S + 1e-10) -> per-clip z-score standardization (S_db - mean) / (std + 1e-6)
    hop_length=128 -> (64, 157); hop_length=80 -> (64, 251).
    """
    x = np.asarray(samples_4k, dtype=np.float32)
    if x.shape[0] < CLIP_SAMPLES:
        x = np.pad(x, (0, CLIP_SAMPLES - x.shape[0]))
    else:
        x = x[:CLIP_SAMPLES]

    # Center reflect padding matching torch.stft(..., center=True)
    pad = n_fft // 2
    x_pad = np.pad(x, (pad, pad), mode="reflect")
    n_frames = 1 + (x_pad.shape[0] - n_fft) // hop_length
    window = np.hanning(n_fft).astype(np.float32)

    # Vectorized framing via stride tricks
    stride = x_pad.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        x_pad,
        shape=(n_frames, n_fft),
        strides=(stride * hop_length, stride),
    )
    spec = np.fft.rfft(frames * window[None, :], n=n_fft, axis=1)
    power = (spec.real ** 2 + spec.imag ** 2).T.astype(np.float32)  # (n_freqs, n_frames)

    fb, center_freqs = build_slaney_mel_filterbank(TARGET_SR, n_fft, n_mels, f_min, f_max)
    mel_spec = np.matmul(fb, power)  # (64, T)
    log_mel = 10.0 * np.log10(np.maximum(mel_spec, 1e-10))

    mean = float(np.mean(log_mel))
    std = float(np.std(log_mel)) + 1e-6
    norm_mel = (log_mel - mean) / std
    return norm_mel.astype(np.float32), center_freqs


def extract_slaney_logmel_payload(entry: RawAudioEntry, hop_length: int = 128) -> dict[str, Any]:
    """Run exact preprocessing + Slaney Log-Mel frontend on the first 5.0s of a raw recording."""
    raw_samples, orig_sr, channels, subtype = _read_float_mono(entry.abs_path)
    x_4k = resample_to_4khz(raw_samples, orig_sr)
    x_bp = apply_clinical_bandpass(x_4k)

    valid_samples = min(CLIP_SAMPLES, int(x_bp.shape[0]))
    clip = np.zeros(CLIP_SAMPLES, dtype=np.float32)
    clip[:valid_samples] = x_bp[:valid_samples]
    if valid_samples > 0:
        rms = float(np.sqrt(np.mean(np.square(clip[:valid_samples]))))
        clip[:valid_samples] = np.clip(clip[:valid_samples] / (rms + 1e-6), -10.0, 10.0)

    hop = 80 if hop_length == 80 else 128
    mel_mat, center_freqs = compute_slaney_logmel_matrix(clip, hop_length=hop)

    return {
        "dataset_id": entry.dataset_id,
        "index": entry.index,
        "filename": entry.filename,
        "orig_sample_rate": orig_sr,
        "sample_rate": TARGET_SR,
        "n_fft": 256,
        "hop_length": hop,
        "shape": [int(mel_mat.shape[0]), int(mel_mat.shape[1])],
        "f_min_hz": 50.0,
        "f_max_hz": 2000.0,
        "valid_samples": valid_samples,
        "duration_sec": 5.0,
        "v_min": -3.0,
        "v_max": 3.0,
        "unit": "z-score",
        "mel_center_hz": [round(float(f), 1) for f in center_freqs],
        "matrix": np.round(mel_mat, 2).tolist(),
    }
