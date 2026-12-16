from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.io import wavfile

from backend.services.dataset_index import RawAudioEntry, parse_icbhi_cycles


def _read_float_mono(path: Path) -> tuple[np.ndarray, int, int, str]:
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        info = sf.info(str(path))
        subtype = info.subtype or "PCM"
        channels = data.shape[1]
        mono_view = data.mean(axis=1) if channels > 1 else data[:, 0]
        return mono_view, int(sr), int(channels), subtype
    except Exception:
        sr, arr = wavfile.read(str(path))
        channels = 1 if arr.ndim == 1 else arr.shape[1]
        arr_f = arr.astype(np.float32)
        if np.issubdtype(arr.dtype, np.integer):
            max_val = float(np.iinfo(arr.dtype).max)
            if max_val > 0:
                arr_f = arr_f / max_val
        mono_view = arr_f.mean(axis=1) if arr_f.ndim > 1 else arr_f
        return mono_view, int(sr), int(channels), str(arr.dtype)


def _read_native_raw_wav(path: Path) -> tuple[np.ndarray, np.ndarray, int, int, str, str]:
    """Return (native_array_2d, float32_array_2d, sr, channels, subtype, native_dtype)."""
    try:
        info = sf.info(str(path))
        subtype = info.subtype or "PCM"
        dtype_map = {"PCM_16": "int16", "PCM_32": "int32", "FLOAT": "float32", "DOUBLE": "float64"}
        req_dtype = dtype_map.get(subtype, "int32" if "PCM" in subtype else "float32")
        native_data, sr = sf.read(str(path), dtype=req_dtype, always_2d=True)
        float_data, _ = sf.read(str(path), dtype="float32", always_2d=True)
        return native_data, float_data, int(sr), int(native_data.shape[1]), subtype, str(native_data.dtype)
    except Exception:
        sr, arr = wavfile.read(str(path))
        arr_2d = arr[:, None] if arr.ndim == 1 else arr
        float_data = arr_2d.astype(np.float32)
        if np.issubdtype(arr_2d.dtype, np.integer):
            max_v = float(np.iinfo(arr_2d.dtype).max)
            if max_v > 0:
                float_data = float_data / max_v
        return arr_2d, float_data, int(sr), int(arr_2d.shape[1]), str(arr_2d.dtype), str(arr_2d.dtype)


def extract_raw_waveform_payload(entry: RawAudioEntry, num_bins: int = 420) -> dict[str, Any]:
    samples, sr, channels, subtype = _read_float_mono(entry.abs_path)
    n_samples = int(samples.shape[0])
    duration_sec = float(n_samples / sr) if sr > 0 else 0.0

    if n_samples == 0:
        mins, maxs = [0.0], [0.0]
        dc_offset = rms = peak_abs = min_val = max_val = 0.0
    else:
        dc_offset = float(np.mean(samples))
        rms = float(np.sqrt(np.mean(np.square(samples))))
        peak_abs = float(np.max(np.abs(samples)))
        min_val = float(np.min(samples))
        max_val = float(np.max(samples))

        bins = min(num_bins, n_samples)
        edges = np.linspace(0, n_samples, bins + 1, dtype=np.int64)
        mins, maxs = [], []
        for b in range(bins):
            seg = samples[edges[b] : edges[b + 1]]
            if seg.size == 0:
                mins.append(0.0)
                maxs.append(0.0)
            else:
                mins.append(round(float(np.min(seg)), 5))
                maxs.append(round(float(np.max(seg)), 5))

    cycles: list[dict[str, Any]] = []
    if entry.dataset_id == "icbhi" and "txt_path" in entry.extra_meta:
        cycles = parse_icbhi_cycles(Path(entry.extra_meta["txt_path"]))

    extra = {k: v for k, v in entry.extra_meta.items() if k != "txt_path"}
    file_size_bytes = entry.abs_path.stat().st_size if entry.abs_path.exists() else 0

    return {
        "dataset_id": entry.dataset_id,
        "index": entry.index,
        "filename": entry.filename,
        "rel_path": entry.rel_path,
        "patient_id": entry.patient_id,
        "diagnosis": entry.diagnosis,
        "clinical_class": entry.clinical_class,
        "device_or_mode": entry.device_or_mode,
        "chest_location": entry.chest_location,
        "sample_rate": sr,
        "channels": channels,
        "subtype": subtype,
        "file_size_bytes": file_size_bytes,
        "num_samples": n_samples,
        "duration_sec": round(duration_sec, 3),
        "min_val": round(min_val, 6),
        "max_val": round(max_val, 6),
        "dc_offset": round(dc_offset, 6),
        "rms": round(rms, 5),
        "peak_abs": round(peak_abs, 5),
        "bins": len(mins),
        "mins": mins,
        "maxs": maxs,
        "cycles": cycles,
        "extra": extra,
        "audio_url": f"/api/audio/{entry.dataset_id}/{entry.index}",
    }


def extract_raw_samples_slice(
    entry: RawAudioEntry,
    offset: int = 0,
    limit: int = 100,
) -> dict[str, Any]:
    """Return actual raw .wav sample rows, encoding info, and numerical statistics."""
    native_2d, float_2d, sr, channels, subtype, native_dtype = _read_native_raw_wav(entry.abs_path)
    n_samples = int(float_2d.shape[0])
    start = max(0, min(offset, max(0, n_samples - 1))) if n_samples > 0 else 0
    end = min(start + limit, n_samples)

    mono_float = float_2d.mean(axis=1) if channels > 1 else float_2d[:, 0]
    zero_crossings = int(np.sum(np.diff(np.signbit(mono_float)))) if n_samples > 1 else 0

    rows = []
    for i in range(start, end):
        native_vals = [
            int(v) if np.issubdtype(native_2d.dtype, np.integer) else round(float(v), 6)
            for v in native_2d[i]
        ]
        float_vals = [round(float(v), 6) for v in float_2d[i]]
        rows.append(
            {
                "sample_idx": i,
                "time_sec": round(i / sr, 6) if sr > 0 else 0.0,
                "raw_native": native_vals[0] if channels == 1 else native_vals,
                "float32": float_vals[0] if channels == 1 else float_vals,
            }
        )

    is_int = np.issubdtype(native_2d.dtype, np.integer)
    return {
        "dataset_id": entry.dataset_id,
        "index": entry.index,
        "filename": entry.filename,
        "sample_rate": sr,
        "channels": channels,
        "subtype": subtype,
        "native_dtype": native_dtype,
        "file_size_bytes": entry.abs_path.stat().st_size if entry.abs_path.exists() else 0,
        "num_samples": n_samples,
        "duration_sec": round(n_samples / sr, 4) if sr > 0 else 0.0,
        "stats": {
            "native_min": int(np.min(native_2d)) if n_samples > 0 and is_int else (round(float(np.min(native_2d)), 6) if n_samples > 0 else 0),
            "native_max": int(np.max(native_2d)) if n_samples > 0 and is_int else (round(float(np.max(native_2d)), 6) if n_samples > 0 else 0),
            "float_min": round(float(np.min(mono_float)), 6) if n_samples > 0 else 0.0,
            "float_max": round(float(np.max(mono_float)), 6) if n_samples > 0 else 0.0,
            "mean_dc": round(float(np.mean(mono_float)), 6) if n_samples > 0 else 0.0,
            "std": round(float(np.std(mono_float)), 6) if n_samples > 0 else 0.0,
            "rms": round(float(np.sqrt(np.mean(np.square(mono_float)))), 6) if n_samples > 0 else 0.0,
            "zero_crossings": zero_crossings,
        },
        "offset": start,
        "limit": limit,
        "rows": rows,
    }


def extract_raw_dft_payload(entry: RawAudioEntry, num_bins: int = 360) -> dict[str, Any]:
    """Compute the Real Discrete Fourier Transform (rFFT) magnitude spectrum of raw audio."""
    samples, sr, channels, subtype = _read_float_mono(entry.abs_path)
    n_samples = int(samples.shape[0])
    nyquist = float(sr / 2.0) if sr > 0 else 0.0

    if n_samples < 2 or sr <= 0:
        return {
            "dataset_id": entry.dataset_id,
            "index": entry.index,
            "filename": entry.filename,
            "sample_rate": sr,
            "channels": channels,
            "subtype": subtype,
            "num_samples": n_samples,
            "nyquist_hz": nyquist,
            "dominant_freq_hz": 0.0,
            "spectral_centroid_hz": 0.0,
            "band_energy_pct": {"below_100hz": 0.0, "lung_100_2000hz": 0.0, "above_2000hz": 0.0},
            "freqs_hz": [0.0],
            "mag_db": [-100.0],
            "mag_linear": [0.0],
        }

    # Hann-windowed Real DFT (preserves raw signal spectrum without filtering/resampling)
    window = np.hanning(n_samples).astype(np.float32)
    win_sum = float(np.sum(window)) or 1.0
    spectrum = np.fft.rfft(samples * window)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / sr)
    mag = (2.0 / win_sum) * np.abs(spectrum)
    power = np.square(mag)

    total_power = float(np.sum(power)) + 1e-18
    below_100 = float(np.sum(power[freqs < 100.0]) / total_power * 100.0)
    lung_band = float(np.sum(power[(freqs >= 100.0) & (freqs <= 2000.0)]) / total_power * 100.0)
    above_2000 = float(np.sum(power[freqs > 2000.0]) / total_power * 100.0)

    # Dominant frequency (ignore DC bin < 5 Hz)
    non_dc_mask = freqs >= 5.0
    if np.any(non_dc_mask):
        non_dc_freqs = freqs[non_dc_mask]
        non_dc_mag = mag[non_dc_mask]
        dominant_freq_hz = float(non_dc_freqs[int(np.argmax(non_dc_mag))])
    else:
        dominant_freq_hz = 0.0

    mag_sum = float(np.sum(mag)) + 1e-18
    spectral_centroid_hz = float(np.sum(freqs * mag) / mag_sum)

    # Peak-preserving binning to `num_bins` so narrowband wheeze peaks stay sharp
    n_fft_bins = freqs.shape[0]
    bins = min(num_bins, n_fft_bins)
    edges = np.linspace(0, n_fft_bins, bins + 1, dtype=np.int64)
    out_freqs: list[float] = []
    out_mag: list[float] = []

    for b in range(bins):
        lo, hi = int(edges[b]), int(edges[b + 1])
        if hi <= lo:
            lo = min(lo, n_fft_bins - 1)
            hi = lo + 1
        seg_mag = mag[lo:hi]
        seg_freq = freqs[lo:hi]
        peak_i = int(np.argmax(seg_mag))
        out_freqs.append(round(float(seg_freq[peak_i]), 2))
        out_mag.append(float(seg_mag[peak_i]))

    out_mag_arr = np.asarray(out_mag, dtype=np.float64)
    max_mag = float(np.max(out_mag_arr)) if out_mag_arr.size else 1.0
    if max_mag <= 0:
        max_mag = 1.0
    mag_linear = [round(float(v / max_mag), 5) for v in out_mag_arr]
    mag_db = [round(float(20.0 * np.log10(max(v / max_mag, 1e-5))), 2) for v in out_mag_arr]

    return {
        "dataset_id": entry.dataset_id,
        "index": entry.index,
        "filename": entry.filename,
        "sample_rate": sr,
        "channels": channels,
        "subtype": subtype,
        "num_samples": n_samples,
        "nyquist_hz": round(nyquist, 1),
        "dominant_freq_hz": round(dominant_freq_hz, 1),
        "spectral_centroid_hz": round(spectral_centroid_hz, 1),
        "band_energy_pct": {
            "below_100hz": round(below_100, 2),
            "lung_100_2000hz": round(lung_band, 2),
            "above_2000hz": round(above_2000, 2),
        },
        "freqs_hz": out_freqs,
        "mag_db": mag_db,
        "mag_linear": mag_linear,
    }
