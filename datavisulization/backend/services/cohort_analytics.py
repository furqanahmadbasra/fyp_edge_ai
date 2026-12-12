from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import welch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from backend.config import PROCESSED_COMBINED_DIR, PROCESSED_LABEL_NAMES, PROCESSED_METADATA_CSV
from backend.services.signal_dsp import (
    TARGET_SR,
    build_slaney_mel_filterbank,
    compute_slaney_logmel_matrix,
)

ACTIVE_LABELS = (0, 1, 2)  # Healthy, COPD, Pneumonia
HOSPITALS = ("ICBHI", "KAUH", "BRACETS")

_METADATA_DF: pd.DataFrame | None = None
_COHORT_CACHE: dict[str, Any] | None = None
_PSD_CACHE: dict[str, Any] | None = None
_PATIENT_FEATURES_CACHE: tuple[np.ndarray, list[dict[str, Any]]] | None = None
_TSNE_CACHE: dict[int, dict[str, Any]] = {}


def _load_metadata() -> pd.DataFrame:
    global _METADATA_DF
    if _METADATA_DF is None:
        if not PROCESSED_METADATA_CSV.exists():
            raise FileNotFoundError(f"Processed metadata not found: {PROCESSED_METADATA_CSV}")
        df = pd.read_csv(PROCESSED_METADATA_CSV)
        df["patient_id"] = df["patient_id"].astype(str)
        df["source_dataset"] = df["source_dataset"].astype(str)
        df["label"] = df["label"].astype(int)
        df["valid_samples"] = df["valid_samples"].astype(int)
        df["disease"] = df["label"].map(PROCESSED_LABEL_NAMES).fillna("Other")
        _METADATA_DF = df
    return _METADATA_DF


def _resolve_chunk_path(row: pd.Series) -> Path:
    return PROCESSED_COMBINED_DIR / str(row["split"]) / str(row["filename"])


def get_cohort_overview() -> dict[str, Any]:
    """
    Whole-dataset cohort & audit metrics from processed 4 kHz archive:
      1. Class Distribution (Patients vs Chunks)
      2. Hospital x Disease Heatmap (Patients & Chunks)
      3. Chunks-Per-Patient Histogram (and per-hospital breakdown)
      4. Valid-Audio-Length / Padding Distribution inside 5.0s chunks
    """
    global _COHORT_CACHE
    if _COHORT_CACHE is not None:
        return _COHORT_CACHE

    df = _load_metadata()
    df3 = df[df["label"].isin(ACTIVE_LABELS)].copy()

    # 1. Class distribution (Patients vs Chunks)
    class_dist = []
    for lbl in ACTIVE_LABELS:
        sub = df3[df3["label"] == lbl]
        class_dist.append(
            {
                "label_id": int(lbl),
                "name": PROCESSED_LABEL_NAMES[lbl],
                "patients": int(sub["patient_id"].nunique()),
                "chunks": int(len(sub)),
                "patient_pct": round(float(sub["patient_id"].nunique() / max(1, df3["patient_id"].nunique()) * 100.0), 1),
                "chunk_pct": round(float(len(sub) / max(1, len(df3)) * 100.0), 1),
            }
        )
    other_rows = df[df["label"] == 3]

    # 2. Hospital x Disease Heatmap (Patients & Chunks)
    heatmap_rows = []
    for hosp in HOSPITALS:
        h_df = df3[df3["source_dataset"] == hosp]
        cells = []
        for lbl in ACTIVE_LABELS:
            sub = h_df[h_df["label"] == lbl]
            cells.append(
                {
                    "disease": PROCESSED_LABEL_NAMES[lbl],
                    "patients": int(sub["patient_id"].nunique()),
                    "chunks": int(len(sub)),
                }
            )
        heatmap_rows.append(
            {
                "hospital": hosp,
                "total_patients": int(h_df["patient_id"].nunique()),
                "total_chunks": int(len(h_df)),
                "cells": cells,
            }
        )

    # 3. Chunks-Per-Patient Histogram
    cpp_df = (
        df3.groupby(["patient_id", "source_dataset", "disease"], as_index=False)
        .size()
        .rename(columns={"size": "n_chunks"})
    )
    counts_arr = cpp_df["n_chunks"].to_numpy(dtype=np.int64)
    cpp_bins = [
        ("1–5", 1, 5),
        ("6–15", 6, 15),
        ("16–30", 16, 30),
        ("31–60", 31, 60),
        ("61–100", 61, 100),
        ("101+", 101, 10**9),
    ]
    cpp_hist = []
    for label, lo, hi in cpp_bins:
        sub = cpp_df[(cpp_df["n_chunks"] >= lo) & (cpp_df["n_chunks"] <= hi)]
        cpp_hist.append(
            {
                "bucket": label,
                "patients": int(len(sub)),
                "by_hospital": {h: int((sub["source_dataset"] == h).sum()) for h in HOSPITALS},
            }
        )

    cpp_summary = {
        "min": int(np.min(counts_arr)),
        "median": round(float(np.median(counts_arr)), 1),
        "mean": round(float(np.mean(counts_arr)), 1),
        "p90": round(float(np.percentile(counts_arr, 90)), 1),
        "max": int(np.max(counts_arr)),
        "by_hospital_median": {
            h: round(float(cpp_df[cpp_df["source_dataset"] == h]["n_chunks"].median()), 1)
            for h in HOSPITALS
        },
    }

    # 4. Valid-Audio-Length vs Zero-Padding Distribution
    valid_sec = df3["valid_samples"].to_numpy(dtype=np.float64) / TARGET_SR
    dur_bins = [
        ("1.0–2.0s", 1.0, 2.0, False),
        ("2.0–3.0s", 2.0, 3.0, False),
        ("3.0–4.0s", 3.0, 4.0, False),
        ("4.0–4.99s", 4.0, 4.9999, False),
        ("Full 5.0s", 4.9999, 5.1, True),
    ]
    dur_hist = []
    for label, lo, hi, is_full in dur_bins:
        mask = (valid_sec >= lo) & (valid_sec <= hi if is_full else valid_sec < hi)
        n = int(np.sum(mask))
        dur_hist.append(
            {
                "bucket": label,
                "chunks": n,
                "pct": round(float(n / max(1, len(valid_sec)) * 100.0), 1),
                "is_full": is_full,
            }
        )

    full_chunks = int(np.sum(df3["valid_samples"] >= 20000))
    padded_chunks = int(len(df3) - full_chunks)
    total_real_sec = float(np.sum(valid_sec))
    total_slot_sec = float(len(valid_sec) * 5.0)
    real_audio_pct = round((total_real_sec / max(1e-6, total_slot_sec)) * 100.0, 2)

    by_hospital_valid = {}
    for h in HOSPITALS:
        sub = df3[df3["source_dataset"] == h]
        h_sec = sub["valid_samples"].to_numpy(dtype=np.float64) / TARGET_SR
        by_hospital_valid[h] = {
            "mean_sec": round(float(np.mean(h_sec)), 2),
            "full_pct": round(float(np.mean(sub["valid_samples"] >= 20000) * 100.0), 1),
        }

    _COHORT_CACHE = {
        "totals": {
            "archived_chunks": int(len(df)),
            "active_3class_chunks": int(len(df3)),
            "active_3class_patients": int(df3["patient_id"].nunique()),
            "archived_other_chunks": int(len(other_rows)),
            "hospitals": list(HOSPITALS),
        },
        "class_distribution": class_dist,
        "hospital_disease_heatmap": heatmap_rows,
        "chunks_per_patient": {
            "histogram": cpp_hist,
            "summary": cpp_summary,
        },
        "valid_duration": {
            "histogram": dur_hist,
            "full_chunks": full_chunks,
            "padded_chunks": padded_chunks,
            "full_pct": round(full_chunks / max(1, len(df3)) * 100.0, 1),
            "real_audio_pct": real_audio_pct,
            "zero_pad_pct": round(100.0 - real_audio_pct, 2),
            "by_hospital": by_hospital_valid,
        },
    }
    return _COHORT_CACHE


def get_class_welch_psd() -> dict[str, Any]:
    """Average Welch PSD across all 190 patients per class (Healthy, COPD, Pneumonia)."""
    global _PSD_CACHE
    if _PSD_CACHE is not None:
        return _PSD_CACHE

    df3 = _load_metadata()
    df3 = df3[df3["label"].isin(ACTIVE_LABELS)]

    freqs_ref: np.ndarray | None = None
    series_out = []

    for lbl in ACTIVE_LABELS:
        cls_df = df3[df3["label"] == lbl]
        patient_psds = []
        chunks_used = 0

        for pid, p_df in cls_df.groupby("patient_id"):
            # Sample up to 3 chunks evenly per patient so every patient gets equal weight!
            n_p = len(p_df)
            idxs = np.linspace(0, n_p - 1, min(3, n_p), dtype=int)
            p_curves = []
            for idx in idxs:
                row = p_df.iloc[int(idx)]
                wav_path = _resolve_chunk_path(row)
                if not wav_path.exists():
                    continue
                data, sr = sf.read(str(wav_path), dtype="float32")
                valid = min(int(row["valid_samples"]), data.shape[0])
                seg = data[:valid]
                if seg.shape[0] < 512:
                    continue
                f, pxx = welch(seg, fs=int(sr), nperseg=512)
                if freqs_ref is None:
                    freqs_ref = f
                # Normalize per-chunk total power so we compare spectral SHAPE across classes
                pxx_norm = pxx / (float(np.sum(pxx)) + 1e-18)
                p_curves.append(10.0 * np.log10(np.maximum(pxx_norm, 1e-12)))
                chunks_used += 1

            if p_curves:
                patient_psds.append(np.mean(p_curves, axis=0))

        mat = np.vstack(patient_psds)
        series_out.append(
            {
                "label_id": int(lbl),
                "name": PROCESSED_LABEL_NAMES[lbl],
                "n_patients": int(mat.shape[0]),
                "n_chunks_sampled": int(chunks_used),
                "mean_db": [round(float(v), 2) for v in np.mean(mat, axis=0)],
                "q25_db": [round(float(v), 2) for v in np.percentile(mat, 25, axis=0)],
                "q75_db": [round(float(v), 2) for v in np.percentile(mat, 75, axis=0)],
            }
        )

    _PSD_CACHE = {
        "sample_rate": TARGET_SR,
        "nperseg": 512,
        "freqs_hz": [round(float(f), 1) for f in (freqs_ref if freqs_ref is not None else [])],
        "series": series_out,
    }
    return _PSD_CACHE


def get_slaney_disease_comparison(sample_idx: int = 0, hop_length: int = 128) -> dict[str, Any]:
    """Return side-by-side 50–2,000 Hz Slaney Log-Mel spectrograms for Healthy, COPD, Pneumonia."""
    df3 = _load_metadata()
    df3 = df3[df3["label"].isin(ACTIVE_LABELS)]
    hop = 80 if hop_length == 80 else 128

    cards = []
    for lbl in ACTIVE_LABELS:
        sub = df3[(df3["label"] == lbl) & (df3["valid_samples"] >= 20000)]
        if sub.empty:
            sub = df3[df3["label"] == lbl]
        # Take 1 representative chunk per unique patient so cycling sample_idx visits different patients
        per_patient = sub.drop_duplicates(subset=["patient_id"]).reset_index(drop=True)
        pick = per_patient.iloc[sample_idx % len(per_patient)]
        wav_path = _resolve_chunk_path(pick)
        data, _ = sf.read(str(wav_path), dtype="float32")
        mel_mat, center_freqs = compute_slaney_logmel_matrix(data, hop_length=hop)
        cards.append(
            {
                "label_id": int(lbl),
                "disease": PROCESSED_LABEL_NAMES[lbl],
                "patient_id": str(pick["patient_id"]),
                "hospital": str(pick["source_dataset"]),
                "filename": str(pick["filename"]),
                "split": str(pick["split"]),
                "valid_samples": int(pick["valid_samples"]),
                "shape": [int(mel_mat.shape[0]), int(mel_mat.shape[1])],
                "f_min_hz": 50.0,
                "f_max_hz": 2000.0,
                "duration_sec": 5.0,
                "v_min": -3.0,
                "v_max": 3.0,
                "unit": "z-score",
                "mel_center_hz": [round(float(f), 1) for f in center_freqs],
                "matrix": np.round(mel_mat, 2).tolist(),
                "available_patients": int(len(per_patient)),
            }
        )

    return {
        "sample_idx": int(sample_idx),
        "hop_length": hop,
        "n_fft": 256,
        "n_mels": 64,
        "sample_rate": TARGET_SR,
        "cards": cards,
    }


def _extract_patient_feature_matrix() -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Compute a 68-dim acoustic feature vector per patient (190 clean patients) for t-SNE."""
    global _PATIENT_FEATURES_CACHE
    if _PATIENT_FEATURES_CACHE is not None:
        return _PATIENT_FEATURES_CACHE

    df3 = _load_metadata()
    df3 = df3[df3["label"].isin(ACTIVE_LABELS)]

    fb32, _ = build_slaney_mel_filterbank(TARGET_SR, n_fft=256, n_mels=32, f_min=50.0, f_max=2000.0)
    fft_freqs = np.linspace(0.0, TARGET_SR / 2.0, 129, dtype=np.float32)

    features = []
    meta_rows = []

    for pid, p_df in df3.groupby("patient_id"):
        n_p = len(p_df)
        idxs = np.linspace(0, n_p - 1, min(3, n_p), dtype=int)
        chunk_vecs = []

        for idx in idxs:
            row = p_df.iloc[int(idx)]
            wav_path = _resolve_chunk_path(row)
            if not wav_path.exists():
                continue
            data, _ = sf.read(str(wav_path), dtype="float32")
            valid = min(int(row["valid_samples"]), data.shape[0])
            seg = data[:valid]
            if seg.shape[0] < 256:
                continue

            # 32-band Slaney log-mel mean + std (64 dims)
            pad = 128
            x_pad = np.pad(seg, (pad, pad), mode="reflect")
            n_frames = 1 + (x_pad.shape[0] - 256) // 128
            win = np.hanning(256).astype(np.float32)
            stride = x_pad.strides[0]
            frames = np.lib.stride_tricks.as_strided(x_pad, shape=(n_frames, 256), strides=(stride * 128, stride))
            spec = np.fft.rfft(frames * win[None, :], n=256, axis=1)
            power = (spec.real ** 2 + spec.imag ** 2).T.astype(np.float32)
            mel = np.matmul(fb32, power)
            log_mel = 10.0 * np.log10(np.maximum(mel, 1e-10))
            log_mel = (log_mel - float(np.mean(log_mel))) / (float(np.std(log_mel)) + 1e-6)

            mel_mean = np.mean(log_mel, axis=1)
            mel_std = np.std(log_mel, axis=1)

            # 4 summary spectral descriptors: centroid, bandwidth, rolloff85, ZCR
            mean_pow = np.mean(power, axis=1) + 1e-12
            pow_sum = float(np.sum(mean_pow))
            centroid = float(np.sum(fft_freqs * mean_pow) / pow_sum)
            bandwidth = float(np.sqrt(np.sum(((fft_freqs - centroid) ** 2) * mean_pow) / pow_sum))
            cum = np.cumsum(mean_pow) / pow_sum
            rolloff = float(fft_freqs[int(np.searchsorted(cum, 0.85))])
            zcr = float(np.mean(np.abs(np.diff(np.signbit(seg)))))

            chunk_vecs.append(np.concatenate([mel_mean, mel_std, np.array([centroid, bandwidth, rolloff, zcr], dtype=np.float32)]))

        if chunk_vecs:
            first = p_df.iloc[0]
            features.append(np.mean(chunk_vecs, axis=0))
            meta_rows.append(
                {
                    "patient_id": str(pid),
                    "disease": str(first["disease"]),
                    "label_id": int(first["label"]),
                    "hospital": str(first["source_dataset"]),
                    "split": str(first["split"]),
                    "n_chunks": int(n_p),
                }
            )

    X = np.vstack(features).astype(np.float32)
    _PATIENT_FEATURES_CACHE = (X, meta_rows)
    return _PATIENT_FEATURES_CACHE


def get_tsne_embedding(perplexity: int = 25) -> dict[str, Any]:
    """Run deterministic 2D t-SNE on all 190 patient acoustic descriptors."""
    perp = max(5, min(50, int(perplexity)))
    if perp in _TSNE_CACHE:
        return _TSNE_CACHE[perp]

    X, meta_rows = _extract_patient_feature_matrix()
    X_scaled = StandardScaler().fit_transform(X)
    n_pca = min(20, X_scaled.shape[0] - 1, X_scaled.shape[1])
    X_pca = PCA(n_components=n_pca, random_state=42).fit_transform(X_scaled)

    safe_perp = min(perp, max(5, (X.shape[0] - 1) // 3))
    tsne = TSNE(
        n_components=2,
        perplexity=safe_perp,
        init="pca",
        learning_rate="auto",
        random_state=42,
    )
    coords = tsne.fit_transform(X_pca)

    # Normalize to [-1, 1] for crisp plotting
    max_abs = float(np.max(np.abs(coords))) + 1e-9
    coords_norm = coords / max_abs

    disease_labels = [m["disease"] for m in meta_rows]
    hospital_labels = [m["hospital"] for m in meta_rows]
    sil_disease = round(float(silhouette_score(coords_norm, disease_labels)), 3)
    sil_hospital = round(float(silhouette_score(coords_norm, hospital_labels)), 3)

    points = []
    for i, m in enumerate(meta_rows):
        points.append(
            {
                **m,
                "x": round(float(coords_norm[i, 0]), 4),
                "y": round(float(coords_norm[i, 1]), 4),
            }
        )

    result = {
        "perplexity": safe_perp,
        "n_patients": len(points),
        "feature_dim": int(X.shape[1]),
        "silhouette_disease": sil_disease,
        "silhouette_hospital": sil_hospital,
        "points": points,
    }
    _TSNE_CACHE[perp] = result
    return result
