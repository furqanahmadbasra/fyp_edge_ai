"""
Plug-and-Play Clinical Audio Inference Pipeline (1.58-Bit Ternary Mamba, 0.438 MB)
==================================================================================
Provides a clean, ready-to-use `TernaryAudioPredictor` and `predict_audio_patient()` API
for real rural-clinic use and multimodal fusion (Chest X-Ray + Text + Audio):
  - Accepts ANY raw .wav stethoscope recording (4 kHz, 8 kHz, 16 kHz, 44.1 kHz, mono/stereo)
  - Applies exact clean 4 kHz preprocessing (anti-aliased resample + 100-1,950 Hz zero-phase
    Butterworth bandpass + z-score clip [-10, 10] + 5.0s zero-padded chunking)
  - Runs the real 0.438 MB 2-bit packed 1.58-Bit Ternary Mamba on CPU (< 50 ms per 5s chunk!)
  - Applies Temperature Scaling (T*) + Clinical Safety Gate ("UNCERTAIN_REFER_TO_DOCTOR")
  - Returns Diagnosis, Confidence %, Referral Flag, 3-Class Probabilities, and 256-dim Embedding

CLI usage:
  python audio_inference.py --demo
  python audio_inference.py --wav path/to/recording.wav --threshold 0.60
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from scipy.signal import butter, resample_poly, sosfiltfilt

from ternary_mamba_model import load_unpacked_ternary_student

CLASS_NAMES = ["Healthy", "COPD", "Pneumonia"]
TARGET_SR = 4000
CHUNK_SAMPLES = 20000  # 5.0 seconds @ 4,000 Hz
BANDPASS_LOW_HZ = 100.0
BANDPASS_HIGH_HZ = 1950.0
CLIP_VAL = 10.0

SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUTS_BASE = SCRIPT_DIR.parent
DEFAULT_PACKED_SEARCH = OUTPUTS_BASE / "outputs_our_fyp_pipline" / "stage5b_part2_ternary_1_58bit_5fold_results_2026_12_09_09_59"
DEFAULT_CAL_JSON = OUTPUTS_BASE / "stage5b_part2_calibration_and_ece_audit" / "results" / "calibration_ece_summary.json"
DEFAULT_DEMO_WAV_DIR = Path(r"D:\0_fyp\project_fyp\data_processed\test")
RESULTS_DIR = SCRIPT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def find_default_packed_checkpoint() -> Path:
    if DEFAULT_PACKED_SEARCH.exists():
        for pat in ("best_ternary_1_58bit_audio_encoder_packed.pt", "*packed*.pt", "*.pt"):
            hits = sorted(DEFAULT_PACKED_SEARCH.rglob(pat))
            if hits:
                return hits[0]
    raise FileNotFoundError(
        f"Could not locate 0.438 MB packed ternary checkpoint under {DEFAULT_PACKED_SEARCH}. "
        "Pass checkpoint_path explicitly."
    )


def load_recommended_temperature(default_temp: float = 1.0) -> float:
    """Loads recommended deploy temperature T* from Task 1 calibration audit if available."""
    if DEFAULT_CAL_JSON.exists():
        try:
            data = json.loads(DEFAULT_CAL_JSON.read_text(encoding="utf-8"))
            mode = str(data.get("recommended_calibration_mode", ""))
            if "Temp-Scaled" in mode:
                return float(data["temperature_scaled_oof"]["recommended_deploy_temperature"])
        except Exception:
            pass
    return float(default_temp)


def preprocess_raw_wav_to_chunks(wav_path: str | Path) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Exact clean 4 kHz preprocessing contract for any real-world stethoscope .wav file:
      1. Read mono float32
      2. Anti-aliased polyphase resample to 4,000 Hz (if sr != 4000)
      3. Zero-phase 4th-order Butterworth bandpass (100 - 1,950 Hz)
      4. Z-score normalize and clip to [-10, 10]
      5. Slice into 5.0-second (20,000-sample) zero-padded chunks + exact valid_samples
    """
    audio, sr = sf.read(str(wav_path), dtype="float32")
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    audio = np.nan_to_num(audio.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    if sr != TARGET_SR:
        g = math.gcd(int(sr), TARGET_SR)
        audio = resample_poly(audio, TARGET_SR // g, int(sr) // g).astype(np.float32)

    # Zero-phase 4th-order Butterworth bandpass (100 - 1,950 Hz)
    if len(audio) > 32:
        sos = butter(4, [BANDPASS_LOW_HZ, BANDPASS_HIGH_HZ], btype="bandpass", fs=TARGET_SR, output="sos")
        audio = sosfiltfilt(sos, audio).astype(np.float32)

    # Z-score standardization + clip [-10, 10]
    std = float(np.std(audio))
    if std > 1e-6:
        audio = (audio - float(np.mean(audio))) / std
    audio = np.clip(audio, -CLIP_VAL, CLIP_VAL).astype(np.float32)

    # Slice into 5.0-second (20,000-sample) zero-padded chunks
    chunks = []
    valid_lens = []
    n_samples = len(audio)
    if n_samples == 0:
        chunks.append(np.zeros(CHUNK_SAMPLES, dtype=np.float32))
        valid_lens.append(1)
    else:
        for start in range(0, n_samples, CHUNK_SAMPLES):
            seg = audio[start : start + CHUNK_SAMPLES]
            vlen = len(seg)
            # Ignore tiny trailing fragments < 0.5s if we already have >= 1 full chunk
            if vlen < int(0.5 * TARGET_SR) and len(chunks) > 0:
                break
            buf = np.zeros(CHUNK_SAMPLES, dtype=np.float32)
            buf[:vlen] = seg
            chunks.append(buf)
            valid_lens.append(vlen)

    wav_tensor = torch.from_numpy(np.stack(chunks, axis=0)).unsqueeze(1)  # (N, 1, 20000)
    valid_tensor = torch.tensor(valid_lens, dtype=torch.long)  # (N,)
    return wav_tensor, valid_tensor


class TernaryAudioPredictor:
    """
    Production CPU/GPU inference wrapper for your 0.438 MB 1.58-Bit Ternary Mamba.
    Includes Temperature Scaling + "Not Sure -> Refer to Doctor" clinical abstention gate.
    """

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        device: str = "cpu",
        confidence_threshold: float = 0.60,
        temperature: float | None = None,
        pneumonia_alert_threshold: float = 0.35,
    ):
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else find_default_packed_checkpoint()
        self.device = device
        self.confidence_threshold = float(confidence_threshold)
        self.temperature = load_recommended_temperature(1.0) if temperature is None else float(temperature)
        self.pneumonia_alert_threshold = float(pneumonia_alert_threshold)
        self.model = load_unpacked_ternary_student(self.checkpoint_path, map_device=self.device)
        self.disk_mb = round(self.checkpoint_path.stat().st_size / (1024 ** 2), 3)

    @torch.no_grad()
    def predict_patient(
        self,
        wav_paths: str | Path | list[str | Path],
        return_embedding: bool = True,
    ) -> dict[str, Any]:
        """
        Diagnoses a patient from one or more stethoscope .wav recordings.
        Aggregates hierarchically (Chunk -> Recording -> Patient), applies Temperature Scaling,
        and enforces the clinical "Not Sure -> Refer to Doctor" safety gate.
        """
        if isinstance(wav_paths, (str, Path)):
            paths = [Path(wav_paths)]
        else:
            paths = [Path(p) for p in wav_paths]

        t0 = time.perf_counter()
        rec_logits = []
        rec_embs = []
        total_chunks = 0

        for p in paths:
            wav_t, valid_t = preprocess_raw_wav_to_chunks(p)
            total_chunks += int(wav_t.shape[0])
            logits, embs = self.model(wav_t.to(self.device), valid_t.to(self.device))
            rec_logits.append(logits.mean(dim=0).cpu().numpy())
            rec_embs.append(embs.mean(dim=0).cpu().numpy())

        patient_logits = np.mean(np.stack(rec_logits, axis=0), axis=0)  # (3,)
        patient_emb = np.mean(np.stack(rec_embs, axis=0), axis=0)       # (256,)

        # Apply Temperature Scaling -> Calibrated Softmax Probabilities
        scaled_logits = patient_logits / max(1e-4, self.temperature)
        probs_t = torch.softmax(torch.tensor(scaled_logits, dtype=torch.float64), dim=0).numpy()

        top_idx = int(np.argmax(probs_t))
        raw_top_class = CLASS_NAMES[top_idx]
        confidence = float(probs_t[top_idx])

        # Clinical Safety Gate: "Not Sure -> Refer to Doctor"
        refer_to_doctor = confidence < self.confidence_threshold
        pneumonia_alert = (probs_t[2] >= self.pneumonia_alert_threshold) and (raw_top_class != "Pneumonia")

        if refer_to_doctor:
            diagnosis = "UNCERTAIN_REFER_TO_DOCTOR"
            referral_reason = (
                f"Low model confidence ({confidence*100:.1f}% < {self.confidence_threshold*100:.0f}% safety cutoff). "
                f"Top tentative class: {raw_top_class}. Recommend repeat auscultation or physician review."
            )
        elif pneumonia_alert:
            diagnosis = raw_top_class
            refer_to_doctor = True
            referral_reason = (
                f"Predicted {raw_top_class} ({confidence*100:.1f}%), but elevated Pneumonia probability "
                f"({probs_t[2]*100:.1f}% >= {self.pneumonia_alert_threshold*100:.0f}%) — flag for clinical pneumonia check."
            )
        else:
            diagnosis = raw_top_class
            referral_reason = "Confident automated screening result (above clinical safety cutoff)."

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        result: dict[str, Any] = {
            "files": [p.name for p in paths],
            "num_recordings": len(paths),
            "num_chunks": total_chunks,
            "diagnosis": diagnosis,
            "raw_top_class": raw_top_class,
            "confidence": round(confidence, 4),
            "confidence_pct": round(confidence * 100.0, 2),
            "refer_to_doctor": bool(refer_to_doctor),
            "referral_reason": referral_reason,
            "probabilities": {
                "Healthy": round(float(probs_t[0]), 4),
                "COPD": round(float(probs_t[1]), 4),
                "Pneumonia": round(float(probs_t[2]), 4),
            },
            "temperature_used": self.temperature,
            "confidence_threshold": self.confidence_threshold,
            "model_disk_mb": self.disk_mb,
            "latency_ms": latency_ms,
        }
        if return_embedding:
            result["embedding_256"] = [round(float(x), 6) for x in patient_emb]
        return result


# Convenience single-call helper for teammates (caches model in memory)
_CACHED_PREDICTOR: TernaryAudioPredictor | None = None


def predict_audio_patient(
    wav_paths: str | Path | list[str | Path],
    confidence_threshold: float = 0.60,
    temperature: float | None = None,
    return_embedding: bool = True,
) -> dict[str, Any]:
    global _CACHED_PREDICTOR
    if _CACHED_PREDICTOR is None:
        _CACHED_PREDICTOR = TernaryAudioPredictor(
            confidence_threshold=confidence_threshold,
            temperature=temperature,
        )
    else:
        _CACHED_PREDICTOR.confidence_threshold = float(confidence_threshold)
        if temperature is not None:
            _CACHED_PREDICTOR.temperature = float(temperature)
    return _CACHED_PREDICTOR.predict_patient(wav_paths, return_embedding=return_embedding)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plug-and-Play 1.58-Bit Ternary Audio Inference")
    parser.add_argument("--wav", nargs="+", help="Path(s) to one or more patient .wav recordings")
    parser.add_argument("--demo", action="store_true", help="Run demo on 6 real test .wav files from data_processed/test")
    parser.add_argument("--threshold", type=float, default=0.60, help="Confidence cutoff below which to refer (default: 0.60)")
    parser.add_argument("--temp", type=float, default=None, help="Optional Temperature T* override")
    args = parser.parse_args()

    predictor = TernaryAudioPredictor(confidence_threshold=args.threshold, temperature=args.temp)
    print("=" * 84)
    print(f"LOADED 1.58-BIT TERNARY AUDIO MODEL: {predictor.checkpoint_path.name} ({predictor.disk_mb} MB)")
    print(f"Safety Cutoff: {predictor.confidence_threshold*100:.0f}% | Temperature T*: {predictor.temperature:.4f} | Device: {predictor.device}")
    print("=" * 84)

    outputs = []
    if args.wav:
        res = predictor.predict_patient(args.wav, return_embedding=True)
        outputs.append(res)
    else:
        # Default / --demo mode: pick up to 6 real unseen .wav files from data_processed/test
        demo_wavs = sorted(DEFAULT_DEMO_WAV_DIR.glob("*.wav"))[:6] if DEFAULT_DEMO_WAV_DIR.exists() else []
        if not demo_wavs:
            raise FileNotFoundError(
                f"No .wav files provided (--wav) and demo directory not found: {DEFAULT_DEMO_WAV_DIR}"
            )
        for wf in demo_wavs:
            outputs.append(predictor.predict_patient(wf, return_embedding=True))

    lines = []
    for r in outputs:
        status = "REFER TO DOCTOR" if r["refer_to_doctor"] else "CONFIDENT DIAGNOSIS"
        p = r["probabilities"]
        line = (
            f"  File: {r['files'][0]:<38} | Diag: {r['diagnosis']:<25} | Conf: {r['confidence_pct']:5.1f}% "
            f"[H:{p['Healthy']*100:4.1f}% C:{p['COPD']*100:4.1f}% P:{p['Pneumonia']*100:4.1f}%] | "
            f"{status} | {r['latency_ms']:.1f} ms | Emb: {len(r['embedding_256'])}-d"
        )
        print(line)
        lines.append(line)

    # Save JSON (with 256-d embeddings) & clean text summary into ./results/
    (RESULTS_DIR / "inference_predictions.json").write_text(json.dumps(outputs, indent=2), encoding="utf-8")
    (RESULTS_DIR / "inference_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("=" * 84)
    print(f"Saved inference results cleanly to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
