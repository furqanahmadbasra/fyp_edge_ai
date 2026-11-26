import datetime
import json
import os


def create_notebook():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    b64_path = os.path.join(script_dir, "configs", "icbhi_cycle_concepts.b64")
    if os.path.exists(b64_path):
        with open(b64_path, "r", encoding="ascii") as f:
            icbhi_concepts_b64 = f.read().strip()
    else:
        icbhi_concepts_b64 = ""

    updated_at = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S PKT")

    nb = {
        "cells": [],
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "gpuType": "T4",
                "provenance": []
            },
            "kernelspec": {
                "display_name": "Python 3",
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3.10.12"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 0
    }

    def add_markdown(source):
        lines = [line + "\n" for line in source.strip().splitlines()]
        nb["cells"].append({
            "cell_type": "markdown",
            "metadata": {},
            "source": lines
        })

    def add_code(source):
        lines = [line + "\n" for line in source.strip().splitlines()]
        nb["cells"].append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": lines
        })

    # Top Markdown Cell (Date & Time of Update at top + Exact Pipeline Summary)
    add_markdown(f"""**Last Updated:** `{updated_at}`

# Respiratory Sound Classification: SincNet (`80-2200 Hz`) + MaskedGlobalChunkNorm + Dual-Scale CNN (`BatchNorm1d`) + Mamba-3 + `Mean+TopK` Pooling
### Exact Mirror of Local Audio Pipeline (`1 + 2 + 4` Combined Dataset, Run 11)

This self-contained Google Colab notebook mirrors the exact local Python codebase:
1. **Data Contract (`data_processed_combined_1_2_4.zip`)**: `9,744` chunks across ICBHI (`3,957`), KAUH (`415`), and BRACETS (`5,372`, including COPD `1,769`), `100-2000 Hz` 5th-order Butterworth bandpass, cosine-crossfaded wrap, `clip_val=10.0`.
2. **SincNet (`80-2200 Hz`)**: `80` learnable bandpass filters (`k=251, s=10`), zero filters wasted above `2.2 kHz`.
3. **Envelope & Feature Norm**: `log1p(|x|) + MaskedGlobalChunkNorm` (preserves 100x+ crackle burst contrast and frequency tilt) + `nn.BatchNorm1d` inside `DualScaleFrontend` (`k=3` fast stream + `k=9` slow stream).
4. **Mamba-3 Sequence Model + Pooling**: `4` Mamba-3 MIMO blocks (`d_model=256`, `mamba_dropout=0.1`) + `MaskedMeanTopKPooling(top_k=32, mean_weight=0.7, topk_weight=0.3)`.
5. **Capped Within-Class Sampler & Augmentations**: `1 / sqrt(n_chunks)` dampened and `<= 8x` capped per patient within each class, normalized to exact `33.3% / 33.3% / 33.3%` class parity; Pneumonia time-stretch + noise + gain + non-wrapping time-shift (`±4000` samples) + `clamp(-10, 10)`.
6. **Loss & Auxiliary Supervision**: `CrossEntropyLoss(label_smoothing=0.05)` + masked auxiliary ICBHI `[has_crackle, has_wheeze]` BCE loss (`weight=0.2`).
7. **Checkpointing & Threshold Calibration**: Best model saved by `0.5 * Val_AUROC + 0.5 * Val_Macro_F1` (`epoch >= 5`); Pneumonia threshold `tau*` tuned strictly on Validation probabilities before evaluating Unseen Test.
8. **Patient-Disjoint Evaluation**: `5-Fold StratifiedGroupKFold` across all `193` active patients (with `EVAL_MODE = "cv"` / `FOLDS_TO_RUN = [1,2,3,4,5]` or fast single-fold / static mode).""")

    # CELL 1: Environment & GPU Check (Date/Time at very top!)
    add_markdown("## Cell 1: Environment Setup & Hardware Diagnostics")
    cell_1_code = f'''# ==============================================================================
# CELL 1: ENVIRONMENT SETUP & HARDWARE DIAGNOSTICS
# Notebook Updated: {updated_at}
# ==============================================================================
!pip install -q ninja gdown einops mamba3-ssm soundfile librosa pandas scikit-learn matplotlib scipy

import os
import sys
import math
import time
import json
import zlib
import base64
import random
import glob
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

import numpy as np
import pandas as pd
import soundfile as sf
import librosa
from scipy.signal import butter, sosfiltfilt
from sklearn.model_selection import train_test_split, StratifiedGroupKFold
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
import matplotlib.pyplot as plt

NOTEBOOK_UPDATED_AT = "{updated_at}"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 70)
print("CELL 1 COMPLETE: SYSTEM & GPU HARDWARE CHECK".center(70))
print("=" * 70)
print(f"  Notebook Updated : {{NOTEBOOK_UPDATED_AT}}")
print(f"  PyTorch Version  : {{torch.__version__}}")
print(f"  Active Device    : {{device}}")
if torch.cuda.is_available():
    print(f"  GPU Model        : {{torch.cuda.get_device_name(0)}}")
    print(f"  CUDA Version     : {{torch.version.cuda}}")
    print(f"  Total VRAM       : {{torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f}} GB")
    print("  Status           : READY for Mamba-3 GPU training!")
else:
    print("  WARNING          : GPU is NOT enabled! Go to Runtime -> Change runtime type -> T4 GPU.")
print("=" * 70)'''
    add_code(cell_1_code)

    # CELL 2: Dataset Acquisition
    add_markdown("## Cell 2: Dataset Acquisition (`data_processed_combined_1_2_4.zip`)")
    cell_2_code = '''# ==============================================================================
# CELL 2: DATASET ACQUISITION (EXCLUSIVELY data_processed_combined_1_2_4.zip)
# ==============================================================================
import os
import glob
import shutil
import zipfile
import pandas as pd

TARGET_ZIP_NAME = "data_processed_combined_1_2_4.zip"
TARGET_EXTRACT_DIR = "/content/data_processed_combined"
METADATA_PATH = os.path.join(TARGET_EXTRACT_DIR, "metadata.csv")
GDRIVE_FILE_ID = "1Zw5WV5uqTmEUdg-YYBoEz4dJC0Md8U_v"

print("[Step 1/4] Checking Google Drive mount...")
try:
    from google.colab import drive
    if not os.path.exists('/content/drive/MyDrive'):
        drive.mount('/content/drive')
    else:
        print("  Google Drive already mounted.")
except Exception as e:
    print(f"  Drive mount notice: {e}")

print(f"[Step 2/4] Locating {TARGET_ZIP_NAME}...")
COMBINED_ZIP = None
CANDIDATE_PATHS = [
    "/content/drive/MyDrive/fyp_audio_data/data_set/data_processed_combined_1_2_4.zip",
    "/content/drive/MyDrive/fyp_data/data_processed_combined_1_2_4.zip",
    "/content/drive/MyDrive/data_processed_combined_1_2_4.zip",
    "/content/data_processed_combined_1_2_4.zip",
]

for p in CANDIDATE_PATHS:
    if os.path.exists(p):
        COMBINED_ZIP = p
        print(f"  Found archive at known path: {COMBINED_ZIP}")
        break

if not COMBINED_ZIP and os.path.exists("/content/drive"):
    print(f"  Searching mounted Google Drive for {TARGET_ZIP_NAME}...")
    zips = glob.glob(f"/content/drive/**/{TARGET_ZIP_NAME}", recursive=True)
    if zips:
        COMBINED_ZIP = zips[0]
        print(f"  Auto-discovered archive in Drive: {COMBINED_ZIP}")

if not COMBINED_ZIP and not os.path.exists(METADATA_PATH):
    print(f"  Not found in Drive mount. Downloading via gdown (ID: {GDRIVE_FILE_ID})...")
    import gdown
    download_dest = f"/content/{TARGET_ZIP_NAME}"
    try:
        gdown.download(url=f"https://drive.google.com/uc?id={GDRIVE_FILE_ID}", output=download_dest, quiet=False, fuzzy=True)
        if os.path.exists(download_dest) and os.path.getsize(download_dest) > 1_000_000:
            COMBINED_ZIP = download_dest
    except Exception as e:
        print(f"  gdown notice: {e}")

FORCE_REEXTRACT = False
should_extract = bool(COMBINED_ZIP) and (
    FORCE_REEXTRACT
    or not os.path.exists(METADATA_PATH)
    or os.path.getmtime(COMBINED_ZIP) > os.path.getmtime(METADATA_PATH)
)

if should_extract:
    if os.path.exists(TARGET_EXTRACT_DIR):
        shutil.rmtree(TARGET_EXTRACT_DIR, ignore_errors=True)
    print(f"[Step 3/4] Extracting {COMBINED_ZIP} to {TARGET_EXTRACT_DIR} (takes ~15-25s)...")
    with zipfile.ZipFile(COMBINED_ZIP, 'r') as zf:
        members = zf.infolist()
        total_m = len(members)
        for idx, member in enumerate(members, 1):
            norm_name = member.filename.replace("\\\\", "/").lstrip("/")
            if norm_name.startswith("data_processed_combined/"):
                out_path = os.path.join("/content", norm_name)
            else:
                out_path = os.path.join(TARGET_EXTRACT_DIR, norm_name)
            if member.is_dir() or norm_name.endswith("/"):
                os.makedirs(out_path, exist_ok=True)
            else:
                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                with zf.open(member) as src, open(out_path, "wb") as dst:
                    shutil.copyfileobj(src, dst)
            if idx % 2500 == 0 or idx == total_m:
                print(f"  Extracted {idx:,}/{total_m:,} files...", flush=True)
else:
    print("[Step 3/4] Dataset already extracted and up to date (skipping extraction).")

PROCESSED_DATA_DIR = TARGET_EXTRACT_DIR
metadata_csv_path = METADATA_PATH

print("\\n" + "=" * 70)
print("[Step 4/4] DATASET ACQUISITION SUMMARY".center(70))
print("=" * 70)
if os.path.exists(METADATA_PATH):
    df_meta = pd.read_csv(METADATA_PATH)
    label_names = {0: "Healthy", 1: "COPD", 2: "Pneumonia", 3: "Others"}
    label_counts = {label_names.get(k, str(k)): int(v) for k, v in df_meta["label"].value_counts().sort_index().items()}
    print(f"  Status       : READY (Unified 1+2+4 Stethoscope Dataset)")
    print(f"  Data Folder  : {TARGET_EXTRACT_DIR}")
    print(f"  Total Chunks : {len(df_meta):,}")
    print(f"  Disk Splits  : {dict(df_meta['split'].value_counts())}")
    print(f"  All Classes  : {label_counts}")
    if "source_dataset" in df_meta.columns:
        print(f"  Hospitals    : {dict(df_meta['source_dataset'].value_counts())}")
else:
    raise RuntimeError(f"FAILED: Could not locate or extract {TARGET_ZIP_NAME}.")
print("=" * 70)'''
    add_code(cell_2_code)

    # CELL 3: Preprocessing Verification & Breakdown
    add_markdown("## Cell 3: Unified Preprocessing Contract & Cohort Verification (`1 + 2 + 4`)")
    cell_3_code = '''# ==============================================================================
# CELL 3: PREPROCESSING CONTRACT VERIFICATION & COHORT SUMMARY
# ==============================================================================
import os
import pandas as pd
import numpy as np
import soundfile as sf
import librosa
from scipy.signal import butter, sosfiltfilt

TARGET_SR = 16000
CHUNK_SAMPLES = 80000
BANDPASS_LOW_HZ = 100.0
BANDPASS_HIGH_HZ = 2000.0
CLIP_VAL = 10.0

def clean_and_filter_audio(audio, orig_sr, low_hz=BANDPASS_LOW_HZ, high_hz=BANDPASS_HIGH_HZ):
    audio = audio - np.mean(audio)
    if orig_sr != TARGET_SR:
        audio = librosa.resample(audio, orig_sr=orig_sr, target_sr=TARGET_SR)
    if low_hz and high_hz:
        sos = butter(5, [low_hz, high_hz], btype='bandpass', fs=TARGET_SR, output='sos')
        if len(audio) > 3 * (2 * 5 + 1):
            audio = sosfiltfilt(sos, audio).astype(np.float32)
    return audio

def pad_crossfade_and_rms_normalize(audio_chunk, crossfade_samples=400, clip_val=CLIP_VAL):
    valid_samples = len(audio_chunk)
    if valid_samples < CHUNK_SAMPLES:
        out = np.empty(CHUNK_SAMPLES, dtype=np.float32)
        out[:valid_samples] = audio_chunk
        fade = min(crossfade_samples, valid_samples // 4)
        pos = valid_samples
        while pos < CHUNK_SAMPLES:
            step = min(valid_samples, CHUNK_SAMPLES - pos)
            seg = audio_chunk[:step].copy()
            if fade > 0 and step >= 2:
                f = min(fade, step)
                t = np.linspace(0.0, np.pi / 2.0, f, dtype=np.float32)
                tail_rev = out[pos - 1:pos - 1 - f:-1] if pos - f >= 1 else out[pos - 1]
                seg[:f] = tail_rev * np.cos(t) + seg[:f] * np.sin(t)
            out[pos:pos + step] = seg
            pos += step
        audio_chunk = out
    elif valid_samples > CHUNK_SAMPLES:
        audio_chunk = audio_chunk[:CHUNK_SAMPLES]
        valid_samples = CHUNK_SAMPLES
    valid_audio = audio_chunk[:valid_samples]
    if len(valid_audio) > 0 and not np.all(valid_audio == 0):
        rms = np.sqrt(np.mean(valid_audio ** 2))
        audio_chunk = np.clip(audio_chunk / (rms + 1e-6), -clip_val, clip_val)
    return audio_chunk.astype(np.float32), valid_samples

if not os.path.exists("/content/data_processed_combined/metadata.csv"):
    raise RuntimeError("Dataset metadata not found. Run Cell 2 first.")

PROCESSED_DATA_DIR = "/content/data_processed_combined"
metadata_csv_path = os.path.join(PROCESSED_DATA_DIR, "metadata.csv")
meta_df = pd.read_csv(metadata_csv_path)
df3 = meta_df[meta_df["label"] < 3].copy()
class_map = {0: "Healthy", 1: "COPD", 2: "Pneumonia"}
df3["class_name"] = df3["label"].map(class_map)

# Quick sample file check on disk
sample_row = df3.iloc[0]
sample_wav, sample_sr = sf.read(os.path.join(PROCESSED_DATA_DIR, str(sample_row["split"]), str(sample_row["filename"])), dtype="float32")

print("=" * 70)
print("CELL 3 COMPLETE: PREPROCESSING & 3-CLASS COHORT AUDIT".center(70))
print("=" * 70)
print(f"  Audio Contract      : {sample_sr} Hz mono | {len(sample_wav)} samples (5.0s) | dtype={sample_wav.dtype}")
print(f"  Filter & Clipping   : 100-2000 Hz Butterworth bandpass | Cosine crossfade wrap | Clip +-{CLIP_VAL}")
print(f"  All 4 Classes Total : {len(meta_df):,} chunks")
print(f"  Active 3-Class Pool : {len(df3):,} chunks across {df3['patient_id'].nunique()} unique patients")
if "source_dataset" in df3.columns:
    print("\\n  Active 3-Class Chunks (Hospital x Disease):")
    print(pd.crosstab(df3["source_dataset"], df3["class_name"], margins=True).to_string().replace("\\n", "\\n    "))
    pts3 = df3[["patient_id", "source_dataset", "class_name"]].drop_duplicates()
    print("\\n  Unique Patients (Hospital x Disease):")
    print(pd.crosstab(pts3["source_dataset"], pts3["class_name"], margins=True).to_string().replace("\\n", "\\n    "))
print("=" * 70)'''
    add_code(cell_3_code)

    # CELL 4: Model Architecture
    add_markdown("## Cell 4: Model Architecture (`SincNet 80-2200 Hz` + `MaskedGlobalChunkNorm` + `BatchNorm1d` CNN + `Mamba-3` + `Mean+TopK` + Aux Concept Head)")
    cell_4_code = '''# ==============================================================================
# CELL 4: MODEL ARCHITECTURE (EXACT MATCH TO LOCAL audio/ MODULES)
# ==============================================================================
import os
import time
import math
import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore", category=FutureWarning)

class FastLinearRecurrence(torch.autograd.Function):
    @staticmethod
    def forward(ctx, decay, u):
        B, L, H, Ds = u.shape
        h_all = torch.empty_like(u)
        h = torch.zeros(B, H, Ds, device=u.device, dtype=u.dtype)
        for t in range(L):
            h = decay[:, t] * h + u[:, t]
            h_all[:, t] = h
        ctx.save_for_backward(decay, h_all)
        return h_all

    @staticmethod
    def backward(ctx, grad_h):
        decay, h_all = ctx.saved_tensors
        B, L, H, Ds = grad_h.shape
        grad_u = torch.empty_like(grad_h)
        grad_decay = torch.empty_like(decay)
        gh = torch.zeros(B, H, Ds, device=grad_h.device, dtype=grad_h.dtype)
        for t in range(L - 1, -1, -1):
            if t + 1 < L:
                gh = grad_h[:, t] + gh * decay[:, t + 1]
            else:
                gh = grad_h[:, t]
            grad_u[:, t] = gh
            if t > 0:
                grad_decay[:, t] = gh * h_all[:, t - 1]
            else:
                grad_decay[:, t] = torch.zeros((B, H, Ds), device=grad_h.device, dtype=grad_h.dtype)
        return grad_decay, grad_u

def fast_ssm_scan_mimo(x, B_proj, C_proj, ADT, DT, trap, D, mimo_x, mimo_o):
    decay = torch.exp(ADT.float())
    dt = DT.float()
    tr = torch.sigmoid(trap.float())

    x_r = torch.einsum('blhp,hrp->blhr', x.float(), mimo_x.float())
    Bx_all = torch.einsum('blhr,blrhd->blhd', x_r, B_proj.float())
    Bx_prev_all = torch.cat([torch.zeros_like(Bx_all[:, :1]), Bx_all[:, :-1]], dim=1)
    tr_exp = tr.unsqueeze(-1)
    blend_all = (1.0 - tr_exp) * Bx_all + tr_exp * 0.5 * (Bx_all + Bx_prev_all)
    u_all = dt.unsqueeze(-1) * blend_all
    decay_exp = decay.unsqueeze(-1).expand_as(u_all).contiguous()

    h_all = FastLinearRecurrence.apply(decay_exp, u_all)

    y_r = torch.einsum('blrhd,blhd->blrh', C_proj.float(), h_all)
    skip = D.unsqueeze(0).unsqueeze(0).unsqueeze(0) * x_r.permute(0, 1, 3, 2)
    y_pre = y_r + skip
    y_out = torch.einsum('blrh,hrp->blhp', y_pre, mimo_o.float())
    return y_out.to(x.dtype)

MAMBA_ACCEL_STATUS = "Fallback"
try:
    import mamba3_ssm
    import mamba3_ssm.layer as m3_layer
    import mamba3_ssm.ops as m3_ops
    mamba3_ssm.ssm_scan_mimo = fast_ssm_scan_mimo
    m3_layer.ssm_scan_mimo = fast_ssm_scan_mimo
    m3_ops.ssm_scan_mimo = fast_ssm_scan_mimo
    from mamba3_ssm import Mamba3
    MAMBA_ACCEL_STATUS = "Official Mamba3 + Fast Vectorized Scan (Active)"
except Exception as e:
    MAMBA_ACCEL_STATUS = f"Fallback Mamba3 ({e})"
    class Mamba3(nn.Module):
        def __init__(self, d_model=256, d_state=16, expand=2, headdim=64, is_mimo=True, mimo_rank=1, rope_fraction=0.5, dtype=torch.float32):
            super().__init__()
            self.d_inner = expand * d_model
            self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)
            self.conv = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=3, padding=1, groups=self.d_inner)
            self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        def forward(self, x):
            xz = self.in_proj(x)
            x_val, z = xz.chunk(2, dim=-1)
            x_conv = self.conv(x_val.transpose(1, 2)).transpose(1, 2)
            return self.out_proj(F.silu(x_conv) * torch.sigmoid(z))

class SincConv1d(nn.Module):
    def __init__(self, out_channels: int = 80, kernel_size: int = 251, stride: int = 10,
                 sample_rate: int = 16000, min_low_hz: float = 80.0, min_band_hz: float = 20.0,
                 max_high_hz: float = 2200.0):
        super().__init__()
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.sample_rate = float(sample_rate)
        self.min_low_hz = float(min_low_hz)
        self.min_band_hz = float(min_band_hz)
        nyquist = self.sample_rate / 2.0
        self.max_hz = float(min(nyquist, max_high_hz)) if max_high_hz is not None else nyquist

        mel_min = 2595.0 * math.log10(1.0 + self.min_low_hz / 700.0)
        mel_max = 2595.0 * math.log10(1.0 + (self.max_hz - 1.0) / 700.0)
        mel_edges = torch.linspace(mel_min, mel_max, out_channels + 2)
        hz_edges = 700.0 * (torch.pow(10.0, mel_edges / 2595.0) - 1.0)
        low_init = hz_edges[:-2]
        high_init = hz_edges[2:].clamp(max=self.max_hz - 1.0)
        width_init = (high_init - low_init).clamp(min=self.min_band_hz + 1e-2)

        low_room = self.max_hz - self.min_low_hz - self.min_band_hz
        low_fraction = ((low_init - self.min_low_hz) / low_room).clamp(1e-4, 1.0 - 1e-4)
        band_room = (self.max_hz - low_init - self.min_band_hz).clamp_min(1e-3)
        band_fraction = ((width_init - self.min_band_hz) / band_room).clamp(1e-4, 1.0 - 1e-4)
        self.low_raw = nn.Parameter(torch.logit(low_fraction))
        self.band_raw = nn.Parameter(torch.logit(band_fraction))

        n = torch.arange(-(kernel_size // 2), kernel_size // 2 + 1, dtype=torch.float32)
        self.register_buffer("time_index", n)
        window = 0.54 + 0.46 * torch.cos(2.0 * math.pi * n / (kernel_size - 1))
        self.register_buffer("window", window)

    def cutoff_frequencies(self):
        low_room = self.max_hz - self.min_low_hz - self.min_band_hz
        low = self.min_low_hz + torch.sigmoid(self.low_raw) * low_room
        band_room = (self.max_hz - low - self.min_band_hz).clamp_min(1e-3)
        bandwidth = self.min_band_hz + torch.sigmoid(self.band_raw) * band_room
        return low, low + bandwidth

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        low, high = self.cutoff_frequencies()
        t = self.time_index.to(device=waveform.device, dtype=waveform.dtype)
        window = self.window.to(device=waveform.device, dtype=waveform.dtype)
        low_norm = (low / self.sample_rate).to(dtype=waveform.dtype)[:, None]
        high_norm = (high / self.sample_rate).to(dtype=waveform.dtype)[:, None]
        lp_high = 2.0 * high_norm * torch.sinc(2.0 * high_norm * t[None, :])
        lp_low = 2.0 * low_norm * torch.sinc(2.0 * low_norm * t[None, :])
        filters = ((lp_high - lp_low) * window[None, :]).unsqueeze(1)
        return F.conv1d(waveform, filters, stride=self.stride, padding=0)

class MaskedGlobalChunkNorm(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-5):
        super().__init__()
        self.num_channels = int(num_channels)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(1, num_channels, 1))
        self.bias = nn.Parameter(torch.zeros(1, num_channels, 1))

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        if mask is None:
            valid = torch.ones((x.shape[0], 1, x.shape[2]), device=x.device, dtype=x.dtype)
        else:
            valid = (mask > 0.0).unsqueeze(1).to(dtype=x.dtype)
        count = (valid.sum(dim=(1, 2), keepdim=True) * self.num_channels).clamp_min(1.0)
        mean = (x * valid).sum(dim=(1, 2), keepdim=True) / count
        var = (((x - mean) * valid) ** 2).sum(dim=(1, 2), keepdim=True) / count
        normed = (x - mean) / torch.sqrt(var + self.eps)
        return (normed * self.weight + self.bias) * valid

class ResidualConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 5, stride: int = 2):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=False)
        self.norm = nn.BatchNorm1d(out_channels)
        self.shortcut = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False)
        )
        self.shortcut_norm = nn.BatchNorm1d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        main = self.norm(self.conv(x))
        skip = self.shortcut_norm(self.shortcut(x))
        return F.leaky_relu(main + skip, negative_slope=0.1)

class DualScaleFrontend(nn.Module):
    def __init__(self, in_channels: int = 80, fast_channels=(48, 64, 96), slow_channels=(48, 64, 96), fused_channels: int = 192):
        super().__init__()
        self.fast_cnn1 = ResidualConvBlock(in_channels, fast_channels[0], kernel_size=3, stride=2)
        self.fast_cnn2 = ResidualConvBlock(fast_channels[0], fast_channels[1], kernel_size=3, stride=2)
        self.fast_cnn3 = ResidualConvBlock(fast_channels[1], fast_channels[2], kernel_size=3, stride=2)

        self.slow_cnn1 = ResidualConvBlock(in_channels, slow_channels[0], kernel_size=9, stride=2)
        self.slow_cnn2 = ResidualConvBlock(slow_channels[0], slow_channels[1], kernel_size=9, stride=2)
        self.slow_cnn3 = ResidualConvBlock(slow_channels[1], slow_channels[2], kernel_size=9, stride=2)

        concat_channels = fast_channels[2] + slow_channels[2]
        self.fusion_conv = nn.Conv1d(concat_channels, fused_channels, kernel_size=1, bias=False)
        self.fusion_norm = nn.BatchNorm1d(fused_channels)
        self.fusion_act = nn.LeakyReLU(negative_slope=0.1)

    def forward(self, x: torch.Tensor):
        f3 = self.fast_cnn3(self.fast_cnn2(self.fast_cnn1(x)))
        s3 = self.slow_cnn3(self.slow_cnn2(self.slow_cnn1(x)))
        fused = torch.cat([f3, s3], dim=1)
        fused = self.fusion_act(self.fusion_norm(self.fusion_conv(fused)))
        return fused, f3, s3

class Mamba3ResidualBlock(nn.Module):
    def __init__(self, d_model: int = 256, d_state: int = 16, expand: int = 2,
                 headdim: int = 64, mimo_rank: int = 1, rope_fraction: float = 0.5, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.RMSNorm(d_model)
        self.mixer = Mamba3(
            d_model=d_model, d_state=d_state, expand=expand, headdim=headdim,
            is_mimo=True, mimo_rank=mimo_rank, rope_fraction=rope_fraction, dtype=torch.float32,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.dropout(self.mixer(self.norm(x)))

def downsample_mask(mask: torch.Tensor, kernel_size: int, stride: int, padding: int = 0) -> torch.Tensor:
    mask = mask.unsqueeze(1).float()
    return F.avg_pool1d(mask, kernel_size=kernel_size, stride=stride, padding=padding, count_include_pad=False).squeeze(1)

class MaskedMeanTopKPooling(nn.Module):
    def __init__(self, top_k: int = 32, mean_weight: float = 0.7, topk_weight: float = 0.3):
        super().__init__()
        self.top_k = int(top_k)
        self.mean_weight = float(mean_weight)
        self.topk_weight = float(topk_weight)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None):
        B, L, _ = x.shape
        weights = torch.ones((B, L), device=x.device, dtype=x.dtype) if mask is None else mask.clamp_min(0.0).to(dtype=x.dtype)
        valid_bool = weights > 0.0
        w_exp = weights.unsqueeze(-1)
        mean_pool = (x * w_exp).sum(dim=1) / w_exp.sum(dim=1).clamp_min(1e-6)

        k_eff = min(self.top_k, L)
        abs_scores = x.abs().masked_fill(~valid_bool.unsqueeze(-1), -1.0)
        _, topk_idx = torch.topk(abs_scores, k=k_eff, dim=1)
        gathered = torch.gather(x, dim=1, index=topk_idx)
        valid_topk = torch.gather(valid_bool.unsqueeze(-1).expand_as(x).to(dtype=x.dtype), dim=1, index=topk_idx)
        topk_pool = (gathered * valid_topk).sum(dim=1) / valid_topk.sum(dim=1).clamp_min(1.0)

        pooled = self.mean_weight * mean_pool + self.topk_weight * topk_pool
        energy = (x.pow(2).mean(dim=-1)) * valid_bool.to(dtype=x.dtype)
        saliency = energy / energy.sum(dim=1, keepdim=True).clamp_min(1e-6)
        return pooled, saliency

class AudioEncoder(nn.Module):
    def __init__(self, input_samples: int = 80000, sample_rate: int = 16000, sinc_filters: int = 80,
                 fast_channels=(48, 64, 96), slow_channels=(48, 64, 96), fused_channels: int = 192,
                 embedding_dim: int = 256, num_mamba_blocks: int = 4, mamba_dropout: float = 0.1,
                 top_k: int = 32):
        super().__init__()
        self.input_samples = input_samples
        self.sinc = SincConv1d(
            out_channels=sinc_filters, kernel_size=251, stride=10,
            sample_rate=sample_rate, min_low_hz=80.0, min_band_hz=20.0, max_high_hz=2200.0
        )
        self.sinc_norm = MaskedGlobalChunkNorm(sinc_filters)
        self.frontend = DualScaleFrontend(
            in_channels=sinc_filters, fast_channels=fast_channels,
            slow_channels=slow_channels, fused_channels=fused_channels
        )
        self.feature_proj = nn.Linear(fused_channels, embedding_dim)
        self.mamba_blocks = nn.ModuleList([
            Mamba3ResidualBlock(d_model=embedding_dim, d_state=16, expand=2, headdim=64,
                                mimo_rank=1, rope_fraction=0.5, dropout=mamba_dropout)
            for _ in range(num_mamba_blocks)
        ])
        self.pool = MaskedMeanTopKPooling(top_k=top_k, mean_weight=0.7, topk_weight=0.3)

    def forward(self, waveform: torch.Tensor, valid_samples: torch.Tensor = None, return_attention: bool = False):
        B, _, L = waveform.shape
        if valid_samples is None:
            valid_samples = torch.full((B,), L, device=waveform.device, dtype=torch.long)
        sample_pos = torch.arange(L, device=waveform.device)
        mask = (sample_pos[None, :] < valid_samples[:, None]).float()

        x = self.sinc(waveform)
        mask = downsample_mask(mask, kernel_size=self.sinc.kernel_size, stride=self.sinc.stride)
        x = torch.log1p(torch.abs(x))
        x = self.sinc_norm(x, mask)

        fused, _, _ = self.frontend(x)
        mask = downsample_mask(mask, kernel_size=5, stride=2, padding=2)
        mask = downsample_mask(mask, kernel_size=5, stride=2, padding=2)
        mask = downsample_mask(mask, kernel_size=5, stride=2, padding=2)

        x = self.feature_proj(fused.transpose(1, 2))
        for block in self.mamba_blocks:
            x = block(x)

        embedding, saliency = self.pool(x, mask)
        if return_attention:
            return embedding, saliency
        return embedding

class AudioClassifier(nn.Module):
    def __init__(self, num_classes: int = 3, embedding_dim: int = 256, dropout: float = 0.2,
                 mamba_dropout: float = 0.1, top_k: int = 32):
        super().__init__()
        self.encoder = AudioEncoder(embedding_dim=embedding_dim, mamba_dropout=mamba_dropout, top_k=top_k)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(embedding_dim, num_classes)
        self.concept_head = nn.Linear(embedding_dim, 2)  # [has_crackle, has_wheeze]

    def forward(self, waveform: torch.Tensor, valid_samples: torch.Tensor = None,
                return_attention: bool = False, return_concepts: bool = False):
        if return_attention:
            emb, saliency = self.encoder(waveform, valid_samples, return_attention=True)
            emb_d = self.dropout(emb)
            logits = self.classifier(emb_d)
            if return_concepts:
                return logits, emb, saliency, self.concept_head(emb_d)
            return logits, emb, saliency
        emb = self.encoder(waveform, valid_samples)
        emb_d = self.dropout(emb)
        logits = self.classifier(emb_d)
        if return_concepts:
            return logits, emb, self.concept_head(emb_d)
        return logits, emb

# Instantiate, Verify & Measure Exact Parameter Breakdown + Speed
test_model = AudioClassifier(num_classes=3, dropout=0.2, mamba_dropout=0.1, top_k=32).to(device)
test_model.eval()
test_input = torch.randn(2, 1, 80000, device=device)
test_valid = torch.tensor([80000, 64000], device=device)
with torch.no_grad():
    out_logits, out_emb, out_saliency, out_concepts = test_model(
        test_input, test_valid, return_attention=True, return_concepts=True
    )
    low_hz, high_hz = test_model.encoder.sinc.cutoff_frequencies()

def _cp(m): return sum(p.numel() for p in m.parameters() if p.requires_grad)
p_sinc = _cp(test_model.encoder.sinc) + _cp(test_model.encoder.sinc_norm)
p_cnn = _cp(test_model.encoder.frontend) + _cp(test_model.encoder.feature_proj)
p_mamba = _cp(test_model.encoder.mamba_blocks)
p_heads = _cp(test_model.classifier) + _cp(test_model.concept_head)
total_params = _cp(test_model)

print("=" * 70)
print("CELL 4 COMPLETE: MODEL ARCHITECTURE VERIFIED".center(70))
print("=" * 70)
print(f"  Mamba-3 Backend       : {MAMBA_ACCEL_STATUS}")
print(f"  SincNet Bands (80)    : {low_hz.min().item():.1f} Hz - {high_hz.max().item():.1f} Hz (0 dead filters)")
print(f"  Envelope Norm         : log1p(|x|) + MaskedGlobalChunkNorm")
print(f"  Frontend + Pooling    : DualScale CNN (BatchNorm1d) + MaskedMean+Top32")
print(f"  Parameters Breakdown  : SincNet={p_sinc:,} | CNN+Proj={p_cnn:,} | Mamba-3={p_mamba:,} | Heads={p_heads:,}")
print(f"  Total Trainable       : {total_params:,} params ({total_params*4/(1024**2):.2f} MB FP32)")
print(f"  Output Shapes         : Logits={tuple(out_logits.shape)} | Aux Concepts={tuple(out_concepts.shape)}")

if torch.cuda.is_available():
    b_x = torch.randn(16, 1, 80000, device=device)
    b_v = torch.full((16,), 80000, device=device)
    b_y = torch.randint(0, 3, (16,), device=device)
    test_model.train()
    for _ in range(2):
        o, _ = test_model(b_x, b_v)
        nn.CrossEntropyLoss()(o, b_y).backward()
        test_model.zero_grad()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(3):
        o, _ = test_model(b_x, b_v)
        nn.CrossEntropyLoss()(o, b_y).backward()
        test_model.zero_grad()
    torch.cuda.synchronize()
    dt_b = (time.time() - t0) / 3
    print(f"  GPU Batch Speed (B=16): {dt_b:.3f}s/batch (~{(dt_b*275)/60:.1f} mins per epoch in CV fold)")
    test_model.eval()

with open("/content/model_parameters_size.txt", "w") as f:
    f.write(f"Run 11 Architecture | Updated: {NOTEBOOK_UPDATED_AT}\\n")
    f.write(f"Total Trainable Params: {total_params:,} ({total_params*4/(1024**2):.2f} MB FP32)\\n")
    f.write(f"SincNet Band Range: {low_hz.min().item():.1f} Hz - {high_hz.max().item():.1f} Hz\\n")
print("=" * 70)'''
    add_code(cell_4_code)

    # CELL 5: Dataset, ICBHI Cycle Concepts, Shift+Stretch Augs, Capped Sampler, 5-Fold CV
    add_markdown("## Cell 5: Dataset, Augmentations, Capped Within-Class Sampler & 5-Fold Patient-Disjoint CV")
    cell_5_code = f'''# ==============================================================================
# CELL 5: DATASET, ICBHI CYCLE CONCEPTS, AUGMENTATIONS, SAMPLER & 5-FOLD CV
# ==============================================================================
import os
import json
import zlib
import base64
import random
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

ICBHI_CONCEPTS_B64 = "{icbhi_concepts_b64}"

def decode_icbhi_concepts():
    if not ICBHI_CONCEPTS_B64:
        return {{}}
    raw = zlib.decompress(base64.b64decode(ICBHI_CONCEPTS_B64)).decode("utf-8")
    return json.loads(raw)

ICBHI_CONCEPTS_MAP = decode_icbhi_concepts()

def shift_audio_without_wrap(waveform: torch.Tensor, valid_samples: int, shift: int):
    if abs(shift) >= valid_samples:
        return waveform
    valid_audio = waveform[..., :valid_samples]
    if shift > 0:
        valid_audio = torch.nn.functional.pad(valid_audio, (shift, 0))[..., :valid_samples]
    elif shift < 0:
        valid_audio = torch.nn.functional.pad(valid_audio, (0, -shift))[..., -shift:valid_samples - shift]
    waveform[..., :valid_samples] = valid_audio
    waveform[..., valid_samples:] = 0.0
    return waveform

def fast_pneumonia_augmentation(waveform: torch.Tensor, valid_samples: int,
                                stretch_prob: float = 0.4, stretch_range: tuple = (0.9, 1.1)) -> tuple:
    if stretch_prob > 0.0 and random.random() < stretch_prob:
        rate = random.uniform(stretch_range[0], stretch_range[1])
        valid_audio = waveform[..., :valid_samples]
        new_len = max(1, min(int(valid_samples / rate), 80000))
        interpolated = torch.nn.functional.interpolate(
            valid_audio.unsqueeze(0), size=new_len, mode='linear', align_corners=False
        ).squeeze(0)
        new_waveform = torch.zeros_like(waveform)
        new_waveform[..., :new_len] = interpolated[..., :new_len]
        return new_waveform, new_len
    return waveform, valid_samples

class AudioChunkDataset(Dataset):
    def __init__(self, metadata_df_or_path, data_dir, split="train", num_classes=3, split_column="split"):
        super().__init__()
        self.data_dir = data_dir
        self.split = split
        self.num_classes = num_classes

        df = metadata_df_or_path.copy() if isinstance(metadata_df_or_path, pd.DataFrame) else pd.read_csv(metadata_df_or_path)
        self.metadata = df[df[split_column] == split].reset_index(drop=True)
        self.metadata = self.metadata[self.metadata["label"] < num_classes].reset_index(drop=True)
        self.metadata["patient_id"] = self.metadata["patient_id"].astype(str)

        hc = np.zeros(len(self.metadata), dtype=np.float32)
        hw = np.zeros(len(self.metadata), dtype=np.float32)
        cmask = np.zeros(len(self.metadata), dtype=np.float32)
        is_icbhi = (
            (self.metadata["source_dataset"].astype(str) == "ICBHI").to_numpy()
            if "source_dataset" in self.metadata.columns
            else np.ones(len(self.metadata), dtype=bool)
        )
        for i, (rec_id, cid, flag) in enumerate(zip(self.metadata["source_recording_id"], self.metadata["chunk_id"], is_icbhi)):
            if not flag:
                continue
            bits = ICBHI_CONCEPTS_MAP.get(str(rec_id))
            if bits is not None and 0 <= int(cid) < len(bits):
                code = int(bits[int(cid)])
                hc[i] = float(code & 1)
                hw[i] = float((code >> 1) & 1)
                cmask[i] = 1.0
        self.metadata["has_crackle"] = hc
        self.metadata["has_wheeze"] = hw
        self.metadata["concept_mask"] = cmask

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        row = self.metadata.iloc[idx]
        disk_split = str(row["split"])
        file_path = os.path.join(self.data_dir, disk_split, row["filename"])
        audio, _ = sf.read(file_path, dtype="float32")

        waveform = torch.from_numpy(audio).unsqueeze(0)
        valid_samples = int(row.get("valid_samples", 80000))
        label = int(row["label"])
        waveform[..., valid_samples:] = 0.0

        if self.split == "train":
            if label == 2:
                waveform, valid_samples = fast_pneumonia_augmentation(waveform, valid_samples)
            valid_audio = waveform[..., :valid_samples]
            if random.random() < 0.5:
                valid_audio = valid_audio + torch.randn_like(valid_audio) * 0.005
            if random.random() < 0.5:
                valid_audio = valid_audio * random.uniform(0.8, 1.2)
            waveform[..., :valid_samples] = valid_audio
            if random.random() < 0.3 and valid_samples > 4001:
                shift = random.randint(-4000, 4000)
                waveform = shift_audio_without_wrap(waveform, valid_samples, shift)
            waveform[..., :valid_samples] = waveform[..., :valid_samples].clamp(-10.0, 10.0)
            waveform[..., valid_samples:] = 0.0

        return {{
            "waveform": waveform,
            "valid_samples": valid_samples,
            "label": label,
            "concept_target": torch.tensor([float(row["has_crackle"]), float(row["has_wheeze"])], dtype=torch.float32),
            "concept_mask": torch.tensor(float(row["concept_mask"]), dtype=torch.float32),
            "patient_id": row["patient_id"],
            "source_recording_id": row["source_recording_id"],
            "channel_id": row["channel_id"]
        }}

def compute_balanced_sampler_weights(meta_df, num_classes=3, dampen_power=0.5, max_patient_ratio=8.0):
    chunks_per_patient = meta_df.groupby("patient_id")["patient_id"].transform("size").to_numpy(dtype=np.float64)
    labels_arr = meta_df["label"].to_numpy(dtype=np.int64)
    weights = np.zeros(len(meta_df), dtype=np.float64)
    for c in range(num_classes):
        mask = labels_arr == c
        raw = 1.0 / np.power(chunks_per_patient[mask], dampen_power)
        if max_patient_ratio is not None and max_patient_ratio > 1.0:
            med = float(np.median(raw))
            half = float(np.sqrt(max_patient_ratio))
            raw = np.clip(raw, med / half, med * half)
        weights[mask] = (raw / raw.sum()) / float(num_classes)
    weights /= weights.mean()
    return torch.as_tensor(weights, dtype=torch.double)

def build_patient_disjoint_folds(metadata_df, n_splits=5, num_classes=3, seed=42):
    df = metadata_df[metadata_df["label"].astype(int) < num_classes].copy().reset_index(drop=True)
    df["patient_id"] = df["patient_id"].astype(str)
    strata = (df["source_dataset"].astype(str) + "_" + df["label"].astype(str)) if "source_dataset" in df.columns else df["label"].astype(str)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_ids = np.zeros(len(df), dtype=np.int64)
    for fold_idx, (_, test_idx) in enumerate(sgkf.split(df, strata, groups=df["patient_id"]), start=1):
        fold_ids[test_idx] = fold_idx
    df["_fold_id"] = fold_ids
    folds = []
    for k in range(1, n_splits + 1):
        val_k = (k % n_splits) + 1
        split_df = df.copy()
        split_df["cv_split"] = "train"
        split_df.loc[split_df["_fold_id"] == val_k, "cv_split"] = "validation"
        split_df.loc[split_df["_fold_id"] == k, "cv_split"] = "test"
        tr_p = set(split_df[split_df["cv_split"] == "train"]["patient_id"])
        va_p = set(split_df[split_df["cv_split"] == "validation"]["patient_id"])
        te_p = set(split_df[split_df["cv_split"] == "test"]["patient_id"])
        assert tr_p.isdisjoint(va_p) and tr_p.isdisjoint(te_p) and va_p.isdisjoint(te_p)
        folds.append({{
            "fold": k, "df": split_df.drop(columns=["_fold_id"]),
            "train_patients": len(tr_p), "val_patients": len(va_p), "test_patients": len(te_p),
        }})
    return folds

if 'PROCESSED_DATA_DIR' not in locals():
    PROCESSED_DATA_DIR = "/content/data_processed_combined"
if 'metadata_csv_path' not in locals():
    metadata_csv_path = os.path.join(PROCESSED_DATA_DIR, "metadata.csv")

BATCH_SIZE = 16
FULL_META_DF = pd.read_csv(metadata_csv_path)
CV_FOLDS_LIST = build_patient_disjoint_folds(FULL_META_DF, n_splits=5, num_classes=3, seed=42)

# Verify Fold 1 sampler parity preview
f1_tr_df = CV_FOLDS_LIST[0]["df"][CV_FOLDS_LIST[0]["df"]["cv_split"] == "train"].copy()
f1_w = compute_balanced_sampler_weights(f1_tr_df, num_classes=3, dampen_power=0.5, max_patient_ratio=8.0).numpy()
f1_tr_df["w"] = f1_w
f1_shares = (f1_tr_df.groupby("label")["w"].sum() / f1_w.sum()).to_dict()

print("=" * 70)
print("CELL 5 COMPLETE: DATASETS, SAMPLER & 5-FOLD SPLITS READY".center(70))
print("=" * 70)
print(f"  ICBHI Cycle Tags      : Loaded {{len(ICBHI_CONCEPTS_MAP)}} recordings (crackle + wheeze)")
print(f"  Fold 1 Train Sampler  : Shares=(H={{f1_shares[0]:.3f}}, C={{f1_shares[1]:.3f}}, P={{f1_shares[2]:.3f}}) | Weights min={{f1_w.min():.2f}}, max={{f1_w.max():.2f}}")
print("  5-Fold Patient Splits (Zero Leakage Verified):")
for f_info in CV_FOLDS_LIST:
    te_pts = f_info["df"][f_info["df"]["cv_split"] == "test"][["patient_id", "label"]].drop_duplicates()
    lbl_c = te_pts["label"].value_counts().sort_index().to_dict()
    print(f"    Fold {{f_info['fold']}} -> Train: {{f_info['train_patients']}} pts | Val: {{f_info['val_patients']}} pts | Test: {{f_info['test_patients']}} pts (H={{lbl_c.get(0,0)}}, C={{lbl_c.get(1,0)}}, P={{lbl_c.get(2,0)}})")
print("=" * 70)
'''
    add_code(cell_5_code)

    # CELL 6: Hierarchical Evaluation & Validation Threshold Calibration
    add_markdown("## Cell 6: Patient-Level Hierarchical Evaluation & Validation Threshold Calibration (`tau*`)")
    cell_6_code = '''# ==============================================================================
# CELL 6: HIERARCHICAL EVALUATION & VALIDATION THRESHOLD CALIBRATION
# ==============================================================================
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

def aggregate_patient_predictions(chunk_results, return_patient_ledger=False):
    df = pd.DataFrame(chunk_results)
    ch_list = []
    for (pid, rid, ch), g in df.groupby(["patient_id", "source_recording_id", "channel_id"], sort=True):
        ch_list.append({
            "patient_id": pid, "source_recording_id": rid, "channel_id": ch,
            "logits": np.mean(np.stack(g["logits"].to_numpy()), axis=0),
            "label": int(g["label"].iloc[0]), "num_chunks": len(g)
        })
    ch_df = pd.DataFrame(ch_list)

    rec_list = []
    for (pid, rid), g in ch_df.groupby(["patient_id", "source_recording_id"], sort=True):
        rec_list.append({
            "patient_id": pid, "source_recording_id": rid,
            "logits": np.mean(np.stack(g["logits"].to_numpy()), axis=0),
            "label": int(g["label"].iloc[0]), "num_chunks": int(g["num_chunks"].sum())
        })
    rec_df = pd.DataFrame(rec_list)

    patient_results, patient_ledger = [], []
    for pid, g in rec_df.groupby("patient_id", sort=True):
        p_logits = np.mean(np.stack(g["logits"].to_numpy()), axis=0)
        p_probs = torch.softmax(torch.tensor(p_logits, dtype=torch.float64), dim=0).numpy()
        p_pred = int(np.argmax(p_logits))
        p_true = int(g["label"].iloc[0])
        patient_results.append((p_true, p_pred, p_probs, p_logits))
        patient_ledger.append({
            "patient_id": pid, "true_label": p_true, "pred_label": p_pred,
            "probs": p_probs, "logits": p_logits,
            "num_recs": len(g), "num_chunks": int(g["num_chunks"].sum())
        })

    y_true, y_pred, y_probs, p_logits = zip(*patient_results)
    if return_patient_ledger:
        return np.asarray(y_true), np.asarray(y_pred), np.stack(y_probs), np.stack(p_logits), patient_ledger
    return np.asarray(y_true), np.asarray(y_pred), np.stack(y_probs), np.stack(p_logits)

def calculate_clinical_metrics(y_true, y_pred, y_probs, num_classes=3):
    labels = list(range(num_classes))
    macro_f1 = f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    try:
        auroc = roc_auc_score(y_true, y_probs, multi_class="ovr", labels=labels) if len(set(y_true)) == num_classes else float("nan")
    except Exception:
        auroc = float("nan")

    sens_l, spec_l, prec_l, f1_l, tp_l, fp_l, tn_l, fn_l = [], [], [], [], [], [], [], []
    for i in labels:
        tp = int(cm[i, i])
        fn = int(np.sum(cm[i, :]) - tp)
        fp = int(np.sum(cm[:, i]) - tp)
        tn = int(np.sum(cm) - (tp + fp + fn))
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1_c = (2.0 * prec * sens) / (prec + sens) if (prec + sens) > 0 else 0.0
        sens_l.append(sens); spec_l.append(spec); prec_l.append(prec); f1_l.append(f1_c)
        tp_l.append(tp); fp_l.append(fp); tn_l.append(tn); fn_l.append(fn)

    accuracy = np.trace(cm) / np.sum(cm) if np.sum(cm) > 0 else 0.0
    return {
        "macro_f1": float(macro_f1), "auroc": float(auroc), "accuracy": float(accuracy),
        "confusion_matrix": cm, "sensitivity_per_class": sens_l, "specificity_per_class": spec_l,
        "precision_per_class": prec_l, "f1_per_class": f1_l,
        "tp": tp_l, "fp": fp_l, "tn": tn_l, "fn": fn_l
    }

def calculate_calibrated_metrics(y_true, y_probs, pneumonia_threshold=0.25, num_classes=3):
    y_pred_cal = [
        2 if (len(p) >= 3 and p[2] >= pneumonia_threshold) else int(np.argmax(p[:2]))
        for p in y_probs
    ]
    res = calculate_clinical_metrics(y_true, y_pred_cal, y_probs, num_classes=num_classes)
    res["y_pred_calibrated"] = np.asarray(y_pred_cal)
    res["threshold"] = float(pneumonia_threshold)
    return res

def calibrate_pneumonia_threshold(y_true, y_probs, num_classes=3):
    best_tau, best_metrics, best_key = 0.30, None, (-1.0, -1.0, -1e9)
    for tau in np.linspace(0.10, 0.60, 51):
        tau_f = float(round(float(tau), 4))
        m = calculate_calibrated_metrics(y_true, y_probs, pneumonia_threshold=tau_f, num_classes=num_classes)
        pneu_f1 = m["f1_per_class"][2] if len(m["f1_per_class"]) >= 3 else 0.0
        key = (m["macro_f1"], pneu_f1, -abs(tau_f - 0.30))
        if key > best_key:
            best_key, best_tau, best_metrics = key, tau_f, m
    return best_tau, best_metrics

def run_evaluation(model, dataloader, device, num_classes=3, return_patient_ledger=False):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    chunk_records = []
    with torch.no_grad():
        for batch in dataloader:
            wav = batch["waveform"].to(device)
            valid_len = batch["valid_samples"].to(device)
            labels = batch["label"].to(device)
            logits, _ = model(wav, valid_len)
            total_loss += criterion(logits, labels).item() * len(labels)
            logits_np = logits.detach().cpu().numpy()
            for idx in range(len(labels)):
                chunk_records.append({
                    "patient_id": batch["patient_id"][idx],
                    "source_recording_id": batch["source_recording_id"][idx],
                    "channel_id": batch["channel_id"][idx],
                    "label": int(labels[idx].item()),
                    "logits": logits_np[idx]
                })
    avg_loss = total_loss / len(dataloader.dataset)
    if return_patient_ledger:
        y_true, y_pred, y_probs, _, ledger = aggregate_patient_predictions(chunk_records, return_patient_ledger=True)
        metrics = calculate_clinical_metrics(y_true, y_pred, y_probs, num_classes=num_classes)
        metrics["y_true"] = y_true; metrics["y_probs"] = y_probs; metrics["patient_ledger"] = ledger
        return avg_loss, metrics, chunk_records
    y_true, y_pred, y_probs, _ = aggregate_patient_predictions(chunk_records)
    metrics = calculate_clinical_metrics(y_true, y_pred, y_probs, num_classes=num_classes)
    metrics["y_true"] = y_true; metrics["y_probs"] = y_probs
    return avg_loss, metrics, chunk_records

print("=" * 70)
print("CELL 6 COMPLETE: HIERARCHICAL METRICS & TAU CALIBRATOR READY".center(70))
print("=" * 70)
print("  Aggregation Path : Chunk -> Channel -> Recording -> Patient")
print("  Calibration Grid : Search Pneumonia cutoff tau in [0.10, 0.60] strictly on Validation")
print("=" * 70)'''
    add_code(cell_6_code)

    # CELL 7: Training Loop with Clear Human-Readable Progress Logs
    add_markdown("## Cell 7: Model Training, Evaluation & Curves")
    cell_7_code = '''# ==============================================================================
# CELL 7: TRAINING, VALIDATION CALIBRATION & UNSEEN TEST EVALUATION (RUN 11)
# ==============================================================================
import os
import json
import time
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
import matplotlib.pyplot as plt

# --- Configuration (Edit EVAL_MODE or FOLDS_TO_RUN here as needed) ---
EVAL_MODE = "cv"                 # "cv" (5-Fold StratifiedGroupKFold) OR "static" (1 original 70/15/15 split)
FOLDS_TO_RUN = [1, 2, 3, 4, 5]   # Tip: set [1] for a ~50-min single-fold test; Folds 1-5 auto-resume from Drive
TOTAL_EPOCHS = 25
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.1
LABEL_SMOOTHING = 0.05
AUX_CONCEPT_WEIGHT = 0.2
WARMUP_EPOCHS = 5
NUM_CLASSES = 3
CLASS_NAMES = ["Healthy", "COPD", "Pneumonia"]
SEED = 42

CV_DIR = "/content/drive/MyDrive/FYP_Audio_Results/cv_run11" if os.path.exists("/content/drive/MyDrive") else "/content/cv_run11"
os.makedirs(CV_DIR, exist_ok=True)
LOG_FILE_PATH = "/content/training_results.txt"
TEST_LOG_PATH = "/content/final_unseen_test_results.txt"
BEST_CHECKPOINT_PATH = "/content/best_audio_mamba3_model.pth"
FINAL_CHECKPOINT_PATH = "/content/final_audio_mamba3_model.pth"

print("=" * 75)
print("STARTING RUN 11 TRAINING PIPELINE".center(75))
print("=" * 75)
print(f"  Evaluation Mode   : {EVAL_MODE.upper()} | Folds Selected: {FOLDS_TO_RUN if EVAL_MODE == 'cv' else ['static']}")
print(f"  Epochs / LR       : {TOTAL_EPOCHS} epochs | AdamW LR={LEARNING_RATE} (Cosine -> 1e-6)")
print(f"  Loss Function     : CrossEntropy (label_smoothing={LABEL_SMOOTHING}) + {AUX_CONCEPT_WEIGHT}*Aux(Crackle/Wheeze)")
print(f"  Best Model Rule   : 0.5*Val_AUROC + 0.5*Val_Macro_F1 (starting at Epoch >= {WARMUP_EPOCHS})")
print(f"  Resume Cache Dir  : {CV_DIR}")
print("=" * 75)

def set_all_seeds(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)

def train_and_eval_split(split_tag, train_df_or_path, val_df_or_path, test_df_or_path, split_col, run_seed):
    oof_cache = os.path.join(CV_DIR, f"{split_tag}_oof.json")
    ckpt_path = os.path.join(CV_DIR, f"{split_tag}_best.pth")
    if os.path.exists(oof_cache) and os.path.exists(ckpt_path):
        print(f"\\n[RESUME] '{split_tag}' already finished -> loaded saved result from {oof_cache}")
        with open(oof_cache, "r") as f:
            return json.load(f)

    set_all_seeds(run_seed)
    tr_ds = AudioChunkDataset(train_df_or_path, PROCESSED_DATA_DIR, split="train", num_classes=NUM_CLASSES, split_column=split_col)
    va_ds = AudioChunkDataset(val_df_or_path, PROCESSED_DATA_DIR, split="validation", num_classes=NUM_CLASSES, split_column=split_col)
    te_ds = AudioChunkDataset(test_df_or_path, PROCESSED_DATA_DIR, split="test", num_classes=NUM_CLASSES, split_column=split_col)

    tr_weights = compute_balanced_sampler_weights(tr_ds.metadata, num_classes=NUM_CLASSES, dampen_power=0.5, max_patient_ratio=8.0)
    sampler = WeightedRandomSampler(tr_weights, num_samples=len(tr_weights), replacement=True)
    tr_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=2, pin_memory=True, persistent_workers=True)
    va_loader = DataLoader(va_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True, persistent_workers=True)
    te_loader = DataLoader(te_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True, persistent_workers=True)

    model = AudioClassifier(num_classes=NUM_CLASSES, embedding_dim=256, dropout=0.2, mamba_dropout=0.1, top_k=32).to(device)
    decay_params, no_decay_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or any(kw in name for kw in ['bias', 'norm', 'A_log', 'D_param', 'dt_bias', 'B_bias', 'C_bias', 'low_raw', 'band_raw']):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    optimizer = optim.AdamW([
        {"params": decay_params, "weight_decay": WEIGHT_DECAY},
        {"params": no_decay_params, "weight_decay": 0.0}
    ], lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    bce_criterion = nn.BCEWithLogitsLoss(reduction="none")
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=TOTAL_EPOCHS, eta_min=1e-6)

    hist_tr_loss, hist_va_loss, hist_va_f1, hist_va_auroc = [], [], [], []
    best_score, best_epoch = -1.0, -1
    total_batches = len(tr_loader)

    print("\\n" + "-" * 75)
    print(f"RUNNING [{split_tag.upper()}] | Train: {len(tr_ds):,} chunks ({total_batches} batches) | Val: {len(va_ds):,} | Test: {len(te_ds):,}")
    print("-" * 75)

    for epoch in range(1, TOTAL_EPOCHS + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        for b_idx, batch in enumerate(tr_loader, start=1):
            wav = batch["waveform"].to(device)
            vlen = batch["valid_samples"].to(device)
            lbl = batch["label"].to(device)
            ctgt = batch["concept_target"].to(device)
            cmask = batch["concept_mask"].to(device)

            optimizer.zero_grad(set_to_none=True)
            logits, _, clogits = model(wav, vlen, return_concepts=True)
            loss_ce = criterion(logits, lbl)
            if AUX_CONCEPT_WEIGHT > 0.0 and cmask.sum() > 0.0:
                loss_bce = (bce_criterion(clogits, ctgt).mean(dim=1) * cmask).sum() / cmask.sum().clamp_min(1.0)
                loss = loss_ce + AUX_CONCEPT_WEIGHT * loss_bce
            else:
                loss = loss_ce
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running_loss += loss.item()
            if b_idx % 50 == 0 or b_idx == total_batches:
                print(f"  [{split_tag} | Ep {epoch:02d}/{TOTAL_EPOCHS:02d}] Batch {b_idx:03d}/{total_batches:03d} | Avg Train Loss: {running_loss/b_idx:.4f}", flush=True)

        tr_loss = running_loss / total_batches
        va_loss, va_m, _ = run_evaluation(model, va_loader, device, num_classes=NUM_CLASSES)
        f1_v, auroc_v, acc_v = va_m["macro_f1"], va_m["auroc"], va_m["accuracy"]
        auroc_safe = 0.0 if np.isnan(auroc_v) else float(auroc_v)
        comp_score = 0.5 * auroc_safe + 0.5 * float(f1_v)

        hist_tr_loss.append(tr_loss); hist_va_loss.append(va_loss)
        hist_va_f1.append(f1_v); hist_va_auroc.append(auroc_safe)
        dt = time.time() - t0
        sens = va_m["sensitivity_per_class"]
        print(
            f"  >> Epoch {epoch:02d}/{TOTAL_EPOCHS:02d} ({dt:.0f}s) | "
            f"TrainLoss={tr_loss:.4f} | ValLoss={va_loss:.4f} | "
            f"ValMacroF1={f1_v:.4f} | ValAUROC={auroc_v:.4f} | Score={comp_score:.4f} | "
            f"Recall[H={sens[0]*100:.0f}%, C={sens[1]*100:.0f}%, P={sens[2]*100:.0f}%]"
        )

        eligible = (epoch >= min(WARMUP_EPOCHS, TOTAL_EPOCHS))
        is_best = (eligible and comp_score > best_score) or (best_epoch == -1)
        if is_best:
            if eligible:
                best_score = comp_score
            best_epoch = epoch
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_macro_f1": float(f1_v),
                "val_auroc": float(auroc_v),
                "selection_score": float(comp_score),
            }, ckpt_path)
            print(f"     [*] Saved NEW BEST Checkpoint -> Epoch {epoch:02d} (Composite Score: {comp_score:.4f})")

        with open(LOG_FILE_PATH, "a") as lf:
            lf.write(f"[{split_tag}] Ep {epoch:02d}/{TOTAL_EPOCHS:02d} | TrLoss={tr_loss:.4f} | VaLoss={va_loss:.4f} | F1={f1_v:.4f} | AUROC={auroc_v:.4f} | Score={comp_score:.4f} | Recalls=[{sens[0]:.2f},{sens[1]:.2f},{sens[2]:.2f}]\\n")
            if is_best:
                lf.write(f"  >>> [*] SAVED NEW BEST CHECKPOINT (Ep {epoch:02d}, Score={comp_score:.4f}) <<<\\n")

        scheduler.step()

    torch.save({"epoch": TOTAL_EPOCHS, "model_state_dict": model.state_dict()}, FINAL_CHECKPOINT_PATH)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    torch.save(ckpt, BEST_CHECKPOINT_PATH)
    model.load_state_dict(ckpt["model_state_dict"])

    _, va_best_m, _ = run_evaluation(model, va_loader, device, num_classes=NUM_CLASSES)
    best_tau, va_cal_m = calibrate_pneumonia_threshold(va_best_m["y_true"], va_best_m["y_probs"], num_classes=NUM_CLASSES)
    _, te_m, te_chunks = run_evaluation(model, te_loader, device, num_classes=NUM_CLASSES, return_patient_ledger=True)
    te_cal_m = calculate_calibrated_metrics(te_m["y_true"], te_m["y_probs"], pneumonia_threshold=best_tau, num_classes=NUM_CLASSES)

    print(f"\\n  === UNSEEN TEST RESULTS FOR [{split_tag.upper()}] (Best Ep {ckpt['epoch']:02d}, Val-Tuned tau*={best_tau:.2f}) ===")
    print(f"    Standard Argmax  -> Macro-F1: {te_m['macro_f1']:.4f} | AUROC: {te_m['auroc']:.4f} | Acc: {te_m['accuracy']*100:.2f}%")
    print(f"    Val-Calib (tau*) -> Macro-F1: {te_cal_m['macro_f1']:.4f} | AUROC: {te_cal_m['auroc']:.4f} | Acc: {te_cal_m['accuracy']*100:.2f}%")
    for i, cn in enumerate(CLASS_NAMES):
        print(f"      {cn:<10}: Sens={te_cal_m['sensitivity_per_class'][i]*100:5.1f}% | Spec={te_cal_m['specificity_per_class'][i]*100:5.1f}% | Prec={te_cal_m['precision_per_class'][i]*100:5.1f}% | Confusion={te_cal_m['confusion_matrix'][i].tolist()}")

    serializable_chunks = [
        {"patient_id": str(c["patient_id"]), "source_recording_id": str(c["source_recording_id"]),
         "channel_id": str(c["channel_id"]), "label": int(c["label"]), "logits": c["logits"].tolist()}
        for c in te_chunks
    ]
    res = {
        "split_tag": split_tag,
        "best_epoch": int(ckpt["epoch"]),
        "best_tau": float(best_tau),
        "test_macro_f1": float(te_m["macro_f1"]),
        "test_auroc": float(te_m["auroc"]),
        "test_accuracy": float(te_m["accuracy"]),
        "calib_macro_f1": float(te_cal_m["macro_f1"]),
        "calib_accuracy": float(te_cal_m["accuracy"]),
        "calib_sens": [float(x) for x in te_cal_m["sensitivity_per_class"]],
        "calib_spec": [float(x) for x in te_cal_m["specificity_per_class"]],
        "y_true": te_m["y_true"].tolist(),
        "y_probs": te_m["y_probs"].tolist(),
        "y_pred_calib": te_cal_m["y_pred_calibrated"].tolist(),
        "hist_tr_loss": [float(x) for x in hist_tr_loss],
        "hist_va_loss": [float(x) for x in hist_va_loss],
        "hist_va_f1": [float(x) for x in hist_va_f1],
        "test_chunks": serializable_chunks,
    }
    with open(oof_cache, "w") as f:
        json.dump(res, f)
    return res

with open(LOG_FILE_PATH, "w") as f:
    f.write(f"RUN 11 TRAINING LOG | Notebook Updated: {NOTEBOOK_UPDATED_AT}\\n")
    f.write("=" * 85 + "\\n")

results_list = []
if EVAL_MODE == "static":
    results_list.append(train_and_eval_split("static", metadata_csv_path, metadata_csv_path, metadata_csv_path, "split", SEED))
else:
    for f_info in CV_FOLDS_LIST:
        k = f_info["fold"]
        if k not in FOLDS_TO_RUN:
            continue
        fdf = f_info["df"]
        results_list.append(train_and_eval_split(f"fold_{k}", fdf, fdf, fdf, "cv_split", SEED + k - 1))

all_y_true, all_y_probs, all_y_pred_cal = [], [], []
for r in results_list:
    all_y_true.extend(r["y_true"])
    all_y_probs.extend(r["y_probs"])
    all_y_pred_cal.extend(r["y_pred_calib"])

all_y_true_arr = np.asarray(all_y_true)
all_y_probs_arr = np.stack(all_y_probs)
all_y_pred_cal_arr = np.asarray(all_y_pred_cal)
oof_argmax_m = calculate_clinical_metrics(all_y_true_arr, np.argmax(all_y_probs_arr, axis=1), all_y_probs_arr, num_classes=NUM_CLASSES)
oof_calib_m = calculate_clinical_metrics(all_y_true_arr, all_y_pred_cal_arr, all_y_probs_arr, num_classes=NUM_CLASSES)

with open(TEST_LOG_PATH, "w") as f:
    f.write("=" * 85 + "\\n")
    f.write(f"RUN 11 FINAL EVALUATION REPORT ({len(results_list)} RUN(S) | {len(all_y_true_arr)} UNSEEN PATIENTS)\\n")
    f.write("=" * 85 + "\\n")
    f.write(f"Mean Fold Macro-F1 (Argmax) : {np.mean([r['test_macro_f1'] for r in results_list]):.4f} +- {np.std([r['test_macro_f1'] for r in results_list]):.4f}\\n")
    f.write(f"Mean Fold AUROC             : {np.mean([r['test_auroc'] for r in results_list]):.4f} +- {np.std([r['test_auroc'] for r in results_list]):.4f}\\n")
    f.write(f"Mean Fold Macro-F1 (Calib)  : {np.mean([r['calib_macro_f1'] for r in results_list]):.4f} +- {np.std([r['calib_macro_f1'] for r in results_list]):.4f}\\n")
    f.write(f"Pooled Argmax -> Macro-F1: {oof_argmax_m['macro_f1']:.4f} | AUROC: {oof_argmax_m['auroc']:.4f} | Acc: {oof_argmax_m['accuracy']*100:.2f}%\\n")
    f.write(f"Pooled Calib  -> Macro-F1: {oof_calib_m['macro_f1']:.4f} | AUROC: {oof_calib_m['auroc']:.4f} | Acc: {oof_calib_m['accuracy']*100:.2f}%\\n\\n")
    for i, cn in enumerate(CLASS_NAMES):
        f.write(f"  {cn:<10}: Sens={oof_calib_m['sensitivity_per_class'][i]*100:5.1f}% | Spec={oof_calib_m['specificity_per_class'][i]*100:5.1f}% | F1={oof_calib_m['f1_per_class'][i]:.4f} | CM={oof_calib_m['confusion_matrix'][i].tolist()}\\n")
    f.write("=" * 85 + "\\n")
print("\\n" + open(TEST_LOG_PATH).read())

# Plot learning curves (handles resumed empty history gracefully)
plot_runs = [r for r in results_list if len(r.get("hist_tr_loss", [])) > 0]
if plot_runs:
    last_r = plot_runs[-1]
    epochs_range = list(range(1, len(last_r["hist_tr_loss"]) + 1))
    plt.figure(figsize=(14, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, last_r["hist_tr_loss"], label="Train Loss", color="royalblue", linewidth=2)
    plt.plot(epochs_range, last_r["hist_va_loss"], label="Val Loss", color="crimson", linewidth=2)
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title(f"Loss Curve ({last_r['split_tag']})"); plt.legend(); plt.grid(True, alpha=0.4)
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, last_r["hist_va_f1"], label="Val Macro-F1", color="forestgreen", linewidth=2)
    plt.xlabel("Epoch"); plt.ylabel("Macro-F1"); plt.title(f"Validation Macro-F1 ({last_r['split_tag']})"); plt.legend(); plt.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.savefig("/content/training_curves.png", dpi=300)
    plt.show()
    print("Saved training curves plot to: /content/training_curves.png")'''
    add_code(cell_7_code)

    # CELL 8: Backup & Download All Artifacts
    add_markdown("## Cell 8: Save & Download All Artifacts")
    cell_8_code = '''# ==============================================================================
# CELL 8: VERIFY, PACKAGE & DOWNLOAD ALL RESULTS
# ==============================================================================
import os
import glob
import zipfile
from google.colab import files

meta_path_for_backup = "/content/data_processed_combined/metadata.csv"
ARTIFACTS = [
    "/content/best_audio_mamba3_model.pth",
    "/content/final_audio_mamba3_model.pth",
    "/content/training_results.txt",
    "/content/final_unseen_test_results.txt",
    "/content/model_parameters_size.txt",
    "/content/training_curves.png",
    meta_path_for_backup,
]
ARTIFACTS.extend(sorted(glob.glob(os.path.join(CV_DIR, "*_oof.json"))) if 'CV_DIR' in locals() else [])

ZIP_PATH = "/content/fyp_audio_mamba3_complete_results.zip"
print("=" * 70)
print("CELL 8: PACKAGING & VERIFYING ARTIFACTS".center(70))
print("=" * 70)
with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as zipf:
    for fp in ARTIFACTS:
        if os.path.exists(fp):
            zipf.write(fp, arcname=os.path.basename(fp))
            print(f"  [INCLUDED] {os.path.basename(fp):<38} ({os.path.getsize(fp)/1024:>7.1f} KB)")
        else:
            print(f"  [SKIPPED ] {os.path.basename(fp):<38} (not present)")
print("-" * 70)
print(f"  Archive Ready : {ZIP_PATH} ({os.path.getsize(ZIP_PATH)/(1024**2):.2f} MB)")
print("=" * 70)
try:
    files.download(ZIP_PATH)
    print("Triggered browser download.")
except Exception as e:
    print(f"Browser download notice: {e}")'''
    add_code(cell_8_code)

    pipeline_dir = os.path.dirname(script_dir)
    output_path = os.path.join(pipeline_dir, "colab_complete_audio_mamba3_pipeline.ipynb")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Notebook updated at {updated_at} -> {output_path}")


if __name__ == "__main__":
    create_notebook()
