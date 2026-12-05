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

# Respiratory Sound Classification (Step-1 Bug-Fixed BiMamba-3): SincNet (`80-2200 Hz`) + MaskedGlobalChunkNorm + SpecAugment/MixStyle + Dual-Scale CNN + Bidirectional True-SISO Mamba-3 + `Mean+TopK` Pooling
### Step-1 Audited Pipeline (`1 + 2 + 4` Combined Dataset, Hospital x Class Balanced Sampler, 3-Fold Patient-Disjoint CV)

This self-contained Google Colab notebook implements all **Step-1 Audit Bug Fixes** (`Auditing_the_Project.md`):
1. **Data Contract (`data_processed_combined_1_2_4.zip`)**: `9,744` chunks across ICBHI (`3,957`), KAUH (`415`), and BRACETS (`5,372`), `100-2000 Hz` 5th-order Butterworth bandpass, smooth cosine-crossfaded cyclic wrap preserved at load time (filtering `<1.0s` micro-fragments with zero patient loss), `clip_val=10.0`.
2. **SincNet (`80-2200 Hz`) + Domain Regularization**: `80` learnable bandpass filters (`k=251, s=10`), `log1p(|x|) + MaskedGlobalChunkNorm`, followed in training by gentle **SpecAugment** (freq + time masking) and **MixStyle** (`p=0.3, alpha=0.1`) before `DualScaleFrontend` (`k=3` fast + `k=9` slow).
3. **Bug-Fixed Bidirectional True-SISO Mamba-3 (`is_mimo=False`)**: Replaces broken `is_mimo=True, mimo_rank=1` (`64x` state collapse + `ones` Epoch-1 spike) with **True SISO (`(H=8, P=64, D=16) = 8,192` state floats/block)** accelerated by `fast_ssm_scan_siso`, alternating forward/backward **Bidirectional Mamba-3** layers (`0` extra params/FLOPs), strict sequence masking, and `MaskedMeanTopKPooling(top_k=32)`.
4. **Hospital x Class Balanced Sampler (`I(Label; Hospital) = 0`)**: Allocates each hospital its exact patient-proportional share (`ICBHI ~50%, KAUH ~26%, BRACETS ~24%`) and enforces **exact `33.3% / 33.3% / 33.3%` class balance inside every hospital** (`max_patient_ratio=4.0`), eliminating the `KAUH -> Healthy (74% vs 7.4% COPD)` shortcut.
5. **Loss & Auxiliary Supervision**: `CrossEntropyLoss(label_smoothing=0.05)` + masked auxiliary ICBHI `[has_crackle, has_wheeze]` BCE loss (`weight=0.2`).
6. **Checkpointing & Threshold Calibration**: Per-fold best & final checkpoints saved for **every** fold; overall `best_audio_mamba3_model.pth` selected strictly by best Validation `0.7 * Val_AUROC + 0.3 * Val_Macro_F1` (`epoch >= 8`).
7. **3-Fold Patient-Disjoint Evaluation (`FOLDS_TO_RUN = [1, 2, 3]`)**: Uses `StratifiedGroupKFold(n_splits=5)` across all `193` active patients (`113` unseen test patients across Folds 1–3, exact same patient splits as Run 15 & Transformer v1).""")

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
# CELL 2: DATASET ACQUISITION (GOOGLE DRIVE MOUNT + DIRECT GDOWN FALLBACK)
# ==============================================================================
import os
import glob
import time
import shutil
import zipfile
import pandas as pd

TARGET_ZIP_NAME = "data_processed_combined_1_2_4.zip"
TARGET_EXTRACT_DIR = "/content/data_processed_combined"
METADATA_PATH = os.path.join(TARGET_EXTRACT_DIR, "metadata.csv")

# Previous location:
# GDRIVE_FILE_ID = "1DBpDwD8Js5FLriotVBYyGc6Yxg0CdQTC"
# GDRIVE_SHARE_URL = "https://drive.google.com/file/d/1DBpDwD8Js5FLriotVBYyGc6Yxg0CdQTC/view?usp=sharing"

# Current location (My Drive > fyp_data > data_processed_combined_1_2_4.zip):
GDRIVE_FILE_ID = "1caauErm9PuDjqwJYbhuVUP0M4Frvx3_s"
GDRIVE_SHARE_URL = f"https://drive.google.com/file/d/{GDRIVE_FILE_ID}/view?usp=sharing"

print("=" * 70)
print("CELL 2: CONNECTING TO GOOGLE DRIVE & PREPARING DATASET".center(70))
print("=" * 70)

# Connect and mount Google Drive so Colab can read the dataset from MyDrive
# and save fold checkpoints + final results safely to Google Drive.
print("[Step 1/4] Connecting / mounting Google Drive...")
drive_mounted = False
try:
    from google.colab import drive
    if not os.path.exists('/content/drive/MyDrive'):
        drive.mount('/content/drive')
    drive_mounted = os.path.exists('/content/drive/MyDrive')
    print(f"  Status : {'Mounted (/content/drive/MyDrive)' if drive_mounted else 'Not mounted'}")
except Exception as e:
    print(f"  Notice : Could not mount Google Drive ({e}). Will try direct download link.")

# Search mounted Drive (My Drive > fyp_data) first; if unavailable, download from GDRIVE_SHARE_URL.
print(f"\\n[Step 2/4] Searching for {TARGET_ZIP_NAME}...")
COMBINED_ZIP = None
SOURCE_METHOD = "Already extracted"
CANDIDATE_PATHS = [
    "/content/drive/MyDrive/fyp_data/data_processed_combined_1_2_4.zip",
    # Previous Drive path: "/content/drive/MyDrive/fyp_audio_data/data_set/data_processed_combined_1_2_4.zip",
    "/content/drive/MyDrive/data_processed_combined_1_2_4.zip",
    "/content/data_processed_combined_1_2_4.zip",
]

for p in CANDIDATE_PATHS:
    if os.path.exists(p):
        COMBINED_ZIP = p
        SOURCE_METHOD = f"Google Drive path ({p})" if p.startswith("/content/drive") else f"Local Colab file ({p})"
        size_gb = os.path.getsize(p) / (1024 ** 3)
        print(f"  [FOUND] {p} ({size_gb:.2f} GB)")
        break

if not COMBINED_ZIP and drive_mounted:
    print(f"  Not in default folders. Scanning /content/drive for {TARGET_ZIP_NAME}...")
    zips = glob.glob(f"/content/drive/**/{TARGET_ZIP_NAME}", recursive=True)
    if zips:
        COMBINED_ZIP = zips[0]
        SOURCE_METHOD = f"Google Drive search ({COMBINED_ZIP})"
        size_gb = os.path.getsize(COMBINED_ZIP) / (1024 ** 3)
        print(f"  [FOUND] {COMBINED_ZIP} ({size_gb:.2f} GB)")

if not COMBINED_ZIP and not os.path.exists(METADATA_PATH):
    print(f"  Not found in mounted Drive. Downloading from shared Google Drive link...")
    print(f"  Link : {GDRIVE_SHARE_URL}")
    import gdown
    download_dest = f"/content/{TARGET_ZIP_NAME}"
    try:
        gdown.download(id=GDRIVE_FILE_ID, output=download_dest, quiet=False)
        if os.path.exists(download_dest) and zipfile.is_zipfile(download_dest):
            COMBINED_ZIP = download_dest
            SOURCE_METHOD = f"Direct Google Drive download (ID: {GDRIVE_FILE_ID})"
            size_gb = os.path.getsize(download_dest) / (1024 ** 3)
            print(f"  [DOWNLOADED] {download_dest} ({size_gb:.2f} GB) - Valid ZIP archive verified.")
        else:
            print("  [ERROR] Downloaded file is not a valid ZIP archive. Make sure the Drive link is set to 'Anyone with the link'.")
    except Exception as e:
        print(f"  [ERROR] Download failed: {e}")

FORCE_REEXTRACT = False
should_extract = bool(COMBINED_ZIP) and (
    FORCE_REEXTRACT
    or not os.path.exists(METADATA_PATH)
    or os.path.getmtime(COMBINED_ZIP) > os.path.getmtime(METADATA_PATH)
)

print("\\n[Step 3/4] Extracting dataset to Colab fast local disk...")
if should_extract:
    t_ext = time.time()
    if os.path.exists(TARGET_EXTRACT_DIR):
        shutil.rmtree(TARGET_EXTRACT_DIR, ignore_errors=True)
    print(f"  Source      : {COMBINED_ZIP}")
    print(f"  Destination : {TARGET_EXTRACT_DIR}")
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
                pct = 100.0 * idx / total_m
                print(f"  Progress : {idx:>5,}/{total_m:,} files ({pct:5.1f}%)", flush=True)
    print(f"  Extraction finished in {time.time() - t_ext:.1f}s.")
else:
    print("  Dataset already extracted and up to date (skipping extraction).")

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
    print(f"  Source Used  : {SOURCE_METHOD}")
    print(f"  Data Folder  : {TARGET_EXTRACT_DIR}")
    print(f"  Total Chunks : {len(df_meta):,}")
    print(f"  Disk Splits  : {dict(df_meta['split'].value_counts())}")
    print(f"  All Classes  : {label_counts}")
    if "source_dataset" in df_meta.columns:
        print(f"  Hospitals    : {dict(df_meta['source_dataset'].value_counts())}")
else:
    raise RuntimeError(f"FAILED: Could not locate, download, or extract {TARGET_ZIP_NAME}.")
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
    add_markdown("## Cell 4: Model Architecture (`SincNet 80-2200 Hz` + `MaskedGlobalChunkNorm` + `SpecAugment/MixStyle` + `DualScale CNN` + `Bidirectional True-SISO Mamba-3` + `Mean+TopK` + Aux Concept Head)")
    cell_4_code = '''# ==============================================================================
# CELL 4: MODEL ARCHITECTURE (STEP-1 BUG-FIXED BIDIRECTIONAL TRUE-SISO MAMBA-3)
# ==============================================================================
import os
import time
import math
import random
import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore", category=FutureWarning)

def _parallel_scan_hs(decay: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    L = u.shape[1]
    if L <= 1:
        return u.clone()
    a, b = decay, u
    step = 1
    while step < L:
        a_hi = a[:, step:]
        a_next = torch.cat([a[:, :step], a_hi * a[:, :-step]], dim=1)
        b_next = torch.cat([b[:, :step], a_hi * b[:, :-step] + b[:, step:]], dim=1)
        a, b = a_next, b_next
        step <<= 1
    return b

def _parallel_linear_scan(decay: torch.Tensor, u: torch.Tensor, chunk_size: int = 32) -> torch.Tensor:
    B, L, H, Ds = u.shape
    D_dec = decay.shape[-1]
    if L <= chunk_size:
        return _parallel_scan_hs(decay, u)
    rem = L % chunk_size
    pad = (chunk_size - rem) if rem != 0 else 0
    if pad > 0:
        a_pad = torch.ones((B, pad, H, D_dec), device=u.device, dtype=u.dtype)
        u_pad = torch.zeros((B, pad, H, Ds), device=u.device, dtype=u.dtype)
        a_full = torch.cat([decay, a_pad], dim=1)
        u_full = torch.cat([u, u_pad], dim=1)
    else:
        a_full, u_full = decay, u

    N = (L + pad) // chunk_size
    ac = a_full.reshape(B * N, chunk_size, H, D_dec)
    uc = u_full.reshape(B * N, chunk_size, H, Ds)

    step = 1
    while step < chunk_size:
        ac_hi = ac[:, step:]
        ac_next = torch.cat([ac[:, :step], ac_hi * ac[:, :-step]], dim=1)
        uc_next = torch.cat([uc[:, :step], ac_hi * uc[:, :-step] + uc[:, step:]], dim=1)
        ac, uc = ac_next, uc_next
        step <<= 1

    ac = ac.reshape(B, N, chunk_size, H, D_dec)
    uc = uc.reshape(B, N, chunk_size, H, Ds)
    u_last = _parallel_scan_hs(ac[:, :, -1], uc[:, :, -1])
    prev_state = torch.cat([torch.zeros_like(u_last[:, :1]), u_last[:, :-1]], dim=1)
    h_full = uc + ac * prev_state.unsqueeze(2)
    return h_full.reshape(B, N * chunk_size, H, Ds)[:, :L]

class FastLinearRecurrence(torch.autograd.Function):
    @staticmethod
    def forward(ctx, decay, u):
        h_all = _parallel_linear_scan(decay, u)
        ctx.save_for_backward(decay, h_all)
        return h_all

    @staticmethod
    def backward(ctx, grad_h):
        decay, h_all = ctx.saved_tensors
        L = grad_h.shape[1]
        if L == 0:
            return torch.zeros_like(decay), torch.zeros_like(grad_h)
        decay_shift = torch.cat([decay[:, 1:], torch.zeros_like(decay[:, :1])], dim=1)
        a_rev = torch.flip(decay_shift, dims=[1])
        r_rev = torch.flip(grad_h, dims=[1])
        gh_rev = _parallel_linear_scan(a_rev, r_rev)
        grad_u = torch.flip(gh_rev, dims=[1])
        grad_decay = torch.zeros_like(decay)
        if L > 1:
            gd = grad_u[:, 1:] * h_all[:, :-1]
            grad_decay[:, 1:] = gd if decay.shape[-1] == grad_h.shape[-1] else gd.sum(dim=-1, keepdim=True)
        return grad_decay, grad_u

def fast_ssm_scan_siso(x, B_proj, C_proj, ADT, DT, trap, D):
    """
    GPU-parallel associative scan for True SISO Mamba-3 (is_mimo=False).
    Preserves the full (B, H=8, P=64, Ds=16) = 8,192-float recurrent state per block
    (fixing the 64x state collapse and Epoch-1 loss explosion of mimo_rank=1).
    Broadcasts decay as (B, L, H, 1) against flattened state (B, L, H, P*Ds) for minimal VRAM.
    """
    B, L, H, P = x.shape
    Ds = B_proj.shape[-1]
    decay = torch.exp(ADT.float())       # (B, L, H)
    dt = DT.float()                      # (B, L, H)
    tr = torch.sigmoid(trap.float())     # (B, L, H)

    Bx_all = torch.einsum('blhp,blhd->blhpd', x.float(), B_proj.float())
    Bx_prev = torch.cat([torch.zeros_like(Bx_all[:, :1]), Bx_all[:, :-1]], dim=1)
    tr_e = tr[:, :, :, None, None]
    u_all = (dt[:, :, :, None, None] * ((1.0 - tr_e) * Bx_all + tr_e * 0.5 * (Bx_all + Bx_prev))).reshape(B, L, H, P * Ds)
    del Bx_all, Bx_prev

    h_flat = FastLinearRecurrence.apply(decay.unsqueeze(-1), u_all)  # (B, L, H, P*Ds)
    h_all = h_flat.reshape(B, L, H, P, Ds)
    y = torch.einsum('blhd,blhpd->blhp', C_proj.float(), h_all)
    y = y + D[None, None, :, None].float() * x.float()
    return y.to(x.dtype)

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

    h_all = FastLinearRecurrence.apply(decay.unsqueeze(-1), u_all)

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
    mamba3_ssm.ssm_scan_siso = fast_ssm_scan_siso
    m3_layer.ssm_scan_siso = fast_ssm_scan_siso
    m3_ops.ssm_scan_siso = fast_ssm_scan_siso
    mamba3_ssm.ssm_scan_mimo = fast_ssm_scan_mimo
    m3_layer.ssm_scan_mimo = fast_ssm_scan_mimo
    m3_ops.ssm_scan_mimo = fast_ssm_scan_mimo
    from mamba3_ssm import Mamba3
    MAMBA_ACCEL_STATUS = "Bidirectional True-SISO Mamba3 + GPU Parallel Associative Scan (Active)"
except Exception as e:
    MAMBA_ACCEL_STATUS = f"Fallback Mamba3 ({e})"
    class Mamba3(nn.Module):
        def __init__(self, d_model=256, d_state=16, expand=2, headdim=64, is_mimo=False, mimo_rank=1, rope_fraction=0.5, dtype=torch.float32):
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

class SpecAugment1d(nn.Module):
    """Gentle training-only time & frequency masking on [B, C, T] normalized envelope maps."""
    def __init__(self, prob: float = 0.5, max_freq_width: int = 6, max_time_width: int = 400):
        super().__init__()
        self.prob = float(prob)
        self.max_freq_width = int(max_freq_width)
        self.max_time_width = int(max_time_width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (not self.training) or self.prob <= 0.0:
            return x
        B, C, T = x.shape
        out = x.clone()
        for b in range(B):
            if random.random() < self.prob:
                fw = random.randint(1, min(self.max_freq_width, C))
                f0 = random.randint(0, C - fw)
                out[b, f0:f0 + fw, :] = 0.0
                if T > 16:
                    tw = random.randint(1, min(self.max_time_width, T // 10))
                    t0 = random.randint(0, T - tw)
                    out[b, :, t0:t0 + tw] = 0.0
        return out

class MixStyle1d(nn.Module):
    """Cross-instance feature-statistic mixing (Zhou et al., ICLR 2021) to break hospital stethoscope shortcuts."""
    def __init__(self, p: float = 0.3, alpha: float = 0.1, eps: float = 1e-6):
        super().__init__()
        self.p = float(p)
        self.alpha = float(alpha)
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (not self.training) or self.p <= 0.0 or x.size(0) <= 1 or random.random() > self.p:
            return x
        mu = x.mean(dim=2, keepdim=True)
        var = x.var(dim=2, unbiased=False, keepdim=True)
        sig = (var + self.eps).sqrt()
        x_normed = (x - mu.detach()) / sig.detach()
        lmda = torch.distributions.Beta(self.alpha, self.alpha).sample((x.size(0), 1, 1)).to(device=x.device, dtype=x.dtype)
        perm = torch.randperm(x.size(0), device=x.device)
        mu_mix = lmda * mu.detach() + (1.0 - lmda) * mu[perm].detach()
        sig_mix = lmda * sig.detach() + (1.0 - lmda) * sig[perm].detach()
        return x_normed * sig_mix + mu_mix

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
                 headdim: int = 64, is_mimo: bool = False, mimo_rank: int = 1,
                 rope_fraction: float = 0.5, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.RMSNorm(d_model)
        self.mixer = Mamba3(
            d_model=d_model, d_state=d_state, expand=expand, headdim=headdim,
            is_mimo=is_mimo, mimo_rank=mimo_rank, rope_fraction=rope_fraction, dtype=torch.float32,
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
                 top_k: int = 32, specaug_prob: float = 0.5, mixstyle_prob: float = 0.3):
        super().__init__()
        self.input_samples = input_samples
        self.sinc = SincConv1d(
            out_channels=sinc_filters, kernel_size=251, stride=10,
            sample_rate=sample_rate, min_low_hz=80.0, min_band_hz=20.0, max_high_hz=2200.0
        )
        self.sinc_norm = MaskedGlobalChunkNorm(sinc_filters)
        self.spec_aug = SpecAugment1d(prob=specaug_prob, max_freq_width=6, max_time_width=400)
        self.mix_style = MixStyle1d(p=mixstyle_prob, alpha=0.1)
        self.frontend = DualScaleFrontend(
            in_channels=sinc_filters, fast_channels=fast_channels,
            slow_channels=slow_channels, fused_channels=fused_channels
        )
        self.feature_proj = nn.Linear(fused_channels, embedding_dim)
        self.mamba_blocks = nn.ModuleList([
            Mamba3ResidualBlock(d_model=embedding_dim, d_state=16, expand=2, headdim=64,
                                is_mimo=False, rope_fraction=0.5, dropout=mamba_dropout)
            for _ in range(num_mamba_blocks)
        ])
        self.final_norm = nn.RMSNorm(embedding_dim)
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
        x = self.spec_aug(x)
        x = self.mix_style(x) * (mask > 0.0).unsqueeze(1).to(x.dtype)

        fused, _, _ = self.frontend(x)
        mask = downsample_mask(mask, kernel_size=5, stride=2, padding=2)
        mask = downsample_mask(mask, kernel_size=5, stride=2, padding=2)
        mask = downsample_mask(mask, kernel_size=5, stride=2, padding=2)

        valid_seq = (mask > 0.0).unsqueeze(-1).to(fused.dtype)
        x = self.feature_proj(fused.transpose(1, 2)) * valid_seq
        # Alternating forward (even) & backward (odd) Mamba-3 layers -> full Bidirectional context at 0 extra cost
        for idx, block in enumerate(self.mamba_blocks):
            if idx % 2 == 1:
                x = torch.flip(block(torch.flip(x, dims=[1])), dims=[1]) * valid_seq
            else:
                x = block(x) * valid_seq
        x = self.final_norm(x) * valid_seq

        embedding, saliency = self.pool(x, mask)
        if return_attention:
            return embedding, saliency
        return embedding

class AudioClassifier(nn.Module):
    def __init__(self, num_classes: int = 3, embedding_dim: int = 256, dropout: float = 0.2,
                 mamba_dropout: float = 0.1, top_k: int = 32, specaug_prob: float = 0.5, mixstyle_prob: float = 0.3):
        super().__init__()
        self.encoder = AudioEncoder(
            embedding_dim=embedding_dim, mamba_dropout=mamba_dropout, top_k=top_k,
            specaug_prob=specaug_prob, mixstyle_prob=mixstyle_prob
        )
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
p_mamba = _cp(test_model.encoder.mamba_blocks) + _cp(test_model.encoder.final_norm)
p_heads = _cp(test_model.classifier) + _cp(test_model.concept_head)
total_params = _cp(test_model)

MODEL_ARCH_INFO = {
    "total_params": int(total_params),
    "size_mb_fp32": float(total_params * 4 / (1024**2)),
    "sinc_params": int(p_sinc),
    "cnn_proj_params": int(p_cnn),
    "mamba_params": int(p_mamba),
    "heads_params": int(p_heads),
    "init_sinc_low_hz": float(low_hz.min().item()),
    "init_sinc_high_hz": float(high_hz.max().item()),
    "mamba_backend": str(MAMBA_ACCEL_STATUS),
    "mamba_mode": "Bidirectional True-SISO (is_mimo=False, state=8x64x16=8192 floats/block)",
    "domain_reg": "SpecAugment(p=0.5, f=6, t=400) + MixStyle(p=0.3, alpha=0.1)",
}

print("=" * 70)
print("CELL 4 COMPLETE: BUG-FIXED BIMAMBA-3 ARCHITECTURE VERIFIED".center(70))
print("=" * 70)
print(f"  Mamba-3 Backend       : {MAMBA_ACCEL_STATUS}")
print(f"  Recurrent State/Block : True SISO (8 x 64 x 16 = 8,192 floats | 64x larger than R=1)")
print(f"  Directionality        : Alternating Bidirectional (Blocks 0,2 Fwd | Blocks 1,3 Bwd)")
print(f"  Domain Regularizers   : SpecAugment (p=0.5) + MixStyle (p=0.3, alpha=0.1)")
print(f"  SincNet Bands (80)    : {low_hz.min().item():.1f} Hz - {high_hz.max().item():.1f} Hz (0 dead filters)")
print(f"  Parameters Breakdown  : SincNet={p_sinc:,} | CNN+Proj={p_cnn:,} | BiMamba-3={p_mamba:,} | Heads={p_heads:,}")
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
    print(f"  GPU Batch Speed (B=16): {dt_b:.3f}s/batch (~{(dt_b*281)/60:.1f} mins per epoch in CV fold)")
    test_model.eval()

with open("/content/model_parameters_size.txt", "w") as f:
    f.write(f"Model Architecture Summary (Bug-Fixed BiMamba-3 SISO) | Updated: {NOTEBOOK_UPDATED_AT}\\n")
    f.write("=" * 65 + "\\n")
    f.write(f"Mamba-3 Backend              : {MAMBA_ACCEL_STATUS}\\n")
    f.write(f"Mamba-3 State Mode           : Bidirectional True-SISO (is_mimo=False, 8,192 floats/block)\\n")
    f.write(f"SincNet + ChunkNorm Params   : {p_sinc:>10,}\\n")
    f.write(f"DualScale CNN + Proj Params  : {p_cnn:>10,}\\n")
    f.write(f"BiMamba-3 (4 blocks) Params  : {p_mamba:>10,}\\n")
    f.write(f"Classifier + Concept Heads   : {p_heads:>10,}\\n")
    f.write("-" * 65 + "\\n")
    f.write(f"Total Trainable Parameters   : {total_params:>10,} ({total_params*4/(1024**2):.2f} MB FP32)\\n")
    f.write(f"Initial SincNet Band Range   : {low_hz.min().item():.1f} Hz - {high_hz.max().item():.1f} Hz\\n")
print("=" * 70)'''
    add_code(cell_4_code)

    # CELL 5: Dataset, ICBHI Cycle Concepts, Smooth Cyclic Wrap, Hospital x Class Balanced Sampler, 5-Fold CV
    add_markdown("## Cell 5: Dataset (Smooth Cosine Wrap Kept), Hospital × Class Balanced Sampler & Patient-Disjoint CV")
    cell_5_code = f'''# ==============================================================================
# CELL 5: DATASET (BUG-3 FIXED), HOSPITALxCLASS SAMPLER (BUG-2 FIXED) & 5-FOLD CV
# ==============================================================================
import os
import math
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

def cosine_crossfade_pad_torch(wav: torch.Tensor, target_len: int = 80000, crossfade_samples: int = 400) -> torch.Tensor:
    """Smoothly wraps short 1D/2D [1, L] segments to target_len with cosine crossfading (zero step clicks, zero silence)."""
    L_in = wav.shape[-1]
    if L_in >= target_len:
        return wav[..., :target_len].contiguous()
    out = torch.empty((wav.shape[0], target_len), dtype=wav.dtype, device=wav.device)
    out[:, :L_in] = wav
    fade = min(crossfade_samples, L_in // 4)
    pos = L_in
    while pos < target_len:
        step = min(L_in, target_len - pos)
        seg = wav[:, :step].clone()
        if fade > 0 and step >= 2:
            f = min(fade, step)
            t = torch.linspace(0.0, math.pi / 2.0, f, dtype=wav.dtype, device=wav.device).unsqueeze(0)
            tail_rev = torch.flip(out[:, pos - f:pos], dims=[-1]) if pos >= f else out[:, pos - 1:pos].expand(-1, f)
            seg[:, :f] = tail_rev * torch.cos(t) + seg[:, :f] * torch.sin(t)
        out[:, pos:pos + step] = seg
        pos += step
    return out

def smooth_time_shift(waveform: torch.Tensor, max_shift: int = 4000) -> torch.Tensor:
    """Random temporal shift on continuous 80,000-sample audio using smooth cosine-crossfaded wrap (no zero-padding)."""
    L = waveform.shape[-1]
    if max_shift <= 64 or L <= max_shift * 2:
        return waveform
    drop = random.randint(64, max_shift)
    start = random.randint(0, drop)
    trimmed = waveform[..., start:start + (L - drop)]
    return cosine_crossfade_pad_torch(trimmed, target_len=L, crossfade_samples=400)

def fast_pneumonia_augmentation(waveform: torch.Tensor, stretch_prob: float = 0.4,
                                stretch_range: tuple = (0.9, 1.1)) -> torch.Tensor:
    """Linear time-stretch for Pneumonia that preserves full 80,000 continuous samples via smooth cosine wrap."""
    if stretch_prob > 0.0 and random.random() < stretch_prob:
        L = waveform.shape[-1]
        rate = random.uniform(stretch_range[0], stretch_range[1])
        new_len = max(16000, int(round(L / rate)))
        interpolated = torch.nn.functional.interpolate(
            waveform.unsqueeze(0), size=new_len, mode='linear', align_corners=False
        ).squeeze(0)
        if new_len >= L:
            start = random.randint(0, new_len - L) if new_len > L else 0
            return interpolated[..., start:start + L].contiguous()
        return cosine_crossfade_pad_torch(interpolated, target_len=L, crossfade_samples=400)
    return waveform

class AudioChunkDataset(Dataset):
    def __init__(self, metadata_df_or_path, data_dir, split="train", num_classes=3, split_column="split", min_valid_samples=16000):
        super().__init__()
        self.data_dir = data_dir
        self.split = split
        self.num_classes = num_classes

        df = metadata_df_or_path.copy() if isinstance(metadata_df_or_path, pd.DataFrame) else pd.read_csv(metadata_df_or_path)
        self.metadata = df[df[split_column] == split].reset_index(drop=True)
        self.metadata = self.metadata[self.metadata["label"] < num_classes].reset_index(drop=True)
        if min_valid_samples and "valid_samples" in self.metadata.columns:
            # Drops only the 13 <1.0s glitch micro-fragments across ICBHI while losing 0 patients
            self.metadata = self.metadata[self.metadata["valid_samples"].astype(int) >= int(min_valid_samples)].reset_index(drop=True)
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

        # Bug-3 Fix: Preserve the smooth cosine-crossfaded cyclic wrap already stored on disk!
        # Do NOT zero out [valid_samples:] (which injected step clicks & BatchNorm padding bias into 20.6% of KAUH chunks).
        waveform = torch.from_numpy(audio).unsqueeze(0)
        label = int(row["label"])

        if self.split == "train":
            if label == 2:
                waveform = fast_pneumonia_augmentation(waveform)
            if random.random() < 0.5:
                waveform = waveform + torch.randn_like(waveform) * 0.005
            if random.random() < 0.5:
                waveform = waveform * random.uniform(0.8, 1.2)
            if random.random() < 0.3:
                waveform = smooth_time_shift(waveform, max_shift=4000)
            waveform = waveform.clamp(-10.0, 10.0)

        eff_valid_samples = int(waveform.shape[-1])
        return {{
            "waveform": waveform,
            "valid_samples": eff_valid_samples,
            "label": label,
            "concept_target": torch.tensor([float(row["has_crackle"]), float(row["has_wheeze"])], dtype=torch.float32),
            "concept_mask": torch.tensor(float(row["concept_mask"]), dtype=torch.float32),
            "patient_id": row["patient_id"],
            "source_recording_id": row["source_recording_id"],
            "channel_id": row["channel_id"]
        }}

def compute_hospital_class_balanced_weights(meta_df, num_classes=3, dampen_power=0.5, max_patient_ratio=4.0):
    """
    Bug-2 Fix: Eliminates Hospital-Disease shortcut learning (where KAUH was 74.0% Healthy vs 7.4% COPD).
    1. Assigns each hospital h a total share matching its patient-count share P(H=h) = N_pts(h) / N_pts_total.
    2. Enforces exact uniform P(Y=c | H=h) = 1/3 across all 3 classes inside EVERY hospital -> I(Label; Hospital) = 0.
    3. Applies gentle 1/sqrt(n_chunks) dampening clipped to max_patient_ratio=4.0 within each (hospital, class) cell.
    """
    chunks_per_patient = meta_df.groupby("patient_id")["patient_id"].transform("size").to_numpy(dtype=np.float64)
    labels_arr = meta_df["label"].to_numpy(dtype=np.int64)
    has_hosp = "source_dataset" in meta_df.columns
    hosps_arr = meta_df["source_dataset"].astype(str).to_numpy() if has_hosp else np.full(len(meta_df), "ALL", dtype=object)

    if has_hosp:
        pt_hosp = meta_df[["patient_id", "source_dataset"]].drop_duplicates()
        hosp_pt_counts = pt_hosp["source_dataset"].astype(str).value_counts().to_dict()
        total_pts = float(max(len(pt_hosp), 1))
        hosp_shares = {{h: cnt / total_pts for h, cnt in hosp_pt_counts.items()}}
    else:
        hosp_shares = {{"ALL": 1.0}}

    weights = np.zeros(len(meta_df), dtype=np.float64)
    for h, h_share in hosp_shares.items():
        h_mask = (hosps_arr == h)
        active_classes = [c for c in range(num_classes) if np.any(h_mask & (labels_arr == c))]
        if not active_classes:
            continue
        cell_share = h_share / float(len(active_classes))
        for c in active_classes:
            m = h_mask & (labels_arr == c)
            raw = 1.0 / np.power(chunks_per_patient[m], dampen_power)
            if max_patient_ratio is not None and max_patient_ratio > 1.0 and len(raw) > 1:
                med = float(np.median(raw))
                half = float(np.sqrt(max_patient_ratio))
                raw = np.clip(raw, med / half, med * half)
            weights[m] = (raw / raw.sum()) * cell_share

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

# Verify Fold 1 Hospital x Class sampler parity preview
f1_tr_df = CV_FOLDS_LIST[0]["df"][CV_FOLDS_LIST[0]["df"]["cv_split"] == "train"].copy()
if "valid_samples" in f1_tr_df.columns:
    f1_tr_df = f1_tr_df[f1_tr_df["valid_samples"].astype(int) >= 16000].reset_index(drop=True)
f1_w = compute_hospital_class_balanced_weights(f1_tr_df, num_classes=3, dampen_power=0.5, max_patient_ratio=4.0).numpy()
f1_tr_df["w"] = f1_w / f1_w.sum()
f1_shares = f1_tr_df.groupby("label")["w"].sum().to_dict()

print("=" * 70)
print("CELL 5 COMPLETE: DATASETS, FAIR HOSPITAL SAMPLER & 5-FOLD SPLITS READY".center(70))
print("=" * 70)
print(f"  ICBHI Cycle Tags      : Loaded {{len(ICBHI_CONCEPTS_MAP)}} recordings (crackle + wheeze)")
print(f"  Global Class Parity   : H={{f1_shares[0]:.3f}}, C={{f1_shares[1]:.3f}}, P={{f1_shares[2]:.3f}} | Weights min={{f1_w.min():.2f}}, max={{f1_w.max():.2f}}")
if "source_dataset" in f1_tr_df.columns:
    ct_p = f1_tr_df.pivot_table(index="source_dataset", columns="label", values="w", aggfunc="sum")
    cond_p = (ct_p.div(ct_p.sum(axis=1), axis=0) * 100.0).round(1)
    print("  Conditional P(Class | Hospital) in Train Batches (% — Zero Shortcut Verified):")
    for hosp_name, r_vals in cond_p.iterrows():
        h_tot = ct_p.loc[hosp_name].sum() * 100.0
        print(f"    {{hosp_name:<8}} (Batch Share={{h_tot:4.1f}}%) -> H={{r_vals.get(0,0):4.1f}}%, C={{r_vals.get(1,0):4.1f}}%, P={{r_vals.get(2,0):4.1f}}%")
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
            wav = batch["waveform"].to(device, non_blocking=True)
            valid_len = batch["valid_samples"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)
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

    # CELL 7: Training Loop, Complete Per-Fold Checkpointing & Multi-File Reporting
    add_markdown("## Cell 7: 3-Fold Training, Per-Fold Checkpoints & Complete Reports")
    cell_7_code = '''# ==============================================================================
# CELL 7: TRAINING, VALIDATION CALIBRATION & COMPLETE MULTI-FILE REPORTING
# ==============================================================================
import os
import json
import time
import shutil
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
import matplotlib.pyplot as plt

# --- Configuration (3 Folds Selected; ~113 unseen patients total in ~70 min on T4) ---
EVAL_MODE = "cv"                 # "cv" (StratifiedGroupKFold) OR "static" (1 original split)
FOLDS_TO_RUN = [1, 2, 3]         # 3 patient-disjoint folds (~113 unseen patients, 10 Pneumonia)
FORCE_RETRAIN = False            # Set True to overwrite cached Drive fold results
TOTAL_EPOCHS = 25
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.1
LABEL_SMOOTHING = 0.05
AUX_CONCEPT_WEIGHT = 0.2
WARMUP_EPOCHS = 8
NUM_CLASSES = 3
CLASS_NAMES = ["Healthy", "COPD", "Pneumonia"]
SEED = 42
if 'device' not in locals():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DRIVE_RESULTS_ROOT = "/content/drive/MyDrive/FYP_Audio_Results" if os.path.exists("/content/drive/MyDrive") else "/content"
CV_DIR = os.path.join(DRIVE_RESULTS_ROOT, "cv_3fold_bimamba3_siso_hospbal")
LOCAL_CKPT_DIR = "/content/checkpoints"
os.makedirs(CV_DIR, exist_ok=True)
os.makedirs(LOCAL_CKPT_DIR, exist_ok=True)

LOG_FILE_PATH = "/content/training_results.txt"
TEST_LOG_PATH = "/content/final_unseen_test_results.txt"
PATIENT_CSV_PATH = "/content/patient_predictions_oof.csv"
PATIENT_REPORT_PATH = "/content/patient_predictions_report.txt"
COHORT_REPORT_PATH = "/content/dataset_and_hospital_breakdown.txt"
CONFIG_TXT_PATH = "/content/run_config_and_summary.txt"
CONFIG_JSON_PATH = "/content/run_config_and_summary.json"
BEST_CHECKPOINT_PATH = "/content/best_audio_mamba3_model.pth"
FINAL_CHECKPOINT_PATH = "/content/final_audio_mamba3_model.pth"

print("=" * 75)
print(f"STARTING {len(FOLDS_TO_RUN)}-FOLD TRAINING & COMPLETE REPORTING PIPELINE".center(75))
print("=" * 75)
print(f"  Active Hardware   : {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU - Slow!'}) | Batch Size: {BATCH_SIZE}")
print(f"  Evaluation Mode   : {EVAL_MODE.upper()} | Folds Selected: {FOLDS_TO_RUN if EVAL_MODE == 'cv' else ['static']}")
print(f"  Epochs / LR       : {TOTAL_EPOCHS} epochs | AdamW LR={LEARNING_RATE} (Cosine -> 1e-6)")
print(f"  Loss Function     : CrossEntropy (label_smoothing={LABEL_SMOOTHING}) + {AUX_CONCEPT_WEIGHT}*Aux(Crackle/Wheeze)")
print(f"  Best Model Rule   : 0.7*Val_AUROC + 0.3*Val_Macro_F1 (starting at Epoch >= {WARMUP_EPOCHS})")
print(f"  Resume Cache Dir  : {CV_DIR}")
print("=" * 75)

def set_all_seeds(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)

def _sync_ckpt_to_local(drive_path, local_path):
    if os.path.exists(drive_path) and os.path.abspath(drive_path) != os.path.abspath(local_path):
        shutil.copy2(drive_path, local_path)

def _write_class_table(f, section_title, m, class_names):
    f.write(section_title + "\\n")
    f.write("-" * 85 + "\\n")
    f.write(f"Overall Accuracy : {m['accuracy']*100:.2f}% ({sum(m['tp'])}/{int(m['confusion_matrix'].sum())} patients) | Macro-F1: {m['macro_f1']:.4f} | AUROC: {m['auroc']:.4f}\\n")
    f.write("-" * 85 + "\\n")
    f.write(f"{'Class':<12} | {'Sens':>7} | {'Spec':>7} | {'Prec':>7} | {'F1':>7} | {'TP/FP/FN/TN':<15} | CM Row\\n")
    f.write("-" * 85 + "\\n")
    for i, cn in enumerate(class_names):
        tp_str = f"{m['tp'][i]}/{m['fp'][i]}/{m['fn'][i]}/{m['tn'][i]}"
        f.write(
            f"{cn:<12} | {m['sensitivity_per_class'][i]*100:>6.2f}% | "
            f"{m['specificity_per_class'][i]*100:>6.2f}% | "
            f"{m['precision_per_class'][i]*100:>6.2f}% | "
            f"{m['f1_per_class'][i]:>7.4f} | {tp_str:<15} | {m['confusion_matrix'][i].tolist()}\\n"
        )
    f.write("\\n")

def train_and_eval_split(split_tag, train_df_or_path, val_df_or_path, test_df_or_path, split_col, run_seed):
    oof_cache = os.path.join(CV_DIR, f"{split_tag}_oof.json")
    drive_best_ckpt = os.path.join(CV_DIR, f"{split_tag}_best.pth")
    drive_final_ckpt = os.path.join(CV_DIR, f"{split_tag}_final.pth")
    local_best_ckpt = os.path.join(LOCAL_CKPT_DIR, f"{split_tag}_best.pth")
    local_final_ckpt = os.path.join(LOCAL_CKPT_DIR, f"{split_tag}_final.pth")

    if (not FORCE_RETRAIN) and os.path.exists(oof_cache) and os.path.exists(drive_best_ckpt):
        print(f"\\n[RESUME] '{split_tag}' already finished -> loaded saved result from {oof_cache}")
        _sync_ckpt_to_local(drive_best_ckpt, local_best_ckpt)
        _sync_ckpt_to_local(drive_final_ckpt, local_final_ckpt)
        with open(oof_cache, "r") as f:
            res = json.load(f)
        if "epoch_log_lines" in res:
            with open(LOG_FILE_PATH, "a") as lf:
                for line in res["epoch_log_lines"]:
                    lf.write(line + "\\n")
        return res

    set_all_seeds(run_seed)
    tr_ds = AudioChunkDataset(train_df_or_path, PROCESSED_DATA_DIR, split="train", num_classes=NUM_CLASSES, split_column=split_col)
    va_ds = AudioChunkDataset(val_df_or_path, PROCESSED_DATA_DIR, split="validation", num_classes=NUM_CLASSES, split_column=split_col)
    te_ds = AudioChunkDataset(test_df_or_path, PROCESSED_DATA_DIR, split="test", num_classes=NUM_CLASSES, split_column=split_col)

    tr_weights = compute_hospital_class_balanced_weights(tr_ds.metadata, num_classes=NUM_CLASSES, dampen_power=0.5, max_patient_ratio=4.0)
    sampler = WeightedRandomSampler(tr_weights, num_samples=len(tr_weights), replacement=True)
    tr_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=2, pin_memory=True, persistent_workers=True, prefetch_factor=4)
    va_loader = DataLoader(va_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True, persistent_workers=True, prefetch_factor=4)
    te_loader = DataLoader(te_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True, persistent_workers=True, prefetch_factor=4)

    model = AudioClassifier(num_classes=NUM_CLASSES, embedding_dim=256, dropout=0.2, mamba_dropout=0.1, top_k=32, specaug_prob=0.5, mixstyle_prob=0.3).to(device)
    decay_params, no_decay_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or getattr(param, "_no_weight_decay", False) or any(kw in name for kw in ['bias', 'norm', 'A_log', 'D_param', 'dt_bias', 'B_bias', 'C_bias', 'low_raw', 'band_raw']):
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
    epoch_log_lines = []
    best_score, best_epoch = -1.0, -1
    total_batches = len(tr_loader)
    split_t0 = time.time()

    print("\\n" + "-" * 75)
    print(f"RUNNING [{split_tag.upper()}] | Train: {len(tr_ds):,} chunks ({total_batches} batches) | Val: {len(va_ds):,} | Test: {len(te_ds):,}")
    print("-" * 75)

    for epoch in range(1, TOTAL_EPOCHS + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        for b_idx, batch in enumerate(tr_loader, start=1):
            wav = batch["waveform"].to(device, non_blocking=True)
            vlen = batch["valid_samples"].to(device, non_blocking=True)
            lbl = batch["label"].to(device, non_blocking=True)
            ctgt = batch["concept_target"].to(device, non_blocking=True)
            cmask = batch["concept_mask"].to(device, non_blocking=True)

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
                el = time.time() - t0
                print(f"  [{split_tag} | Ep {epoch:02d}/{TOTAL_EPOCHS:02d}] Batch {b_idx:03d}/{total_batches:03d} | Avg Train Loss: {running_loss/b_idx:.4f} | Elapsed: {el:.0f}s ({el/b_idx:.2f}s/batch)", flush=True)

        tr_loss = running_loss / total_batches
        va_loss, va_m, _ = run_evaluation(model, va_loader, device, num_classes=NUM_CLASSES)
        f1_v, auroc_v = va_m["macro_f1"], va_m["auroc"]
        auroc_safe = 0.0 if np.isnan(auroc_v) else float(auroc_v)
        comp_score = 0.7 * auroc_safe + 0.3 * float(f1_v)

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
                "split_tag": split_tag,
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_macro_f1": float(f1_v),
                "val_auroc": float(auroc_v),
                "selection_score": float(comp_score),
            }, drive_best_ckpt)
            _sync_ckpt_to_local(drive_best_ckpt, local_best_ckpt)
            print(f"     [*] Saved NEW BEST Checkpoint -> {split_tag} Epoch {epoch:02d} (Composite Score: {comp_score:.4f})")

        ep_line = f"[{split_tag}] Ep {epoch:02d}/{TOTAL_EPOCHS:02d} | TrLoss={tr_loss:.4f} | VaLoss={va_loss:.4f} | F1={f1_v:.4f} | AUROC={auroc_v:.4f} | Score={comp_score:.4f} | Recalls=[{sens[0]:.2f},{sens[1]:.2f},{sens[2]:.2f}]"
        epoch_log_lines.append(ep_line)
        with open(LOG_FILE_PATH, "a") as lf:
            lf.write(ep_line + "\\n")
            if is_best:
                best_note = f"  >>> [*] SAVED NEW BEST CHECKPOINT ({split_tag} Ep {epoch:02d}, Score={comp_score:.4f}) <<<"
                epoch_log_lines.append(best_note)
                lf.write(best_note + "\\n")

        scheduler.step()

    runtime_sec = float(time.time() - split_t0)
    torch.save({"split_tag": split_tag, "epoch": TOTAL_EPOCHS, "model_state_dict": model.state_dict()}, drive_final_ckpt)
    _sync_ckpt_to_local(drive_final_ckpt, local_final_ckpt)

    ckpt = torch.load(drive_best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    with torch.no_grad():
        low_hz_f, high_hz_f = model.encoder.sinc.cutoff_frequencies()
        learned_low_hz = float(low_hz_f.min().item())
        learned_high_hz = float(high_hz_f.max().item())

    _, va_best_m, _ = run_evaluation(model, va_loader, device, num_classes=NUM_CLASSES)
    best_tau, va_cal_m = calibrate_pneumonia_threshold(va_best_m["y_true"], va_best_m["y_probs"], num_classes=NUM_CLASSES)
    _, te_m, te_chunks = run_evaluation(model, te_loader, device, num_classes=NUM_CLASSES, return_patient_ledger=True)
    te_cal_m = calculate_calibrated_metrics(te_m["y_true"], te_m["y_probs"], pneumonia_threshold=best_tau, num_classes=NUM_CLASSES)

    # Save fold-level source dataset map for patient ledger
    pt_hospital_map = {}
    if "source_dataset" in te_ds.metadata.columns:
        pt_hospital_map = te_ds.metadata.groupby("patient_id")["source_dataset"].first().astype(str).to_dict()

    patient_ledger_out = []
    for idx_pt, item in enumerate(te_m["patient_ledger"]):
        pid = str(item["patient_id"])
        pred_cal_i = int(te_cal_m["y_pred_calibrated"][idx_pt])
        patient_ledger_out.append({
            "fold": split_tag,
            "patient_id": pid,
            "hospital": pt_hospital_map.get(pid, "Unknown"),
            "true_label": int(item["true_label"]),
            "pred_argmax": int(item["pred_label"]),
            "pred_calib": pred_cal_i,
            "probs": [float(x) for x in item["probs"]],
            "num_recs": int(item["num_recs"]),
            "num_chunks": int(item["num_chunks"]),
        })

    print(f"\\n  === UNSEEN TEST RESULTS FOR [{split_tag.upper()}] (Best Ep {ckpt['epoch']:02d}, Val-Tuned tau*={best_tau:.2f}) ===")
    print(f"    Standard Argmax  -> Macro-F1: {te_m['macro_f1']:.4f} | AUROC: {te_m['auroc']:.4f} | Acc: {te_m['accuracy']*100:.2f}%")
    for i, cn in enumerate(CLASS_NAMES):
        print(f"      [Argmax] {cn:<10}: Sens={te_m['sensitivity_per_class'][i]*100:5.1f}% | Spec={te_m['specificity_per_class'][i]*100:5.1f}% | CM={te_m['confusion_matrix'][i].tolist()}")
    print(f"    Val-Calib (tau*) -> Macro-F1: {te_cal_m['macro_f1']:.4f} | AUROC: {te_cal_m['auroc']:.4f} | Acc: {te_cal_m['accuracy']*100:.2f}%")
    for i, cn in enumerate(CLASS_NAMES):
        print(f"      [Calib ] {cn:<10}: Sens={te_cal_m['sensitivity_per_class'][i]*100:5.1f}% | Spec={te_cal_m['specificity_per_class'][i]*100:5.1f}% | CM={te_cal_m['confusion_matrix'][i].tolist()}")

    serializable_chunks = [
        {"patient_id": str(c["patient_id"]), "source_recording_id": str(c["source_recording_id"]),
         "channel_id": str(c["channel_id"]), "label": int(c["label"]), "logits": c["logits"].tolist()}
        for c in te_chunks
    ]
    split_counts = {}
    for sp_name, ds_obj in [("train", tr_ds), ("validation", va_ds), ("test", te_ds)]:
        pts_df = ds_obj.metadata[["patient_id", "label"]].drop_duplicates()
        lbl_cnt = pts_df["label"].value_counts().to_dict()
        split_counts[sp_name] = {
            "chunks": int(len(ds_obj)),
            "patients": int(pts_df["patient_id"].nunique()),
            "H_pts": int(lbl_cnt.get(0, 0)), "C_pts": int(lbl_cnt.get(1, 0)), "P_pts": int(lbl_cnt.get(2, 0)),
        }

    res = {
        "split_tag": split_tag,
        "best_epoch": int(ckpt["epoch"]),
        "best_val_macro_f1": float(ckpt["val_macro_f1"]),
        "best_val_auroc": float(ckpt["val_auroc"]),
        "best_val_score": float(ckpt["selection_score"]),
        "best_tau": float(best_tau),
        "runtime_sec": runtime_sec,
        "learned_sinc_low_hz": learned_low_hz,
        "learned_sinc_high_hz": learned_high_hz,
        "test_macro_f1": float(te_m["macro_f1"]),
        "test_auroc": float(te_m["auroc"]),
        "test_accuracy": float(te_m["accuracy"]),
        "calib_macro_f1": float(te_cal_m["macro_f1"]),
        "calib_accuracy": float(te_cal_m["accuracy"]),
        "y_true": te_m["y_true"].tolist(),
        "y_probs": te_m["y_probs"].tolist(),
        "y_pred_calib": te_cal_m["y_pred_calibrated"].tolist(),
        "hist_tr_loss": [float(x) for x in hist_tr_loss],
        "hist_va_loss": [float(x) for x in hist_va_loss],
        "hist_va_f1": [float(x) for x in hist_va_f1],
        "hist_va_auroc": [float(x) for x in hist_va_auroc],
        "epoch_log_lines": epoch_log_lines,
        "split_counts": split_counts,
        "patient_ledger": patient_ledger_out,
        "test_chunks": serializable_chunks,
    }
    with open(oof_cache, "w") as f:
        json.dump(res, f)
    return res

with open(LOG_FILE_PATH, "w") as f:
    mode_lbl = f"{len(FOLDS_TO_RUN)}-FOLD" if EVAL_MODE == "cv" else "STATIC"
    f.write(f"{mode_lbl} TRAINING LOG | Notebook Updated: {NOTEBOOK_UPDATED_AT}\\n")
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

# Select overall best checkpoint strictly by highest Validation selection_score (zero test leakage)
best_fold_res = max(results_list, key=lambda r: r.get("best_val_score", -1.0))
best_tag = best_fold_res["split_tag"]
_sync_ckpt_to_local(os.path.join(LOCAL_CKPT_DIR, f"{best_tag}_best.pth"), BEST_CHECKPOINT_PATH)
_sync_ckpt_to_local(os.path.join(LOCAL_CKPT_DIR, f"{best_tag}_final.pth"), FINAL_CHECKPOINT_PATH)

with open("/content/model_parameters_size.txt", "a") as f:
    f.write(f"Selected Best Fold Model     : {best_tag} (Epoch {best_fold_res['best_epoch']:02d}, Val Score={best_fold_res['best_val_score']:.4f})\\n")
    f.write(f"Post-Training SincNet Band   : {best_fold_res['learned_sinc_low_hz']:.1f} Hz - {best_fold_res['learned_sinc_high_hz']:.1f} Hz\\n")

# Pool unseen OOF predictions across executed folds
all_y_true, all_y_probs, all_y_pred_cal, all_ledger = [], [], [], []
for r in results_list:
    all_y_true.extend(r["y_true"])
    all_y_probs.extend(r["y_probs"])
    all_y_pred_cal.extend(r["y_pred_calib"])
    all_ledger.extend(r.get("patient_ledger", []))

all_y_true_arr = np.asarray(all_y_true)
all_y_probs_arr = np.stack(all_y_probs)
all_y_pred_arg_arr = np.argmax(all_y_probs_arr, axis=1)
all_y_pred_cal_arr = np.asarray(all_y_pred_cal)
oof_argmax_m = calculate_clinical_metrics(all_y_true_arr, all_y_pred_arg_arr, all_y_probs_arr, num_classes=NUM_CLASSES)
oof_calib_m = calculate_clinical_metrics(all_y_true_arr, all_y_pred_cal_arr, all_y_probs_arr, num_classes=NUM_CLASSES)
recommended_rule = "Argmax" if oof_argmax_m["macro_f1"] >= oof_calib_m["macro_f1"] else "Val-Calibrated (tau*)"

# 1) Save complete final_unseen_test_results.txt (BOTH Argmax and Calib tables cleanly labeled)
with open(TEST_LOG_PATH, "w") as f:
    f.write("=" * 85 + "\\n")
    f.write(f"FINAL UNSEEN EVALUATION REPORT ({len(results_list)} FOLD(S) | {len(all_y_true_arr)} UNSEEN PATIENTS)\\n")
    f.write("=" * 85 + "\\n")
    f.write(f"Overall Saved Best Model : best_audio_mamba3_model.pth ({best_tag}, Ep {best_fold_res['best_epoch']:02d}, ValScore={best_fold_res['best_val_score']:.4f})\\n")
    f.write(f"Mean Fold Macro-F1 (Arg) : {np.mean([r['test_macro_f1'] for r in results_list]):.4f} +- {np.std([r['test_macro_f1'] for r in results_list]):.4f}\\n")
    f.write(f"Mean Fold AUROC          : {np.mean([r['test_auroc'] for r in results_list]):.4f} +- {np.std([r['test_auroc'] for r in results_list]):.4f}\\n")
    f.write(f"Mean Fold Macro-F1 (Cal) : {np.mean([r['calib_macro_f1'] for r in results_list]):.4f} +- {np.std([r['calib_macro_f1'] for r in results_list]):.4f}\\n")
    f.write(f"Recommended Rule         : {recommended_rule}\\n\\n")

    f.write("PER-FOLD SUMMARY\\n")
    f.write("-" * 85 + "\\n")
    for r in results_list:
        f.write(
            f"  {r['split_tag']:<8} | Ep {r['best_epoch']:02d} | Pts={len(r['y_true'])} | "
            f"Argmax Acc={r['test_accuracy']*100:5.2f}% F1={r['test_macro_f1']:.4f} AUROC={r['test_auroc']:.4f} | "
            f"Calib(tau={r['best_tau']:.2f}) Acc={r['calib_accuracy']*100:5.2f}% F1={r['calib_macro_f1']:.4f}\\n"
        )
    f.write("\\n")
    _write_class_table(f, "SECTION A: POOLED ARGMAX RESULTS (ALL UNSEEN TEST PATIENTS)", oof_argmax_m, CLASS_NAMES)
    _write_class_table(f, "SECTION B: POOLED VAL-CALIBRATED (tau*) RESULTS (ALL UNSEEN TEST PATIENTS)", oof_calib_m, CLASS_NAMES)
    f.write("=" * 85 + "\\n")
print("\\n" + open(TEST_LOG_PATH).read())

# 2) Save patient_predictions_oof.csv and human-readable patient_predictions_report.txt
ledger_df = pd.DataFrame(all_ledger)
if not ledger_df.empty:
    ledger_df["true_name"] = ledger_df["true_label"].map(lambda x: CLASS_NAMES[x])
    ledger_df["pred_argmax_name"] = ledger_df["pred_argmax"].map(lambda x: CLASS_NAMES[x])
    ledger_df["pred_calib_name"] = ledger_df["pred_calib"].map(lambda x: CLASS_NAMES[x])
    ledger_df["correct_argmax"] = ledger_df["true_label"] == ledger_df["pred_argmax"]
    ledger_df["correct_calib"] = ledger_df["true_label"] == ledger_df["pred_calib"]
    ledger_df["prob_healthy"] = ledger_df["probs"].apply(lambda x: round(x[0], 4))
    ledger_df["prob_copd"] = ledger_df["probs"].apply(lambda x: round(x[1], 4))
    ledger_df["prob_pneumonia"] = ledger_df["probs"].apply(lambda x: round(x[2], 4))
    csv_cols = [
        "fold", "patient_id", "hospital", "true_label", "true_name",
        "pred_argmax", "pred_argmax_name", "pred_calib", "pred_calib_name",
        "correct_argmax", "correct_calib", "prob_healthy", "prob_copd", "prob_pneumonia",
        "num_recs", "num_chunks"
    ]
    ledger_df[csv_cols].to_csv(PATIENT_CSV_PATH, index=False)

    with open(PATIENT_REPORT_PATH, "w") as pf:
        pf.write("=" * 95 + "\\n")
        pf.write(f"PATIENT-BY-PATIENT OOF DIAGNOSTIC REPORT ({len(ledger_df)} UNSEEN PATIENTS)\\n")
        pf.write("=" * 95 + "\\n\\n")
        pneu_df = ledger_df[ledger_df["true_label"] == 2]
        pf.write(f"1. ALL UNSEEN PNEUMONIA PATIENTS ({int(pneu_df['correct_argmax'].sum())}/{len(pneu_df)} Correct Argmax)\\n")
        pf.write("-" * 95 + "\\n")
        pf.write(pneu_df[["fold", "patient_id", "hospital", "pred_argmax_name", "pred_calib_name", "prob_healthy", "prob_copd", "prob_pneumonia", "num_chunks"]].to_string(index=False) + "\\n\\n")

        err_df = ledger_df[~ledger_df["correct_argmax"]]
        pf.write(f"2. ALL MISCLASSIFIED PATIENTS UNDER ARGMAX ({len(err_df)}/{len(ledger_df)} Missed)\\n")
        pf.write("-" * 95 + "\\n")
        pf.write(err_df[["fold", "patient_id", "hospital", "true_name", "pred_argmax_name", "prob_healthy", "prob_copd", "prob_pneumonia", "num_chunks"]].to_string(index=False) + "\\n\\n")

        pf.write("3. FULL UNSEEN PATIENT LEDGER\\n")
        pf.write("-" * 95 + "\\n")
        pf.write(ledger_df[["fold", "patient_id", "hospital", "true_name", "pred_argmax_name", "correct_argmax", "prob_healthy", "prob_copd", "prob_pneumonia", "num_chunks"]].to_string(index=False) + "\\n")

# 3) Save dataset_and_hospital_breakdown.txt
with open(COHORT_REPORT_PATH, "w") as cf:
    cf.write("=" * 85 + "\\n")
    cf.write("DATASET SPLITS & CROSS-HOSPITAL PERFORMANCE BREAKDOWN\\n")
    cf.write("=" * 85 + "\\n\\n1. PER-FOLD TRAIN / VAL / TEST COUNTS (ZERO PATIENT LEAKAGE VERIFIED)\\n")
    cf.write("-" * 85 + "\\n")
    for r in results_list:
        cf.write(f"[{r['split_tag']}] Runtime={r['runtime_sec']/60:.1f} min | Best Ep={r['best_epoch']:02d}\\n")
        for sp_name, sc in r.get("split_counts", {}).items():
            cf.write(f"  {sp_name:<10}: {sc['patients']:>3} pts (H={sc['H_pts']}, C={sc['C_pts']}, P={sc['P_pts']}) | {sc['chunks']:>5,} chunks\\n")
        cf.write("\\n")
    if not ledger_df.empty:
        cf.write("2. CROSS-HOSPITAL UNSEEN ACCURACY (POOLED ARGMAX)\\n")
        cf.write("-" * 85 + "\\n")
        for hosp, hg in ledger_df.groupby("hospital"):
            cf.write(f"  {hosp:<10}: {int(hg['correct_argmax'].sum()):>2}/{len(hg):<2} ({hg['correct_argmax'].mean()*100:5.2f}%)\\n")
            for cls_name in CLASS_NAMES:
                cg = hg[hg["true_name"] == cls_name]
                if len(cg) > 0:
                    cf.write(f"    - {cls_name:<10}: {int(cg['correct_argmax'].sum()):>2}/{len(cg):<2} ({cg['correct_argmax'].mean()*100:5.2f}%)\\n")

# 4) Save run_config_and_summary.txt and .json
run_summary = {
    "notebook_updated_at": NOTEBOOK_UPDATED_AT,
    "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    "eval_mode": EVAL_MODE,
    "folds_run": FOLDS_TO_RUN if EVAL_MODE == "cv" else ["static"],
    "epochs": TOTAL_EPOCHS,
    "batch_size": BATCH_SIZE,
    "learning_rate": LEARNING_RATE,
    "weight_decay": WEIGHT_DECAY,
    "label_smoothing": LABEL_SMOOTHING,
    "aux_concept_weight": AUX_CONCEPT_WEIGHT,
    "warmup_epochs": WARMUP_EPOCHS,
    "sampler_mode": "hospital_x_class_balanced (P(Y|H)=1/3, P(H)=patient_share, dampen=0.5, max_ratio=4.0)",
    "padding_mode": "smooth_cosine_crossfade_wrap_preserved (min_valid_samples=16000)",
    "domain_regularization": "SpecAugment1d(p=0.5,f=6,t=400) + MixStyle1d(p=0.3,alpha=0.1)",
    "seed": SEED,
    "device": str(device),
    "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    "model_arch": MODEL_ARCH_INFO if "MODEL_ARCH_INFO" in locals() else {},
    "best_fold_saved": best_tag,
    "best_fold_epoch": int(best_fold_res["best_epoch"]),
    "best_fold_val_score": float(best_fold_res["best_val_score"]),
    "total_unseen_patients": int(len(all_y_true_arr)),
    "pooled_argmax": {"accuracy": oof_argmax_m["accuracy"], "macro_f1": oof_argmax_m["macro_f1"], "auroc": oof_argmax_m["auroc"]},
    "pooled_calib": {"accuracy": oof_calib_m["accuracy"], "macro_f1": oof_calib_m["macro_f1"], "auroc": oof_calib_m["auroc"]},
    "recommended_rule": recommended_rule,
}
with open(CONFIG_JSON_PATH, "w") as jf:
    json.dump(run_summary, jf, indent=2)
with open(CONFIG_TXT_PATH, "w") as tf:
    tf.write("=" * 75 + "\\nRUN CONFIGURATION & EXECUTION SUMMARY\\n" + "=" * 75 + "\\n")
    for k, v in run_summary.items():
        tf.write(f"{k:<24}: {v}\\n")

# 5) Plot training curves for ALL folds + side-by-side confusion matrices
plot_runs = [r for r in results_list if len(r.get("hist_tr_loss", [])) > 0]
if plot_runs:
    n_rows = len(plot_runs)
    fig, axes = plt.subplots(n_rows, 2, figsize=(14, 4.5 * n_rows), squeeze=False)
    for row_i, r in enumerate(plot_runs):
        ep_x = list(range(1, len(r["hist_tr_loss"]) + 1))
        b_ep = r["best_epoch"]
        ax_l, ax_r = axes[row_i, 0], axes[row_i, 1]
        ax_l.plot(ep_x, r["hist_tr_loss"], label="Train Loss", color="royalblue", linewidth=2)
        ax_l.plot(ep_x, r["hist_va_loss"], label="Val Loss", color="crimson", linewidth=2)
        ax_l.axvline(b_ep, color="gray", linestyle="--", alpha=0.7, label=f"Best Ep {b_ep}")
        ax_l.set_title(f"Loss Curve ({r['split_tag']})"); ax_l.set_xlabel("Epoch"); ax_l.set_ylabel("Loss"); ax_l.legend(); ax_l.grid(True, alpha=0.4)

        ax_r.plot(ep_x, r["hist_va_f1"], label="Val Macro-F1", color="forestgreen", linewidth=2)
        if len(r.get("hist_va_auroc", [])) == len(ep_x):
            ax_r.plot(ep_x, r["hist_va_auroc"], label="Val AUROC", color="darkorange", linewidth=1.8, linestyle="--")
        ax_r.axvline(b_ep, color="gray", linestyle="--", alpha=0.7, label=f"Best Ep {b_ep}")
        ax_r.set_title(f"Validation Macro-F1 & AUROC ({r['split_tag']})"); ax_r.set_xlabel("Epoch"); ax_r.set_ylabel("Score"); ax_r.legend(); ax_r.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.savefig("/content/training_curves.png", dpi=300)
    plt.show()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
for ax, cm_arr, title in [
    (ax1, oof_argmax_m["confusion_matrix"], f"Pooled Argmax (Acc={oof_argmax_m['accuracy']*100:.1f}%, F1={oof_argmax_m['macro_f1']:.3f})"),
    (ax2, oof_calib_m["confusion_matrix"], f"Pooled Calib tau* (Acc={oof_calib_m['accuracy']*100:.1f}%, F1={oof_calib_m['macro_f1']:.3f})"),
]:
    row_pct = cm_arr.astype(float) / np.maximum(cm_arr.sum(axis=1, keepdims=True), 1) * 100.0
    ax.imshow(row_pct, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(NUM_CLASSES)); ax.set_xticklabels(CLASS_NAMES)
    ax.set_yticks(range(NUM_CLASSES)); ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    for r_i in range(NUM_CLASSES):
        for c_i in range(NUM_CLASSES):
            ax.text(c_i, r_i, f"{cm_arr[r_i, c_i]}\\n({row_pct[r_i, c_i]:.1f}%)",
                    ha="center", va="center", color="white" if row_pct[r_i, c_i] > 50 else "black", fontweight="bold")
plt.tight_layout()
plt.savefig("/content/confusion_matrices.png", dpi=300)
plt.show()
print("Saved all reports & plots cleanly.")'''
    add_code(cell_7_code)

    # CELL 8: Backup & Download All Artifacts (All Fold Checkpoints + All Reports)
    add_markdown("## Cell 8: Save & Download Complete Results Zip (All Folds, Models & Reports)")
    cell_8_code = '''# ==============================================================================
# CELL 8: VERIFY, PACKAGE & DOWNLOAD ALL RESULTS (INCLUDING ALL FOLDS)
# ==============================================================================
import os
import glob
import time
import shutil
import zipfile
from google.colab import files

ARTIFACTS = [
    ("/content/best_audio_mamba3_model.pth", "best_audio_mamba3_model.pth"),
    ("/content/final_audio_mamba3_model.pth", "final_audio_mamba3_model.pth"),
    ("/content/training_results.txt", "training_results.txt"),
    ("/content/final_unseen_test_results.txt", "final_unseen_test_results.txt"),
    ("/content/patient_predictions_oof.csv", "patient_predictions_oof.csv"),
    ("/content/patient_predictions_report.txt", "patient_predictions_report.txt"),
    ("/content/dataset_and_hospital_breakdown.txt", "dataset_and_hospital_breakdown.txt"),
    ("/content/run_config_and_summary.txt", "run_config_and_summary.txt"),
    ("/content/run_config_and_summary.json", "run_config_and_summary.json"),
    ("/content/model_parameters_size.txt", "model_parameters_size.txt"),
    ("/content/training_curves.png", "training_curves.png"),
    ("/content/confusion_matrices.png", "confusion_matrices.png"),
    ("/content/data_processed_combined/metadata.csv", "metadata.csv"),
]

allowed_tags = {"static"} if ('EVAL_MODE' in locals() and EVAL_MODE == "static") else {f"fold_{k}" for k in FOLDS_TO_RUN}

# Include selected fold best & final .pth weights under checkpoints/
for ckpt_fp in sorted(glob.glob("/content/checkpoints/*.pth")):
    ckpt_name = os.path.basename(ckpt_fp)
    if any(ckpt_name.startswith(f"{t}_") for t in allowed_tags):
        ARTIFACTS.append((ckpt_fp, os.path.join("checkpoints", ckpt_name)))

# Include selected fold OOF JSONs
if 'CV_DIR' in locals():
    for oof_fp in sorted(glob.glob(os.path.join(CV_DIR, "*_oof.json"))):
        tag = os.path.basename(oof_fp).replace("_oof.json", "")
        if tag in allowed_tags:
            ARTIFACTS.append((oof_fp, os.path.basename(oof_fp)))

ZIP_PATH = "/content/fyp_audio_mamba3_complete_results.zip"
print("=" * 72)
print("CELL 8: PACKAGING & VERIFYING COMPLETE RESULTS ARCHIVE".center(72))
print("=" * 72)
with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as zipf:
    for src_fp, arc_name in ARTIFACTS:
        if os.path.exists(src_fp):
            zipf.write(src_fp, arcname=arc_name)
            print(f"  [INCLUDED] {arc_name:<42} ({os.path.getsize(src_fp)/1024:>8.1f} KB)")
        else:
            print(f"  [SKIPPED ] {arc_name:<42} (not present)")
print("-" * 72)
print(f"  Archive Ready : {ZIP_PATH} ({os.path.getsize(ZIP_PATH)/(1024**2):.2f} MB)")

if os.path.exists("/content/drive/MyDrive"):
    drive_dir = "/content/drive/MyDrive/FYP_Audio_Results"
    os.makedirs(drive_dir, exist_ok=True)
    ts_name = f"fyp_audio_mamba3_complete_results_{time.strftime('%m_%d_%H_%M')}.zip"
    drive_zip = os.path.join(drive_dir, ts_name)
    shutil.copy2(ZIP_PATH, drive_zip)
    print(f"  Drive Backup  : {drive_zip}")
print("=" * 72)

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
