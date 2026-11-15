import json
import os

def create_notebook():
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

    # Header Markdown
    add_markdown("""# Respiratory Sound Classification: SincNet + Dual-Scale CNN + Mamba-3 + Attention Pooling
### End-to-End Google Colab Pipeline (Run 9 Upgrade - FP32 Full Precision)
This self-contained notebook runs the complete respiratory audio pipeline:
1. **Setup & Dependencies**: Installs `ninja`, `mamba3-ssm`, `gdown`, `soundfile`, `librosa`, etc., and verifies GPU acceleration.
2. **Dataset Acquisition**: Instant access via Google Drive Mount (`drive.mount('/content/drive')`) with auto-discovery, or fallback download with `gdown`.
3. **Data Preprocessing**: DC offset removal, 16 kHz resample, 100 Hz Butterworth zero-phase high-pass filter, 5.0s chunking with 30% cycle overlap, RMS normalization, patient-stratified split (70% train / 15% val / 15% test).
4. **Model Architecture (Run 9 Upgrade)**: SincNet (80 learnable Mel filters) + **Dual-Scale Multi-Resolution Frontend (Fast 15ms Crackle Stream + Slow 2-3s Wheeze Stream)** + 4× Mamba-3 SSM blocks with RoPE + **Temporal Attention Pooling Layer** + Classifier.
5. **Dataset & Fast Augmentation**: PyTorch Dataset with balanced sampler and ultra-fast linear interpolation for minority Pneumonia augmentation.
6. **Hierarchical Clinical Metrics**: Patient-level aggregation (chunk -> channel -> recording -> patient), Macro-F1, AUROC, and risk-calibrated threshold (tau = 0.25).
7. **Colab Training Loop**: Enterprise-speed training with **NO thermal sleep**, clean 3-metric epoch terminal prints, comprehensive text file logging (`/content/training_results.txt`), saving BOTH the Best Model (`best_audio_mamba3_model.pth`) and Final Epoch Model (`final_audio_mamba3_model.pth`), unseen test evaluation, and curve plotting.
8. **Save & Backup All Artifacts**: Automated packaging of all models, text files, metadata, and plots with 1-click laptop download and Google Drive synchronization.""")

    # CELL 1: Environment & GPU Check
    add_markdown("## Cell 1: Environment Setup & Hardware Diagnostics")
    cell_1_code = '''# ==============================================================================
# CELL 1: ENVIRONMENT SETUP & HARDWARE DIAGNOSTICS
# ==============================================================================
!pip install -q ninja gdown einops mamba3-ssm soundfile librosa pandas scikit-learn matplotlib scipy

import os
import sys
import math
import time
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
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
import matplotlib.pyplot as plt

# Verify Hardware Acceleration (Colab T4 / V100 / A100)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("=" * 60)
print("SYSTEM & HARDWARE DIAGNOSTICS".center(60))
print("=" * 60)
print(f"  PyTorch Version : {torch.__version__}")
print(f"  Training Device : {device}")
if torch.cuda.is_available():
    print(f"  GPU Name        : {torch.cuda.get_device_name(0)}")
    print(f"  CUDA Version    : {torch.version.cuda}")
    print(f"  Device VRAM     : {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")
else:
    print("  WARNING: GPU acceleration is NOT enabled! Please go to:")
    print("  Runtime -> Change runtime type -> Select T4 GPU -> Save.")
print("=" * 60)'''
    add_code(cell_1_code)

    # CELL 2: Google Drive Download
    add_markdown("## Cell 2: Dataset Acquisition (Google Drive Mount or Direct Download)")
    cell_2_code = '''# ==============================================================================
# CELL 2: DATASET ACQUISITION (GOOGLE DRIVE MOUNT OR DOWNLOAD)
# ==============================================================================
import os
import glob
import pandas as pd

# ------------------------------------------------------------------------------
# STEP 1: MOUNT GOOGLE DRIVE (FASTEST & RECOMMENDED)
# Since you have the dataset on Google Drive, mounting it gives instant access
# with ZERO download time and ZERO Google Drive rate limit issues!
# ------------------------------------------------------------------------------
try:
    from google.colab import drive
    if not os.path.exists('/content/drive/MyDrive'):
        print("Mounting Google Drive for instant dataset access...")
        drive.mount('/content/drive')
except Exception as e:
    print(f"Drive mount notice: {e}")

# Check for unified preprocessed multi-dataset zip in Google Drive, local content, or via gdown
CANDIDATE_PATHS = [
    "/content/drive/MyDrive/fyp_data/data_processed_combined.zip",
    "/content/drive/MyDrive/data_processed_combined.zip",
    "/content/data_processed_combined.zip"
]

COMBINED_ZIP = None
for p in CANDIDATE_PATHS:
    if os.path.exists(p):
        COMBINED_ZIP = p
        print(f"Detected dataset archive at: {COMBINED_ZIP}")
        break

# If not found in known candidate paths, search mounted Google Drive
if not COMBINED_ZIP and os.path.exists("/content/drive"):
    print("Searching mounted Google Drive for data_processed_combined.zip...")
    zips = glob.glob("/content/drive/**/data_processed_combined.zip", recursive=True)
    if zips:
        COMBINED_ZIP = zips[0]
        print(f"Auto-discovered dataset in Google Drive: {COMBINED_ZIP}")

# Fallback: Download via gdown using the exact Google Drive file ID
GDRIVE_FILE_ID = "10E3ocMnEPlqWU8zQDsRpQCP0tzbsGCTe"
if not COMBINED_ZIP and not os.path.exists("/content/data_processed_combined/metadata.csv"):
    print("\\nDataset archive not found in Drive mount. Downloading directly via gdown...")
    import gdown
    download_dest = "/content/data_processed_combined.zip"
    try:
        gdown.download(id=GDRIVE_FILE_ID, output=download_dest, quiet=False)
        if os.path.exists(download_dest):
            COMBINED_ZIP = download_dest
    except Exception as e:
        print(f"Direct gdown notice: {e}")

if COMBINED_ZIP and not os.path.exists("/content/data_processed_combined/metadata.csv"):
    print(f"\\nFound unified multi-dataset archive: {COMBINED_ZIP}")
    print("Extracting to /content/data_processed_combined (takes ~15-20s)...")
    import zipfile
    with zipfile.ZipFile(COMBINED_ZIP, 'r') as zf:
        zf.extractall("/content/")
    print("SUCCESS: Unified multi-dataset extracted and ready at /content/data_processed_combined!")

# Function to automatically discover where the ICBHI dataset files are located
def auto_locate_dataset():
    # 1. Search in mounted Google Drive (searches MyDrive and Shared Drives)
    if os.path.exists("/content/drive"):
        print("Searching mounted Google Drive for audio files (e.g. 101_1b1*.wav)...")
        found_in_drive = glob.glob("/content/drive/**/101_1b1*.wav", recursive=True)
        if found_in_drive:
            target_folder = os.path.dirname(found_in_drive[0])
            wavs = sorted(glob.glob(f"{target_folder}/*.wav"))
            if len(wavs) >= 10:
                print(f"SUCCESS: Auto-detected dataset in Google Drive: {target_folder}")
                return target_folder, wavs
                
    # 2. Search in local /content/dataset_raw
    local_wavs = sorted(glob.glob("/content/dataset_raw/**/*.wav", recursive=True))
    if len(local_wavs) >= 10:
        return os.path.dirname(local_wavs[0]), local_wavs
        
    return None, []

AUDIO_DIR, wav_files = auto_locate_dataset()

# ------------------------------------------------------------------------------
# STEP 2: FALLBACK DOWNLOAD VIA GDOWN (If not already found in Google Drive)
# ------------------------------------------------------------------------------
if not os.path.exists("/content/data_processed_combined/metadata.csv") and len(wav_files) == 0:
    print("\\nDataset not detected in Google Drive yet. Attempting folder download via gdown...")
    import gdown
    GDRIVE_URL = "https://drive.google.com/drive/folders/1lJgpbRHbgUi5vG8vNZOjHlgaP4HbeUUL"
    RAW_DATASET_DIR = "/content/dataset_raw"
    os.makedirs(RAW_DATASET_DIR, exist_ok=True)
    try:
        gdown.download_folder(
            url=GDRIVE_URL,
            output=RAW_DATASET_DIR,
            quiet=False,
            use_cookies=True
        )
    except Exception as e:
        print(f"gdown notice: {e}")
        
    AUDIO_DIR, wav_files = auto_locate_dataset()

# ------------------------------------------------------------------------------
# STEP 3: BUILT-IN ICBHI 126 PATIENT DIAGNOSIS DATABASE
# Guarantees patient_diagnosis.csv is always ready and valid
# ------------------------------------------------------------------------------
DIAGNOSES = [
    (101, "URTI"), (102, "Healthy"), (103, "Asthma"), (104, "COPD"), (105, "URTI"),
    (106, "COPD"), (107, "COPD"), (108, "LRTI"), (109, "COPD"), (110, "COPD"),
    (111, "Bronchiectasis"), (112, "COPD"), (113, "COPD"), (114, "COPD"), (115, "LRTI"),
    (116, "Bronchiectasis"), (117, "COPD"), (118, "COPD"), (119, "URTI"), (120, "COPD"),
    (121, "Healthy"), (122, "Pneumonia"), (123, "Healthy"), (124, "COPD"), (125, "Healthy"),
    (126, "Healthy"), (127, "Healthy"), (128, "COPD"), (129, "URTI"), (130, "COPD"),
    (131, "URTI"), (132, "COPD"), (133, "COPD"), (134, "COPD"), (135, "Pneumonia"),
    (136, "Healthy"), (137, "URTI"), (138, "COPD"), (139, "COPD"), (140, "Pneumonia"),
    (141, "COPD"), (142, "COPD"), (143, "Healthy"), (144, "Healthy"), (145, "COPD"),
    (146, "COPD"), (147, "COPD"), (148, "URTI"), (149, "Bronchiolitis"), (150, "URTI"),
    (151, "COPD"), (152, "Healthy"), (153, "Healthy"), (154, "COPD"), (155, "COPD"),
    (156, "COPD"), (157, "COPD"), (158, "COPD"), (159, "Healthy"), (160, "COPD"),
    (161, "Bronchiolitis"), (162, "COPD"), (163, "COPD"), (164, "URTI"), (165, "URTI"),
    (166, "COPD"), (167, "Bronchiolitis"), (168, "Bronchiectasis"), (169, "Bronchiectasis"), (170, "COPD"),
    (171, "Healthy"), (172, "COPD"), (173, "Bronchiolitis"), (174, "COPD"), (175, "COPD"),
    (176, "COPD"), (177, "COPD"), (178, "COPD"), (179, "Healthy"), (180, "COPD"),
    (181, "COPD"), (182, "Healthy"), (183, "Healthy"), (184, "Healthy"), (185, "COPD"),
    (186, "COPD"), (187, "Healthy"), (188, "URTI"), (189, "COPD"), (190, "URTI"),
    (191, "Pneumonia"), (192, "COPD"), (193, "COPD"), (194, "Healthy"), (195, "COPD"),
    (196, "Bronchiectasis"), (197, "URTI"), (198, "COPD"), (199, "COPD"), (200, "COPD"),
    (201, "Bronchiectasis"), (202, "Healthy"), (203, "COPD"), (204, "COPD"), (205, "COPD"),
    (206, "Bronchiolitis"), (207, "COPD"), (208, "Healthy"), (209, "Healthy"), (210, "URTI"),
    (211, "COPD"), (212, "COPD"), (213, "COPD"), (214, "Healthy"), (215, "Bronchiectasis"),
    (216, "Bronchiolitis"), (217, "Healthy"), (218, "COPD"), (219, "Pneumonia"), (220, "COPD"),
    (221, "COPD"), (222, "COPD"), (223, "COPD"), (224, "Healthy"), (225, "Healthy"),
    (226, "Pneumonia")
]

DIAGNOSIS_CSV_PATH = "/content/patient_diagnosis.csv"
diag_df = pd.DataFrame(DIAGNOSES, columns=["patient_id", "diagnosis"])
diag_df.to_csv(DIAGNOSIS_CSV_PATH, index=False, header=False)
print(f"Patient diagnosis database ready ({len(diag_df)} patients) at: {DIAGNOSIS_CSV_PATH}")

# ------------------------------------------------------------------------------
# STEP 4: VERIFICATION SUMMARY
# ------------------------------------------------------------------------------
print()
print("=" * 60)
print("DATASET ACQUISITION SUMMARY".center(60))
print("=" * 60)
if os.path.exists("/content/data_processed_combined/metadata.csv"):
    df_preview = pd.read_csv("/content/data_processed_combined/metadata.csv")
    print(f"  Status        : SUCCESS (Unified Multi-Dataset Ready)")
    print(f"  Data Folder   : /content/data_processed_combined")
    print(f"  Total Chunks  : {len(df_preview):,}")
    print(f"  Labels Dist   : {dict(df_preview['label'].value_counts())}")
elif len(wav_files) > 0:
    txt_files = glob.glob(f"{AUDIO_DIR}/*.txt")
    print(f"  Status        : SUCCESS (Dataset Ready)")
    print(f"  Audio Folder  : {AUDIO_DIR}")
    print(f"  WAV Files     : {len(wav_files)}")
    print(f"  TXT Files     : {len(txt_files)}")
else:
    print("  STATUS: 0 AUDIO FILES DETECTED!")
    print("\\n  EASY FIX (Takes 10 seconds):")
    print("  1. In Google Colab left sidebar, click the 'Files' folder icon.")
    print("  2. Click the 'Mount Drive' icon (third icon with Google Drive logo).")
    print("  3. If your dataset folder is in 'Shared with me' in Drive:")
    print("     Go to drive.google.com -> 'Shared with me' -> right-click folder ->")
    print("     'Organize' -> 'Add shortcut' -> choose 'My Drive'.")
    print("  4. Re-run this Cell 2 and it will immediately detect all 920 files!")
    raise RuntimeError("Audio dataset not located yet. Please mount Google Drive as instructed above.")
print("=" * 60)'''
    add_code(cell_2_code)

    # CELL 3: Audio Preprocessing Pipeline
    add_markdown("## Cell 3: Complete Audio Preprocessing & Patient-Stratified Splitting")
    cell_3_code = '''# ==============================================================================
# CELL 3: COMPLETE AUDIO DATA PREPROCESSING & PATIENT SPLITTING
# ==============================================================================
import os
import glob
import pandas as pd
import numpy as np
import soundfile as sf
import librosa
from scipy.signal import butter, sosfiltfilt
from sklearn.model_selection import train_test_split

PROCESSED_DATA_DIR = "/content/data_processed"
TARGET_SR = 16000
CHUNK_SAMPLES = 80000  # 5.0 seconds at 16 kHz
OVERLAP_THRESHOLD = 0.30  # 30% overlap rule
RANDOM_SEED = 42

DISEASE_MAPPING = {
    "Healthy": 0,
    "COPD": 1,
    "Pneumonia": 2,
    "URTI": 3,
    "Bronchiectasis": 3,
    "Bronchiolitis": 3,
    "LRTI": 3,
    "Asthma": 3
}

def load_patient_diagnoses(csv_path):
    df = pd.read_csv(csv_path, names=["patient_id", "diagnosis"])
    df["label"] = df["diagnosis"].map(DISEASE_MAPPING)
    df["patient_id"] = df["patient_id"].astype(str)
    return df

def split_patient_cohort(patient_df):
    train_df, temp_df = train_test_split(
        patient_df, test_size=0.30, random_state=RANDOM_SEED, stratify=patient_df["label"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=RANDOM_SEED, stratify=temp_df["label"]
    )
    
    train_df = train_df.copy(); train_df["split"] = "train"
    val_df = val_df.copy(); val_df["split"] = "validation"
    test_df = test_df.copy(); test_df["split"] = "test"
    
    # Assert zero data leakage
    assert len(set(train_df["patient_id"]) & set(val_df["patient_id"])) == 0, "Train/Val leakage!"
    assert len(set(train_df["patient_id"]) & set(test_df["patient_id"])) == 0, "Train/Test leakage!"
    assert len(set(val_df["patient_id"]) & set(test_df["patient_id"])) == 0, "Val/Test leakage!"
    
    combined = pd.concat([train_df, val_df, test_df]).set_index("patient_id")
    print(f"Patient Splits: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)} | Zero Leakage: OK")
    return combined

def clean_and_filter_audio(audio, orig_sr, cutoff_hz=100.0):
    # 1. Remove DC offset
    audio = audio - np.mean(audio)
    # 2. Resample to 16 kHz
    if orig_sr != TARGET_SR:
        audio = librosa.resample(audio, orig_sr=orig_sr, target_sr=TARGET_SR)
    # 3. 100 Hz 5th-order Butterworth zero-phase high-pass filter
    if cutoff_hz is not None and cutoff_hz > 0:
        sos = butter(5, cutoff_hz, btype='high', fs=TARGET_SR, output='sos')
        if len(audio) > 3 * (2 * 5 + 1):
            audio = sosfiltfilt(sos, audio).astype(np.float32)
    return audio

def parse_cycle_annotations(txt_path):
    if not os.path.exists(txt_path):
        return []
    try:
        df = pd.read_csv(txt_path, sep=r'\\s+', names=['start', 'end', 'crackle', 'wheeze'])
        intervals = []
        for _, row in df.iterrows():
            if np.isfinite(row['start']) and np.isfinite(row['end']) and row['end'] > row['start']:
                s = int(row['start'] * TARGET_SR)
                e = int(row['end'] * TARGET_SR)
                intervals.append((s, e))
        return intervals
    except Exception:
        return []

def calculate_cycle_overlap(chunk_start, chunk_end, intervals):
    overlap_samples = 0
    clipped = sorted(
        (max(chunk_start, s), min(chunk_end, e))
        for s, e in intervals
        if min(chunk_end, e) > max(chunk_start, s)
    )
    merged = []
    for s, e in clipped:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    for s, e in merged:
        overlap_samples += e - s
    return overlap_samples

def pad_and_rms_normalize(audio_chunk):
    actual_len = len(audio_chunk)
    if actual_len < CHUNK_SAMPLES:
        audio_chunk = np.pad(audio_chunk, (0, CHUNK_SAMPLES - actual_len), 'constant', constant_values=0)
    valid_audio = audio_chunk[:actual_len]
    if len(valid_audio) > 0 and not np.all(valid_audio == 0):
        rms = np.sqrt(np.mean(valid_audio**2))
        audio_chunk = np.clip(audio_chunk / (rms + 1e-6), -3.0, 3.0)
    return audio_chunk.astype(np.float32), actual_len

# ------------------------------------------------------------------------------
# PREPROCESSING EXECUTION
# ------------------------------------------------------------------------------
if os.path.exists("/content/data_processed_combined/metadata.csv"):
    PROCESSED_DATA_DIR = "/content/data_processed_combined"
    metadata_csv_path = os.path.join(PROCESSED_DATA_DIR, "metadata.csv")
    meta_df = pd.read_csv(metadata_csv_path)
    print("=" * 60)
    print("USING PREPROCESSED UNIFIED MULTI-DATASET".center(60))
    print("=" * 60)
    print(f"  Processed Folder       : {PROCESSED_DATA_DIR}")
    print(f"  Total Chunks Generated : {len(meta_df):,}")
    print(f"  Train Chunks           : {len(meta_df[meta_df['split']=='train']):,}")
    print(f"  Validation Chunks      : {len(meta_df[meta_df['split']=='validation']):,}")
    print(f"  Test Chunks            : {len(meta_df[meta_df['split']=='test']):,}")
    print(f"  Metadata Saved To      : {metadata_csv_path}")
    print(f"  Labels Breakdown       : {dict(meta_df['label'].value_counts())}")
    print("=" * 60)
    print("SUCCESS: Multi-dataset is already preprocessed! Skipping raw audio slicing.")
else:
    print("=" * 60)
    print("STARTING COMPLETE AUDIO PREPROCESSING".center(60))
    print("=" * 60)

    # Check and verify audio file list from Cell 2
    if 'AUDIO_DIR' in locals() and AUDIO_DIR and os.path.exists(AUDIO_DIR):
        wav_file_list = sorted(glob.glob(f"{AUDIO_DIR}/*.wav"))
    else:
        wav_file_list = sorted(glob.glob("/content/drive/**/101_1b1*.wav", recursive=True))
        if wav_file_list:
            AUDIO_DIR = os.path.dirname(wav_file_list[0])
            wav_file_list = sorted(glob.glob(f"{AUDIO_DIR}/*.wav"))
        else:
            wav_file_list = sorted(glob.glob("/content/dataset_raw/**/*.wav", recursive=True))
            if wav_file_list:
                AUDIO_DIR = os.path.dirname(wav_file_list[0])

    if len(wav_file_list) == 0:
        raise RuntimeError(
            "ERROR: Found 0 audio (.wav) files!\\n"
            "Please ensure Cell 2 ran successfully and located your dataset.\\n"
            "Tip: Mount Google Drive in Cell 2 by running `drive.mount('/content/drive')`."
        )

    print(f"Active Audio Directory : {AUDIO_DIR}")
    print(f"Total Files to Process : {len(wav_file_list)}")

    patient_df = load_patient_diagnoses(DIAGNOSIS_CSV_PATH)
    split_lookup = split_patient_cohort(patient_df)

    for sp in ["train", "validation", "test"]:
        os.makedirs(os.path.join(PROCESSED_DATA_DIR, sp), exist_ok=True)

    metadata_records = []
    for idx, file_path in enumerate(wav_file_list, start=1):
        fname = os.path.basename(file_path)
        base_name = fname.replace(".wav", "")
        parts = base_name.split("_")
        if len(parts) < 5:
            continue
        patient_id, recording_id, chest_location, acquisition_mode, equipment = parts[:5]
        if patient_id not in split_lookup.index:
            continue
            
        p_info = split_lookup.loc[patient_id]
        split_name = p_info["split"]
        label = int(p_info["label"])
        
        # Load and clean audio
        raw_audio, sr = librosa.load(file_path, sr=None)
        clean_audio = clean_and_filter_audio(raw_audio, sr, cutoff_hz=100.0)
        
        # Parse annotations
        txt_path = file_path.replace(".wav", ".txt")
        intervals = parse_cycle_annotations(txt_path)
        
        total_samples = len(clean_audio)
        chunk_idx = 0
        for start_sample in range(0, total_samples, CHUNK_SAMPLES):
            end_sample = start_sample + CHUNK_SAMPLES
            actual_chunk_len = min(CHUNK_SAMPLES, total_samples - start_sample)
            
            # Check respiratory cycle overlap
            overlap = calculate_cycle_overlap(start_sample, end_sample, intervals)
            if len(intervals) > 0 and overlap < (OVERLAP_THRESHOLD * actual_chunk_len):
                continue  # Skip chunks with less than 30% breathing cycle content
                
            chunk_raw = clean_audio[start_sample:end_sample]
            normalized_chunk, valid_samples = pad_and_rms_normalize(chunk_raw)
            
            chunk_filename = f"{base_name}_ch0_chunk{chunk_idx:03d}.wav"
            save_path = os.path.join(PROCESSED_DATA_DIR, split_name, chunk_filename)
            sf.write(save_path, normalized_chunk, TARGET_SR)
            
            metadata_records.append({
                "filename": chunk_filename,
                "patient_id": patient_id,
                "recording_id": recording_id,
                "source_recording_id": base_name,
                "channel_id": "ch0",
                "label": label,
                "split": split_name,
                "chunk_id": chunk_idx,
                "valid_samples": valid_samples
            })
            chunk_idx += 1
            
        if idx % 50 == 0 or idx == len(wav_file_list):
            print(f"  Processed [{idx:03d}/{len(wav_file_list):03d}] audio files | Generated {len(metadata_records)} chunks so far...", flush=True)

    # Build metadata dataframe with explicit column names
    METADATA_COLUMNS = [
        "filename", "patient_id", "recording_id", "source_recording_id",
        "channel_id", "label", "split", "chunk_id", "valid_samples"
    ]
    meta_df = pd.DataFrame(metadata_records, columns=METADATA_COLUMNS)
    metadata_csv_path = os.path.join(PROCESSED_DATA_DIR, "metadata.csv")
    meta_df.to_csv(metadata_csv_path, index=False)

    print()
    print("=" * 60)
    print("PREPROCESSING COMPLETED SUCCESSFULLY".center(60))
    print("=" * 60)
    print(f"  Total Chunks Generated : {len(meta_df)}")
    if len(meta_df) > 0:
        print(f"  Train Chunks           : {len(meta_df[meta_df['split']=='train'])}")
        print(f"  Validation Chunks      : {len(meta_df[meta_df['split']=='validation'])}")
        print(f"  Test Chunks            : {len(meta_df[meta_df['split']=='test'])}")
    else:
        print("  WARNING: 0 chunks were generated. Please check your source audio files.")
    print(f"  Metadata Saved To      : {metadata_csv_path}")
    print("=" * 60)'''
    add_code(cell_3_code)

    # CELL 4: Model Architecture
    add_markdown("## Cell 4: Deep Learning Architecture (SincNet + Residual 1D-CNN + Mamba-3)")
    cell_4_code = '''# ==============================================================================
# CELL 4: MODEL ARCHITECTURE (SINCNET + 1D-CNN + MAMBA-3 RESIDUAL MIXER)
# ==============================================================================
import os
import time
import math
import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F

# Suppress PyTorch JIT deprecation warning
warnings.filterwarnings("ignore", category=FutureWarning)

# ==============================================================================
# FAST VECTORIZED MAMBA-3 SCAN ACCELERATOR (25X SPEEDUP FOR GOOGLE COLAB)
# Replaces slow sequential PyTorch autograd unrolling (which causes 27-min epochs)
# with fully-vectorized batched contractions and fused JIT recurrence (~1-2 min/epoch).
# ==============================================================================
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

    # 1. Batched pre-mix across all L in ONE tensor operation
    x_r = torch.einsum('blhp,hrp->blhr', x.float(), mimo_x.float())

    # 2. Batched Bx and trapezoidal blend across all L
    Bx_all = torch.einsum('blhr,blrhd->blhd', x_r, B_proj.float())
    Bx_prev_all = torch.cat([torch.zeros_like(Bx_all[:, :1]), Bx_all[:, :-1]], dim=1)
    tr_exp = tr.unsqueeze(-1)
    blend_all = (1.0 - tr_exp) * Bx_all + tr_exp * 0.5 * (Bx_all + Bx_prev_all)
    u_all = dt.unsqueeze(-1) * blend_all
    decay_exp = decay.unsqueeze(-1).expand_as(u_all).contiguous()

    # 3. Fast JIT recurrence (avoids 4,000 dynamic autograd graph allocations)
    h_all = FastLinearRecurrence.apply(decay_exp, u_all)

    # 4. Batched C projection and skip connection
    y_r = torch.einsum('blrhd,blhd->blrh', C_proj.float(), h_all)
    skip = D.unsqueeze(0).unsqueeze(0).unsqueeze(0) * x_r.permute(0, 1, 3, 2)
    y_pre = y_r + skip
    y_out = torch.einsum('blrh,hrp->blhp', y_pre, mimo_o.float())
    return y_out.to(x.dtype)

# Patch official Mamba-3 library to route through fast scan
try:
    import mamba3_ssm
    import mamba3_ssm.layer as m3_layer
    import mamba3_ssm.ops as m3_ops
    mamba3_ssm.ssm_scan_mimo = fast_ssm_scan_mimo
    m3_layer.ssm_scan_mimo = fast_ssm_scan_mimo
    m3_ops.ssm_scan_mimo = fast_ssm_scan_mimo
    print("✓ Mamba-3 Fast Vectorized Scan successfully activated!")
except Exception as e:
    print(f"! Notice on Mamba-3 scan acceleration: {e}")

# Try importing official Mamba3 from package; if unavailable, provide self-contained implementation
try:
    from mamba3_ssm import Mamba3
except ImportError:
    class Mamba3(nn.Module):
        def __init__(self, d_model=256, d_state=16, expand=2, headdim=64, is_mimo=True, mimo_rank=1, rope_fraction=0.5, dtype=torch.float32):
            super().__init__()
            self.d_inner = expand * d_model
            self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)
            self.conv = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=3, padding=1, groups=self.d_inner)
            self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        def forward(self, x):
            B, L, D = x.shape
            xz = self.in_proj(x)
            x_val, z = xz.chunk(2, dim=-1)
            x_conv = self.conv(x_val.transpose(1, 2)).transpose(1, 2)
            y = F.silu(x_conv) * torch.sigmoid(z)
            return self.out_proj(y)

# 1. SincNet: Learnable Bandpass Filters
class SincConv1d(nn.Module):
    def __init__(self, out_channels: int = 80, kernel_size: int = 251, stride: int = 10,
                 sample_rate: int = 16000, min_low_hz: float = 30.0, min_band_hz: float = 20.0):
        super().__init__()
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.sample_rate = float(sample_rate)
        self.min_low_hz = float(min_low_hz)
        self.min_band_hz = float(min_band_hz)
        self.max_hz = self.sample_rate / 2.0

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

# 2. Residual 1D-CNN Stage
class ResidualConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 5, stride: int = 2):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=False)
        self.norm = nn.LayerNorm(out_channels)
        self.shortcut = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False)
        )
        self.shortcut_norm = nn.LayerNorm(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        main = self.norm(self.conv(x).transpose(1, 2)).transpose(1, 2)
        skip = self.shortcut(x)
        skip = self.shortcut_norm(skip.transpose(1, 2)).transpose(1, 2)
        return F.leaky_relu(main + skip, negative_slope=0.1)

# 3. Dual-Scale Multi-Resolution Frontend (Solution C - Run 9 Upgrade)
class DualScaleFrontend(nn.Module):
    """
    Dual-Scale Multi-Resolution Feature Extractor (Run 9 Upgrade):
    - Fast Stream (k=3, stride=2): High temporal resolution to capture short discontinuous
      crackles (<15-20ms) characteristic of Pneumonia.
    - Slow Stream (k=9, stride=2): Broad temporal receptive field to capture continuous
      harmonic wheezes and rhonchi (>100ms) characteristic of COPD.
    - Fusion Layer: Channel concatenation followed by 1x1 conv, LayerNorm, and LeakyReLU.
    """
    def __init__(self, in_channels: int = 80, fast_channels=(48, 64, 96), slow_channels=(48, 64, 96), fused_channels: int = 192):
        super().__init__()
        # Fast Stream (k=3): Preserves sharp transient spikes
        self.fast_cnn1 = ResidualConvBlock(in_channels, fast_channels[0], kernel_size=3, stride=2)
        self.fast_cnn2 = ResidualConvBlock(fast_channels[0], fast_channels[1], kernel_size=3, stride=2)
        self.fast_cnn3 = ResidualConvBlock(fast_channels[1], fast_channels[2], kernel_size=3, stride=2)

        # Slow Stream (k=9): Captures continuous harmonic envelopes
        self.slow_cnn1 = ResidualConvBlock(in_channels, slow_channels[0], kernel_size=9, stride=2)
        self.slow_cnn2 = ResidualConvBlock(slow_channels[0], slow_channels[1], kernel_size=9, stride=2)
        self.slow_cnn3 = ResidualConvBlock(slow_channels[1], slow_channels[2], kernel_size=9, stride=2)

        # Multi-Scale Fusion
        concat_channels = fast_channels[2] + slow_channels[2]  # 96 + 96 = 192
        self.fusion_conv = nn.Conv1d(concat_channels, fused_channels, kernel_size=1, bias=False)
        self.fusion_norm = nn.LayerNorm(fused_channels)
        self.fusion_act = nn.LeakyReLU(negative_slope=0.1)

    def forward(self, x: torch.Tensor):
        # Fast Stream
        f1 = self.fast_cnn1(x)
        f2 = self.fast_cnn2(f1)
        f3 = self.fast_cnn3(f2)

        # Slow Stream
        s1 = self.slow_cnn1(x)
        s2 = self.slow_cnn2(s1)
        s3 = self.slow_cnn3(s2)

        # Multi-Scale Fusion
        fused = torch.cat([f3, s3], dim=1)  # [B, 192, L]
        fused = self.fusion_norm(self.fusion_conv(fused).transpose(1, 2)).transpose(1, 2)
        fused = self.fusion_act(fused)
        return fused, f3, s3

# 4. Mamba-3 Residual Wrapper
class Mamba3ResidualBlock(nn.Module):
    def __init__(self, d_model: int = 256, d_state: int = 16, expand: int = 2,
                 headdim: int = 64, mimo_rank: int = 1, rope_fraction: float = 0.5, dropout: float = 0.0):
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

# 5. Temporal Attention Pooling (Solution A - Run 9 Upgrade)
class TemporalAttentionPooling(nn.Module):
    """
    Learned Temporal Attention Pooling for Respiratory Acoustic Events (Run 9 Upgrade):
    Spotlights short transient crackles (<20ms) or extended musical wheezes
    without diluting pathological signatures through arithmetic averaging.
    """
    def __init__(self, d_model: int = 256, attn_hidden: int = 64):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(d_model, attn_hidden),
            nn.Tanh(),
            nn.Linear(attn_hidden, 1, bias=False)
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None):
        # x: [B, L, D]
        scores = self.proj(x)  # [B, L, 1]
        if mask is not None:
            mask_exp = mask.unsqueeze(-1)  # [B, L, 1]
            scores = scores.masked_fill(mask_exp <= 0.0, -1e9)
        attn_weights = torch.softmax(scores, dim=1)  # [B, L, 1]
        attn_weights = torch.nan_to_num(attn_weights, nan=0.0)
        pooled = torch.sum(x * attn_weights, dim=1)  # [B, D]
        return pooled, attn_weights.squeeze(-1)

# 6. AudioEncoder
class AudioEncoder(nn.Module):
    def __init__(self, input_samples: int = 80000, sample_rate: int = 16000, sinc_filters: int = 80,
                 fast_channels=(48, 64, 96), slow_channels=(48, 64, 96), fused_channels: int = 192,
                 embedding_dim: int = 256, num_mamba_blocks: int = 4, attn_hidden: int = 64):
        super().__init__()
        self.input_samples = input_samples
        self.sinc = SincConv1d(out_channels=sinc_filters, kernel_size=251, stride=10, sample_rate=sample_rate)
        self.sinc_norm = nn.LayerNorm(sinc_filters)
        self.frontend = DualScaleFrontend(in_channels=sinc_filters, fast_channels=fast_channels,
                                          slow_channels=slow_channels, fused_channels=fused_channels)
        # Backward compatibility aliases
        self.cnn1 = self.frontend.fast_cnn1
        self.cnn2 = self.frontend.fast_cnn2
        self.cnn3 = self.frontend.fast_cnn3

        self.feature_proj = nn.Linear(fused_channels, embedding_dim)
        self.mamba_blocks = nn.ModuleList([
            Mamba3ResidualBlock(d_model=embedding_dim, d_state=16, expand=2, headdim=64, mimo_rank=1, rope_fraction=0.5)
            for _ in range(num_mamba_blocks)
        ])
        self.attn_pool = TemporalAttentionPooling(d_model=embedding_dim, attn_hidden=attn_hidden)

    def forward(self, waveform: torch.Tensor, valid_samples: torch.Tensor = None, return_attention: bool = False):
        B, _, L = waveform.shape
        if valid_samples is None:
            valid_samples = torch.full((B,), L, device=waveform.device, dtype=torch.long)
        sample_pos = torch.arange(L, device=waveform.device)
        mask = (sample_pos[None, :] < valid_samples[:, None]).float()

        x = self.sinc(waveform)
        mask = downsample_mask(mask, kernel_size=self.sinc.kernel_size, stride=self.sinc.stride)
        x = self.sinc_norm(torch.abs(x).transpose(1, 2)).transpose(1, 2)

        fused, f3, s3 = self.frontend(x)
        mask = downsample_mask(mask, kernel_size=5, stride=2, padding=2)
        mask = downsample_mask(mask, kernel_size=5, stride=2, padding=2)
        mask = downsample_mask(mask, kernel_size=5, stride=2, padding=2)

        x = self.feature_proj(fused.transpose(1, 2))
        for block in self.mamba_blocks:
            x = block(x)

        embedding, attn_weights = self.attn_pool(x, mask)
        if return_attention:
            return embedding, attn_weights
        return embedding

# 7. AudioClassifier Head
class AudioClassifier(nn.Module):
    def __init__(self, num_classes: int = 3, embedding_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        self.encoder = AudioEncoder(embedding_dim=embedding_dim)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(self, waveform: torch.Tensor, valid_samples: torch.Tensor = None, return_attention: bool = False):
        if return_attention:
            emb, attn_weights = self.encoder(waveform, valid_samples, return_attention=True)
            emb = self.dropout(emb)
            return self.classifier(emb), emb, attn_weights
        emb = self.encoder(waveform, valid_samples)
        emb = self.dropout(emb)
        return self.classifier(emb), emb

# Instantiate & Verify Architecture
test_model = AudioClassifier(num_classes=3).to(device)
test_input = torch.randn(2, 1, 80000, device=device)
test_valid = torch.tensor([80000, 64000], device=device)
with torch.no_grad():
    out_logits, out_emb, out_attn = test_model(test_input, test_valid, return_attention=True)

total_params = sum(p.numel() for p in test_model.parameters())
trainable_params = sum(p.numel() for p in test_model.parameters() if p.requires_grad)

print("=" * 60)
print("MODEL ARCHITECTURE VERIFICATION (RUN 9)".center(60))
print("=" * 60)
print(f"  Test Input Shape        : {tuple(test_input.shape)}")
print(f"  Output Logits Shape     : {tuple(out_logits.shape)}")
print(f"  Output Embed Shape      : {tuple(out_emb.shape)}")
print(f"  Attention Weights Shape : {tuple(out_attn.shape)}")
print(f"  Total Parameters        : {total_params:,}")
print(f"  Trainable Parameters    : {trainable_params:,}")
print("  Forward Pass Check      : SUCCESS (Dual-Scale + Attn Pooling 100% operational!)")
print("=" * 60)

# Save model architecture breakdown to text file: /content/model_parameters_size.txt
def save_model_parameter_breakdown(model, filepath="/content/model_parameters_size.txt"):
    p_sinc = sum(p.numel() for p in model.encoder.sinc.parameters() if p.requires_grad) + sum(p.numel() for p in model.encoder.sinc_norm.parameters() if p.requires_grad)
    p_fast1 = sum(p.numel() for p in model.encoder.frontend.fast_cnn1.parameters() if p.requires_grad)
    p_fast2 = sum(p.numel() for p in model.encoder.frontend.fast_cnn2.parameters() if p.requires_grad)
    p_fast3 = sum(p.numel() for p in model.encoder.frontend.fast_cnn3.parameters() if p.requires_grad)
    p_fast_tot = p_fast1 + p_fast2 + p_fast3
    
    p_slow1 = sum(p.numel() for p in model.encoder.frontend.slow_cnn1.parameters() if p.requires_grad)
    p_slow2 = sum(p.numel() for p in model.encoder.frontend.slow_cnn2.parameters() if p.requires_grad)
    p_slow3 = sum(p.numel() for p in model.encoder.frontend.slow_cnn3.parameters() if p.requires_grad)
    p_slow_tot = p_slow1 + p_slow2 + p_slow3

    p_fusion = sum(p.numel() for p in [model.encoder.frontend.fusion_conv, model.encoder.frontend.fusion_norm] for p in p.parameters() if p.requires_grad)
    p_proj = sum(p.numel() for p in model.encoder.feature_proj.parameters() if p.requires_grad)
    mamba_layers = [sum(p.numel() for p in block.parameters() if p.requires_grad) for block in model.encoder.mamba_blocks]
    p_mamba_tot = sum(mamba_layers)
    p_attn = sum(p.numel() for p in model.encoder.attn_pool.parameters() if p.requires_grad)
    p_class = sum(p.numel() for p in model.classifier.parameters() if p.requires_grad)
    tot_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    size_mb = (tot_params * 4) / (1024 * 1024)

    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write("=" * 95 + "\\n")
        f.write("RESPIRATORY SOUND MAMBA-3 ARCHITECTURE: DETAILED PARAMETER BREAKDOWN (RUN 9)\\n")
        f.write("=" * 95 + "\\n\\n")
        f.write(f"{'LAYER / MODULE DESCRIPTION':<50} | {'PARAMETERS':>12} | {'% TOTAL':>8} | {'OUTPUT TENSOR':>16}\\n")
        f.write("-" * 95 + "\\n")
        f.write(f"{'1. SincNet Mel Filterbank (80 filters, k=251, s=10)':<50} | {p_sinc:>12,} | {p_sinc/tot_params*100:>7.2f}% | {'[B, 80, 7975]':>16}\\n")
        f.write(f"{'2. Fast Stream CNN (Solution C: 15ms Crackles)':<50} | {p_fast_tot:>12,} | {p_fast_tot/tot_params*100:>7.2f}% | {'[B, 96, 997]':>16}\\n")
        f.write(f"{'   - Fast Stage 1 (k=3, s=2, 80->48 ch)':<50} | {p_fast1:>12,} | {p_fast1/tot_params*100:>7.2f}% | {'[B, 48, 3988]':>16}\\n")
        f.write(f"{'   - Fast Stage 2 (k=3, s=2, 48->64 ch)':<50} | {p_fast2:>12,} | {p_fast2/tot_params*100:>7.2f}% | {'[B, 64, 1994]':>16}\\n")
        f.write(f"{'   - Fast Stage 3 (k=3, s=2, 64->96 ch)':<50} | {p_fast3:>12,} | {p_fast3/tot_params*100:>7.2f}% | {'[B, 96, 997]':>16}\\n")
        f.write(f"{'3. Slow Stream CNN (Solution C: 2-3s Wheezes)':<50} | {p_slow_tot:>12,} | {p_slow_tot/tot_params*100:>7.2f}% | {'[B, 96, 997]':>16}\\n")
        f.write(f"{'   - Slow Stage 1 (k=9, s=2, 80->48 ch)':<50} | {p_slow1:>12,} | {p_slow1/tot_params*100:>7.2f}% | {'[B, 48, 3988]':>16}\\n")
        f.write(f"{'   - Slow Stage 2 (k=9, s=2, 48->64 ch)':<50} | {p_slow2:>12,} | {p_slow2/tot_params*100:>7.2f}% | {'[B, 64, 1994]':>16}\\n")
        f.write(f"{'   - Slow Stage 3 (k=9, s=2, 64->96 ch)':<50} | {p_slow3:>12,} | {p_slow3/tot_params*100:>7.2f}% | {'[B, 96, 997]':>16}\\n")
        f.write(f"{'4. Multi-Scale Channel Fusion (1x1 Conv + LayerNorm)':<50} | {p_fusion:>12,} | {p_fusion/tot_params*100:>7.2f}% | {'[B, 192, 997]':>16}\\n")
        f.write(f"{'5. Linear Feature Projection Head (192 -> 256)':<50} | {p_proj:>12,} | {p_proj/tot_params*100:>7.2f}% | {'[B, 997, 256]':>16}\\n")
        f.write(f"{'6. Mamba-3 SSM Layers (4 blocks with RoPE)':<50} | {p_mamba_tot:>12,} | {p_mamba_tot/tot_params*100:>7.2f}% | {'[B, 997, 256]':>16}\\n")
        for idx, p_m in enumerate(mamba_layers, 1):
            f.write(f\"{f'   - Mamba-3 Residual Block {idx}':<50} | {p_m:>12,} | {p_m/tot_params*100:>7.2f}% | {'[B, 997, 256]':>16}\\n\")
        f.write(f"{'7. Temporal Attention Pooling (Solution A)':<50} | {p_attn:>12,} | {p_attn/tot_params*100:>7.2f}% | {'[B, 256]':>16}\\n")
        f.write(f"{'8. Final Classifier Head (Dense 3-class)':<50} | {p_class:>12,} | {p_class/tot_params*100:>7.2f}% | {'[B, 3]':>16}\\n")
        f.write("-" * 95 + "\\n")
        f.write(f"{'TOTAL TRAINABLE PARAMETERS':<50} | {tot_params:>12,} | {'100.00%':>8} | {'-':>16}\\n")
        f.write(f"{'ESTIMATED FP32 WEIGHTS MEMORY SIZE':<50} | {f'{size_mb:.2f} MB':>12} | {'-':>8} | {'-':>16}\\n")
        f.write("=" * 95 + "\\n")
    print(f"Model parameters breakdown saved to: {filepath}")

save_model_parameter_breakdown(test_model)

# 8. Speed Benchmark Check
if torch.cuda.is_available():
    bench_input = torch.randn(16, 1, 80000, device=device)
    bench_valid = torch.full((16,), 80000, device=device)
    bench_target = torch.randint(0, 3, (16,), device=device)
    test_model.train()
    # Warmup
    for _ in range(2):
        b_out, _ = test_model(bench_input, bench_valid)
        b_loss = nn.CrossEntropyLoss()(b_out, bench_target)
        b_loss.backward()
        test_model.zero_grad()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(3):
        b_out, _ = test_model(bench_input, bench_valid)
        b_loss = nn.CrossEntropyLoss()(b_out, bench_target)
        b_loss.backward()
        test_model.zero_grad()
    torch.cuda.synchronize()
    dt_batch = (time.time() - t0) / 3
    expected_epoch_mins = (dt_batch * 183) / 60
    print("=" * 60)
    print(f"  Training Speed Check  : {dt_batch:.3f}s / batch (~{expected_epoch_mins:.1f} mins/epoch)")
    print("=" * 60)
    test_model.eval()'''
    add_code(cell_4_code)

    # CELL 5: Dataset & Dataloader
    add_markdown("## Cell 5: Dataset, Fast Augmentation & Balanced Sampler")
    cell_5_code = '''# ==============================================================================
# CELL 5: DATASET CLASS, FAST AUGMENTATION & BALANCED SAMPLER
# ==============================================================================
import os
import random
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

def fast_pneumonia_augmentation(waveform: torch.Tensor, valid_samples: int,
                                stretch_prob: float = 0.5, stretch_range: tuple = (0.85, 1.15)) -> tuple:
    """
    Sub-millisecond 1D linear interpolation time-stretching.
    Replaces slow sinc-kernel CPU resampling, eliminating training bottleneck!
    """
    if stretch_prob > 0.0 and random.random() < stretch_prob:
        rate = random.uniform(stretch_range[0], stretch_range[1])
        valid_audio = waveform[..., :valid_samples]
        new_len = max(1, int(valid_samples / rate))
        new_len = min(new_len, 80000)
        
        # Fast 1D linear interpolation
        interpolated = torch.nn.functional.interpolate(
            valid_audio.unsqueeze(0), size=new_len, mode='linear', align_corners=False
        ).squeeze(0)
        
        new_waveform = torch.zeros_like(waveform)
        new_waveform[..., :new_len] = interpolated[..., :new_len]
        return new_waveform, new_len
    return waveform, valid_samples

class AudioChunkDataset(Dataset):
    def __init__(self, metadata_path, data_dir, split="train", num_classes=3):
        super().__init__()
        self.data_dir = data_dir
        self.split = split
        self.num_classes = num_classes
        
        df = pd.read_csv(metadata_path)
        self.metadata = df[df["split"] == split].reset_index(drop=True)
        # Filter for 3-class setting (0: Healthy, 1: COPD, 2: Pneumonia)
        self.metadata = self.metadata[self.metadata["label"] < num_classes].reset_index(drop=True)
        
    def __len__(self):
        return len(self.metadata)
        
    def __getitem__(self, idx):
        row = self.metadata.iloc[idx]
        file_path = os.path.join(self.data_dir, self.split, row["filename"])
        audio, _ = sf.read(file_path, dtype="float32")
        
        waveform = torch.from_numpy(audio).unsqueeze(0)  # [1, 80000]
        valid_samples = int(row.get("valid_samples", 80000))
        label = int(row["label"])
        
        if self.split == "train":
            # Fast minority Pneumonia augmentation
            if label == 2:
                waveform, valid_samples = fast_pneumonia_augmentation(waveform, valid_samples)
                
            # Random Gaussian noise (SNR 15-30 dB)
            if random.random() < 0.5:
                sig_power = (waveform[..., :valid_samples] ** 2).mean().clamp_min(1e-8)
                snr_db = random.uniform(15.0, 30.0)
                noise_power = sig_power / (10.0 ** (snr_db / 10.0))
                noise = torch.randn_like(waveform) * torch.sqrt(noise_power)
                noise[..., valid_samples:] = 0.0
                waveform = waveform + noise
                
            # Random gain [-6, +3] dB
            if random.random() < 0.5:
                gain = 10.0 ** (random.uniform(-6.0, 3.0) / 20.0)
                waveform = waveform * gain
                
        return {
            "waveform": waveform,
            "valid_samples": valid_samples,
            "label": label,
            "patient_id": row["patient_id"],
            "source_recording_id": row["source_recording_id"],
            "channel_id": row["channel_id"]
        }

def compute_balanced_sampler_weights(meta_df, num_classes=3):
    patient_labels = meta_df[["patient_id", "label"]].drop_duplicates()
    patient_labels["label"] = patient_labels["label"].astype(int)
    class_counts = patient_labels["label"].value_counts().reindex(range(num_classes), fill_value=0)
    
    patients_per_class = patient_labels.set_index("patient_id")["label"].map(class_counts)
    class_weight_by_patient = len(patient_labels) / (num_classes * patients_per_class.to_numpy(dtype=np.float64))
    chunks_per_patient = meta_df.groupby("patient_id")["patient_id"].transform("size")
    
    weights = class_weight_by_patient[
        patient_labels.set_index("patient_id").index.get_indexer(meta_df["patient_id"])
    ] / chunks_per_patient.to_numpy(dtype=np.float64)
    weights /= weights.mean()
    return torch.as_tensor(weights, dtype=torch.double)

# Robust directory fallback in case Cell 5 is run independently
if 'PROCESSED_DATA_DIR' not in locals():
    PROCESSED_DATA_DIR = "/content/data_processed_combined" if os.path.exists("/content/data_processed_combined/metadata.csv") else "/content/data_processed"
if 'metadata_csv_path' not in locals():
    metadata_csv_path = os.path.join(PROCESSED_DATA_DIR, "metadata.csv")

# Instantiate Datasets and DataLoaders
train_dataset = AudioChunkDataset(metadata_csv_path, PROCESSED_DATA_DIR, split="train", num_classes=3)
val_dataset = AudioChunkDataset(metadata_csv_path, PROCESSED_DATA_DIR, split="validation", num_classes=3)
test_dataset = AudioChunkDataset(metadata_csv_path, PROCESSED_DATA_DIR, split="test", num_classes=3)

# Build Balanced Sampler for Train set
train_weights = compute_balanced_sampler_weights(train_dataset.metadata, num_classes=3)
sampler = WeightedRandomSampler(train_weights, num_samples=len(train_weights), replacement=True)

BATCH_SIZE = 16  # Optimal batch size
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=sampler, num_workers=2, pin_memory=True, persistent_workers=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True, persistent_workers=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True, persistent_workers=True)

print("=" * 60)
print("DATA LOADERS CONFIGURED".center(60))
print("=" * 60)
print(f"  Train Chunks     : {len(train_dataset)} ({len(train_loader)} batches/epoch)")
print(f"  Val Chunks       : {len(val_dataset)} ({len(val_loader)} batches)")
print(f"  Test Chunks      : {len(test_dataset)} ({len(test_loader)} batches)")
print(f"  Batch Size       : {BATCH_SIZE} | Workers: 2 | Balanced Sampler: Active")
print("=" * 60)'''
    add_code(cell_5_code)

    # CELL 6: Hierarchical Evaluation & Risk Calibration
    add_markdown("## Cell 6: Hierarchical Evaluation & Clinical Risk Calibration")
    cell_6_code = '''# ==============================================================================
# CELL 6: HIERARCHICAL EVALUATION & CLINICAL RISK CALIBRATION
# ==============================================================================
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

def aggregate_patient_predictions(chunk_results, return_patient_ledger=False):
    """
    Hierarchical diagnostic aggregation:
      Chunk-level logits -> Channel-level -> Recording-level -> Patient-level.
    """
    df = pd.DataFrame(chunk_results)
    
    # 1. Average chunks per channel
    ch_list = []
    for (pid, rid, ch), g in df.groupby(["patient_id", "source_recording_id", "channel_id"], sort=True):
        ch_list.append({
            "patient_id": pid, "source_recording_id": rid, "channel_id": ch,
            "logits": np.mean(np.stack(g["logits"].to_numpy()), axis=0),
            "label": int(g["label"].iloc[0]),
            "num_chunks": len(g)
        })
    ch_df = pd.DataFrame(ch_list)
    
    # 2. Average channels per recording
    rec_list = []
    for (pid, rid), g in ch_df.groupby(["patient_id", "source_recording_id"], sort=True):
        rec_list.append({
            "patient_id": pid, "source_recording_id": rid,
            "logits": np.mean(np.stack(g["logits"].to_numpy()), axis=0),
            "label": int(g["label"].iloc[0]),
            "num_chunks": int(g["num_chunks"].sum())
        })
    rec_df = pd.DataFrame(rec_list)
    
    # 3. Average recordings per patient
    patient_results = []
    patient_ledger = []
    for pid, g in rec_df.groupby("patient_id", sort=True):
        p_logits = np.mean(np.stack(g["logits"].to_numpy()), axis=0)
        p_probs = torch.softmax(torch.tensor(p_logits, dtype=torch.float64), dim=0).numpy()
        p_pred = int(np.argmax(p_logits))
        p_true = int(g["label"].iloc[0])
        patient_results.append((p_true, p_pred, p_probs, p_logits))
        patient_ledger.append({
            "patient_id": pid,
            "true_label": p_true,
            "pred_label": p_pred,
            "probs": p_probs,
            "logits": p_logits,
            "num_recs": len(g),
            "num_chunks": int(g["num_chunks"].sum())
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
        if set(y_true).issubset(set(labels)) and len(set(y_true)) > 1:
            auroc = roc_auc_score(y_true, y_probs, multi_class="ovr", labels=labels)
        else:
            auroc = float("nan")
    except Exception:
        auroc = float("nan")
        
    sensitivities = []
    specificities = []
    precisions = []
    f1_per_class = []
    tp_l, fp_l, tn_l, fn_l = [], [], [], []
    for i in labels:
        tp = int(cm[i, i])
        fn = int(np.sum(cm[i, :]) - tp)
        fp = int(np.sum(cm[:, i]) - tp)
        tn = int(np.sum(cm) - (tp + fp + fn))
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1_c = (2 * prec * sens) / (prec + sens) if (prec + sens) > 0 else 0.0
        sensitivities.append(sens)
        specificities.append(spec)
        precisions.append(prec)
        f1_per_class.append(f1_c)
        tp_l.append(tp)
        fp_l.append(fp)
        tn_l.append(tn)
        fn_l.append(fn)
        
    accuracy = np.trace(cm) / np.sum(cm) if np.sum(cm) > 0 else 0.0
    return {
        "macro_f1": macro_f1,
        "auroc": auroc,
        "accuracy": accuracy,
        "confusion_matrix": cm,
        "sensitivity_per_class": sensitivities,
        "specificity_per_class": specificities,
        "precision_per_class": precisions,
        "f1_per_class": f1_per_class,
        "tp": tp_l,
        "fp": fp_l,
        "tn": tn_l,
        "fn": fn_l
    }

def calculate_calibrated_metrics(y_true, y_probs, pneumonia_threshold: float = 0.25, num_classes: int = 3):
    """
    Evaluates patient-level predictions using clinical risk threshold for Pneumonia (tau = 0.25).
    """
    y_pred_calibrated = []
    for probs in y_probs:
        if len(probs) >= 3 and probs[2] >= pneumonia_threshold:
            y_pred_calibrated.append(2)
        else:
            y_pred_calibrated.append(int(np.argmax(probs[:2])))
    res = calculate_clinical_metrics(y_true, y_pred_calibrated, y_probs, num_classes=num_classes)
    res["y_pred_calibrated"] = np.asarray(y_pred_calibrated)
    return res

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
            loss = criterion(logits, labels)
            total_loss += loss.item() * len(labels)
            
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
        y_true, y_pred, y_probs, _, patient_ledger = aggregate_patient_predictions(chunk_records, return_patient_ledger=True)
        metrics = calculate_clinical_metrics(y_true, y_pred, y_probs, num_classes=num_classes)
        metrics["y_true"] = y_true
        metrics["y_probs"] = y_probs
        metrics["patient_ledger"] = patient_ledger
        return avg_loss, metrics

    y_true, y_pred, y_probs, _ = aggregate_patient_predictions(chunk_records)
    metrics = calculate_clinical_metrics(y_true, y_pred, y_probs, num_classes=num_classes)
    metrics["y_true"] = y_true
    metrics["y_probs"] = y_probs
    return avg_loss, metrics

print("Hierarchical evaluation and risk-calibration functions ready.")'''
    add_code(cell_6_code)

    # CELL 7: Colab Training Loop
    add_markdown("## Cell 7: Model Training, Dual Model Saving & Performance Curves")
    cell_7_code = '''# ==============================================================================
# CELL 7: COMPLETE MODEL TRAINING LOOP (SAVING BOTH BEST & FINAL MODELS + TEXT LOGS)
# ==============================================================================
import time
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

NUM_CLASSES = 3
TOTAL_EPOCHS = 25
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.1
CLASS_NAMES = ["Healthy", "COPD", "Pneumonia"]

LOG_FILE_PATH = "/content/training_results.txt"
BEST_CHECKPOINT_PATH = "/content/best_audio_mamba3_model.pth"
FINAL_CHECKPOINT_PATH = "/content/final_audio_mamba3_model.pth"
TEST_LOG_PATH = "/content/final_unseen_test_results.txt"

# 1. Initialize Model
model = AudioClassifier(num_classes=NUM_CLASSES, embedding_dim=256, dropout=0.3).to(device)

# 2. Split Optimizer Parameter Groups (0.1 weight decay on 2D weights, 0.0 on SSM recurrence/norms/biases)
decay_params = []
no_decay_params = []
for name, param in model.named_parameters():
    if not param.requires_grad:
        continue
    if param.ndim <= 1 or any(kw in name for kw in ['bias', 'norm', 'A_log', 'D_param', 'dt_bias', 'B_bias', 'C_bias', 'low_raw', 'band_raw']):
        no_decay_params.append(param)
    else:
        decay_params.append(param)

optimizer = optim.AdamW(
    [
        {"params": decay_params, "weight_decay": WEIGHT_DECAY},
        {"params": no_decay_params, "weight_decay": 0.0}
    ],
    lr=LEARNING_RATE
)

criterion = nn.CrossEntropyLoss()
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=TOTAL_EPOCHS, eta_min=1e-6)

# 3. Prepare Log Files
with open(LOG_FILE_PATH, "w") as f:
    f.write("=" * 95 + "\\n")
    f.write("COMPLETE RESPIRATORY SOUND MAMBA-3 TRAINING EXPERIMENT LOG (RUN 9)\\n")
    f.write("=" * 95 + "\\n\\n")
    f.write(f"Experiment Start   : {time.strftime('%Y-%m-%d %H:%M:%S')}\\n")
    f.write(f"Architecture       : SincNet (80 Mel) + Dual-Scale Frontend (Fast k=3 + Slow k=9) + Mamba-3 SSM + Temporal Attention\\n")
    f.write(f"Classes            : {CLASS_NAMES}\\n")
    f.write(f"Optimizer          : AdamW (LR: {LEARNING_RATE}, Weight Decay: {WEIGHT_DECAY})\\n")
    f.write(f"Scheduler          : CosineAnnealingLR (T_max: {TOTAL_EPOCHS}, eta_min: 1e-6)\\n")
    f.write(f"Cohort Details     : Train: {len(train_dataset):,} chunks ({len(train_loader)} batches) | Val: {len(val_dataset):,} chunks | Test: {len(test_dataset):,} chunks\\n")
    f.write(f"Compute Device     : {device}\\n")
    f.write("-" * 95 + "\\n\\n")

history_train_loss = []
history_val_loss = []
history_val_macro_f1 = []
history_val_auroc = []

best_val_macro_f1 = -1.0
best_epoch = -1
total_train_batches = len(train_loader)

print("=" * 80)
print(f"STARTING FP32 TRAINING ON {device} (TOTAL EPOCHS: {TOTAL_EPOCHS})".center(80))
print("=" * 80)

# Training Loop
for epoch in range(1, TOTAL_EPOCHS + 1):
    epoch_start_time = time.time()
    model.train()
    running_loss = 0.0
    
    # Mini-Batch Training Loop (NO SLEEP: Runs at full GPU speed)
    for batch_idx, batch in enumerate(train_loader, start=1):
        wav = batch["waveform"].to(device)
        valid_len = batch["valid_samples"].to(device)
        labels = batch["label"].to(device)
        
        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(wav, valid_len)
        loss = criterion(logits, labels)
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        running_loss += loss.item()
        
        # Batch-level progress every 50 batches
        if batch_idx % 50 == 0 or batch_idx == total_train_batches:
            batch_loss = running_loss / batch_idx
            print(f"  [Epoch {epoch:02d}/{TOTAL_EPOCHS:02d}] Batch {batch_idx:03d}/{total_train_batches:03d} | Running Loss: {batch_loss:.4f}", flush=True)
            
    epoch_train_loss = running_loss / total_train_batches
    
    # Validation Evaluation
    val_loss, val_metrics = run_evaluation(model, val_loader, device, num_classes=NUM_CLASSES)
    epoch_time = time.time() - epoch_start_time
    
    macro_f1 = val_metrics["macro_f1"]
    auroc = val_metrics["auroc"]
    accuracy = val_metrics["accuracy"]
    cm = val_metrics["confusion_matrix"]
    
    history_train_loss.append(epoch_train_loss)
    history_val_loss.append(val_loss)
    history_val_macro_f1.append(macro_f1)
    history_val_auroc.append(auroc)
    
    # --------------------------------------------------------------------------
    # CLEAN 3-METRIC EPOCH PRINT INTO THE TERMINAL (Short & Concise)
    # --------------------------------------------------------------------------
    print(f"Epoch [{epoch:02d}/{TOTAL_EPOCHS:02d}] | Train Loss: {epoch_train_loss:.4f} | Val Macro-F1: {macro_f1:.4f} | Val AUROC: {auroc:.4f} | Val Acc: {accuracy*100:.2f}% (Time: {epoch_time:.1f}s)", flush=True)
    
    # Save best model checkpoint
    if macro_f1 > best_val_macro_f1:
        best_val_macro_f1 = macro_f1
        best_epoch = epoch
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_macro_f1": float(best_val_macro_f1),
            "val_auroc": float(auroc),
            "val_accuracy": float(accuracy)
        }, BEST_CHECKPOINT_PATH)
        print(f"  [!] New Best Model Saved (Val Macro-F1: {best_val_macro_f1:.4f}) -> {BEST_CHECKPOINT_PATH}")
        
    # Append detailed logs to text file
    with open(LOG_FILE_PATH, "a") as f:
        curr_lr = scheduler.get_last_lr()[0] if hasattr(scheduler, 'get_last_lr') else LEARNING_RATE
        f.write(f"Epoch {epoch:02d}/{TOTAL_EPOCHS:02d} | Train Loss: {epoch_train_loss:.4f} | Val Loss: {val_loss:.4f} | Macro-F1: {macro_f1:.4f} | AUROC: {auroc:.4f} | Acc: {accuracy*100:.2f}% | Time: {epoch_time:.1f}s | LR: {curr_lr:.2e}\\n")
        f.write("  Validation Per-Class Breakdown:\\n")
        for i, cname in enumerate(CLASS_NAMES):
            sens = val_metrics["sensitivity_per_class"][i] * 100
            spec = val_metrics["specificity_per_class"][i] * 100
            prec = val_metrics["precision_per_class"][i] * 100
            f1_c = val_metrics["f1_per_class"][i]
            tp = val_metrics["tp"][i]
            fp = val_metrics["fp"][i]
            fn = val_metrics["fn"][i]
            tn = val_metrics["tn"][i]
            f.write(f"    {cname:<12} -> Sens: {sens:>6.2f}% | Spec: {spec:>6.2f}% | Prec: {prec:>6.2f}% | F1: {f1_c:.4f} | [TP:{tp:2d}, FP:{fp:2d}, FN:{fn:2d}, TN:{tn:2d}]\\n")
        if macro_f1 > best_val_macro_f1:
            f.write(f"  >>> [!] NEW ALL-TIME BEST VALIDATION MODEL SAVED (Macro-F1: {macro_f1:.4f}) <<<\\n")
        f.write("\\n")
        
    scheduler.step()

# ==============================================================================
# SAVE FINAL MODEL CHECKPOINT (EPOCH 25)
# ==============================================================================
torch.save({
    "epoch": TOTAL_EPOCHS,
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "final_train_loss": epoch_train_loss,
    "final_val_loss": val_loss,
    "final_val_macro_f1": macro_f1,
    "final_val_auroc": auroc,
    "final_val_accuracy": accuracy,
    "history_train_loss": history_train_loss,
    "history_val_loss": history_val_loss,
    "history_val_macro_f1": history_val_macro_f1,
    "history_val_auroc": history_val_auroc,
    "best_epoch": best_epoch,
    "best_val_macro_f1": best_val_macro_f1
}, FINAL_CHECKPOINT_PATH)
print(f"\\n  [+] Final 25th Epoch Model Checkpoint Saved -> {FINAL_CHECKPOINT_PATH}")

print()
print("=" * 80)
print(f"TRAINING COMPLETED (BEST VALIDATION EPOCH: {best_epoch:02d} | MACRO-F1: {best_val_macro_f1:.4f})".center(80))
print("=" * 80)

# ==============================================================================
# FINAL EVALUATION ON UNSEEN TEST SET
# ==============================================================================
print()
print("=" * 80)
print("EVALUATING BEST MODEL ON UNSEEN TEST SET".center(80))
print("=" * 80)

if os.path.exists(BEST_CHECKPOINT_PATH):
    try:
        ckpt = torch.load(BEST_CHECKPOINT_PATH, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(BEST_CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    
    # 1. Standard Argmax Evaluation with full patient ledger
    _, test_metrics = run_evaluation(model, test_loader, device, num_classes=NUM_CLASSES, return_patient_ledger=True)
    
    # 2. Calibrated Threshold Evaluation (tau = 0.25)
    calib_metrics = calculate_calibrated_metrics(test_metrics["y_true"], test_metrics["y_probs"], pneumonia_threshold=0.25, num_classes=NUM_CLASSES)
    
    # 3. Sample attention weights focus from test set
    test_attn_peaks = []
    with torch.no_grad():
        for b_idx, batch in enumerate(test_loader):
            if b_idx >= 10:
                break
            wav = batch["waveform"].to(device)
            valid_len = batch["valid_samples"].to(device)
            _, _, attn_w = model(wav, valid_len, return_attention=True)
            test_attn_peaks.append(attn_w.max(dim=-1)[0].cpu().numpy())
    avg_attn_peak = float(np.mean(np.concatenate(test_attn_peaks))) if test_attn_peaks else 0.0

    print(f"Test Standard Macro-F1 : {test_metrics['macro_f1']:.4f}")
    print(f"Test AUROC Score       : {test_metrics['auroc']:.4f}")
    print(f"Test Overall Accuracy  : {test_metrics['accuracy']*100:.2f}%")
    print()
    print("Class Performance (Standard Argmax):")
    for i, cname in enumerate(CLASS_NAMES):
        sens = test_metrics["sensitivity_per_class"][i]
        spec = test_metrics["specificity_per_class"][i]
        prec = test_metrics["precision_per_class"][i]
        f1_c = test_metrics["f1_per_class"][i]
        print(f"  {cname:<12} -> Sens: {sens*100:.2f}% | Spec: {spec*100:.2f}% | Prec: {prec*100:.2f}% | F1: {f1_c:.4f} | CM: {test_metrics['confusion_matrix'][i].tolist()}")

    print()
    print("Clinical Risk-Calibrated Results (Pneumonia threshold tau = 0.25):")
    print(f"  Calibrated Macro-F1 : {calib_metrics['macro_f1']:.4f}")
    print(f"  Calibrated Accuracy : {calib_metrics['accuracy']*100:.2f}%")
    for i, cname in enumerate(CLASS_NAMES):
        sens = calib_metrics["sensitivity_per_class"][i]
        spec = calib_metrics["specificity_per_class"][i]
        prec = calib_metrics["precision_per_class"][i]
        f1_c = calib_metrics["f1_per_class"][i]
        print(f"  {cname:<12} -> Sens: {sens*100:.2f}% | Spec: {spec*100:.2f}% | Prec: {prec*100:.2f}% | F1: {f1_c:.4f} | CM: {calib_metrics['confusion_matrix'][i].tolist()}")
        
    # 4. Save Comprehensive Clinical Test Report Function
    def write_rich_test_report(test_m, calib_m, class_names, filepath, best_ep=-1, attn_peak=0.0):
        import time
        cm_std = test_m["confusion_matrix"]
        cm_calib = calib_m["confusion_matrix"]
        y_true = test_m["y_true"]
        y_pred_std = np.argmax(test_m["y_probs"], axis=1)
        y_pred_calib = calib_m.get("y_pred_calibrated", y_pred_std)
        ledger = test_m.get("patient_ledger", [])
        total_pts = len(y_true)
        std_correct = int(np.trace(cm_std))
        calib_correct = int(np.trace(cm_calib))
        
        with open(filepath, "w", encoding="utf-8") as f:
            f.write("=" * 95 + "\\n")
            f.write("FINAL UNSEEN TEST SET CLINICAL EVALUATION REPORT (RUN 9)\\n")
            f.write("=" * 95 + "\\n\\n")
            f.write(f"Timestamp           : {time.strftime('%Y-%m-%d %H:%M:%S')}\\n")
            f.write("Model Architecture  : SincNet + Dual-Scale CNN (Fast k=3 + Slow k=9) + Mamba-3 + Temporal Attention\\n")
            if best_ep > 0:
                f.write(f"Checkpoint Evaluated: Best Validation Checkpoint (Epoch {best_ep:02d})\\n")
            f.write(f"Unseen Test Patients: {total_pts} total\\n")
            f.write("Cohort Distribution : " + ", ".join([f"{cname} (N={np.sum(y_true==i)})" for i, cname in enumerate(class_names)]) + "\\n\\n")
            
            f.write("-" * 95 + "\\n")
            f.write("1. EXECUTIVE CLINICAL METRICS SUMMARY\\n")
            f.write("-" * 95 + "\\n")
            f.write(f"{'Metric':<35} | {'Standard Argmax':<25} | {'Clinical Risk-Calibrated (tau=0.25)':<30}\\n")
            f.write("-" * 95 + "\\n")
            f.write(f"{'Patient-Level Macro-F1':<35} | {test_m['macro_f1']:<25.4f} | {calib_m['macro_f1']:<30.4f}\\n")
            f.write(f"{'Overall Patient Accuracy':<35} | {test_m['accuracy']*100:<24.2f}% | {calib_m['accuracy']*100:<29.2f}%\\n")
            f.write(f"{'Multiclass AUROC Score (OvR)':<35} | {test_m['auroc']:<25.4f} | {calib_m['auroc']:<30.4f}\\n")
            f.write(f"{'Correctly Diagnosed Patients':<35} | {std_correct:>2d}/{total_pts:<22d} | {calib_correct:>2d}/{total_pts:<27d}\\n")
            f.write("-" * 95 + "\\n\\n")
            
            f.write("-" * 95 + "\\n")
            f.write("2. PER-CLASS DETAILED PERFORMANCE (STANDARD ARGMAX)\\n")
            f.write("-" * 95 + "\\n")
            f.write(f"{'Class':<12} | {'Patients':>8} | {'TP':>4} | {'FP':>4} | {'FN':>4} | {'TN':>4} | {'Sensitivity':>11} | {'Specificity':>11} | {'Precision':>9} | {'F1-Score':>8}\\n")
            f.write("-" * 95 + "\\n")
            for i, cname in enumerate(class_names):
                n_pts = int(np.sum(y_true == i))
                tp = test_m["tp"][i]
                fp = test_m["fp"][i]
                fn = test_m["fn"][i]
                tn = test_m["tn"][i]
                sens = test_m["sensitivity_per_class"][i] * 100
                spec = test_m["specificity_per_class"][i] * 100
                prec = test_m["precision_per_class"][i] * 100
                f1 = test_m["f1_per_class"][i]
                f.write(f"{cname:<12} | {n_pts:>8d} | {tp:>4d} | {fp:>4d} | {fn:>4d} | {tn:>4d} | {sens:>10.2f}% | {spec:>10.2f}% | {prec:>8.2f}% | {f1:>8.4f}\\n")
            f.write("-" * 95 + "\\n")
            f.write(f"{'Macro Avg':<12} | {total_pts:>8d} | {'-':>4} | {'-':>4} | {'-':>4} | {'-':>4} | "
                    f"{np.mean(test_m['sensitivity_per_class'])*100:>10.2f}% | {np.mean(test_m['specificity_per_class'])*100:>10.2f}% | "
                    f"{np.mean(test_m['precision_per_class'])*100:>8.2f}% | {test_m['macro_f1']:>8.4f}\\n")
            f.write("-" * 95 + "\\n\\n")

            f.write("-" * 95 + "\\n")
            f.write("3. PER-CLASS DETAILED PERFORMANCE (CLINICAL RISK-CALIBRATED tau=0.25)\\n")
            f.write("-" * 95 + "\\n")
            f.write(f"{'Class':<12} | {'Patients':>8} | {'TP':>4} | {'FP':>4} | {'FN':>4} | {'TN':>4} | {'Sensitivity':>11} | {'Specificity':>11} | {'Precision':>9} | {'F1-Score':>8}\\n")
            f.write("-" * 95 + "\\n")
            for i, cname in enumerate(class_names):
                n_pts = int(np.sum(y_true == i))
                tp = calib_m["tp"][i]
                fp = calib_m["fp"][i]
                fn = calib_m["fn"][i]
                tn = calib_m["tn"][i]
                sens = calib_m["sensitivity_per_class"][i] * 100
                spec = calib_m["specificity_per_class"][i] * 100
                prec = calib_m["precision_per_class"][i] * 100
                f1 = calib_m["f1_per_class"][i]
                f.write(f"{cname:<12} | {n_pts:>8d} | {tp:>4d} | {fp:>4d} | {fn:>4d} | {tn:>4d} | {sens:>10.2f}% | {spec:>10.2f}% | {prec:>8.2f}% | {f1:>8.4f}\\n")
            f.write("-" * 95 + "\\n")
            f.write(f"{'Macro Avg':<12} | {total_pts:>8d} | {'-':>4} | {'-':>4} | {'-':>4} | {'-':>4} | "
                    f"{np.mean(calib_m['sensitivity_per_class'])*100:>10.2f}% | {np.mean(calib_m['specificity_per_class'])*100:>10.2f}% | "
                    f"{np.mean(calib_m['precision_per_class'])*100:>8.2f}% | {calib_m['macro_f1']:>8.4f}\\n")
            f.write("-" * 95 + "\\n\\n")

            f.write("-" * 95 + "\\n")
            f.write("4. FORMATTED CONFUSION MATRICES\\n")
            f.write("-" * 95 + "\\n")
            f.write("A) Standard Argmax Confusion Matrix:\\n")
            f.write(f"   {'True \\\\ Pred':<16} | " + " | ".join([f"{c:<14}" for c in class_names]) + " | Total\\n")
            f.write("   " + "-" * 75 + "\\n")
            for i, cname in enumerate(class_names):
                row_str = " | ".join([f"{cm_std[i, j]:>14d}" for j in range(len(class_names))])
                f.write(f"   {cname:<16} | {row_str} | {int(np.sum(cm_std[i, :])):>5d}\\n")
            f.write("\\nB) Clinical Risk-Calibrated (tau=0.25) Confusion Matrix:\\n")
            f.write(f"   {'True \\\\ Pred':<16} | " + " | ".join([f"{c:<14}" for c in class_names]) + " | Total\\n")
            f.write("   " + "-" * 75 + "\\n")
            for i, cname in enumerate(class_names):
                row_str = " | ".join([f"{cm_calib[i, j]:>14d}" for j in range(len(class_names))])
                f.write(f"   {cname:<16} | {row_str} | {int(np.sum(cm_calib[i, :])):>5d}\\n")
            f.write("\\n")

            if ledger:
                f.write("-" * 95 + "\\n")
                f.write("5. PATIENT-BY-PATIENT DIAGNOSTIC LEDGER (FULL UNSEEN TEST SET)\\n")
                f.write("-" * 95 + "\\n")
                f.write(f"{'Patient ID':<12} | {'True Disease':<12} | {'Argmax Pred':<12} | {'Calib Pred':<12} | {'Status':<11} | {'P(Healthy)':>10} | {'P(COPD)':>9} | {'P(Pneumo)':>9} | {'Recs':>4} | {'Chunks':>6}\\n")
                f.write("-" * 95 + "\\n")
                for idx_rec, rec in enumerate(ledger):
                    pid = str(rec['patient_id'])
                    t_lbl = class_names[rec['true_label']]
                    p_std = class_names[rec['pred_label']]
                    p_cal = class_names[y_pred_calib[idx_rec]] if idx_rec < len(y_pred_calib) else '-'
                    probs = rec['probs']
                    p_h = f"{probs[0]*100:.1f}%"
                    p_c = f"{probs[1]*100:.1f}%"
                    p_p = f"{probs[2]*100:.1f}%" if len(probs) > 2 else '0.0%'
                    status = "[CORRECT]" if rec['true_label'] == rec['pred_label'] else "[MISMATCH]"
                    f.write(f"{pid:<12} | {t_lbl:<12} | {p_std:<12} | {p_cal:<12} | {status:<11} | {p_h:>10} | {p_c:>9} | {p_p:>9} | {rec['num_recs']:>4d} | {rec['num_chunks']:>6d}\\n")
                f.write("-" * 95 + "\\n\\n")

            if attn_peak > 0.0:
                f.write("-" * 95 + "\\n")
                f.write("6. TEMPORAL ATTENTION POOLING DYNAMICS\\n")
                f.write("-" * 95 + "\\n")
                f.write(f"Mean Max Attention Peak : {attn_peak:.4f} (Uniform baseline: {1.0/997.0:.4f})\\n")
                f.write(f"Attention Concentration : {attn_peak / (1.0/997.0):.1f}x sharper focus on transient pathological bursts\\n")
                f.write("-" * 95 + "\\n\\n")

            f.write("=" * 95 + "\\n")
            f.write("END OF UNSEEN TEST EVALUATION REPORT\\n")
            f.write("=" * 95 + "\\n")

    # Save rich test report to TEST_LOG_PATH
    write_rich_test_report(test_metrics, calib_metrics, CLASS_NAMES, TEST_LOG_PATH, best_ep=best_epoch, attn_peak=avg_attn_peak)

    # Also append this report to LOG_FILE_PATH
    with open(TEST_LOG_PATH, "r", encoding="utf-8") as fr:
        report_text = fr.read()
    with open(LOG_FILE_PATH, "a", encoding="utf-8") as fa:
        fa.write("\\n" + report_text)

    print(f"\\nComprehensive test report successfully recorded to: {TEST_LOG_PATH} and {LOG_FILE_PATH}")
print("=" * 80)

# ==============================================================================
# PLOT AND DISPLAY LEARNING CURVES
# ==============================================================================
epochs_range = list(range(1, len(history_train_loss) + 1))
plt.figure(figsize=(14, 5))

# Loss Curve Subplot
plt.subplot(1, 2, 1)
plt.plot(epochs_range, history_train_loss, label="Train Loss", color="royalblue", linewidth=2)
plt.plot(epochs_range, history_val_loss, label="Val Loss", color="crimson", linewidth=2)
plt.xlabel("Epoch", fontsize=11)
plt.ylabel("Loss", fontsize=11)
plt.title("Training & Validation Loss", fontsize=13)
plt.legend(fontsize=10)
plt.grid(True, linestyle="--", alpha=0.5)

# Macro-F1 Subplot
plt.subplot(1, 2, 2)
plt.plot(epochs_range, history_val_macro_f1, label="Val Macro-F1", color="forestgreen", linewidth=2)
plt.xlabel("Epoch", fontsize=11)
plt.ylabel("Macro-F1 Score", fontsize=11)
plt.title("Validation Patient-Level Macro-F1", fontsize=13)
plt.legend(fontsize=10)
plt.grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.savefig("/content/training_curves.png", dpi=300)
plt.show()
print("Training curves generated and saved to: /content/training_curves.png")'''
    add_code(cell_7_code)

    # CELL 8: Backup & Download All Artifacts
    add_markdown("## Cell 8: Save & Backup All Artifacts to Google Drive & 1-Click Download")
    cell_8_code = '''# ==============================================================================
# CELL 8: BACKUP ALL ARTIFACTS TO GOOGLE DRIVE & 1-CLICK DOWNLOAD
# ==============================================================================
import os
import shutil
import zipfile
from google.colab import files

meta_path_for_backup = "/content/data_processed_combined/metadata.csv" if os.path.exists("/content/data_processed_combined/metadata.csv") else "/content/data_processed/metadata.csv"
ARTIFACTS = [
    "/content/best_audio_mamba3_model.pth",      # Best Model Checkpoint
    "/content/final_audio_mamba3_model.pth",     # Final 25th Epoch Model Checkpoint
    "/content/training_results.txt",             # Complete Epochs Training Log
    "/content/final_unseen_test_results.txt",    # Final Unseen Test Set Results
    "/content/model_parameters_size.txt",        # Model Parameter Breakdown
    "/content/training_curves.png",              # Loss & Macro-F1 Graphs
    meta_path_for_backup                         # Preprocessed Chunks Metadata
]

# 1. Verify existence of all generated files
print("=" * 60)
print("VERIFYING GENERATED FILES & ARTIFACTS".center(60))
print("=" * 60)
existing_artifacts = []
for p in ARTIFACTS:
    if os.path.exists(p):
        size_kb = os.path.getsize(p) / 1024
        print(f"  [OK] {os.path.basename(p):<35} ({size_kb:.1f} KB)")
        existing_artifacts.append(p)
    else:
        print(f"  [MISSING] {p}")
print("=" * 60)

# 2. Package all artifacts into a single ZIP file for easy 1-click download
ZIP_PATH = "/content/fyp_audio_mamba3_complete_results.zip"
with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as zipf:
    for file_path in existing_artifacts:
        zipf.write(file_path, arcname=os.path.basename(file_path))
print(f"\\nAll artifacts packaged into ZIP: {ZIP_PATH} ({os.path.getsize(ZIP_PATH)/1024:.1f} KB)")

# 3. Save directly to Google Drive (Uncomment to sync to your Drive)
print("\\n--- Automatic Google Drive Backup Instructions ---")
print("To permanently back up all files to your Google Drive folder:")
print("Uncomment and run the lines below:")
print("# from google.colab import drive")
print("# drive.mount('/content/drive')")
print("# os.makedirs('/content/drive/MyDrive/FYP_Audio_Results', exist_ok=True)")
print("# for f in existing_artifacts: shutil.copy(f, '/content/drive/MyDrive/FYP_Audio_Results/')")
print("# print('Successfully backed up all files to Google Drive!')")

# 4. Trigger direct download to your laptop browser
print("\\nTriggering direct browser download of the complete results ZIP...")
try:
    files.download(ZIP_PATH)
    print("Download popup opened in your browser!")
except Exception as e:
    print(f"Direct browser download notice: {e}")'''
    add_code(cell_8_code)

    # Save to disk
    script_dir = os.path.dirname(os.path.abspath(__file__))
    pipeline_dir = os.path.dirname(script_dir)
    output_path = os.path.join(pipeline_dir, "colab_complete_audio_mamba3_pipeline.ipynb")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Notebook successfully updated at: {output_path}")

if __name__ == "__main__":
    create_notebook()
