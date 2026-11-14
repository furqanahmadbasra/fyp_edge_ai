import os
from pathlib import Path

# Paths configuration
PROJECT_DIR = Path(__file__).resolve().parents[3]  # C:\0_fyp\project_fyp
RAW_DATA_DIR = PROJECT_DIR / "data_set" / "anotherdataset_kauh"
AUDIO_DIR = RAW_DATA_DIR / "Audio Files"
ANNOTATION_FILE = RAW_DATA_DIR / "Data annotation.xlsx"

PROCESSED_DATA_DIR = PROJECT_DIR / "audio_pipeline" / "data_processed_kauh"

# Audio parameters (standardized to match ICBHI model input contract)
TARGET_SR = 16000
CHUNK_DURATION = 5.0  # seconds
CHUNK_SAMPLES = int(TARGET_SR * CHUNK_DURATION)  # 80,000 samples
MIN_CHUNK_SAMPLES = 16000  # Discard residual chunks shorter than 1.0 second
HIGHPASS_CUTOFF_HZ = 100.0  # 100 Hz Butterworth filter to remove friction and low rumble

# Stethoscope Filter Mode:
# In KAUH, each patient has BP (Bell: 20-250 Hz), DP (Diaphragm: 50-500 Hz), EP (Extended: 50-500 Hz).
# We standardize on 'EP' (Extended Mode: 112 patients x 1 file = 112 recordings)
FILTER_MODE_PREFIX = "EP"

# Diagnosis Label Mapping:
# 0: Healthy (Normal), 1: COPD, 2: Pneumonia, 3: Others (Asthma, Heart Failure, Fibrosis, etc.)
DIAGNOSIS_MAP = {
    "n": 0,
    "copd": 1,
    "pneumonia": 2
}

# Patient split ratios (Fixed seed 42, Zero-Leakage Patient-Level Stratification)
SPLIT_RATIOS = {
    "train": 0.70,
    "validation": 0.15,
    "test": 0.15
}
RANDOM_SEED = 42
