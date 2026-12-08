import os
from pathlib import Path

# Paths configuration
PROJECT_DIR = Path(__file__).resolve().parents[3]  # C:\0_fyp\project_fyp
RAW_DATA_DIR = PROJECT_DIR / "data_set" / "anotherdataset_kauh"
AUDIO_DIR = RAW_DATA_DIR / "Audio Files"
ANNOTATION_FILE = RAW_DATA_DIR / "Data annotation.xlsx"

PROCESSED_DATA_DIR = PROJECT_DIR / "audio_pipeline" / "data_processed_kauh_4khz"

# Audio parameters (standardized to unified clean 4 kHz contract)
TARGET_SR = 4000
CHUNK_DURATION = 5.0  # seconds
CHUNK_SAMPLES = int(TARGET_SR * CHUNK_DURATION)  # 20,000 samples
MIN_CHUNK_SAMPLES = 4000  # Discard residual chunks shorter than 1.0 second

# Clinical Bandpass Filter (100 Hz to 1,950 Hz; strictly below 2,000 Hz Nyquist):
BANDPASS_LOW_HZ = 100.0
BANDPASS_HIGH_HZ = 1950.0

# Corrupt / comorbid patients excluded from clean KAUH dataset:
# - KAUH_005, KAUH_007: Heart Failure + COPD (wet crackles, comorbid label contamination)
# - KAUH_076: Bitwise duplicate WAV of KAUH_077 (Asthma) mislabeled as Healthy
EXCLUDED_PATIENTS = {"KAUH_005", "KAUH_007", "KAUH_076"}

# Stethoscope Filter Mode:
# Standardize on 'EP' (Extended Mode: 112 patients x 1 file = 112 recordings)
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
