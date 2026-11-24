import os
from pathlib import Path

# Paths configuration
PROJECT_DIR = Path(__file__).resolve().parents[3]  # C:\0_fyp\project_fyp
RAW_DATA_DIR = PROJECT_DIR / "data_set" / "RespiratoryDatabase_COPD_3" / "RespiratoryDatabase_COPD_3"
AUDIO_DIR = RAW_DATA_DIR / "RespiratoryDatabase_COPD_3"
LABEL_FILE = RAW_DATA_DIR / "Labels.xlsx"

PROCESSED_DATA_DIR = PROJECT_DIR / "audio_pipeline" / "data_processed_tr"

# Audio parameters (Standardized to match ICBHI model input contract)
TARGET_SR = 16000
CHUNK_DURATION = 5.0  # seconds
CHUNK_SAMPLES = int(TARGET_SR * CHUNK_DURATION)  # 80,000 samples
MIN_CHUNK_SAMPLES = 16000  # Discard residual chunks shorter than 1.0 second
HIGHPASS_CUTOFF_HZ = 100.0  # 100 Hz Butterworth filter to remove friction and low rumble

# Diagnosis Label Mapping:
# COPD0 -> Healthy Controls (Label 0)
# COPD1, COPD2, COPD3, COPD4 -> COPD Patients across GOLD stages 1-4 (Label 1)
DIAGNOSIS_MAP = {
    "COPD0": 0,  # Healthy Control
    "COPD1": 1,  # Mild COPD (GOLD 1)
    "COPD2": 1,  # Moderate COPD (GOLD 2)
    "COPD3": 1,  # Severe COPD (GOLD 3)
    "COPD4": 1   # Very Severe COPD (GOLD 4)
}

# Patient split ratios (Fixed seed 42, Zero-Leakage Patient-Level Stratification)
SPLIT_RATIOS = {
    "train": 0.70,
    "validation": 0.15,
    "test": 0.15
}
RANDOM_SEED = 42
