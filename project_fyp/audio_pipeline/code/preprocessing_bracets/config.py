import os
from pathlib import Path

# Paths configuration
PROJECT_DIR = Path(__file__).resolve().parents[3]  # C:\0_fyp\project_fyp
RAW_DATA_DIR = PROJECT_DIR / "data_set" / "BRACETS"
AUDIO_DIR = RAW_DATA_DIR / "Data"
METADATA_FILE = RAW_DATA_DIR / "Metadata" / "Metadata.txt"
FILEPAIRS_FILE = RAW_DATA_DIR / "Metadata" / "FilePairs.txt"
SPLIT_TASK_FILE = RAW_DATA_DIR / "Metadata" / "Split_Task_A3_B3.txt"

PROCESSED_DATA_DIR = PROJECT_DIR / "audio_pipeline" / "data_processed_bracets_4khz"

# Audio parameters (standardized across ICBHI, KAUH, BRACETS @ 4,000 Hz)
TARGET_SR = 4000
CHUNK_DURATION = 5.0  # seconds
CHUNK_SAMPLES = int(TARGET_SR * CHUNK_DURATION)  # 20,000 samples
MIN_CHUNK_SAMPLES = 4000   # Discard residual chunks shorter than 1.0 second

# Clinical Bandpass Filter (100 Hz to 1,950 Hz; strictly below 2,000 Hz Nyquist):
# - < 100 Hz: Removes chest-wall friction, transducer displacement, and low-frequency heart sounds
# - 100 Hz - 1,950 Hz: Captures all clinical lung acoustics (vesicular breath, crackles 350-650 Hz, wheezes 400-1600 Hz)
# - > 1,950 Hz: Strictly below Nyquist @ 4,000 Hz
BANDPASS_LOW_HZ = 100.0
BANDPASS_HIGH_HZ = 1950.0

# Stethoscope Filter Mode:
# Standardized on 'EXTD' (matching KAUH 'EP' standard: 1,097 unique physical auscultations)
FILTER_MODE = "EXTD"

# Acquisition Mode Filter:
# Keep all recordings (TbDb + TbCS) so all 128 pneumonia recordings are preserved
ACQUISITION_FILTER = None

# Diagnosis Label Mapping (Unified 4-Class Architecture):
# 0: Healthy (Normal), 1: COPD, 2: Pneumonia (Infection), 3: Others (Asthma, ILD)
DIAGNOSIS_MAP = {
    "healthy": 0,
    "copd": 1,
    "infection": 2,  # Clinically confirmed Pulmonary Infection / Pneumonia
    "asthma": 3,
    "ild": 3
}

# Patient split ratios (Fixed seed 42, Zero-Leakage Patient-Level Stratification)
SPLIT_RATIOS = {
    "train": 0.70,
    "validation": 0.15,
    "test": 0.15
}
RANDOM_SEED = 42
