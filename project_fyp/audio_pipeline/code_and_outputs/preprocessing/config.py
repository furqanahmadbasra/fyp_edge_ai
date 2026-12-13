import os
from pathlib import Path

# --- Configuration & Directories ---
BASE_DIR = Path(__file__).resolve().parents[3]  # Project root (D:\0_fyp\project_fyp)
RAW_DATA_DIR = BASE_DIR / "data_set" / "archive" / "Respiratory_Sound_Database" / "Respiratory_Sound_Database"
PROCESSED_DATA_DIR = BASE_DIR / "audio_pipeline" / "data_processed_4khz"

RANDOM_SEED = 42
TARGET_SR = 4000           # Unified 4 kHz SR (99.95%+ lung sound energy < 2 kHz)
CHUNK_SAMPLES = 20000      # 5.0 seconds @ 4,000 Hz
BANDPASS_LOW_HZ = 100.0
BANDPASS_HIGH_HZ = 1950.0  # Strictly below 2,000 Hz Nyquist @ 4,000 Hz
OVERLAP_THRESHOLD = 0.30   # Minimum 30% overlap with respiratory cycle

# Label mapping definition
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
