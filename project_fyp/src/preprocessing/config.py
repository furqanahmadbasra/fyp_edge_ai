import os
from pathlib import Path

# --- Configuration & Directories ---
BASE_DIR = Path(r"C:\0_fyp\project_fyp")
RAW_DATA_DIR = BASE_DIR / "data_set" / "archive" / "Respiratory_Sound_Database" / "Respiratory_Sound_Database"
PROCESSED_DATA_DIR = BASE_DIR / "data_processed"

RANDOM_SEED = 42
TARGET_SR = 16000          # 16 kHz for SincNet
CHUNK_SAMPLES = 80000      # 5 seconds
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
