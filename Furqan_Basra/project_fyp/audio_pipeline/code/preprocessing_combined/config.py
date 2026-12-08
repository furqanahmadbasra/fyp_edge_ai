import os
from pathlib import Path

# Base project paths
PROJECT_DIR = Path(__file__).resolve().parents[3]  # C:\0_fyp\project_fyp

# Input processed directories (Only genuine clinical stethoscopes @ clean 4,000 Hz!)
ICBHI_DIR = PROJECT_DIR / "audio_pipeline" / "data_processed_4khz"
KAUH_DIR = PROJECT_DIR / "audio_pipeline" / "data_processed_kauh_4khz"
BRACETS_DIR = PROJECT_DIR / "audio_pipeline" / "data_processed_bracets_4khz"

# TR is completely excluded from multi-dataset training:
# 1. TR has ZERO Pneumonia patients.
# 2. TR used a 12-sensor elastic chest vest with non-stethoscope acoustics.
# 3. TR is retained ONLY as an optional external test benchmark if needed.
TR_DIR = PROJECT_DIR / "audio_pipeline" / "data_processed_tr"

# Unified clean 4 kHz output directory & zip archive
COMBINED_DIR = PROJECT_DIR / "audio_pipeline" / "data_processed_combined_4khz"
COMBINED_ZIP_PATH = PROJECT_DIR / "audio_pipeline" / "data_processed_combined_4khz_clean.zip"

# Multi-dataset combination policy (1_2_4 clean contract):
# - ICBHI: All classes [0, 1, 2, 3]
# - KAUH: All classes [0, 1, 2, 3]
# - BRACETS: All classes [0, 1, 2, 3] (including COPD=1 to prevent hospital-class shortcuts)
# - TR: EXCLUDED (0 chunks)
DATASET_INCLUSION_POLICY = {
    "ICBHI": [0, 1, 2, 3],
    "KAUH": [0, 1, 2, 3],
    "BRACETS": [0, 1, 2, 3]
}
