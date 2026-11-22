import os
from pathlib import Path

# Base project paths
PROJECT_DIR = Path(__file__).resolve().parents[3]  # C:\0_fyp\project_fyp

# Input processed directories (Only genuine clinical stethoscopes!)
ICBHI_DIR = PROJECT_DIR / "data_processed"
KAUH_DIR = PROJECT_DIR / "audio_pipeline" / "data_processed_kauh"
BRACETS_DIR = PROJECT_DIR / "audio_pipeline" / "data_processed_bracets"

# TR is completely excluded from multi-dataset training:
# 1. TR has ZERO Pneumonia patients.
# 2. TR used a 12-sensor elastic chest vest with non-stethoscope acoustics.
# 3. TR is retained ONLY as an optional external test benchmark if needed.
TR_DIR = PROJECT_DIR / "audio_pipeline" / "data_processed_tr"

# Unified output directory
COMBINED_DIR = PROJECT_DIR / "audio_pipeline" / "data_processed_combined"

# Multi-dataset combination policy:
# - ICBHI: All classes [0, 1, 2, 3]
# - KAUH: All classes [0, 1, 2, 3]
# - BRACETS: [0, 2] -> Specifically pool Healthy (0) and Pneumonia/Infection (2)
#   to fix the two critical clinical deficits without further inflating the COPD class.
# - TR: EXCLUDED (0 chunks)
DATASET_INCLUSION_POLICY = {
    "ICBHI": [0, 1, 2, 3],
    "KAUH": [0, 1, 2, 3],
    "BRACETS": [0, 2]  # Healthy + Pneumonia
}
