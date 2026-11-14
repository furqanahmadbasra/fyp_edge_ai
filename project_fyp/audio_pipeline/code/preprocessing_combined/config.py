import os
from pathlib import Path

# Base project paths
PROJECT_DIR = Path(__file__).resolve().parents[3]  # C:\0_fyp\project_fyp

# Input processed directories
ICBHI_DIR = PROJECT_DIR / "data_processed"
KAUH_DIR = PROJECT_DIR / "audio_pipeline" / "data_processed_kauh"
TR_DIR = PROJECT_DIR / "audio_pipeline" / "data_processed_tr"

# Unified output directory
COMBINED_DIR = PROJECT_DIR / "audio_pipeline" / "data_processed_combined"

# Multi-dataset combination policy:
# - Healthy (0): Pool ICBHI + KAUH + TR (COPD0 controls) -> Solves the extreme Healthy data deficit
# - COPD (1): Pool ICBHI + KAUH -> Keeps clinical balance without exploding COPD representation
# - Pneumonia (2): Pool ICBHI + KAUH -> Maximizes scarce pneumonia clinical examples
# - Other (3): Pool ICBHI + KAUH -> Captures non-COPD/Pneumonia respiratory conditions
# - TR COPD (1): Retained in TR standalone dataset as external clinical generalization benchmark
DATASET_INCLUSION_POLICY = {
    "ICBHI": [0, 1, 2, 3],  # Include all classes
    "KAUH": [0, 1, 2, 3],   # Include all classes
    "TR": [0]               # Include Healthy controls (COPD0) only
}
