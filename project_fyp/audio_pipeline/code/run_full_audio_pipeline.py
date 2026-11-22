import os
import sys
import time
from pathlib import Path

# Paths configuration
CODE_DIR = Path(__file__).resolve().parent

def run_master_pipeline():
    """
    One-click master runner to execute the full audio preprocessing pipeline:
      1. Preprocesses BRACETS (1,097 recordings -> 5,372 chunks).
      2. Preprocesses KAUH (112 recordings -> 415 chunks).
      3. Builds the unified Combined Dataset (ICBHI + KAUH + BRACETS [0, 2] -> 6,115 chunks).
    """
    t_start = time.time()
    print("=" * 75)
    print("STARTING FULL RESPIRATORY AUDIO PIPELINE EXECUTION".center(75))
    print("=" * 75)
    
    # 1. Run BRACETS Preprocessing
    print("\n>>> [1/3] Running BRACETS Preprocessing Pipeline...")
    sys.path.insert(0, str(CODE_DIR / "preprocessing_bracets"))
    from complete_bracets_data_processing import generate_bracets_dataset
    generate_bracets_dataset()
    
    # 2. Run KAUH Preprocessing
    print("\n>>> [2/3] Running KAUH Preprocessing Pipeline...")
    sys.path.insert(0, str(CODE_DIR / "preprocessing_kauh"))
    from complete_kauh_data_processing import generate_kauh_dataset
    generate_kauh_dataset()
    
    # 3. Build Unified Combined Dataset
    print("\n>>> [3/3] Building Unified Combined Database (Zero-Leakage)...")
    sys.path.insert(0, str(CODE_DIR / "preprocessing_combined"))
    from build_combined_dataset import build_combined_respiratory_dataset
    build_combined_respiratory_dataset(copy_audio=True, prune_unselected=True)
    
    elapsed = time.time() - t_start
    print("\n" + "=" * 75)
    print("ALL PIPELINES EXECUTED AND SYNCHRONIZED SUCCESSFULLY".center(75))
    print(f"Total Elapsed Time: {elapsed:.2f} seconds")
    print("=" * 75)

if __name__ == "__main__":
    run_master_pipeline()
