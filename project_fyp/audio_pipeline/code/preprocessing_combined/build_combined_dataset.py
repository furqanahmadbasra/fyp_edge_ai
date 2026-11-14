import os
import shutil
import pandas as pd
from pathlib import Path

from config import ICBHI_DIR, KAUH_DIR, TR_DIR, COMBINED_DIR, DATASET_INCLUSION_POLICY

def build_combined_respiratory_dataset(copy_audio=True):
    """
    Builds a unified multi-dataset respiratory audio database:
      1. Pools Healthy (0) from ICBHI, KAUH, and TR COPD0 controls.
      2. Pools Pneumonia (2) from ICBHI and KAUH.
      3. Pools COPD (1) from ICBHI and KAUH (preserving TR COPD as independent external benchmark).
      4. Pools Other (3) from ICBHI and KAUH.
      5. Maintains zero-leakage patient-level splits across all source datasets.
      6. Generates unified metadata.csv and copies standardized chunks into train/val/test splits.
    """
    print("=" * 75)
    print("BUILDING UNIFIED MULTI-DATASET RESPIRATORY DATABASE".center(75))
    print("=" * 75)
    
    os.makedirs(COMBINED_DIR, exist_ok=True)
    for sp in ["train", "validation", "test"]:
        os.makedirs(COMBINED_DIR / sp, exist_ok=True)
        
    datasets = [
        ("ICBHI", ICBHI_DIR),
        ("KAUH", KAUH_DIR),
        ("TR", TR_DIR)
    ]
    
    combined_records = []
    
    for name, base_path in datasets:
        meta_path = base_path / "metadata.csv"
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing metadata for {name}: {meta_path}")
            
        df = pd.read_csv(meta_path)
        allowed_labels = DATASET_INCLUSION_POLICY[name]
        filtered = df[df["label"].isin(allowed_labels)].copy()
        filtered["source_dataset"] = name
        
        print(f"[{name}] Loaded {len(df)} total chunks -> Retained {len(filtered)} chunks (Labels: {allowed_labels})")
        
        if copy_audio:
            for _, row in filtered.iterrows():
                src_split = row["split"]
                filename = row["filename"]
                src_file = base_path / src_split / filename
                dst_file = COMBINED_DIR / src_split / filename
                
                if not dst_file.exists():
                    shutil.copy2(src_file, dst_file)
                    
        combined_records.append(filtered)
        
    combined_df = pd.concat(combined_records, ignore_index=True)
    out_meta_path = COMBINED_DIR / "metadata.csv"
    combined_df.to_csv(out_meta_path, index=False)
    
    print("\n" + "=" * 75)
    print("UNIFIED DATASET SUMMARY".center(75))
    print("=" * 75)
    print(f"Total Combined Chunks : {len(combined_df):,}")
    print(f"  Train Chunks        : {len(combined_df[combined_df['split']=='train']):,}")
    print(f"  Validation Chunks   : {len(combined_df[combined_df['split']=='validation']):,}")
    print(f"  Test Chunks         : {len(combined_df[combined_df['split']=='test']):,}")
    print("\nChunks by Class Label:")
    class_names = {0: "Healthy", 1: "COPD", 2: "Pneumonia", 3: "Other"}
    for lbl, count in combined_df["label"].value_counts().items():
        print(f"  Label {lbl} ({class_names.get(lbl, 'Unknown')}): {count:,} chunks")
        
    print("\nClass Breakdown by Source Dataset:")
    breakdown = pd.crosstab(combined_df["source_dataset"], combined_df["label"].map(class_names))
    print(breakdown)
    print("=" * 75)
    print(f"Combined metadata saved to: {out_meta_path}")
    print("=" * 75)

if __name__ == "__main__":
    build_combined_respiratory_dataset()
