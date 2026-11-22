import os
import shutil
import pandas as pd
from pathlib import Path

from config import ICBHI_DIR, KAUH_DIR, BRACETS_DIR, COMBINED_DIR, DATASET_INCLUSION_POLICY

def build_combined_respiratory_dataset(copy_audio=True, prune_unselected=True):
    """
    Builds a unified multi-dataset respiratory audio database:
      1. Pools genuine clinical stethoscope recordings ONLY (ICBHI, KAUH, BRACETS).
      2. Completely EXCLUDES Dataset 3 (TR) to prevent non-stethoscope sensor artifacts
         and severe COPD class skew.
      3. Injects BRACETS Healthy (0) and Pneumonia (2) to solve the critical deficits.
      4. Maintains zero-leakage patient-level splits across all source datasets.
      5. Generates unified metadata.csv and synchronizes standardized chunks into train/val/test splits.
    """
    print("=" * 75)
    print("BUILDING UNIFIED MULTI-DATASET RESPIRATORY DATABASE".center(75))
    print("=" * 75)
    
    os.makedirs(COMBINED_DIR, exist_ok=True)
    for sp in ["train", "validation", "test"]:
        os.makedirs(COMBINED_DIR / sp, exist_ok=True)
        
    # Only genuine clinical stethoscope datasets (TR is completely excluded)
    datasets = [
        ("ICBHI", ICBHI_DIR),
        ("KAUH", KAUH_DIR),
        ("BRACETS", BRACETS_DIR)
    ]
    
    combined_records = []
    
    for name, base_path in datasets:
        meta_path = base_path / "metadata.csv"
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing metadata for {name}: {meta_path}")
            
        df = pd.read_csv(meta_path)
        allowed_labels = DATASET_INCLUSION_POLICY.get(name, [0, 1, 2, 3])
        filtered = df[df["label"].isin(allowed_labels)].copy()
        filtered["source_dataset"] = name
        
        print(f"[{name:<8}] Loaded {len(df):5,d} total chunks -> Retained {len(filtered):5,d} chunks (Labels: {allowed_labels})")
        
        if copy_audio:
            synced_count = 0
            for _, row in filtered.iterrows():
                src_split = row["split"]
                filename = row["filename"]
                src_file = base_path / src_split / filename
                dst_file = COMBINED_DIR / src_split / filename
                
                # Copy / sync if not present or source modified
                if not dst_file.exists() or src_file.stat().st_mtime > dst_file.stat().st_mtime:
                    shutil.copy2(src_file, dst_file)
                    synced_count += 1
            if synced_count > 0:
                print(f"  -> Synchronized {synced_count:,d} updated audio chunks to {COMBINED_DIR.name}")
                    
        combined_records.append(filtered)
        
    combined_df = pd.concat(combined_records, ignore_index=True)
    out_meta_path = COMBINED_DIR / "metadata.csv"
    combined_df.to_csv(out_meta_path, index=False)
    
    # Prune unselected or stale audio files from previous builds (e.g. TR files)
    if prune_unselected:
        retained_files = set(combined_df["filename"].values)
        deleted_count = 0
        for sp in ["train", "validation", "test"]:
            split_dir = COMBINED_DIR / sp
            if split_dir.exists():
                for f in split_dir.glob("*.wav"):
                    if f.name not in retained_files:
                        f.unlink()
                        deleted_count += 1
        if deleted_count > 0:
            print(f"  -> Pruned {deleted_count:,d} unselected/stale chunks from {COMBINED_DIR.name}")
            
    print("\n" + "=" * 75)
    print("UNIFIED DATASET SUMMARY".center(75))
    print("=" * 75)
    print(f"Total Combined Chunks : {len(combined_df):,}")
    print(f"  Train Chunks        : {len(combined_df[combined_df['split']=='train']):,}")
    print(f"  Validation Chunks   : {len(combined_df[combined_df['split']=='validation']):,}")
    print(f"  Test Chunks         : {len(combined_df[combined_df['split']=='test']):,}")
    print("\nChunks by Class Label:")
    class_names = {0: "Healthy", 1: "COPD", 2: "Pneumonia", 3: "Other"}
    for lbl, count in combined_df["label"].value_counts().sort_index().items():
        print(f"  Label {lbl} ({class_names.get(lbl, 'Unknown'):<9}): {count:6,d} chunks")
        
    print("\nChunks by Split and Label:")
    crosstab_split = pd.crosstab(combined_df["split"], combined_df["label"].map(class_names))
    print(crosstab_split)
    
    print("\nClass Breakdown by Source Dataset:")
    breakdown = pd.crosstab(combined_df["source_dataset"], combined_df["label"].map(class_names))
    print(breakdown)
    print("=" * 75)
    print(f"Combined metadata saved to: {out_meta_path}")
    print("=" * 75)
    return combined_df

if __name__ == "__main__":
    build_combined_respiratory_dataset(copy_audio=True, prune_unselected=True)
