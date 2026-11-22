import os
import glob
import pandas as pd
import numpy as np
from pathlib import Path

from config import (
    RAW_DATA_DIR,
    AUDIO_DIR,
    METADATA_FILE,
    FILEPAIRS_FILE,
    FILTER_MODE,
    ACQUISITION_FILTER,
    DIAGNOSIS_MAP,
    RANDOM_SEED
)

def load_and_map_bracets_metadata():
    """
    Scans the BRACETS dataset directory for audio recordings matching FILTER_MODE (default 'EXTD'),
    merges patient clinical metadata and acquisition types, and maps diagnoses to integer classes.
    
    Returns:
        pd.DataFrame containing all indexed recording records.
    """
    if not METADATA_FILE.exists():
        raise FileNotFoundError(f"BRACETS metadata file not found at {METADATA_FILE}")
    if not FILEPAIRS_FILE.exists():
        raise FileNotFoundError(f"BRACETS FilePairs file not found at {FILEPAIRS_FILE}")
        
    # 1. Load patient metadata (demographics and clinical diagnosis)
    meta_df = pd.read_csv(METADATA_FILE)
    meta_dict = {}
    for _, row in meta_df.iterrows():
        pid_int = int(row["SubjectID"])
        meta_dict[pid_int] = {
            "age": row.get("Age", np.nan),
            "gender": str(row.get("Gender", "")).strip(),
            "raw_diagnosis": str(row.get("Diagnosis", "")).strip(),
            "place": str(row.get("Place", "")).strip()
        }
        
    # 2. Load FilePairs to map acquisition types (TbDb vs TbCS)
    fp_df = pd.read_csv(FILEPAIRS_FILE)
    acq_dict = {}
    for _, row in fp_df.iterrows():
        acq_type = str(row.get("AcquistionType", "")).strip()
        if pd.notna(row.get("AudioFilename1")):
            acq_dict[str(row["AudioFilename1"]).strip()] = acq_type
        if pd.notna(row.get("AudioFilename2")):
            acq_dict[str(row["AudioFilename2"]).strip()] = acq_type
            
    # 3. Locate all audio files matching FILTER_MODE
    search_pattern = str(AUDIO_DIR / "*" / "Sound" / FILTER_MODE / "*.wav")
    wav_files = glob.glob(search_pattern)
    if not wav_files:
        raise FileNotFoundError(f"No WAV files found matching pattern: {search_pattern}")
        
    records = []
    for fpath_str in wav_files:
        fpath = Path(fpath_str)
        fname = fpath.name  # e.g. 01_01_PBL.wav
        stem = fpath.stem   # e.g. 01_01_PBL
        parts = stem.split("_")
        
        try:
            pid_int = int(parts[0])
        except ValueError:
            continue
            
        patient_id = f"BRACETS_{pid_int:03d}"
        chest_loc = parts[2] if len(parts) >= 3 else "Unknown"
        acq_type = acq_dict.get(fname, "Unknown")
        
        # Optional filter by acquisition mode (e.g. TbDb vs TbCS)
        if ACQUISITION_FILTER is not None and acq_type != ACQUISITION_FILTER:
            continue
            
        pat_info = meta_dict.get(pid_int, {})
        raw_diag = pat_info.get("raw_diagnosis", "Unknown")
        diag_lower = raw_diag.lower()
        
        # Map diagnosis to standard 4-class architecture
        # 0: Healthy, 1: COPD, 2: Pneumonia (Infection), 3: Others (Asthma, ILD)
        label = DIAGNOSIS_MAP.get(diag_lower, None)
        if label is None:
            if "infection" in diag_lower or "pneumonia" in diag_lower:
                label = 2
            elif "copd" in diag_lower:
                label = 1
            elif "health" in diag_lower or "normal" in diag_lower:
                label = 0
            else:
                label = 3
                
        records.append({
            "patient_id": patient_id,
            "patient_num": pid_int,
            "raw_filename": fname,
            "source_recording_id": stem,
            "file_path": str(fpath.resolve()),
            "filter_mode": FILTER_MODE,
            "chest_location": chest_loc,
            "acquisition_type": acq_type,
            "raw_diagnosis": raw_diag,
            "diagnosis": "Healthy" if label == 0 else ("COPD" if label == 1 else ("Pneumonia" if label == 2 else "Others")),
            "label": label,
            "age": pat_info.get("age", np.nan),
            "gender": pat_info.get("gender", ""),
            "place": pat_info.get("place", "")
        })
        
    df = pd.DataFrame(records)
    return df

def split_bracets_patients(records_df):
    """
    Performs patient-stratified Train (70%), Validation (15%), Test (15%) splitting.
    Guarantees ZERO patient leakage: all recordings for a patient reside strictly
    within a single partition.
    
    Returns:
        pd.DataFrame with 'split' column assigned.
    """
    rng = np.random.RandomState(RANDOM_SEED)
    
    # Get unique patients with their diagnosis/label
    unique_patients = records_df[["patient_id", "patient_num", "raw_diagnosis", "label"]].drop_duplicates().reset_index(drop=True)
    
    patient_splits = {}
    
    # Stratify by diagnosis to ensure balanced class distribution
    for diag, grp in unique_patients.groupby("raw_diagnosis"):
        pts = list(grp["patient_id"].values)
        rng.shuffle(pts)
        n = len(pts)
        
        if n == 1:
            patient_splits[pts[0]] = "train"
        elif n <= 8:
            # Minority classes (e.g. Infection n=6, Healthy n=8, Asthma n=8):
            # Guarantee 1 in validation, 1 in test, remainder in train
            val_pts = pts[:1]
            test_pts = pts[1:2]
            train_pts = pts[2:]
            for p in train_pts:
                patient_splits[p] = "train"
            for p in val_pts:
                patient_splits[p] = "validation"
            for p in test_pts:
                patient_splits[p] = "test"
        else:
            # Larger classes (COPD n=32, ILD n=24):
            # Target 15% validation and 15% test
            n_test = max(1, int(round(0.15 * n)))
            n_val = max(1, int(round(0.15 * n)))
            val_pts = pts[:n_val]
            test_pts = pts[n_val:n_val + n_test]
            train_pts = pts[n_val + n_test:]
            for p in train_pts:
                patient_splits[p] = "train"
            for p in val_pts:
                patient_splits[p] = "validation"
            for p in test_pts:
                patient_splits[p] = "test"
                
    records_df = records_df.copy()
    records_df["split"] = records_df["patient_id"].map(patient_splits)
    
    # Rigorous leakage verification assertion
    train_pts = set(records_df[records_df["split"] == "train"]["patient_id"])
    val_pts = set(records_df[records_df["split"] == "validation"]["patient_id"])
    test_pts = set(records_df[records_df["split"] == "test"]["patient_id"])
    
    assert len(train_pts & val_pts) == 0, "Patient leakage detected between Train and Validation!"
    assert len(train_pts & test_pts) == 0, "Patient leakage detected between Train and Test!"
    assert len(val_pts & test_pts) == 0, "Patient leakage detected between Validation and Test!"
    
    return records_df
