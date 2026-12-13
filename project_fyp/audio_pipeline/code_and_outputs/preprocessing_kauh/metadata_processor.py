import os
import re
import glob
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split

from config import AUDIO_DIR, FILTER_MODE_PREFIX, DIAGNOSIS_MAP, RANDOM_SEED, EXCLUDED_PATIENTS

def load_and_map_kauh_metadata():
    """
    Scans the KAUH Audio Files folder, filters for the primary 'EP' stethoscope files,
    parses patient IDs, diagnoses, and acoustic metadata from filenames.
    
    Returns:
        pd.DataFrame containing indexed patient records and numeric class labels.
    """
    pattern = os.path.join(AUDIO_DIR, f"{FILTER_MODE_PREFIX}*.wav")
    wav_files = glob.glob(pattern)
    if not wav_files:
        raise FileNotFoundError(f"No {FILTER_MODE_PREFIX} files found in {AUDIO_DIR}")
        
    records = []
    for file_path in wav_files:
        filename = os.path.basename(file_path)
        # Regex format: EP<pid>_<diagnosis>,<sound_type>,<location>,<age>,<gender>.wav
        # Example: EP100_N,N,P R M,70,F.wav
        match = re.match(r"^EP(\d+)_(.*?),(.*)\.wav$", filename, re.IGNORECASE)
        if not match:
            continue
            
        raw_pid, raw_diag, rest = match.groups()
        patient_id = f"KAUH_{int(raw_pid):03d}"
        if patient_id in EXCLUDED_PATIENTS:
            continue

        # Clean diagnosis string (handle comorbid Heart Failure before COPD)
        diag_clean = raw_diag.strip().lower()
        if "heart failure" in diag_clean or "hf" in diag_clean:
            label = 3
            condition = "Others"
        elif diag_clean == "n":
            label = 0
            condition = "Healthy"
        elif "copd" in diag_clean:
            label = 1
            condition = "COPD"
        elif "pneumonia" in diag_clean:
            label = 2
            condition = "Pneumonia"
        else:
            label = 3
            condition = "Others"
            
        records.append({
            "patient_id": patient_id,
            "raw_filename": filename,
            "file_path": file_path,
            "raw_diagnosis": raw_diag.strip(),
            "diagnosis": condition,
            "label": label
        })
        
    df = pd.DataFrame(records).drop_duplicates(subset=["patient_id"]).reset_index(drop=True)
    return df

def split_kauh_patients(patient_df):
    """
    Splits unique KAUH patients into Train (70%), Validation (15%), and Test (15%)
    using patient-level stratification to ensure ZERO patient leakage.
    """
    rng = np.random.RandomState(RANDOM_SEED)
    patient_df = patient_df.copy()
    patient_df["split"] = "train"
    
    # Stratify by label so all classes have balanced presence across splits
    for label, group in patient_df.groupby("label"):
        pts = list(group["patient_id"].values)
        rng.shuffle(pts)
        n_pts = len(pts)
        
        if n_pts == 1:
            # Single patient assigned to train
            patient_df.loc[patient_df["patient_id"].isin(pts), "split"] = "train"
        elif n_pts <= 5:
            # Minority class (e.g. Pneumonia with 5 patients): 3 train, 1 val, 1 test
            n_val = 1
            n_test = 1
            val_pts = pts[:n_val]
            test_pts = pts[n_val:n_val + n_test]
            train_pts = pts[n_val + n_test:]
            
            patient_df.loc[patient_df["patient_id"].isin(val_pts), "split"] = "validation"
            patient_df.loc[patient_df["patient_id"].isin(test_pts), "split"] = "test"
            patient_df.loc[patient_df["patient_id"].isin(train_pts), "split"] = "train"
        else:
            n_test = max(1, int(round(0.15 * n_pts)))
            n_val = max(1, int(round(0.15 * n_pts)))
            val_pts = pts[:n_val]
            test_pts = pts[n_val:n_val + n_test]
            train_pts = pts[n_val + n_test:]
            
            patient_df.loc[patient_df["patient_id"].isin(val_pts), "split"] = "validation"
            patient_df.loc[patient_df["patient_id"].isin(test_pts), "split"] = "test"
            patient_df.loc[patient_df["patient_id"].isin(train_pts), "split"] = "train"
            
    return patient_df.set_index("patient_id")
