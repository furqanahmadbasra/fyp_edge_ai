import os
import glob
import pandas as pd
import numpy as np
from pathlib import Path

from config import AUDIO_DIR, LABEL_FILE, DIAGNOSIS_MAP, RANDOM_SEED

def load_and_map_tr_metadata():
    """
    Loads Labels.xlsx and maps TR patients into standardized classes:
      - COPD0 -> Healthy (Label 0)
      - COPD1..4 -> COPD (Label 1)
    
    Associates each patient with their corresponding audio files (L1..L12 recordings).
    """
    if not os.path.exists(LABEL_FILE):
        raise FileNotFoundError(f"TR Labels file not found: {LABEL_FILE}")
        
    df_labels = pd.read_excel(LABEL_FILE)
    df_labels.columns = [c.strip() for c in df_labels.columns]
    
    patient_records = []
    for _, row in df_labels.iterrows():
        raw_pid = str(row["Patient ID"]).strip()
        raw_diag = str(row["Diagnosis"]).strip().upper()
        
        if raw_diag not in DIAGNOSIS_MAP:
            continue
            
        label = DIAGNOSIS_MAP[raw_diag]
        condition = "Healthy" if label == 0 else "COPD"
        
        # Discover all auscultation recordings for this patient
        pattern = os.path.join(AUDIO_DIR, f"{raw_pid}_*.wav")
        matching_files = glob.glob(pattern)
        
        if not matching_files:
            continue
            
        patient_records.append({
            "patient_id": f"TR_{raw_pid}",
            "raw_patient_id": raw_pid,
            "raw_diagnosis": raw_diag,
            "diagnosis": condition,
            "label": label,
            "num_recordings": len(matching_files),
            "audio_files": matching_files
        })
        
    df = pd.DataFrame(patient_records)
    return df

def split_tr_patients(patient_df):
    """
    Performs strict patient-level stratified splitting (70% Train, 15% Val, 15% Test)
    with fixed random seed to ensure ZERO data leakage.
    """
    rng = np.random.RandomState(RANDOM_SEED)
    patient_df = patient_df.copy()
    patient_df["split"] = "train"
    
    for label, group in patient_df.groupby("label"):
        pts = list(group["patient_id"].values)
        rng.shuffle(pts)
        n_pts = len(pts)
        
        if n_pts <= 6:
            # Healthy controls (6 patients): 4 Train, 1 Validation, 1 Test
            n_val = 1
            n_test = 1
        else:
            n_val = max(1, int(round(0.15 * n_pts)))
            n_test = max(1, int(round(0.15 * n_pts)))
            
        val_pts = pts[:n_val]
        test_pts = pts[n_val:n_val + n_test]
        train_pts = pts[n_val + n_test:]
        
        patient_df.loc[patient_df["patient_id"].isin(val_pts), "split"] = "validation"
        patient_df.loc[patient_df["patient_id"].isin(test_pts), "split"] = "test"
        patient_df.loc[patient_df["patient_id"].isin(train_pts), "split"] = "train"
        
    return patient_df.set_index("patient_id")
