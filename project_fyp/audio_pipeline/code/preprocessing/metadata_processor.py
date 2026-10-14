import pandas as pd
from sklearn.model_selection import train_test_split
from config import RAW_DATA_DIR, RANDOM_SEED, DISEASE_MAPPING

def load_and_map_labels():
    print("Executing Subtask 1: Loading and mapping labels...")
    csv_path = RAW_DATA_DIR / "patient_diagnosis.csv"
    df = pd.read_csv(csv_path, names=["patient_id", "diagnosis"])
    df["label"] = df["diagnosis"].map(DISEASE_MAPPING)
    df["patient_id"] = df["patient_id"].astype(str)
    
    if df["label"].isnull().any():
        raise ValueError("Found unknown diagnoses in the dataset that are not mapped.")
    if df["patient_id"].duplicated().any():
        duplicates = df.loc[df["patient_id"].duplicated(), "patient_id"].tolist()
        raise ValueError(f"Diagnosis file contains duplicate patient IDs: {duplicates}")
    return df

def split_patients(df):
    print("Executing Subtask 2: Patient-level splitting (70/15/15)...")
    try:
        train_df, temp_df = train_test_split(df, test_size=0.30, random_state=RANDOM_SEED, stratify=df["label"])
        val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=RANDOM_SEED, stratify=temp_df["label"])
    except ValueError as exc:
        raise ValueError(
            "Could not create the requested stratified patient splits. "
            "Review per-class patient counts instead of silently using an "
            "unstratified split."
        ) from exc

    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()
    
    train_df["split"] = "train"
    val_df["split"] = "validation"
    test_df["split"] = "test"
    
    # --- QC Check: Data Leakage Verification ---
    assert len(set(train_df.index) & set(val_df.index)) == 0, "Leakage Error: Train/Val overlap!"
    assert len(set(train_df.index) & set(test_df.index)) == 0, "Leakage Error: Train/Test overlap!"
    assert len(set(val_df.index) & set(test_df.index)) == 0, "Leakage Error: Val/Test overlap!"
    for split_name, split_df in (
        ("train", train_df), ("validation", val_df), ("test", test_df)
    ):
        missing_labels = set(df["label"].unique()) - set(split_df["label"].unique())
        if missing_labels:
            raise ValueError(
                f"{split_name} split is missing classes: {sorted(missing_labels)}"
            )
    print("QC Check Passed: Zero data leakage between patient splits.")
    
    return pd.concat([train_df, val_df, test_df]).set_index("patient_id")
