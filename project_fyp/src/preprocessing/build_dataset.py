import os
import glob
import pandas as pd
import numpy as np
import librosa
from sklearn.model_selection import train_test_split

# Import from our modular structure
from config import RAW_DATA_DIR, RANDOM_SEED, DISEASE_MAPPING
from audio_processor import clean_and_resample, parse_annotations, chunk_audio

def load_and_map_labels():
    print("Executing Subtask 1: Loading and mapping labels...")
    csv_path = RAW_DATA_DIR / "patient_diagnosis.csv"
    df = pd.read_csv(csv_path, names=["patient_id", "diagnosis"])
    df["label"] = df["diagnosis"].map(DISEASE_MAPPING)
    df["patient_id"] = df["patient_id"].astype(str)
    
    if df["label"].isnull().any():
        raise ValueError("Found unknown diagnoses in the dataset that are not mapped.")
    return df

def split_patients(df):
    print("Executing Subtask 2: Patient-level splitting (70/15/15)...")
    try:
        train_df, temp_df = train_test_split(df, test_size=0.30, random_state=RANDOM_SEED, stratify=df["label"])
        val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=RANDOM_SEED, stratify=temp_df["label"])
    except ValueError:
        train_df, temp_df = train_test_split(df, test_size=0.30, random_state=RANDOM_SEED)
        val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=RANDOM_SEED)

    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()
    
    train_df["split"] = "train"
    val_df["split"] = "validation"
    test_df["split"] = "test"
    
    return pd.concat([train_df, val_df, test_df]).set_index("patient_id")

def process_audio_files(split_lookup):
    print("Executing Subtasks 3, 4, 5, and 6: Processing audio and chunks...\n")
    audio_dir = RAW_DATA_DIR / "audio_and_txt_files"
    wav_files = glob.glob(os.path.join(audio_dir, "*.wav"))
    
    total_valid_chunks = 0
    
    # We will process just the first 10 files as a test run to show the pipeline working quickly
    for file_path in wav_files[:10]:
        filename = os.path.basename(file_path)
        parts = filename.replace(".wav", "").split("_")
        if len(parts) < 5:
            continue
            
        patient_id, recording_id, chest_location, acquisition_mode, equipment = parts[:5]
        if patient_id not in split_lookup.index:
            continue
            
        # --- Subtask 3: Load Audio & Separate Channels ---
        audio_data, original_sr = librosa.load(file_path, sr=None, mono=False)
        channels = []
        if acquisition_mode == "mc" and audio_data.ndim == 2:
            for i in range(audio_data.shape[0]):
                channels.append({"channel_id": f"ch{i}", "waveform": audio_data[i]})
        else:
            if audio_data.ndim == 2:
                audio_data = np.mean(audio_data, axis=0)
            channels.append({"channel_id": "ch0", "waveform": audio_data})
            
        # --- Subtask 5: Parse Annotations for this file ---
        txt_path = file_path.replace(".wav", ".txt")
        intervals = parse_annotations(txt_path)
            
        for ch in channels:
            waveform = ch["waveform"]
            ch_id = ch["channel_id"]
            
            # --- Subtask 4: DC Offset & Resample ---
            clean_waveform = clean_and_resample(waveform, original_sr)
            
            # --- Subtask 6: Annotation-Aware Chunking ---
            valid_chunks = chunk_audio(clean_waveform, intervals)
            total_valid_chunks += len(valid_chunks)
            
            print(f"[{filename} | {ch_id}] -> Generated {len(valid_chunks)} valid chunks (Silences discarded)")

            # --- FUTURE PLACEHOLDER FOR SUBTASKS 7 to 9 ---
            # Subtask 7: Padding
            # Subtask 8: Normalization
            # Subtask 9: Quality Control & Saving
            
    print(f"\nSuccessfully generated a total of {total_valid_chunks} annotation-verified chunks from the test batch.")

if __name__ == "__main__":
    patient_df = load_and_map_labels()
    patient_split_lookup = split_patients(patient_df)
    process_audio_files(patient_split_lookup)
