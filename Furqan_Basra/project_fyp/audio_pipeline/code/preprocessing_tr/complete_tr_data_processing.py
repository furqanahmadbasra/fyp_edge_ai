import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import librosa
import soundfile as sf

# Ensure script directory is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import PROCESSED_DATA_DIR, TARGET_SR
from metadata_processor import load_and_map_tr_metadata, split_tr_patients
from audio_processor import clean_and_resample, chunk_audio_continuous, pad_chunk, rms_normalize

def generate_tr_dataset():
    """
    Master orchestration script for TR (COPD / Healthy) auscultation dataset:
      1. Loads patient metadata from Labels.xlsx and maps COPD0 -> Healthy (0), COPD1..4 -> COPD (1).
      2. Performs patient-stratified train/val/test splitting with zero data leakage.
      3. For each of the 12 recording locations (L1..L6, R1..R6) per patient:
         a. Resamples audio from 4,000 Hz to 16,000 Hz.
         b. Slices continuous waveforms into 5.0-second chunks (80,000 samples).
         c. Applies zero-padding and RMS energy normalization.
         d. Writes chunk .wav files to train/, validation/, and test/ folders.
      4. Exports standardized metadata.csv matching the ICBHI model input contract.
    """
    print("=" * 70)
    print("STARTING TR COPD DATASET AUDIO PREPROCESSING PIPELINE".center(70))
    print("=" * 70)
    
    # 1. Metadata loading & patient-level splitting
    patient_df = load_and_map_tr_metadata()
    split_lookup = split_tr_patients(patient_df)
    
    # Summary of patients per split
    print(f"Total Unique Patients: {len(split_lookup)}")
    for sp in ["train", "validation", "test"]:
        sp_pts = split_lookup[split_lookup["split"] == sp]
        diag_counts = sp_pts["diagnosis"].value_counts().to_dict()
        print(f"  [{sp.capitalize()}] Patients: {len(sp_pts)} -> {diag_counts}")
        os.makedirs(PROCESSED_DATA_DIR / sp, exist_ok=True)
        
    # 2. Process audio files
    metadata_records = []
    total_patients = len(split_lookup)
    processed_files = 0
    total_files = int(split_lookup["num_recordings"].sum())
    
    print(f"\nProcessing {total_files} audio files across {total_patients} patients...")
    for patient_id, row in split_lookup.iterrows():
        raw_pid = row["raw_patient_id"]
        target_label = int(row["label"])
        dataset_split = row["split"]
        audio_files = row["audio_files"]
        
        for file_path in audio_files:
            file_name = Path(file_path).name
            source_recording_id = Path(file_path).stem  # e.g., H002_L1
            # Extract location tag (e.g. L1, R2)
            parts = source_recording_id.split("_")
            recording_id = parts[1] if len(parts) > 1 else "chest"
            
            # Load audio (TR is 4,000 Hz mono)
            audio_data, orig_sr = librosa.load(file_path, sr=None, mono=True)
            
            # Clean (DC offset, 100 Hz highpass filter) & resample to 16,000 Hz
            clean_audio = clean_and_resample(audio_data, orig_sr)
            
            # Chunk into 5-second windows (80,000 samples)
            chunks = chunk_audio_continuous(clean_audio)
            
            for chunk_idx, chunk_info in enumerate(chunks):
                raw_chunk = chunk_info["audio"]
                padded_chunk, valid_samples = pad_chunk(raw_chunk)
                normalized_chunk = rms_normalize(padded_chunk, valid_samples)
                
                # Quality assertions
                assert normalized_chunk.shape == (80000,), f"Shape error: {normalized_chunk.shape}"
                assert np.isfinite(normalized_chunk).all(), "Found non-finite values in normalized audio"
                
                # Output filename matching ICBHI convention
                out_filename = f"{patient_id}_{recording_id}_ch0_chunk{chunk_idx:03d}.wav"
                out_path = PROCESSED_DATA_DIR / dataset_split / out_filename
                
                sf.write(out_path, normalized_chunk, TARGET_SR, subtype="FLOAT")
                
                metadata_records.append({
                    "filename": out_filename,
                    "patient_id": patient_id,
                    "recording_id": recording_id,
                    "source_recording_id": source_recording_id,
                    "channel_id": "ch0",
                    "label": target_label,
                    "split": dataset_split,
                    "chunk_id": chunk_idx,
                    "valid_samples": valid_samples
                })
                
            processed_files += 1
            if processed_files % 50 == 0 or processed_files == total_files:
                print(f"  Processed {processed_files}/{total_files} files ({len(metadata_records)} chunks generated)...")
                
    # 3. Export metadata
    if not metadata_records:
        raise RuntimeError("Preprocessing produced zero chunks!")
        
    meta_df = pd.DataFrame(metadata_records)
    meta_csv_path = PROCESSED_DATA_DIR / "metadata.csv"
    meta_df.to_csv(meta_csv_path, index=False)
    
    print("=" * 70)
    print("TR DATASET PREPROCESSING COMPLETED SUCCESSFULLY".center(70))
    print("=" * 70)
    print(f"  Total Chunks Generated : {len(meta_df):,}")
    print(f"  Train Chunks           : {len(meta_df[meta_df['split']=='train']):,}")
    print(f"  Validation Chunks      : {len(meta_df[meta_df['split']=='validation']):,}")
    print(f"  Test Chunks            : {len(meta_df[meta_df['split']=='test']):,}")
    print(f"  Chunks by Class Label  : {dict(meta_df['label'].value_counts())}")
    print(f"  Metadata Saved To      : {meta_csv_path}")
    print("=" * 70)

if __name__ == "__main__":
    generate_tr_dataset()
