import os
import sys
import time
from pathlib import Path
import pandas as pd
import numpy as np
import soundfile as sf

# Ensure script directory is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import PROCESSED_DATA_DIR, TARGET_SR, CHUNK_SAMPLES
from metadata_processor import load_and_map_bracets_metadata, split_bracets_patients
from audio_processor import clean_and_resample, chunk_audio_continuous, pad_chunk_cyclic, rms_normalize

def generate_bracets_dataset():
    """
    Master orchestration pipeline for the BRACETS dataset:
      1. Loads patient metadata and maps clinical diagnoses to 4-class labels.
      2. Performs patient-stratified train/val/test splitting with ZERO data leakage.
      3. Resamples audio from native 4,000 Hz to standardized 16,000 Hz.
      4. Applies 100 Hz - 2,000 Hz 5th-order Butterworth Band-pass filter.
      5. Slices continuous waveforms into 5.0-second windows (80,000 samples).
      6. Applies cyclic wrap repetition for short chunks and RMS energy normalization.
      7. Writes chunk .wav files to train/, validation/, and test/ directories.
      8. Exports standardized metadata.csv and metadata_full.csv.
    """
    t_start = time.time()
    print("=" * 75)
    print("STARTING BRACETS AUDIO PREPROCESSING PIPELINE".center(75))
    print("=" * 75)
    
    # 1. Metadata loading & patient-level stratified splitting
    raw_df = load_and_map_bracets_metadata()
    split_df = split_bracets_patients(raw_df)
    
    total_recordings = len(split_df)
    total_patients = split_df["patient_id"].nunique()
    print(f"Total Unique Patients  : {total_patients}")
    print(f"Total Audio Recordings : {total_recordings}")
    print("\nPatient Distribution across Splits:")
    unique_pts = split_df[["patient_id", "diagnosis", "label", "split"]].drop_duplicates()
    for sp in ["train", "validation", "test"]:
        sp_pts = unique_pts[unique_pts["split"] == sp]
        diag_counts = sp_pts["diagnosis"].value_counts().to_dict()
        print(f"  [{sp.capitalize():<10}] Patients: {len(sp_pts):2d} -> {diag_counts}")
        os.makedirs(PROCESSED_DATA_DIR / sp, exist_ok=True)
        
    print("\nRecording Distribution across Splits:")
    for sp in ["train", "validation", "test"]:
        sp_recs = split_df[split_df["split"] == sp]
        diag_counts = sp_recs["diagnosis"].value_counts().to_dict()
        print(f"  [{sp.capitalize():<10}] Recordings: {len(sp_recs):4d} -> {diag_counts}")
        
    # 2. Process audio recordings and slice into standardized chunks
    metadata_records = []
    metadata_full_records = []
    processed_count = 0
    
    print(f"\nProcessing {total_recordings} audio files (EXTD mode with 100-2000Hz Bandpass + Cyclic Wrap)...")
    for idx, row in split_df.iterrows():
        fpath = row["file_path"]
        source_rec_id = row["source_recording_id"]  # e.g. 01_01_PBL
        patient_id = row["patient_id"]              # e.g. BRACETS_001
        target_label = int(row["label"])
        dataset_split = row["split"]
        
        # Load audio (native 4,000 Hz, mono)
        audio_data, orig_sr = sf.read(fpath, dtype="float32")
        
        # Clean (DC offset, 100-2000 Hz Butterworth bandpass filter) & resample to 16,000 Hz
        clean_audio = clean_and_resample(audio_data, orig_sr)
        
        # Chunk into fixed 5.0-second windows (80,000 samples)
        chunks = chunk_audio_continuous(clean_audio)
        
        for chunk_idx, chunk_info in enumerate(chunks):
            raw_chunk = chunk_info["audio"]
            # Cyclic wrap padding to avoid silence cliffs
            padded_chunk, valid_samples = pad_chunk_cyclic(raw_chunk)
            normalized_chunk = rms_normalize(padded_chunk, valid_samples)
            
            # Rigorous shape and numerical stability asserts
            assert normalized_chunk.shape == (CHUNK_SAMPLES,), f"Shape error: {normalized_chunk.shape}"
            assert np.isfinite(normalized_chunk).all(), "Found non-finite values in normalized audio"
            
            # Standardized chunk filename
            out_filename = f"BRACETS_{source_rec_id}_ch0_chunk{chunk_idx:03d}.wav"
            out_path = PROCESSED_DATA_DIR / dataset_split / out_filename
            
            sf.write(out_path, normalized_chunk, TARGET_SR, subtype="FLOAT")
            
            # Core standard metadata record (strictly matching ICBHI, KAUH, TR format)
            core_record = {
                "filename": out_filename,
                "patient_id": patient_id,
                "recording_id": "EXTD",
                "source_recording_id": source_rec_id,
                "channel_id": "ch0",
                "label": target_label,
                "split": dataset_split,
                "chunk_id": chunk_idx,
                "valid_samples": valid_samples
            }
            metadata_records.append(core_record)
            
            # Extended metadata record with clinical demographics
            full_record = dict(core_record)
            full_record.update({
                "chest_location": row["chest_location"],
                "acquisition_type": row["acquisition_type"],
                "diagnosis": row["diagnosis"],
                "age": row["age"],
                "gender": row["gender"],
                "place": row["place"]
            })
            metadata_full_records.append(full_record)
            
        processed_count += 1
        if processed_count % 100 == 0 or processed_count == total_recordings:
            print(f"  Processed {processed_count:4d}/{total_recordings} files ({len(metadata_records):,d} chunks generated)...")
            
    # 3. Export metadata files
    if not metadata_records:
        raise RuntimeError("Preprocessing produced zero chunks! Aborting.")
        
    meta_df = pd.DataFrame(metadata_records)
    meta_csv_path = PROCESSED_DATA_DIR / "metadata.csv"
    meta_df.to_csv(meta_csv_path, index=False)
    
    meta_full_df = pd.DataFrame(metadata_full_records)
    meta_full_csv_path = PROCESSED_DATA_DIR / "metadata_full.csv"
    meta_full_df.to_csv(meta_full_csv_path, index=False)
    
    elapsed = time.time() - t_start
    print("=" * 75)
    print("BRACETS PREPROCESSING COMPLETED SUCCESSFULLY".center(75))
    print("=" * 75)
    print(f"  Total Chunks Generated : {len(meta_df):,}")
    print(f"  Train Chunks           : {len(meta_df[meta_df['split']=='train']):,}")
    print(f"  Validation Chunks      : {len(meta_df[meta_df['split']=='validation']):,}")
    print(f"  Test Chunks            : {len(meta_df[meta_df['split']=='test']):,}")
    print("\nChunks by Class Label:")
    class_names = {0: "Healthy", 1: "COPD", 2: "Pneumonia", 3: "Others"}
    for lbl, count in meta_df["label"].value_counts().sort_index().items():
        print(f"  Label {lbl} ({class_names.get(lbl, 'Unknown'):<9}): {count:5,d} chunks")
        
    print("\nChunks by Split and Label:")
    crosstab_chunks = pd.crosstab(meta_df["split"], meta_df["label"].map(class_names))
    print(crosstab_chunks)
    
    print(f"\nElapsed Time             : {elapsed:.2f} seconds")
    print(f"Standard Metadata Saved  : {meta_csv_path}")
    print(f"Extended Metadata Saved  : {meta_full_csv_path}")
    print("=" * 75)
    return meta_df

if __name__ == "__main__":
    generate_bracets_dataset()
