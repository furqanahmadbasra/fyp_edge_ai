import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import soundfile as sf

# Ensure script directory is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import PROCESSED_DATA_DIR, TARGET_SR, CHUNK_SAMPLES
from metadata_processor import load_and_map_kauh_metadata, split_kauh_patients
from audio_processor import clean_and_resample, chunk_audio_continuous, pad_chunk_cyclic, rms_normalize

def generate_kauh_dataset():
    """
    Master orchestration script for KAUH dataset:
      1. Loads patient metadata and maps diagnoses to integer classes.
      2. Performs patient-stratified train/val/test splitting with zero data leakage.
      3. Resamples audio from 4,000 Hz to 16,000 Hz and applies 100-2,000 Hz Band-pass filter.
      4. Slices continuous waveforms into 5.0-second chunks (80,000 samples).
      5. Applies cyclic wrap repetition and RMS energy normalization.
      6. Writes chunk .wav files to train/, validation/, and test/ folders.
      7. Exports standardized metadata.csv.
    """
    print("=" * 70)
    print("STARTING KAUH AUDIO PREPROCESSING PIPELINE".center(70))
    print("=" * 70)
    
    # 1. Metadata loading & patient-level splitting
    patient_df = load_and_map_kauh_metadata()
    split_lookup = split_kauh_patients(patient_df)
    
    # Summary of patients per split
    print(f"Total Unique Patients: {len(split_lookup)}")
    for sp in ["train", "validation", "test"]:
        sp_pts = split_lookup[split_lookup["split"] == sp]
        diag_counts = sp_pts["diagnosis"].value_counts().to_dict()
        print(f"  [{sp.capitalize()}] Patients: {len(sp_pts)} -> {diag_counts}")
        os.makedirs(PROCESSED_DATA_DIR / sp, exist_ok=True)
        
    # 2. Process audio files
    metadata_records = []
    processed_files = 0
    total_files = len(split_lookup)
    
    print(f"\nProcessing {total_files} primary 'EP' stethoscope audio files (@ {TARGET_SR} Hz, Zero-Pad)...")
    for patient_id, row in split_lookup.iterrows():
        file_path = row["file_path"]
        raw_filename = row["raw_filename"]
        target_label = int(row["label"])
        dataset_split = row["split"]
        source_recording_id = Path(raw_filename).stem
        
        # Load audio (KAUH is 4,000 Hz mono)
        audio_data, orig_sr = sf.read(file_path, dtype="float32")
        
        # Clean (DC offset, 100-2,000 Hz bandpass filter) & resample to 16,000 Hz
        clean_audio = clean_and_resample(audio_data, orig_sr)
        
        # Chunk into 5-second windows (80,000 samples)
        chunks = chunk_audio_continuous(clean_audio)
        
        for chunk_idx, chunk_info in enumerate(chunks):
            raw_chunk = chunk_info["audio"]
            padded_chunk, valid_samples = pad_chunk_cyclic(raw_chunk)
            normalized_chunk = rms_normalize(padded_chunk, valid_samples)
            
            # Quality asserts
            assert normalized_chunk.shape == (CHUNK_SAMPLES,), f"Shape error: {normalized_chunk.shape}"
            assert np.isfinite(normalized_chunk).all(), "Found non-finite values in normalized audio"
            
            # Output filename matching ICBHI convention
            out_filename = f"{patient_id}_EP_ch0_chunk{chunk_idx:03d}.wav"
            out_path = PROCESSED_DATA_DIR / dataset_split / out_filename
            
            sf.write(out_path, normalized_chunk, TARGET_SR, subtype="FLOAT")
            
            metadata_records.append({
                "filename": out_filename,
                "patient_id": patient_id,
                "recording_id": "EP",
                "source_recording_id": source_recording_id,
                "channel_id": "ch0",
                "label": target_label,
                "split": dataset_split,
                "chunk_id": chunk_idx,
                "valid_samples": valid_samples
            })
            
        processed_files += 1
        if processed_files % 25 == 0 or processed_files == total_files:
            print(f"  Processed {processed_files}/{total_files} files ({len(metadata_records)} chunks generated)...")
            
    # 3. Export metadata
    if not metadata_records:
        raise RuntimeError("Preprocessing produced zero chunks!")
        
    meta_df = pd.DataFrame(metadata_records)
    meta_csv_path = PROCESSED_DATA_DIR / "metadata.csv"
    meta_df.to_csv(meta_csv_path, index=False)
    
    print("=" * 70)
    print("KAUH PREPROCESSING COMPLETED SUCCESSFULLY".center(70))
    print("=" * 70)
    print(f"  Total Chunks Generated : {len(meta_df):,}")
    print(f"  Train Chunks           : {len(meta_df[meta_df['split']=='train']):,}")
    print(f"  Validation Chunks      : {len(meta_df[meta_df['split']=='validation']):,}")
    print(f"  Test Chunks            : {len(meta_df[meta_df['split']=='test']):,}")
    print(f"  Chunks by Class Label  : {dict(meta_df['label'].value_counts())}")
    print(f"  Metadata Saved To      : {meta_csv_path}")
    print("=" * 70)

if __name__ == "__main__":
    generate_kauh_dataset()
