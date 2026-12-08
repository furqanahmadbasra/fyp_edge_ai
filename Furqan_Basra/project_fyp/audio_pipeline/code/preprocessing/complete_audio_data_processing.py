import os
import sys
from pathlib import Path
import glob
import pandas as pd
import numpy as np
import librosa
import soundfile as sf

# Ensure script directory is in sys.path regardless of current working directory
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Import from our modular structure
from config import RAW_DATA_DIR, PROCESSED_DATA_DIR, TARGET_SR, CHUNK_SAMPLES
from metadata_processor import load_and_map_labels, split_patients
from audio_processor import (
    clean_and_resample, parse_annotations, chunk_audio, 
    pad_chunk, rms_normalize
)

def generate_dataset():
    """
    Master orchestration function.
    Runs the entire pipeline from raw files to fully normalized chunks.
    """
    print("=== FYP AUDIO PREPROCESSING PIPELINE ===")
    
    # --- Task 1 & 2: Metadata and Splitting ---
    patient_df = load_and_map_labels()
    split_lookup = split_patients(patient_df)
    
    # --- Task 3 through 9: Audio Processing ---
    print("\nExecuting Subtasks 3 through 9: Processing and saving the complete dataset...")
    audio_dir = RAW_DATA_DIR / "audio_and_txt_files"
    wav_files = glob.glob(os.path.join(audio_dir, "*.wav"))

    metadata_records = []
    files_without_chunks = []
    processed_files = 0
    for split_name in ["train", "validation", "test"]:
        os.makedirs(PROCESSED_DATA_DIR / split_name, exist_ok=True)
        
    print(f"\nStarting pipeline on {len(wav_files)} total files. (This will take a few minutes)...")
    
    for file_path in wav_files:
        filename = os.path.basename(file_path)
        parts = filename.replace(".wav", "").split("_")
        if len(parts) < 5:
            raise ValueError(f"Unexpected source audio filename format: {filename}")
            
        patient_id, recording_id, chest_location, acquisition_mode, equipment = parts[:5]
        if patient_id not in split_lookup.index:
            raise ValueError(
                f"No diagnosis/split is available for source audio {filename} "
                f"(patient {patient_id})."
            )
            
        patient_info = split_lookup.loc[patient_id]
        dataset_split = patient_info["split"]
        target_label = int(patient_info["label"])
        
        # Subtask 3: Load & Channel Separation
        audio_data, original_sr = librosa.load(file_path, sr=None, mono=False)
        channels = []
        if acquisition_mode == "mc" and audio_data.ndim == 2:
            for i in range(audio_data.shape[0]):
                channels.append({"channel_id": f"ch{i}", "waveform": audio_data[i]})
        else:
            if audio_data.ndim == 2:
                audio_data = np.mean(audio_data, axis=0)
            channels.append({"channel_id": "ch0", "waveform": audio_data})
            
        # Subtask 5: Parse Annotations
        txt_path = file_path.replace(".wav", ".txt")
        intervals = parse_annotations(txt_path)
        source_recording_id = os.path.splitext(filename)[0]
        processed_files += 1
        chunks_before = len(metadata_records)

        if processed_files % 50 == 0 or processed_files == len(wav_files):
            print(f"  -> Processed {processed_files}/{len(wav_files)} source files ({len(metadata_records)} chunks saved)...", flush=True)
            
        for ch in channels:
            waveform = ch["waveform"]
            ch_id = ch["channel_id"]
            
            # Subtask 4: DC Offset & Resample
            clean_waveform = clean_and_resample(waveform, original_sr)
            
            # Subtask 6: Annotation-Aware Chunking
            valid_chunks = chunk_audio(clean_waveform, intervals)
            
            for chunk_idx, chunk_dict in enumerate(valid_chunks):
                audio_chunk = chunk_dict["audio"]
                
                # Subtask 7: Padding
                padded_chunk, valid_samples = pad_chunk(audio_chunk)
                
                # Subtask 8: RMS Normalization
                normalized_chunk = rms_normalize(padded_chunk, valid_samples)
                
                # Subtask 9: Quality Control
                assert normalized_chunk.shape == (CHUNK_SAMPLES,), f"Shape mismatch: {normalized_chunk.shape}"
                assert np.isfinite(normalized_chunk).all(), "Non-finite values found!"
                
                # Subtask 9: File Saving
                out_filename = f"{patient_id}_{recording_id}_{chest_location}_{acquisition_mode}_{equipment}_{ch_id}_chunk{chunk_idx:03d}.wav"
                out_filepath = PROCESSED_DATA_DIR / dataset_split / out_filename
                
                sf.write(out_filepath, normalized_chunk, TARGET_SR, subtype='FLOAT')
                
                metadata_records.append({
                    "filename": out_filename,
                    "patient_id": patient_id,
                    "recording_id": recording_id,
                    "source_recording_id": source_recording_id,
                    "channel_id": ch_id,
                    "label": target_label,
                    "split": dataset_split,
                    "chunk_id": chunk_idx,
                    "valid_samples": valid_samples
                })
        if len(metadata_records) == chunks_before:
            files_without_chunks.append(filename)

    # Finalize Metadata
    if not metadata_records:
        raise RuntimeError("Preprocessing produced no audio chunks; metadata was not written.")
    metadata_df = pd.DataFrame(metadata_records)
    metadata_path = PROCESSED_DATA_DIR / "metadata.csv"
    metadata_df.to_csv(metadata_path, index=False)
    
    print(f"\nProcessed source files: {processed_files}/{len(wav_files)} discovered.")
    print(f"Files with no qualifying annotated chunks: {len(files_without_chunks)}")
    print(f"Total verified & padded chunks saved: {len(metadata_df)}")
    print(f"Master metadata saved to: {metadata_path}")
    print("Pipeline execution is 100% complete!")

if __name__ == "__main__":
    generate_dataset()
