import numpy as np
import librosa
import os
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from config import TARGET_SR, CHUNK_SAMPLES, OVERLAP_THRESHOLD

def clean_and_resample(audio, orig_sr, cutoff_hz=100.0):
    # Task 4: Remove DC Offset & Resample
    audio = audio - np.mean(audio)
    if orig_sr != TARGET_SR:
        audio = librosa.resample(audio, orig_sr=orig_sr, target_sr=TARGET_SR)
    
    # Apply 100 Hz Butterworth High-Pass Filter (strip friction and rumble)
    if cutoff_hz is not None and cutoff_hz > 0:
        sos = butter(5, cutoff_hz, btype='high', fs=TARGET_SR, output='sos')
        padlen = 3 * (2 * 5 + 1)
        if len(audio) > padlen:
            audio = sosfiltfilt(sos, audio).astype(np.float32)
            
    return audio

def parse_annotations(txt_path):
    # Task 5: Parse Annotations
    if not os.path.exists(txt_path):
        raise FileNotFoundError(f"Annotation file not found: {txt_path}")
    df = pd.read_csv(txt_path, sep=r'\s+', names=['start', 'end', 'crackle', 'wheeze'])
    if df.empty:
        raise ValueError(f"Annotation file contains no intervals: {txt_path}")

    intervals = []
    for _, row in df.iterrows():
        if not np.isfinite(row["start"]) or not np.isfinite(row["end"]):
            raise ValueError(f"Non-finite annotation interval in {txt_path}")
        if row["start"] < 0 or row["end"] <= row["start"]:
            raise ValueError(f"Invalid annotation interval in {txt_path}: {row}")
        start_sample = int(row['start'] * TARGET_SR)
        end_sample = int(row['end'] * TARGET_SR)
        intervals.append((start_sample, end_sample))
    return intervals

def check_overlap(chunk_start, chunk_end, intervals):
    overlap_samples = 0
    clipped = sorted(
        (max(chunk_start, start), min(chunk_end, end))
        for start, end in intervals
        if min(chunk_end, end) > max(chunk_start, start)
    )
    merged = []
    for start, end in clipped:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    for start, end in merged:
        overlap_samples += end - start
    return overlap_samples

def chunk_audio(audio, intervals):
    # Task 6: Annotation-Aware Chunking
    total_samples = len(audio)
    valid_chunks = []
    for start_idx in range(0, total_samples, CHUNK_SAMPLES):
        end_idx = start_idx + CHUNK_SAMPLES
        overlap = check_overlap(start_idx, end_idx, intervals)
        chunk_actual_length = min(CHUNK_SAMPLES, total_samples - start_idx)
        required_overlap = OVERLAP_THRESHOLD * chunk_actual_length
        if overlap >= required_overlap:
            chunk_data = audio[start_idx:end_idx]
            valid_chunks.append({
                "start_idx": start_idx,
                "end_idx": end_idx,
                "audio": chunk_data
            })
    return valid_chunks

def pad_chunk(audio_array):
    """
    Subtask 7: Zero-Padding & Mask Tracking
    Pads short audio chunks to exactly 80,000 samples and returns the valid length.
    """
    valid_samples = len(audio_array)
    if valid_samples < CHUNK_SAMPLES:
        padding = CHUNK_SAMPLES - valid_samples
        audio_array = np.pad(audio_array, (0, padding), 'constant', constant_values=0)
    return audio_array, valid_samples

def rms_normalize(audio_array, valid_samples, epsilon=1e-6, clip_val=3.0):
    """
    Subtask 8: RMS Normalization
    Scales amplitude using Root Mean Square, calculated ONLY on valid samples 
    so zero-padding doesn't artificially lower the measured energy.
    """
    valid_audio = audio_array[:valid_samples]
    # Guard against completely silent chunks
    if len(valid_audio) == 0 or np.all(valid_audio == 0):
        return audio_array
        
    rms = np.sqrt(np.mean(valid_audio**2))
    normalized = audio_array / (rms + epsilon)
    if clip_val is not None:
        normalized = np.clip(normalized, -clip_val, clip_val)
    return normalized
