import numpy as np
import librosa
import os
import pandas as pd
from config import TARGET_SR, CHUNK_SAMPLES, OVERLAP_THRESHOLD

def clean_and_resample(audio, orig_sr):
    # Task 4: Remove DC Offset & Resample
    audio = audio - np.mean(audio)
    if orig_sr != TARGET_SR:
        audio = librosa.resample(audio, orig_sr=orig_sr, target_sr=TARGET_SR)
    return audio

def parse_annotations(txt_path):
    # Task 5: Parse Annotations
    intervals = []
    if not os.path.exists(txt_path):
        return intervals
    df = pd.read_csv(txt_path, sep=r'\s+', names=['start', 'end', 'crackle', 'wheeze'])
    for _, row in df.iterrows():
        start_sample = int(row['start'] * TARGET_SR)
        end_sample = int(row['end'] * TARGET_SR)
        intervals.append((start_sample, end_sample))
    return intervals

def check_overlap(chunk_start, chunk_end, intervals):
    overlap_samples = 0
    for (start, end) in intervals:
        o_start = max(chunk_start, start)
        o_end = min(chunk_end, end)
        if o_end > o_start:
            overlap_samples += (o_end - o_start)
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
