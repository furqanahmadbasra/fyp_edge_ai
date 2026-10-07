import numpy as np
import librosa
import os
import pandas as pd
from config import TARGET_SR, CHUNK_SAMPLES, OVERLAP_THRESHOLD

def clean_and_resample(audio, orig_sr):
    """
    Subtask 4: Signal Cleaning & Resampling
    Removes DC offset to center the waveform at 0, and resamples to 16 kHz.
    """
    # Remove DC Offset
    audio = audio - np.mean(audio)
    
    # Resample
    if orig_sr != TARGET_SR:
        audio = librosa.resample(audio, orig_sr=orig_sr, target_sr=TARGET_SR)
        
    return audio

def parse_annotations(txt_path):
    """
    Subtask 5: Parse Annotations
    Reads ICBHI .txt files to extract respiratory cycle boundaries.
    Converts timestamps (seconds) to array indices (at TARGET_SR).
    """
    intervals = []
    if not os.path.exists(txt_path):
        return intervals
    
    # ICBHI format: start_time \t end_time \t crackle \t wheeze
    df = pd.read_csv(txt_path, sep='\t', names=['start', 'end', 'crackle', 'wheeze'])
    
    for _, row in df.iterrows():
        start_sample = int(row['start'] * TARGET_SR)
        end_sample = int(row['end'] * TARGET_SR)
        intervals.append((start_sample, end_sample))
        
    return intervals

def check_overlap(chunk_start, chunk_end, intervals):
    """
    Helper function to calculate how many samples in a chunk overlap 
    with actual annotated respiratory cycles.
    """
    overlap_samples = 0
    for (start, end) in intervals:
        o_start = max(chunk_start, start)
        o_end = min(chunk_end, end)
        if o_end > o_start:
            overlap_samples += (o_end - o_start)
    return overlap_samples

def chunk_audio(audio, intervals):
    """
    Subtask 6: Annotation-Aware Chunking
    Slices audio into 80,000-sample chunks. Discards chunks that are mostly silence.
    """
    total_samples = len(audio)
    valid_chunks = []
    
    # Create non-overlapping chunks
    for start_idx in range(0, total_samples, CHUNK_SAMPLES):
        end_idx = start_idx + CHUNK_SAMPLES
        
        # Check overlap with annotations
        overlap = check_overlap(start_idx, end_idx, intervals)
        
        # Calculate required threshold (30% of the actual length of this chunk)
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
