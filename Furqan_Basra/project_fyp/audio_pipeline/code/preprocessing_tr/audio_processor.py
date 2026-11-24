import os
import numpy as np
import librosa
from scipy.signal import butter, sosfiltfilt
from config import TARGET_SR, CHUNK_SAMPLES, MIN_CHUNK_SAMPLES, HIGHPASS_CUTOFF_HZ

def clean_and_resample(audio, orig_sr, cutoff_hz=HIGHPASS_CUTOFF_HZ):
    """
    1. Removes DC offset.
    2. Resamples audio to TARGET_SR (16,000 Hz).
    3. Applies 5th-order high-pass Butterworth filter at 100 Hz to remove friction rumble.
    """
    audio = audio - np.mean(audio)
    if orig_sr != TARGET_SR:
        audio = librosa.resample(audio, orig_sr=orig_sr, target_sr=TARGET_SR)
        
    if cutoff_hz is not None and cutoff_hz > 0:
        sos = butter(5, cutoff_hz, btype='high', fs=TARGET_SR, output='sos')
        padlen = 3 * (2 * 5 + 1)
        if len(audio) > padlen:
            audio = sosfiltfilt(sos, audio).astype(np.float32)
            
    return audio

def chunk_audio_continuous(audio, chunk_samples=CHUNK_SAMPLES, min_samples=MIN_CHUNK_SAMPLES):
    """
    Slices continuous multi-second lung sound recordings into fixed 5-second windows (80,000 samples).
    Residual trailing segments shorter than min_samples (1.0s / 16,000 samples) are discarded.
    """
    total_samples = len(audio)
    chunks = []
    
    for start_idx in range(0, total_samples, chunk_samples):
        end_idx = start_idx + chunk_samples
        chunk_data = audio[start_idx:end_idx]
        if len(chunk_data) >= min_samples:
            chunks.append({
                "start_idx": start_idx,
                "end_idx": min(end_idx, total_samples),
                "audio": chunk_data
            })
    return chunks

def pad_chunk(audio_array, chunk_samples=CHUNK_SAMPLES):
    """
    Right zero-pads chunks that are shorter than 80,000 samples and returns unpadded valid_samples count.
    """
    valid_samples = len(audio_array)
    if valid_samples < chunk_samples:
        padding = chunk_samples - valid_samples
        audio_array = np.pad(audio_array, (0, padding), 'constant', constant_values=0)
    return audio_array, valid_samples

def rms_normalize(audio_array, valid_samples, epsilon=1e-6, clip_val=3.0):
    """
    Applies RMS energy normalization calculated strictly over valid non-padded samples,
    standardizing acoustic amplitude across different recordings.
    """
    valid_audio = audio_array[:valid_samples]
    if len(valid_audio) == 0 or np.all(valid_audio == 0):
        return audio_array
        
    rms = np.sqrt(np.mean(valid_audio**2))
    normalized = audio_array / (rms + epsilon)
    return np.clip(normalized, -clip_val, clip_val).astype(np.float32)
