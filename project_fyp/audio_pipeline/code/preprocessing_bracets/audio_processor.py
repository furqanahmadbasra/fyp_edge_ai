import os
import numpy as np
import librosa
from scipy.signal import butter, sosfiltfilt
from config import (
    TARGET_SR,
    CHUNK_SAMPLES,
    MIN_CHUNK_SAMPLES,
    BANDPASS_LOW_HZ,
    BANDPASS_HIGH_HZ
)

def clean_and_resample(audio, orig_sr, low_hz=BANDPASS_LOW_HZ, high_hz=BANDPASS_HIGH_HZ):
    """
    1. Removes DC offset.
    2. Resamples audio from orig_sr (4,000 Hz) to TARGET_SR (16,000 Hz).
    3. Applies 5th-order Butterworth Band-Pass filter (100 Hz to 2,000 Hz) to strip
       friction rumble below 100 Hz and high-frequency electronic sensor hiss above 2,000 Hz.
    """
    # 1. Remove DC offset
    audio = audio - np.mean(audio)
    
    # 2. Resample to 16 kHz
    if orig_sr != TARGET_SR:
        audio = librosa.resample(audio, orig_sr=orig_sr, target_sr=TARGET_SR)
        
    # 3. 5th-order Butterworth Band-pass filter [100 Hz, 2,000 Hz]
    if low_hz is not None and high_hz is not None:
        sos = butter(5, [low_hz, high_hz], btype='bandpass', fs=TARGET_SR, output='sos')
        padlen = 3 * (2 * 5 + 1)
        if len(audio) > padlen:
            audio = sosfiltfilt(sos, audio).astype(np.float32)
            
    return audio

def chunk_audio_continuous(audio, chunk_samples=CHUNK_SAMPLES, min_samples=MIN_CHUNK_SAMPLES):
    """
    Slices continuous multi-second lung sound recordings into fixed 5.0-second windows (80,000 samples).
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

def pad_chunk_cyclic(audio_array, chunk_samples=CHUNK_SAMPLES, crossfade_samples=400):
    """
    Standardizes short trailing chunks to exactly 80,000 samples using cosine-crossfaded cyclic wrap.
    Leaves [0:valid_samples] untouched and smooths wrap seams.
    """
    valid_samples = len(audio_array)
    if valid_samples < chunk_samples:
        out = np.empty(chunk_samples, dtype=np.float32)
        out[:valid_samples] = audio_array
        fade = min(crossfade_samples, valid_samples // 4)
        pos = valid_samples
        while pos < chunk_samples:
            step = min(valid_samples, chunk_samples - pos)
            seg = audio_array[:step].copy()
            if fade > 0 and step >= 2:
                f = min(fade, step)
                t = np.linspace(0.0, np.pi / 2.0, f, dtype=np.float32)
                tail_rev = out[pos - 1:pos - 1 - f:-1] if pos - f >= 1 else out[pos - 1]
                seg[:f] = tail_rev * np.cos(t) + seg[:f] * np.sin(t)
            out[pos:pos + step] = seg
            pos += step
        audio_array = out
    elif valid_samples > chunk_samples:
        audio_array = audio_array[:chunk_samples]
        valid_samples = chunk_samples
    return audio_array, valid_samples

def rms_normalize(audio_array, valid_samples, epsilon=1e-6, clip_val=10.0):
    """
    Applies RMS energy normalization calculated strictly over valid non-repeated samples,
    standardizing acoustic amplitude across different recordings.
    """
    valid_audio = audio_array[:valid_samples]
    if len(valid_audio) == 0 or np.all(valid_audio == 0):
        return audio_array
        
    rms = np.sqrt(np.mean(valid_audio**2))
    normalized = audio_array / (rms + epsilon)
    return np.clip(normalized, -clip_val, clip_val).astype(np.float32)
