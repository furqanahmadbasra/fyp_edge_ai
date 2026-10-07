# The 10-Step Preprocessing Implementation Guide

This document breaks down the entire `preprocessing_final_3.md` pipeline into **10 logical coding subtasks**. You can use this as a direct checklist for writing your Python scripts step-by-step.

---

### Subtask 1: Dataset Indexing & Label Mapping
* **What to code:** Write a Python script to read `patient_diagnosis.csv` and scan the dataset folder. Create a dictionary that maps the 8 original diseases into our 4 target classes (`0`: Healthy, `1`: COPD, `2`: Pneumonia, `3`: Others).
* **Goal:** A clean, loaded metadata table in Python (like a Pandas DataFrame) containing every patient and their assigned integer label (0-3).

### Subtask 2: Patient-Level Train/Val/Test Splitting
* **What to code:** Write a script to divide the unique Patient IDs into Training (70%), Validation (15%), and Test (15%) groups. **Use a fixed random seed** so the split is reproducible. 
* **Goal:** Three distinct lists of Patient IDs. Ensure that no patient ID appears in more than one list (preventing data leakage).

### Subtask 3: Audio Loading & Channel Handling
* **What to code:** Use an audio library (like `torchaudio` or `librosa`) to load the `.wav` files. Write logic to check the filename for the acquisition mode. If the file is single-channel (`sc`), load it normally. If it is multi-channel (`mc`), **separate the channels** into distinct 1D arrays instead of averaging them.
* **Goal:** A loop that yields single-channel (mono) raw audio arrays, each tagged with its source patient and channel ID.

### Subtask 4: Signal Cleaning (DC Offset & Resampling)
* **What to code:** 
  1. Subtract the mathematical mean from the waveform array to remove DC offset (center it at zero).
  2. Use a resampling function to convert the audio from its original rate (e.g., 4 kHz or 44.1 kHz) to exactly **16,000 Hz**.
* **Goal:** Clean, centered, 16 kHz 1D audio arrays.

### Subtask 5: Parsing Respiratory Annotations
* **What to code:** Write a parser to read the ICBHI `.txt` annotation files. Extract the `start_time` and `end_time` of every actual breathing cycle. Convert those time values (in seconds) into array indices (multiply by 16,000).
* **Goal:** A list of valid index ranges (e.g., `[ [16000, 48000], [60000, 92000] ]`) representing where the patient is actually breathing in the array.

### Subtask 6: Annotation-Aware 5-Second Chunking
* **What to code:** Write a sliding window algorithm that cuts the audio array into 5-second chunks (80,000 samples). For each chunk, check if it mathematically overlaps (e.g., by at least 30%) with the breathing indices found in Subtask 5. If it doesn't overlap (it's just silence), discard it.
* **Goal:** A collection of 5-second candidate chunks that are guaranteed to contain actual respiratory sounds.

### Subtask 7: Zero-Padding & Mask Tracking
* **What to code:** If a valid chunk (like the tail end of a recording) is shorter than 80,000 samples, append zeros to the end until it reaches exactly 80,000. Count how many real samples existed before the zeros were added and store this number in a variable called `valid_samples`.
* **Goal:** Tensors that are all exactly 80,000 samples long, paired with an integer tracking their real length.

### Subtask 8: Amplitude Normalization
* **What to code:** Apply RMS (Root Mean Square) normalization to the chunk. Calculate the RMS energy of the chunk, and divide the array by that RMS value (add a tiny epsilon like `1e-6` to prevent division by zero). Optionally, clip any extreme values to `[-3.0, 3.0]`.
* **Goal:** Audio arrays that have a mathematically consistent volume scale, protecting the AI from hardware noise spikes.

### Subtask 9: Quality Control & File Saving
* **What to code:** Run `assert` statements to guarantee every array has shape `[1, 80000]` and contains no `NaN` (Not a Number) values. Save the processed `.wav` files into structured directories (`/train/`, `/validation/`, `/test/`). Save a master `metadata.csv` file that records the filename, label, and `valid_samples` for every saved chunk.
* **Goal:** A clean, finalized dataset folder on your hard drive, ready to be used for AI training at any time.

### Subtask 10: PyTorch Dataset & DataLoader Construction
* **What to code:** Write a custom PyTorch `Dataset` class that reads the `metadata.csv` and loads the 5-second `.wav` files. Implement your training-time class balancing here (like class-weighted loss or light audio augmentations).
* **Goal:** A PyTorch DataLoader that feeds perfectly formatted `[Batch, 1, 80000]` tensors and their validity masks directly into the SincNet architecture.
