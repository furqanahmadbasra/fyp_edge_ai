# Deep Context Guide: The Complete Lifecycle of Our Audio Data

This document is a comprehensive, massive deep-dive into our entire audio preprocessing pipeline. It includes actual data examples, mathematical representations, internal array structures, and architectural diagrams to explain the *exact* physical and conceptual state of the data at every single stage.

---

## 1. The Starting Point: The Raw ICBHI Dataset

Before our Python code begins, the raw data sits on your hard drive here:
`C:\0_fyp\project_fyp\data_set\archive\Respiratory_Sound_Database\Respiratory_Sound_Database\`

Inside this folder, the data exists in three raw formats:

### A. The Labels (`patient_diagnosis.csv`)
This is a raw comma-separated text file with no headers. It links a patient to a disease.
```csv
101,URTI
102,Healthy
103,Asthma
104,COPD
105,URTI
```

### B. The Audio (`.wav` files)
These are raw medical recordings with a very specific naming convention.
Example filename: `101_1b1_Al_sc_Meditron.wav`
* `101` = Patient ID
* `1b1` = Recording Index
* `Al` = Chest Location (Anterior Left)
* `sc` = Acquisition Mode (Single Channel)
* `Meditron` = Equipment Used

### C. The Annotations (`.txt` files)
For every `.wav` file, there is a matching text file where doctors manually wrote down the timestamps (in seconds) of when the patient actually took a breath, and whether they heard crackles or wheezes.
```text
0.036    0.579    0    0
0.579    2.450    0    0
2.450    3.893    1    0
3.893    5.501    0    1
```
*(Column 1: Start Time, Column 2: End Time, Column 3: Crackles (Binary), Column 4: Wheezes (Binary))*

---

## 2. Stage-by-Stage Breakdown: The Data's Journey

### Stage 1: Label Mapping and Secure Patient Splitting
**What we do:** We read `patient_diagnosis.csv` into a Pandas DataFrame. The original dataset has 8 diseases. We map them into 4 core integer classes. Then we securely split the data.

```json
{
    "Healthy": 0,
    "COPD": 1,
    "Pneumonia": 2,
    "URTI": 3, "Bronchiectasis": 3, "Bronchiolitis": 3, "LRTI": 3, "Asthma": 3
}
```

**The Data Leakage Check:**
We mathematically split the data based on the **Patient ID**, never the audio chunk.

```mermaid
flowchart TD
    A[All 126 Patients] --> B(Train Split: 70%)
    A --> C(Temp Split: 30%)
    C --> D(Validation Split: 15%)
    C --> E(Test Split: 15%)
    
    B --> F[Patient 101, 103, 104...]
    D --> G[Patient 102, 108...]
    E --> H[Patient 105, 110...]
    
    style B fill:#2ecc71,stroke:#27ae60
    style D fill:#f1c40f,stroke:#f39c12
    style E fill:#e74c3c,stroke:#c0392b
```

**What the data looks like:** 
In the computer's memory, we now have a `split_lookup` Pandas table:
| patient_id | diagnosis | label | split |
|------------|-----------|-------|-------|
| 101 | URTI | 3 | train |
| 102 | Healthy | 0 | validation |
| 104 | COPD | 1 | train |


### Stage 2: Loading Audio and Protecting Spatial Microphones
**What we do:** We use the `librosa` library to load the `.wav` file into memory. We check the filename. If it says `mc` (Multi-Channel), it means two microphones were on the patient's chest simultaneously. We explicitly rip these apart into two different 1D arrays so we don't destroy the spatial difference by averaging them.

**What the data looks like:**
If the file is `sc` (Single Channel), the computer sees a 1D Array:
```python
# Shape: (882000,)
audio_data = [0.015, -0.022, 0.040, -0.011, 0.005, ...] 
```

If the file is `mc` (Multi Channel), the computer sees a 2D Matrix:
```python
# Shape: (2, 882000)
audio_data = [
    [0.015, -0.022, 0.040, ...],  # Microphone 1 (Left Chest)
    [0.010, -0.018, 0.033, ...]   # Microphone 2 (Right Chest)
]
```
Our code splits the 2D matrix into two separate dictionary objects: `ch0` and `ch1`.


### Stage 3: Removing Hardware Glitches (DC Offset)
**What we do:** Cheap digital stethoscopes often have a "DC Offset" glitch. The microphone's "silence" isn't recording as `0.0`; it hovers around a positive or negative number. Neural networks struggle to learn if the baseline is constantly shifting. We calculate the mean and subtract it.

**Actual Data Example:**
```python
# 1. Raw recorded audio with a positive hardware glitch
raw_audio = [0.21, 0.25, 0.19, 0.22, 0.20]

# 2. The computer calculates the mathematical mean (average)
mean_value = sum(raw_audio) / 5  # = 0.214

# 3. We subtract the mean from every single number
centered_audio = [-0.004, 0.036, -0.024, 0.006, -0.014]
```
**What the data looks like:** The wave is physically shifted down so it oscillates perfectly around absolute zero.


### Stage 4: Aligning the Time Grid (Resampling to 16 kHz)
**What we do:** The AI cannot handle a mixture of 4,000 Hz and 44,100 Hz files. We mathematically resample every single array to exactly **16,000 samples per second**. 

**The Math:** 
* A 5-second chunk at 44.1 kHz = `220,500` numbers.
* A 5-second chunk at 16.0 kHz = `80,000` numbers.
By forcing every array to 16 kHz, every file speaks the exact same mathematical "language of time."


### Stage 5: Translating Doctor Annotations into Array Math
**What we do:** We parse the `.txt` file using Pandas. We multiply the doctor's seconds by `16000` to convert time into exact array positions.

**Actual Data Mapping:**
```text
Raw TXT line:  1.54    3.82    0    0

Calculation:
Start Index = 1.54 * 16000 = 24640
End Index   = 3.82 * 16000 = 61120
```

**What the data looks like:**
We generate a Python list of tuples. This acts as a treasure map, telling the computer exactly which slices of the massive audio array contain actual lung sounds.
```python
intervals = [
    (576, 9264),      # Breath 1
    (9264, 39200),    # Breath 2
    (39200, 62288)    # Breath 3
]
```


### Stage 6: The Sliding Window (Annotation-Aware Chunking)
**What we do:** SincNet needs exactly 5-second pieces (`80,000` numbers). We create a "sliding window" that chops the massive audio array. Before we keep a chunk, we compare it against our `intervals` treasure map. If the chunk does not overlap with actual breathing by at least 30%, it is mostly room silence, so we discard it.

**Chunking Visualized:**
```mermaid
gantt
    title Audio Chunking vs Actual Breathing (30% Overlap Rule)
    dateFormat  s
    axisFormat  %S
    
    section Actual Breaths
    Breath 1 (Keep) :a1, 00:01, 3s
    Breath 2 (Keep) :a2, 00:06, 2s
    
    section 5-Sec Chunks
    Chunk 1 [0s-5s] (Passes 30% rule) :crit, c1, 00:00, 5s
    Chunk 2 [5s-10s] (Passes 30% rule):crit, c2, 00:05, 5s
    Chunk 3 [10s-15s] (FAILS rule - mostly silence) :active, c3, 00:10, 5s
```

**The Math Check:**
If Chunk 3 goes from `10.0s` to `15.0s` (Samples `160,000` to `240,000`), but the only breathing in that window was from `10.0s` to `11.0s` (`16,000` samples).
* Total valid breathing inside chunk = `16,000`
* Chunk total length = `80,000`
* Overlap = `16,000 / 80,000 = 20%`
* **Result:** `20% < 30% Threshold`. The chunk is permanently deleted.


### Stage 7: Zero-Padding and Mask Tracking (Fixing the Ends)
**What we do:** If the last valid chunk of a recording hits the end of the file, it might only contain 3 seconds of audio (`48,000` numbers). PyTorch requires perfectly square matrices (`80,000`). We append exactly `32,000` pure zeros to the end. 

**Actual Data Example:**
```python
# Before Padding (Length: 48000)
chunk = [0.012, 0.055, -0.021, 0.030, ...] 

# After Padding (Length: 80000)
chunk = [0.012, 0.055, -0.021, 0.030, ..., 0.0, 0.0, 0.0, 0.0, 0.0]

# The Mask Tracker
valid_samples = 48000
```
**Why do we track `valid_samples`?** Later on, the AI's Mamba attention mechanism will use this integer to cast an "attention mask" over the array, forcing the neural network to completely ignore the fake `0.0`s at the end.


### Stage 8: Standardizing the Volume (RMS Normalization)
**What we do:** We must standardize the volume across hundreds of different stethoscopes. If we used standard "Peak" normalization, a single loud noise (like dropping the stethoscope) would force all the breathing to become incredibly quiet to compensate. Instead, we use **Root Mean Square (RMS)** normalization. 

**The Math:**
$$ RMS = \sqrt{\frac{1}{N_{valid}} \sum_{i=1}^{N_{valid}} x_i^2} $$
$$ Normalized = \frac{Array}{RMS + 1e^{-6}} $$

*Crucially*, we only calculate the RMS energy on the `valid_samples` (the real audio). If we included the `32,000` padded zeros in the calculation, the average energy would appear artificially low, causing the math to explode and over-amplify the signal. 


### Stage 9: Quality Control and Writing to the Hard Drive
**What we do:** The script does a final `assert` check to guarantee the array is exactly `(80000,)` shaped and has no corrupted `NaN` values. We then save the array back to your hard drive.

**The Output Format:**
The audio is saved as a **32-bit Float `.wav` file**. Standard `.wav` files are 16-bit integers, which would round and destroy our delicate decimal RMS normalization. 32-bit floats preserve the exact decimal values perfectly.

**The Master Metadata CSV:**
We generate a `metadata.csv` file that tracks the exact provenance of every single chunk we created.
| filename | patient_id | recording_id | channel_id | label | split | chunk_id | valid_samples |
|----------|------------|--------------|------------|-------|-------|----------|---------------|
| 101_1b1_ch0_chunk000.wav | 101 | 1b1 | ch0 | 3 | train | 0 | 80000 |
| 101_1b1_ch0_chunk001.wav | 101 | 1b1 | ch0 | 3 | train | 1 | 80000 |
| 101_1b1_ch0_chunk002.wav | 101 | 1b1 | ch0 | 3 | train | 2 | 48000 |

---

## 3. The Final Handoff to the AI (Stage 10)

When you run your PyTorch training script, our custom `ICBHIDataset` class takes over. It reads the `metadata.csv` and loads the `.wav` file.

### The Ultimate Tensor Representation
Right as the data enters the AI's first layer, it is physically represented as a PyTorch Tensor with the exact shape:

```python
Tensor Shape: [Batch, 1, 80000]
```
* **`Batch`**: The number of chunks we feed the AI at once (e.g., 32).
* **`1`**: It is a single-channel (mono) audio file.
* **`80000`**: The 80,000 continuous time-steps (decimals) representing exactly 5 seconds of perfectly clean, centered, volume-normalized, 16 kHz audio.

### The Training Augmentation
During training *only*, the Dataset class applies a very light dusting of Gaussian Noise to the array to prevent the AI from memorizing the exact sound of the training data. 

**Actual Data Code Execution:**
```python
# Generate random static noise
noise = torch.randn_like(waveform) * 0.005

# IMPORTANT: We only add noise up to the 'valid_samples' mark!
# The padded zeros remain completely untouched and pure.
waveform[0, :valid_samples] += noise[0, :valid_samples]
```

This represents the complete, mathematically sound lifecycle of the data—from a messy, real-world hospital recording, all the way into a perfect tensor ready for deep learning.
