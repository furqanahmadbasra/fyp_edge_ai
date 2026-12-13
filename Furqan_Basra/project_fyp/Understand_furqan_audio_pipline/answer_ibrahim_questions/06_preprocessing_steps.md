# 6. Complete Preprocessing Steps (Step-by-Step From Raw Audio to Model-Ready Input)

> **Purpose of this guide:** Walk a beginner step by step from a messy raw hospital `.wav` recording all the way to the exact `(Batch, 64, 157)` tensor entering our neural network — explaining **what each step does, WHY we do it, and WHAT WENT WRONG when we tried other approaches.**

---

## 1. Visual Flowchart of the Complete Preprocessing Pipeline

```text
RAW HOSPITAL .WAV (4 kHz – 48 kHz, varying duration, loudness, noise & heartbeats)
   │
   ▼  STEP 1: Load as Mono float32 + Remove DC Offset (subtract mean)
   │
   ▼  STEP 2: Resample All 3 Hospitals to Unified 4,000 Hz
   │
   ▼  STEP 3: 5th-Order Zero-Phase Butterworth Bandpass Filter (100 Hz – 1,950 Hz)
   │
   ▼  STEP 4: Slice into Fixed 5.0-Second Windows (20,000 samples)
   │
   ▼  STEP 5: Uniform Zero-Padding + Save Exact `valid_samples` Mask
   │
   ▼  STEP 6: RMS Loudness Normalization (on real audio only) + Clip [-10, +10]
   │
   ▼  STEP 7: Patient-Disjoint Splitting + 4 Automated QC Gates -> Clean .zip
   │
   ▼  STEP 8 (Training Only): Online Audio Augmentation (Noise, Gain, Shift, Stretch)
   │
   ▼  STEP 9 (Inside Model Frontend): 64-Bin Slaney Log-Mel (50–2,000 Hz) + Per-Clip Norm
   │
   ▼  MODEL-READY TENSOR: (Batch, 64, 157) float32 -> Conv1d Stem -> Mamba!
```

---

## 2. Offline Preprocessing (Building `data_processed_combined_4khz_clean.zip`)

### Step 1: Load as Mono & Remove DC Offset
- **What happens:** Load `.wav` as a 1D mono `float32` array and subtract its mean (`audio = audio - mean(audio)`).
- **WHY:** Cheap electronic microphones often introduce a constant voltage bias (DC offset) that shifts the whole wave above or below zero.
- **What goes wrong without it:** Creates a fake giant spike at `0 Hz` in frequency analysis and distorts loudness normalization.

### Step 2: Resample Everything to Unified `4,000 Hz`
- **What happens:** Resample all recordings (whether `44.1 kHz`, `48 kHz`, or `16 kHz`) to **`4,000 samples/second`** (`4 kHz`), covering all frequencies up to **`2,000 Hz`** (Nyquist limit = `4,000 / 2`).
- **WHY `4,000 Hz` instead of `16,000 Hz`?**
  - Normal breath sounds (`100–1,000 Hz`), Pneumonia crackles (`350–650 Hz`), and COPD wheezes (`400–1,600 Hz`) all live below `2,000 Hz`.
  - Our real FFT energy audit proved **`99.95% – 99.99%` of all lung acoustic energy is below `2,000 Hz`**.
  - **KAUH's native stethoscope rate is `4,000 Hz`**.
- **What went wrong earlier at `16,000 Hz`:**
  1. Upsampling KAUH `4 kHz → 16 kHz` created **75% empty silence** from `2–8 kHz`, wasting **4× compute and memory**!
  2. Worse, ICBHI/BRACETS had faint sensor hiss above `2 kHz` while KAUH had dead zeros — giving the AI a **"hospital shortcut"** to guess which hospital recorded the clip instead of learning lung disease! Unifying to `4,000 Hz` removed that particular shortcut (other hospital differences can remain: KAUH COPD is still only 1/9 correct).

### Step 3: 5th-Order Zero-Phase Butterworth Bandpass Filter (`100 Hz – 1,950 Hz`)
- **What happens:** Apply `scipy.signal.butter(5, [100, 1950], btype="bandpass", fs=4000, output="sos")` with `sosfiltfilt` (forward + backward pass = **zero time shift**).
- **WHY these exact cutoffs?**
  - **Below `100 Hz` (removed):** Strong **heartbeats (`20–100 Hz`)**, shirt/skin friction, and electrical room hum.
  - **`100 – 1,950 Hz` (kept):** All clinically relevant breath sounds, crackles, and wheezes.
  - **Why `1,950 Hz` instead of `2,000 Hz`?** At `4,000 Hz`, `2,000 Hz` is the exact mathematical Nyquist boundary where `butter()` crashes; `1,950 Hz` (`97.5%` Nyquist) is numerically safe.
- **What goes wrong without it:** Loud low-frequency heartbeats (`lub-dub`) overpower faint Pneumonia crackles!

### Step 4: Slice Into Fixed `5.0`-Second Windows (`20,000` Samples)
- **What happens:** Cut recordings into non-overlapping `5.0`-second windows (`5.0 × 4,000 = 20,000` samples):
  - **ICBHI:** Annotation-aware chunking — keeps a 5s window only if **`>= 30%`** overlaps doctor-labeled breathing cycles (drops dead silence at start/end).
  - **KAUH & BRACETS:** Continuous 5s slicing; discards tiny leftover tails `< 1.0s` (`4,000` samples).
- **WHY `5.0` seconds?** One adult inhale + exhale breath cycle takes `~3–4` seconds, so `5.0` seconds guarantees **1 to 2 complete breaths** per clip while keeping batches uniform and CPU inference fast.
- **What goes wrong if too short (`1s`) or too long (`30s`)?** `1s` cuts breaths in half (missing exhale wheezes); `30s` makes short KAUH clips 80% empty padding and slows CPU latency.

### Step 5: Uniform Zero-Padding + Exact `valid_samples` Mask
- **What happens:** If a final chunk is shorter than `5.0s` (e.g., `3.2s` = `12,800` samples), append zeros up to `20,000` samples and record `valid_samples = 12800` in `metadata.csv` so our model's pooling layer ignores the silent tail.
- **What went wrong earlier with Crossfade Looping on KAUH?** Earlier, KAUH padded short clips by looping audio with a `25 ms` crossfade while ICBHI/BRACETS used zero-padding. That created artificial repeating splice rhythms *only* in KAUH — another hospital shortcut! Uniform zero-padding across all 3 hospitals removed that bias.

### Step 6: RMS Energy Normalization (Real Audio Only) + Clipping `[-10, +10]`
- **What happens:** Compute Root-Mean-Square loudness **strictly on `[0 : valid_samples]`**:
  $$\text{rms} = \sqrt{\text{mean}(\text{valid\_audio}^2)}, \qquad \text{audio} = \text{clip}\!\left(\frac{\text{audio}}{\text{rms} + 10^{-6}}, -10, +10\right)$$
- **WHY on `valid_samples` only?** If zeros were included in `rms`, a `2s` clip padded to `5s` would look quieter and get artificially amplified too loudly!
- **WHY clip at `[-10, +10]`?** Prevents sudden stethoscope drops or microphone pops from producing huge numerical spikes while keeping sharp Pneumonia crackles intact.

### Step 7: Zero-Leakage Patient Splitting + 4 Automated Quality Control Gates
Before zipping `data_processed_combined_4khz_clean.zip`, `build_combined_dataset.py` enforces **4 mandatory runtime assertions**:
1. **Zero Patient Leakage:** `0` shared `patient_id`s across train/val/test.
2. **Clean Cohort:** Confirms `KAUH_005`, `KAUH_007`, and `KAUH_076` are completely excluded.
3. **Zero Bitwise Duplicates:** CRC32 hash check across all `.wav` files confirms `0` duplicate audio files.
4. **Exact Audio Contract:** Verifies `4,000 Hz`, exact `(20000,)` shape, and `float32` dtype.

---

## 3. Online Preprocessing (During Training & Inside the Model)

### Step 8: Online Audio Augmentation (Training Split ONLY — Zero on Val/Test!)
To prevent our model from memorizing our `190` patients (`17` Pneumonia), every training clip gets fresh random variations each epoch:
- **Pneumonia Time-Stretch (`40%` chance, `0.9× – 1.1×` speed):** Expands diversity for our rarest class.
- **Gaussian Noise (`50%` chance, `std = 0.005`):** Simulates clinic background static.
- **Random Gain (`50%` chance, `0.8× – 1.2×`):** Simulates pressing the stethoscope firmer or lighter.
- **Random Time Shift (`30%` chance, `±0.25s`):** Ensures the model doesn't memorize *where* in the 5s window a crackle occurs.
- *(Note: During Knowledge Distillation, the Teacher sees **clean** audio while the Student sees **augmented** audio — "Clean-Teacher / Noisy-Student" regularization!)*

### Step 9: On-the-Fly `StudentLogMelFrontend` (`(1, 20000)` $\rightarrow$ `(64, 157)`)
Inside the model (`0` learnable params, runs in `< 1 ms` on GPU/CPU):
1. Computes `MelSpectrogram(sample_rate=4000, n_fft=256, hop_length=128, n_mels=64, f_min=50, f_max=2000, mel_scale="slaney")`.
2. Converts power to decibels (`10 * log10`) and standardizes each clip independently (`(S - mean) / std`).
3. Applies gentle **SpecAugment** (up to `8` freq bins + `12` time frames masked) during training only.
4. Outputs a clean `float32` tensor **`(Batch, 64, 157)`** directly into the `Conv1d + GroupNorm` stem!

---

## 4. 30-Second Summary to Explain Out Loud
> *"Every raw stethoscope recording from ICBHI, KAUH, and BRACETS goes through a strict 9-step pipeline: mono DC removal, resampling to a unified 4,000 Hz (where 99.95% of lung energy lives, removing hospital sample-rate shortcuts), a 5th-order zero-phase Butterworth bandpass filter (100–1,950 Hz) to strip heartbeats, slicing into 5-second (20,000-sample) breath windows, uniform zero-padding with exact `valid_samples` masks, and RMS loudness normalization over real audio only. Four automated QC gates verify zero patient leakage and zero CRC32 duplicates before packaging. Finally, training applies light online audio augmentation, and our zero-parameter `StudentLogMelFrontend` converts each 5-second wave into a 64×157 Slaney Log-Mel tensor strictly inside 50–2,000 Hz."*
