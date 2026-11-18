# FYP Audio Pipeline History (Part 1): Early Design, Architecture Rationale & Preprocessing Evolution

> **Consolidated chronologically from 10 original documents:**
> `1_sincnet_understanding.md`, `2_cnn_understanding.md`, `6_classification_goals.md`, `7_pipeline_input_format.md`, `8_preprocessing_plan.md`, `9_possible_preprocessing_corrections.md`, `10_possible_preprocessing_corrections_2.md`, `11_preprocessing_final_2.md`, `12_preprocessing_final_3.md`, and `13_preprocessing_10_step_implementation_guide.md`.
>
> **Purpose:** Preserve every important design decision, mathematical formula, scientific critique, preprocessing rule, and verified dataset result in strict chronological order so you can trace *what we designed first, what flaws we found, how we corrected them, and what clean dataset we produced*.

---

## Master Chronological Timeline (Part 1)

| Phase | Source Docs | What We Did | Key Problems Found / Changes Made | Verified Result / Output |
| :--- | :---: | :--- | :--- | :--- |
| **Phase 1: Core Architecture & Goal Setup** | Docs 1, 2, 6, 7 | Defined raw-waveform `SincNet → 1D-CNN → Mamba-3` pipeline, 4-class target ontology, and `[B, 1, 80000]` input contract. | Chose raw 1D waveforms over 2D spectrograms to keep model lightweight and learn frequency filters directly. | Locked tensor flow: `[B, 1, 80000] → [B, 80, 7975] → [B, 192, 997]`. |
| **Phase 2: First Preprocessing Plan (v1)** | Doc 8 | Studied 2 raw-waveform 1D-CNN papers (`Paper 1` & `EasyNet`) and drafted a 10-step ICBHI preprocessing plan. | Used blind 5s chopping, stereo averaging, peak normalization, Train/Test-only split, and no DC offset removal. | First concrete blueprint ready for technical audit. |
| **Phase 3: Critical Review & 14 Flaws** | Docs 9, 10 | Audited Plan v1 rigorously from DSP, clinical, and ML methodology perspectives. | Caught **14 major flaws**: Nyquist 16 kHz error, multichannel averaging, 0 Hz DC spike, peak-norm brittleness, silent chunks, unmasked padding, weak supervision, missing validation set, etc. | Redesigned pipeline around patient-level splits, `sc/mc` separation, RMS norm, annotation-aware chunking, and masking. |
| **Phase 4: Final Spec (v2 → v3) & 10-Step Code** | Docs 11, 12, 13 | Formalized the full specification across 3 pipeline layers and wrote the 10-subtask Python preprocessing suite. | Separated offline signal processing, dataset indexing, and training-only balancing; added 5 strict QC gates. | Produced clean ICBHI dataset: **920 raw WAVs → 3,957 unique 5s FP32 chunks** across **88 / 19 / 19 zero-leakage patients**. |

---

## Phase 1: Initial Component Design, Input Contract & Target Goals *(Docs 1, 2, 6, 7)*

### 1.1 Why Raw 1D Waveforms Instead of 2D Spectrograms
At the start of the project, we designed the audio branch of **Ternary-Diagnostic** to process **raw 1D lung sound waveforms** directly rather than converting audio into 2D images (Mel-spectrograms). Because raw audio is fed directly into learnable filters, the input tensor had to obey a strict mathematical contract:

* **Sampling Rate:** Exactly **16,000 Hz (16 kHz)** — any recording captured at 4 kHz, 10 kHz, or 44.1 kHz must be resampled.
* **Channels:** Strictly **Mono (1 channel)** per training example.
* **Duration:** Fixed **5.0 seconds** per clip = `80,000` samples at 16 kHz.
  * Shorter clips are padded at the end with zeros.
  * Longer clips are sliced into multiple 5-second chunks (e.g., a 15-second file yields 3 chunks).
* **Tensor Shape:** `[1, 80000]` per chunk, and **`[Batch, 1, 80000]`** (e.g., `[16, 1, 80000]`) when batched into PyTorch.

### 1.2 Stage-by-Stage Early Architecture Flow

1. **Stage 1 — SincNet (Learned Frequency Extraction):**
   * Instead of a standard Conv1d layer that learns thousands of arbitrary weights, **SincNet** applies **80 learnable sinc-based band-pass filters** directly to the raw waveform.
   * Each filter learns only **2 parameters** (low cutoff frequency and bandwidth) to focus on a diagnostic frequency band (e.g., 50–150 Hz, 150–300 Hz, crackle bands, wheeze bands).
   * **Filter Specifications:** `kernel_size = 251` samples (~15.7 ms at 16 kHz), `stride = 10` samples.
   * **Post-Processing Block:**
     1. **Absolute Value (`|x|`):** Extracts signal envelope / magnitude strength rather than oscillating sign.
     2. **Normalization:** Stabilizes feature scale *(originally BatchNorm, later upgraded to per-timestep LayerNorm to prevent zero-padding leakage)*.
     3. **LeakyReLU:** Introduces non-linearity.
   * **Output Shape:** **`[Batch, 80, 7975]`** — 80 learned frequency channels across 7,975 time steps. SincNet does not diagnose diseases; it transforms raw audio into frequency-focused sequences while keeping exact temporal structure.

2. **Stage 2 — 1D-CNN (Local Lung-Sound Pattern Extraction):**
   * Receives SincNet's `[Batch, 80, 7975]` output and looks at nearby time steps to learn localized combinations of frequencies (crackles, wheezes, breath onset).
   * **Original 3-Block Design (Total Stride = 8):**
     * **Block 1:** `80 → 96` channels (stride 2 → `3,988` steps)
     * **Block 2:** `96 → 128` channels (stride 2 → `1,994` steps)
     * **Block 3:** `128 → 192` channels (stride 2 → `997` steps)
   * **Output Shape:** **`[Batch, 192, 997]`**.
   * *(Historical Note: In Run 9, this single-stream 1D-CNN was upgraded to the **Dual-Scale Multi-Resolution Frontend** with a Fast `k=3` Crackle stream and Slow `k=9` Wheeze stream fused to 192 channels.)*

3. **Stage 3 — Mamba-3 (Global Sequence Modeling):**
   * Projects `[Batch, 192, 997]` → `[Batch, 997, 256]` and passes through 4 Mamba-3 SSM blocks to learn long-range relationships across the full 5-second breathing window.

### 1.3 Original 4-Class Clinical Target Ontology
We mapped the 8 original ICBHI 2017 disease strings into **4 integer targets**:

| Integer Label | Target Class | Original ICBHI Diagnoses Included | Clinical Meaning |
| :---: | :--- | :--- | :--- |
| **`0`** | **Normal (Healthy)** | `Healthy` | Clean vesicular lung sounds; no respiratory pathology detected. |
| **`1`** | **COPD** | `COPD` | Chronic Obstructive Pulmonary Disease (wheezes, prolonged expiration, crackles). |
| **`2`** | **Pneumonia** | `Pneumonia` | Acute lower respiratory infection (focal fine/coarse crackles). |
| **`3`** | **Others** | `URTI`, `Bronchiectasis`, `Bronchiolitis`, `LRTI`, `Asthma` | Catch-all out-of-scope respiratory anomaly bucket alerting the user that lungs are *not* healthy even if the pattern is neither COPD nor Pneumonia. |

*(Historical Note: Later in Runs 8–9, after adding KAUH and TR datasets, we focused training directly on the 3 primary target classes `0: Healthy`, `1: COPD`, `2: Pneumonia` to sharpen clinical precision.)*

---

## Phase 2: First Preprocessing Plan (v1) & Reference Paper Lessons *(Doc 8)*

Before writing our preprocessing code, we reviewed two published raw-waveform 1D-CNN papers on ICBHI 2017 (**Paper 1: 1D-CNN CDSS** and **Paper 2: EasyNet 2024**) and compared their preprocessing choices against our requirements:

| Design Choice | Paper 1 (1D-CNN CDSS) | Paper 2 (EasyNet 2024) | Our Plan v1 Choice |
| :--- | :--- | :--- | :--- |
| **Input Type** | Raw 1D Waveform | Raw 1D Waveform | **Raw 1D Waveform** |
| **Sampling Rate** | 4 kHz | 4 kHz | **16 kHz** (for SincNet) |
| **Segment Duration** | 2.7s breathing cycles | 3.0s fixed frames | **5.0s chunks** (for Mamba-3 context) |
| **Bandpass Filter** | Not reported | Not reported | **None initially** (let SincNet choose bands) |
| **Normalization** | Not emphasized | Per-frame normalization | **Peak normalization** (later changed to RMS) |
| **Splitting** | Cycle/segment level | Frame level | **Strict Patient-Level Split** (zero leakage) |

### What Plan v1 Proposed (10 Initial Steps)
1. Load `patient_diagnosis.csv` and map 8 diseases → 4 integer labels.
2. Load raw `.wav` files (varying from 4 kHz to 44.1 kHz, 10s to 90s).
3. Convert stereo files to mono by averaging channels.
4. Resample all recordings to 16 kHz.
5. Blindly chop recordings into 5-second chunks (zero-padding short tails).
6. Apply per-chunk peak normalization (`chunk / max(|chunk|)`).
7. Deliberately skip manual bandpass filtering so SincNet keeps full freedom to learn frequency bands (relying on 16 kHz Nyquist to act as a natural 8 kHz low-pass filter).
8. Split patients 80% Train / 20% Test (no validation set yet).
9. Handle class imbalance at the chunk level.
10. Save cleaned `.wav` chunks and `metadata.csv` to disk.

---

## Phase 3: Critical Architecture Review — All 14 Flaws Found & Corrected *(Docs 9 & 10)*

Before writing Python code, we ran a strict DSP, medical, and ML methodology review of Plan v1. This audit caught **14 critical flaws**, each documented with its mathematical/clinical root cause and exact correction:

### Part A: Raw Signal & DSP Corrections

1. **The 16 kHz Nyquist Justification Error**
   * *Original Flaw:* Claiming upsampling everything to 16 kHz universally "gives SincNet a richer frequency space."
   * *Deep Reason:* By the **Nyquist-Shannon Theorem**, ICBHI recordings captured at `4 kHz` (`Litt3200`) physically contain **zero** acoustic energy above `2 kHz`. Resampling `4 kHz → 16 kHz` only interpolates intermediate points; it does not recreate missing 2–8 kHz sound.
   * *Correction:* Document accurately that 16 kHz provides a **common temporal grid** that preserves high-frequency content *only where it exists* (`44.1 kHz` files) without inventing frequencies for `4 kHz` files.

2. **Blind Multichannel Averaging (Spatial Data Destruction)**
   * *Original Flaw:* Averaging stereo channels to mono.
   * *Deep Reason:* ICBHI tags files as `sc` (single-channel) or `mc` (multichannel — simultaneous sensors on *different chest locations*, e.g., left vs. right lung). If pneumonia crackles are only in Channel 1 while Channel 2 is normal, averaging `(Ch1 + Ch2) / 2` cuts the crackle amplitude in half.
   * *Correction:* Parse acquisition mode from filename. Keep `sc` as mono; for `mc`, split channels into separate mono arrays (`ch0`, `ch1`, ...) belonging to the same patient — preserving localized pathology and naturally expanding training data.

3. **Missing DC Offset Removal (The 0 Hz Hardware Artifact)**
   * *Original Flaw:* Jumping straight to normalization without centering the wave.
   * *Deep Reason:* Electronic stethoscopes introduce a constant baseline voltage shift (appearing as a massive spike at `0 Hz`), forcing SincNet to waste learnable filters ignoring hardware offset.
   * *Correction:* Apply zero-cost mean subtraction to every waveform first:
     $$x_{\text{clean}}[n] = x[n] - \frac{1}{N}\sum_{i=1}^{N} x[i]$$

4. **Peak Normalization Vulnerability → RMS Normalization**
   * *Original Flaw:* Scaling each chunk by `max(abs(chunk))`.
   * *Deep Reason:* One single stethoscope tap or cough artifact sets `max = 1.0` and crushes quiet diagnostic lung breathing down to `0.05` (virtually invisible to CNNs).
   * *Correction:* Switch to **RMS (Root Mean Square) normalization** computed over the valid (non-padded) signal energy:
     $$x_{\text{rms}} = \sqrt{\frac{1}{N_{\text{valid}}}\sum_{n=1}^{N_{\text{valid}}} x[n]^2}, \qquad x_{\text{norm}} = \text{clip}\left(\frac{x}{x_{\text{rms}} + \epsilon}, -3.0, 3.0\right)$$
   * *(Later Audit Note: While RMS norm solved loud tap brittleness, our later Phase-9 spectral audit noted that hard-clipping at `±3.0` clips ~1.5% of sharp peaks, which should be reviewed carefully for crackle preservation.)*

### Part B: Chunking, Masking & Label Corrections

5. **Blind 5-Second Chunking → Annotation-Aware Chunking**
   * *Original Flaw:* Blindly slicing 0–5s, 5–10s, 10–15s regardless of silence or stethoscope movement noise.
   * *Deep Reason:* Labeling pure silence as "COPD" or "Pneumonia" injects garbage gradients into training.
   * *Correction:* Parse each recording's `.txt` respiratory cycle annotations (`[start_time, end_time, crackle, wheeze]`) and **only retain 5-second windows that overlap annotated breathing cycles by at least 30%**.

6. **Zero-Padding Without Masking (Signal Dilution)**
   * *Original Flaw:* Padding short trailing chunks with zeros without telling the model where real sound ends.
   * *Deep Reason:* A chunk with 2 seconds of real breathing and 3 seconds of zero-padding has its global pooled embedding diluted by 60% silence.
   * *Correction:* Save exact `valid_samples` in `metadata.csv` and pass a downsampled validity mask into pooling so padded zeros receive zero weight.

7. **The Weak Supervision Paradox → Patient-Level Aggregation**
   * *Original Flaw:* Treating every individual 5-second chunk as a standalone diagnosis.
   * *Deep Reason:* A sick patient (COPD/Pneumonia) still breathes normally during parts of a recording; disease is a **patient-level** property, not a single-chunk property.
   * *Correction:* Treat the encoder as producing a 256-D **chunk embedding** and aggregate all chunks/channels/recordings per patient before making the final patient-level diagnosis.

### Part C: Splitting, Balancing & Evaluation Rigor

8. **Missing Validation Set → Frozen 70 / 15 / 15 Patient-Level Split**
   * *Original Flaw:* Only Train (80%) and Test (20%). Tuning architecture choices on Test turns Test into leaked training data.
   * *Correction:* Freeze a stratified, patient-disjoint **70% Train / 15% Validation / 15% Test** split with `RANDOM_SEED = 42`. Seal the Test set for final evaluation only.

9. **Naive Chunk-Level Balancing → Patient-Aware Balancing**
   * *Original Flaw:* Duplicating chunks of rare classes (6 Pneumonia patients) until chunk counts matched COPD (64 patients).
   * *Deep Reason:* Repeating one patient's 2 chunks 40 times causes the AI to memorize that specific human's room echo instead of Pneumonia. Also rejected applying **SMOTE** directly to 80,000-D raw waveforms (creates unphysical acoustic artifacts).
   * *Correction:* Use patient-aware loss weighting + light, physically realistic on-the-fly waveform augmentations (noise, gain, shift).

10. **Misleading Accuracy Metric → Clinical Patient-Level Metrics**
    * *Original Flaw:* Relying on raw accuracy (guessing "COPD" for everyone yields >50–80% accuracy).
    * *Correction:* Report **Patient-Level Macro-F1**, **Per-Class Sensitivity (Recall)**, **Per-Class Specificity**, **AUROC**, and **Patient Confusion Matrices**.

### Part D: Mamba-3, Quantization & Scope Realism

11. **Aggressive W1.58A8 Quantization Assumption:** Quantizing Mamba-3 SSM recurrence matrices (`A`, `B`, `C`, `dt`) on day 1 risks collapsing state dynamics. **Correction:** Build and validate a full **FP32 baseline** first; defer QAT/ternary quantization to a later phase while protecting sensitive SSM state parameters.
12. **Unproven CPU Speed Claim:** Linear $O(L)$ complexity does not guarantee faster CPU speed than ONNX-optimized Transformers due to the **Memory Wall** and lack of CPU Mamba-3 kernels. **Correction:** Treat CPU speed as a hypothesis to benchmark empirically.
13. **Need for Controlled Baselines:** Planned ablation baselines (`CNN-alone`, `Mamba-alone`, `Transformer-alone`) to prove each component's real contribution.
14. **Clarified "Others" Class Scope:** Defined Class `3 (Others)` strictly as an out-of-scope catch-all negative bucket so clinical optimization concentrates on **Healthy, COPD, and Pneumonia**.

---

## Phase 4: Finalized Preprocessing Specification (v2 → v3) & 10-Step Coding Pipeline *(Docs 11, 12, 13)*

The revised pipeline was locked into `12_preprocessing_final_3.md` by separating preprocessing into **three clean architectural layers**:
1. **Layer 1 — Signal-Level Processing (Offline, Deterministic):** Loading, channel separation, DC removal, resampling, annotation-aware 5s windowing, zero-padding, RMS normalization.
2. **Layer 2 — Dataset Organization (Offline, Leak-Free):** Patient-level 70/15/15 stratified splitting, physical folder separation (`train/`, `validation/`, `test/`), and standardized `metadata.csv`.
3. **Layer 3 — Training-Time Balancing & Augmentation (Online, Train Split Only):** Never modifying validation/test audio; applying class/patient balancing and light waveform augmentations dynamically in PyTorch.

### The 10 Implemented Coding Subtasks (`code/preprocessing/`)
1. **Subtask 1 — Index & Map Labels:** Read `patient_diagnosis.csv` and map the 8 diseases → integers `0–3`.
2. **Subtask 2 — Patient-Level Splitting:** Stratified 70/15/15 split over 126 unique Patient IDs (`seed=42`) with strict disjointness assertions.
3. **Subtask 3 — Audio Load & Channel Separation:** Load `.wav` at native rate (`sr=None, mono=False`); split `mc` files into independent mono channels (`ch0`, `ch1`, ...).
4. **Subtask 4 — Signal Cleaning:** Subtract DC mean and resample to `16,000 Hz` *(subsequently enhanced with a 5th-order 100 Hz Butterworth high-pass filter to strip body rumble/friction)*.
5. **Subtask 5 — Parse `.txt` Annotations:** Read `[start_sec, end_sec, crackle, wheeze]`, validate bounds, convert to sample indices at 16 kHz, and merge overlapping intervals.
6. **Subtask 6 — Annotation-Aware 5s Chunking:** Step through audio in 80,000-sample windows; retain only windows with **≥30% annotated respiratory cycle coverage**.
7. **Subtask 7 — Zero-Padding & Mask Tracking:** Right-pad tail chunks `< 80,000` samples with zeros and record `valid_samples`.
8. **Subtask 8 — RMS Amplitude Normalization:** Normalize using RMS strictly over `[:valid_samples]` and clip extreme spikes to `[-3.0, 3.0]`.
9. **Subtask 9 — Five Mandatory QC Gates & Saving:** Verify `(1) exact shape (80000,)`, `(2) zero NaN/Inf`, `(3) non-corrupt audio`, `(4) valid patient/recording ID linkage`, and `(5) zero patient overlap across splits`. Export FP32 `.wav` files + `metadata.csv` with schema:
   `filename, patient_id, recording_id, source_recording_id, channel_id, label, split, chunk_id, valid_samples`.
10. **Subtask 10 — PyTorch Dataset & DataLoader:** Stream verified `[B, 1, 80000]` tensors and masks directly to `AudioEncoder`.

---

## Verified Final Result of Part 1: Good & Bad Outcomes

Running the completed 10-step preprocessing pipeline on the raw ICBHI 2017 archive produced clear **wins (Good)** as well as **remaining trade-offs/limitations (Bad)** that surfaced during later training:

### What Went Right (Good Results)
* **100% Source Coverage:** All **920 / 920 raw `.wav` files** and all **920 matching `.txt` annotation files** processed cleanly without crashes.
* **Clean, Standardized Tensor Output:** Produced **3,957 unique 5-second FP32 chunks** (`80,000` samples each, `0` NaN/Inf values, `97` partial tail chunks accurately tracked via `valid_samples`).
* **Strict Zero Data Leakage:** Patient splits were 100% disjoint (`88` Train / `19` Validation / `19` Test patients; **`0` overlapping patients**).
* **Preserved Spatial Information:** Multichannel (`mc`) recordings were separated into independent mono channels instead of blurred together.
* **Solid Foundation for Expansion:** This exact standardized pipeline was later reused directly to process and merge the **KAUH** and **TR** datasets into `data_processed_combined`.

### What Went Wrong or Remained Difficult (Bad Results / Trade-Offs)
* **Extreme Chunk-Level COPD Dominance:** Even though COPD was only **45/88 (51.1%)** of training patients, those patients had far more recordings, generating **2,689 / 3,064 (87.8%)** of all training chunks — which directly triggered Run 1's single-class COPD collapse (see **Part 2**).
* **Tiny Minority Holdout Sets:** With only 6 Pneumonia patients in all of ICBHI 2017, the 70/15/15 split left **only 1 Pneumonia patient in Validation and 1 in Test**, causing massive metric swings on single-patient mistakes.
* **Unfiltered Upper-Frequency Stethoscope Mismatch:** Skipping a `1,950 Hz` low-pass filter left `44.1 kHz` files (`AKGC417L`) with energy up to `8 kHz` while `4 kHz` files (`Litt3200`, KAUH, TR) had zero signal above `2 kHz` — creating a potential hardware shortcut.
* **Hard Clipping at `±3.0` Flattened Loud Peaks:** While RMS normalization prevented quiet breaths from being crushed by taps, hard-clipping at `[-3.0, 3.0]` later clipped ~1.5% of the loudest samples (risking flattening sharp transient crackle spikes).
* **Residual Weak-Supervision Noise:** Requiring ≥30% overlap with *any* breathing cycle removed pure silence, but still stamped `COPD` / `Pneumonia` labels onto 5-second chunks whose cycles were acoustically normal `(crackle=0, wheeze=0)`.
