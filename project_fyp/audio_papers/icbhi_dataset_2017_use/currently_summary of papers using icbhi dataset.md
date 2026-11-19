# Comprehensive Technical Summary of Research Papers on the ICBHI 2017 Dataset: Leak-Free vs. Data-Leaked Benchmarks

This document provides a complete, structured reference of all published research papers analyzing the **ICBHI 2017 Respiratory Sound Database**.

The papers are organized strictly into two primary paradigms:
1. **Class 1: Papers WITHOUT Data Leakage** (Strict patient-independent holdout splits adhering to the official challenge rules).
2. **Class 2: Papers WITH Data Leakage** (Random chunk-level, frame-level, or recording-level splits that leak patient acoustic fingerprints).

Under each class, papers are further subdivided into:
* **Sub-Class 1: Raw Audio Models (1D Numerical Waveforms)**
* **Sub-Class 2: Spectrogram / Image Models (2D Time-Frequency Representations)**

---

## 1. Foundational Architecture of the ICBHI 2017 Dataset

Before analyzing the papers, two structural aspects of the ICBHI 2017 database dictate model design and performance:

### 1.1 The Two Distinct Types of Classification in ICBHI

| Classification Type | Target Unit | Source of Labels | Target Classes | Evaluation Metric |
| :--- | :--- | :--- | :--- | :--- |
| **Type 1: Sound-Level Classification** *(Respiratory Cycle)* | Single breathing cycle (one inhale + one exhale) | Doctor `.txt` annotation files | **4 Classes:** `Normal`, `Crackle`, `Wheeze`, `Both`<br>*(or 2-Class: Normal vs. Abnormal)* | **Official ICBHI Score:**<br>$S_{\text{ICBHI}} = \frac{S_e + S_p}{2}$ |
| **Type 2: Disease-Level Diagnosis** *(Patient Diagnosis)* | Entire patient / audio recording | `patient_diagnosis.csv` | **8 Original Diagnoses:** Healthy, COPD, Pneumonia, URTI, Bronchiectasis, Bronchiolitis, LRTI, Asthma.<br>*(Typically grouped into 3 or 4 classes)* | Multi-class Accuracy, Macro-F1, Macro-AUROC |

#### Why Top Papers Do NOT Predict All 8 Raw Diseases Directly:
In the ICBHI dataset (126 total patients), disease distribution is severely skewed:
* `COPD`: **64 patients** (dominates $>50\%$ of the entire dataset)
* `Healthy`: **26 patients**
* `URTI`: **14 patients**
* `Bronchiectasis`: **7 patients**
* `Pneumonia`: **6 patients**
* `Bronchiolitis`: **6 patients**
* `LRTI`: **2 patients**
* `Asthma`: **ONLY 1 patient**!

Because **Asthma has only 1 patient** and **LRTI has only 2 patients**, evaluating an 8-class patient-independent test set is statistically broken (the single Asthma patient is either in Train or in Test; the model cannot train on 0 patients or test on 0 patients).  
Therefore, peer-reviewed papers either:
1. Predict **Type 1 Sound Classes** (`Normal`, `Crackle`, `Wheeze`, `Both`), or
2. Group diseases into **3 Classes** (`Healthy`, `Chronic`, `Non-Chronic`), or
3. Focus on binary **COPD Screening** (`COPD` vs. `Non-COPD`), or
4. Use our FYP **4-Class Triage** (`Healthy: 0`, `COPD: 1`, `Pneumonia: 2`, `Other: 3`).

---

### 1.2 The Golden Rule of ICBHI: Zero Leakage vs. Leaked Benchmarks

The dataset creators published an official patient partitioning file: **`ICBHI_challenge_train_test.txt`**.
* **The Rule:** Exactly **77 patients in Train** and **49 patients in Test**. No audio, cycle, or frame from a training patient may ever appear in the testing set.
* **The Benchmark Reality:**
  * **Zero Patient Leakage:** True state-of-the-art models (even massive Transformers from *INTERSPEECH 2024/2025*) achieve **60% to 65.5%** ICBHI score.
  * **With Patient Leakage:** Basic 2-layer CNNs achieve **95% to 99.7%** accuracy by memorizing the patient's background room echo, chest friction, and stethoscope sensor hum.

---

# CLASS 1: PAPERS WITHOUT DATA LEAKAGE (STRICT PATIENT-LEVEL SPLIT)

These papers strictly adhere to patient-isolated holdout protocols with zero patient overlap between training and testing sets.

---

## Sub-Class 1.1: Raw Audio Models (1D Waveform Numbers)

In published literature, almost all papers attempting raw waveforms succumbed to the chunk-level random splitting trap (see Class 2.1). The primary leak-free raw waveform system is our own FYP research baseline:

### Our Project FYP Baseline Pipeline (*Ternary-Diagnostic Audio Branch*)
* **Input Representation:** 1D Raw Waveform Numbers at **16,000 Hz (16 kHz)**.
* **Target Task:** **Type 2: Patient Disease Diagnosis (4 Unified Classes):**
  * `Class 0: Healthy`
  * `Class 1: COPD`
  * `Class 2: Pneumonia`
  * `Class 3: Other Respiratory Abnormality` (Combines URTI, Bronchiectasis, Bronchiolitis, LRTI, Asthma)
* **Complete Preprocessing Pipeline:**
  1. **Strict Patient Split:** Split purely by `patient_id` from `patient_diagnosis.csv` (70% Train, 15% Val, 15% Test). Explicit assertion checks verify $0\%$ patient overlap.
  2. **Multi-Channel Preservation:** Single-channel (`sc`) and multi-channel (`mc`) files are kept separated rather than averaged, preserving spatial chest microphone differences.
  3. **DC Offset Removal & Resampling:** High-pass detrending / DC removal, resampled to uniform **16,000 Hz**.
  4. **Annotation-Aware Chunking:** Segments continuous audio into fixed 5.0-second windows (80,000 samples) mapped to clinical intervals.
  5. **Padding & RMS Normalization:** Constant zero-padding for shorter cycles + Root-Mean-Square (RMS) amplitude normalization.
* **AI Model Architecture:** SincNet (learnable bandpass filter kernels) $\rightarrow$ 3-stage 1D-CNN $\rightarrow$ Bidirectional Mamba-3 State Space Model $\rightarrow$ Classification Head.
* **Leak-Free Performance:** Macro-AUROC of **0.8851** across disease classes under strict patient holdout.

---

## Sub-Class 1.2: Spectrogram / Image Models (2D Time-Frequency)

---

### 1. ADD-RSC (*Dong et al., INTERSPEECH 2025*)
* **Paper Title:** *Adaptive Differential Denoising for Respiratory Sounds Classification*
* **Publication Venue:** *INTERSPEECH 2025*, pp. 1–5 (arXiv:2506.02505).
* **Codebase:** `https://github.com/deegy666/ADD-RSC`
* **Target Task:** **Type 1: Sound-Level Classification (4 Classes):** `Normal`, `Crackle`, `Wheeze`, `Both`.

#### Preprocessing Pipeline (Raw Audio to 2D Spectrogram):
1. **Resampling:** Uniform resampling to **16,000 Hz** (`torchaudio`).
2. **Cycle Slicing:** Exact `[start_sec, end_sec]` sample boundary slicing using `.txt` annotations, followed by amplitude normalization.
3. **Adaptive Frequency Filter (AFF — 2D Modulation Domain):**
   * Converts cycles to Log-Mel Spectrograms.
   * Embeds an Adaptive Frequency Filter inside the network using 2D Fourier modulation spectrum masking with soft-shrinkage ($\alpha = 0.02$) to dynamically suppress hospital room hum and heart sounds without erasing transient crackle impulses.

#### AI Model Architecture:
* **Differential AST-Base:** Audio Spectrogram Transformer equipped with **Differential Denoise Layers (DDL)** using Multi-Head Differential Attention (MHDA) that subtracts two softmax attention maps to cancel common-mode noise.

#### Results (Official 60/40 Patient Split — Zero Leakage):
* **Official 60/40 ICBHI Score:** **`65.53%`** (Sensitivity $S_e = 45.94\%$, Specificity $S_p = 85.13\%$).  
  *(Current published leak-free world record on the official ICBHI 2017 challenge benchmark).*

---

### 2. Patch-Mix AST (*Bae et al., INTERSPEECH 2023*)
* **Paper Title:** *Patch-Mix Contrastive Learning with Audio Spectrogram Transformer on Respiratory Sound Classification*
* **Publication Venue:** *INTERSPEECH 2023* (Expanded arXiv v5, Dec 2024).
* **Codebase:** `https://github.com/raymin0223/patch-mix_contrastive_learning`
* **Target Tasks:**
  * **Primary (Type 1):** 4 Sound Classes (`Normal`, `Crackle`, `Wheeze`, `Both`) & 2 Classes (`Normal` vs. `Abnormal`).
  * **Secondary (Type 2 — in official repo):** 3 Disease Classes (`Healthy`, `Chronic`, `Non-Chronic`).

#### Preprocessing Pipeline (Raw Audio to 2D Spectrogram):
1. **Resampling:** Resamples all recordings to **16,000 Hz (16 kHz)** using `torchaudio.transforms.Resample`.
2. **Cycle Slicing:** Slices individual breaths using the clinical `.txt` timestamps.
3. **Linear Fade Circular Padding (8.0s Window):**
   * Standardizes cycles to exactly **8.0 seconds** (128,000 samples at 16 kHz).
   * Applies a **62.5 ms linear fade-in and fade-out ramp** before circular repetition. This prevents sharp step discontinuities at the wrap boundary, which neural networks falsely classify as crackles.
4. **2D Filterbank Extraction:** Computes Kaldi Log Mel-Filterbanks (`Fbank`):
   * 128 Mel frequency bins, 25 ms window length, 10 ms hop size.
   * Produces a 2D feature matrix of shape **`(1, 798, 128)`** (798 time steps $\times$ 128 Mel channels).
5. **Data Augmentation:** SpecAugment (2 frequency masks, 2 time masks) + Token-level **Patch-Mix** in latent embedding space.

#### AI Model Architecture:
* **Audio Spectrogram Transformer (AST):** Vision Transformer (`ViT-Base`, 12 layers, 12 attention heads, 768 hidden dimension) pretrained on dual-domain ImageNet-1K and AudioSet (`audioset_10_10_0.4593.pth`).

#### Results (Official 60/40 Patient Split — Zero Leakage):
* **4-Class ICBHI Score:** **`62.37% ± 0.61%`** (Sensitivity $S_e = 44.59\%$, Specificity $S_p = 80.15\%$).
* **2-Class ICBHI Score:** **`68.31% ± 0.53%`**.

---

### 3. RespireNet (*Gairola et al., IEEE EMBC 2021 / Microsoft Research*)
* **Paper Title:** *RespireNet: A Deep Neural Network for Accurately Detecting Abnormal Lung Sounds in Limited Data Setting*
* **Publication Venue:** *IEEE EMBC 2021*.
* **Codebase:** `https://github.com/microsoft/RespireNet`
* **Target Tasks:**
  * **Primary (Type 1):** 4 Sound Classes (`Normal`, `Crackle`, `Wheeze`, `Both`) & 2 Classes (`Normal` vs. `Anomalous`).
  * **Secondary (Type 2):** Binary COPD Detection (`COPD` vs. `Non-COPD`).

#### Preprocessing Pipeline (Raw Audio to 2D Spectrogram):
1. **Equipment Metadata Correction:** Parses `filename_differences.txt` to fix 92 mislabeled stethoscope device filenames before stratifying.
2. **5th-Order Butterworth Bandpass Filter (50 Hz – 1,950 Hz):**
   * Lower cutoff $f_{\text{low}} = 50\text{ Hz}$ removes cardiac sounds and chest motion drift.
   * Upper cutoff $f_{\text{high}} = 1,950\text{ Hz}$ removes high-frequency sensor hiss while avoiding SciPy Nyquist overflow at 4 kHz.
3. **Smart Padding to 7.0 Seconds:**
   * Slices individual cycles using `.txt` timestamps.
   * Copies whole cycles $\lfloor 7.0 / d \rfloor$ integer times to prevent cutting breaths mid-cycle, fills remaining fractional seconds from adjacent audio, and peak-normalizes to $[-1, 1]$.
4. **Concatenation-Based Augmentation (CBA — Waveform Domain):**
   * Stitches two 7-second training cycles along the time axis to synthesize rare classes:  
     `Crackle (1,0)` + `Wheeze (0,1)` $\rightarrow$ **`Both (1,1)`**.
5. **Log-Mel Spectrogram with Blank Region Clipping (BRC):**
   * Computes Mel-spectrogram: `n_fft = 2048`, `hop_length = 512`, `n_mels = 128`.
   * **Blank Region Clipping (BRC):** Clips out empty upper-frequency bins caused by 4 kHz stethoscopes (Littmann 3200) so the CNN cannot cheat by identifying the stethoscope device.
   * Resizes and applies colormap conversion to yield a 3-channel image tensor: **`(3, 128, 256)`**.
6. **Online Augmentation:** SpecAugment + Random Horizontal Roll.

#### AI Model Architecture:
* **ResNet-34** (16 BasicBlocks, 34 convolution layers, ImageNet pretrained) with a two-stage training regime (global training + device-specific fine-tuning).

#### Results (Strict Patient-Level Split — Zero Leakage):
* **Official 60/40 Split (4-Class):** **`56.20%` ICBHI Score** ($S_p = 75.80\%, S_e = 36.60\%$).
* **5-Fold Patient-Wise 80/20 Split (4-Class):** **`68.50% ± 2.3%` ICBHI Score** ($S_p = 84.10\%, S_e = 52.90\%$).
* **Patient-Wise 80/20 Split (2-Class):** **`77.00%`**.

---

# CLASS 2: PAPERS WITH DATA LEAKAGE (CHUNK / RECORDING LEVEL SPLIT)

These papers split audio by segments, frames, or recordings without strictly isolating individual patients between training and test sets. Their high reported numbers (>94%) are caused by the model memorizing patient-specific background noise and equipment signatures.

---

## Sub-Class 2.1: Raw Audio Models (1D Waveform Numbers)

---

### 1. EasyNet (*Hassan et al., BSPC 2024*)
* **Paper Title:** *Lung disease detection using EasyNet*
* **Publication Venue:** *Biomedical Signal Processing and Control*, Vol. 91, May 2024.
* **Datasets Used:** ICBHI 2017 + KAUH dataset.
* **Target Task:** **Type 2: Disease Diagnosis (Binary):** Respiratory Disease vs. Healthy.

#### Preprocessing Pipeline (Raw Audio to 1D Format):
1. **Audio Loading:** Loads raw 1D time-domain waveforms (`.wav`), varying from 5s to 90s, with mixed sampling rates (4 kHz, 10 kHz, 44.1 kHz).
2. **Resampling:** Resamples all audio to **4,000 Hz (4 kHz)**.
3. **Blind Fixed-Window Framing (3.0s Chunks):**
   * Chops the continuous 4 kHz waveform into fixed **3.0-second non-overlapping frames**.
   * Ignores doctor-annotated `.txt` breathing cycles.
   * Produces 1D arrays of exactly **12,000 raw amplitude numbers** ($4,000 \times 3.0 = 12,000$).
4. **Per-Frame Amplitude Normalization:** Rescales amplitudes within each 3-second frame so differing stethoscope contact pressure does not mislead the model into learning "loud = diseased".
5. **Final AI Input:** 1D array of shape `(1, 12,000)`.

#### AI Model:
* **EasyNet:** An ultra-shallow 2-layer 1D Convolutional Neural Network (Conv1D $\rightarrow$ MaxPool $\rightarrow$ Conv1D $\rightarrow$ Dense).

#### Reported Results:
* **Reported Accuracy:** **`99.7%`**.

#### The Source of Data Leakage:
* **Frame-Level Random Splitting:** The authors dumped all 3-second frames into a single pool and performed random train/test splitting. Frames from the same patient existed simultaneously in both the training set and testing set. The shallow CNN memorized the patients' background acoustic signatures rather than disease pathology.

---

### 2. Fraiwan et al. (2021/2022) — 1D-CNN + BiLSTM on Merged KAUH & ICBHI
* **Paper Title:** *Detection of pulmonary diseases from lung sounds using 1D convolutional and bidirectional LSTM networks* (*J. Ambient Intell. Humaniz. Comput.*, PMC8019351).
* **Datasets Used:** Merged **110 ICBHI 2017 subjects** + **103 KAUH subjects** (213 total subjects).
* **Target Task:** **Type 2: Disease Diagnosis (6 Classes):** `Normal`, `Asthma`, `Pneumonia`, `BRON`, `COPD`, `Heart Failure`.

#### Preprocessing Pipeline (Raw Audio to 1D Format):
1. **Resampling:** Resamples all recordings from both datasets to uniform **4,000 Hz (4 kHz)**.
2. **Blind Fixed-Window Framing (5.0s Chunks):**
   * Slices continuous audio into fixed **5.0-second non-overlapping chunks**.
   * Produces 1D vectors of exactly **20,000 samples** ($4,000 \times 5.0 = 20,000$).
3. **Wavelet Denoising (DWT `sym5`):**
   * Applies Discrete Wavelet Transform with 5th-order Symlets (`sym5` at level 4–5) and minimax soft thresholding. Suppresses stethoscope contact spikes and hiss while preserving sharp crackle edges.
4. **High-Pass Detrending (50 Hz):**
   * 50 Hz high-pass filter removes low-frequency chest-wall displacement drift.
5. **Per-Segment Z-Score Normalization:**
   * Normalizes each 20,000-sample vector to zero mean and unit variance: $\tilde{\mathbf{x}} = (\mathbf{x} - \mu) / (\sigma + \epsilon)$.
6. **Final AI Input:** 1D tensor of shape `(1, 20,000)`.

#### AI Model:
* 3 sequential 1D-CNN blocks $\rightarrow$ 1-layer Bidirectional LSTM (hidden size 200) $\rightarrow$ Class-weighted softmax head.

#### Reported Results:
* **10-Fold Cross-Validation Accuracy:** **`99.62% ± 0.36%`**.
* **Sensitivity:** **`98.43%`**, **Specificity:** **`99.69%`**, **F1-Score:** **`98.64%`**, **Kappa:** **`98.26%`**.

#### The Source of Data Leakage:
* **Non-Patient-Isolated 10-Fold CV:** Standard 10-fold cross-validation was executed across the combined pool of 5-second segments. In KAUH, each patient has 3 filter recordings (`B`, `D`, `E`), and in ICBHI, patients have multiple recordings. Because segments were randomly split into folds, chunks and filter views from the same patient were split between training and testing folds, producing an artificially inflated ~99.6% accuracy.

---

### 3. Ali et al. (*Sensors 2024*) — 1D-CNN Decision Support
* **Paper Title:** *Towards the Development of the Clinical Decision Support System for the Identification of Respiration Diseases via Lung Sound Classification Using 1D-CNN* (*Sensors*, 2024).
* **Dataset Used:** ICBHI 2017 (920 recordings, 6,898 cycles).
* **Target Task:** **Type 1: Sound-Level Classification (4 Classes):** `Normal`, `Crackle`, `Wheeze`, `Both`.

#### Preprocessing Pipeline (Raw Audio to 1D Format):
1. **Resampling:** Resamples all recordings to **4,000 Hz**.
2. **Cycle Slicing:** Extracts respiratory cycles using `.txt` annotations.
3. **Length Truncation:** Truncates cycles longer than 2.7s down to **2.7 seconds** (10,800 samples at 4 kHz).
4. **Micro-Segmentation:** Further chops the 2.7s signal into tiny **20–25 ms micro-segments** to isolate brief crackles.
5. **Offline Spectrogram Validation (Quality Check Only):**
   * Generates 2D spectrograms purely for manual/script inspection to discard invalid/noisy segments. *Spectrograms are NOT given to the AI.*
6. **SMOTE on 1D Feature Vectors:** Applies Synthetic Minority Over-sampling Technique (SMOTE) to synthetically balance minority class feature vectors.
7. **Final AI Input:** 1D numerical array (reported input shape: `8000 × 1`).

#### AI Model:
* Multi-layer 1D-CNN with residual skip connections, batch normalization, and dropout.

#### Reported Results:
* *Numerical accuracy metrics were omitted in the summary documentation file (`paper_1.md`), which focused on architectural layers and preprocessing justification.*

#### The Source of Data Leakage:
* Applying SMOTE across micro-segments without strict patient-level isolation causes synthetic vectors to interpolate between train and test distributions, causing significant information leakage.

---

## Sub-Class 2.2: Spectrogram / Image Models (2D Time-Frequency)

---

### 1. Bowen Han et al. (*MDPI Sensors 2026*)
* **Paper Title:** *Respiratory Disease Classification Using NMF-Enhanced Log-Mel Spectrograms and Convolutional Recurrent Neural Networks* (*Sensors 2026*, Vol. 26, 4268).
* **Reference File:** `sensors-26-04268 (1).pdf`
* **Datasets Used:** ICBHI 2017 + CWLS dataset (+ HLS-CMDS auxiliary dataset for dictionary training).
* **Target Task:** **Type 2: Disease Diagnosis (7 Unified Classes):** `Asthma`, `Bronchiectasis`, `Bronchiolitis`, `COPD`, `Healthy`, `Pneumonia`, `URTI`.

#### Preprocessing Pipeline (Raw Audio to 2D Spectrogram):
1. **Resampling & Mono Conversion:** Converts all audio to mono (averaging dual channels) and resamples to **4,000 Hz (4 kHz)**.
2. **Fixed-Window Segmentation:** Slices recordings into fixed **5.0-second snippets with 50% overlap** (ignores breath cycle annotations).
3. **NMF-Based Signal Enhancement:**
   * Uses Non-negative Matrix Factorization (NMF) with dictionary bases pre-learned from the `HLS-CMDS` dataset to separate lung sounds from background interference.
4. **Log-Mel Spectrogram Generation:** Converts enhanced 5s snippets into Log-Mel Spectrograms, preserving 38 temporal steps for recurrent modeling.

#### AI Model:
* **CRNN:** 3 Convolutional blocks $\rightarrow$ 2-layer Bidirectional GRU (BiGRU) $\rightarrow$ Temporal Attention pooling $\rightarrow$ Fully connected classification head.

#### Reported Results:
* **Accuracy:** **`96.14% ± 0.50%`**.
* **Macro-F1:** **`94.05% ± 1.21%`**.

#### The Source of Data Leakage:
* **Recording-Level Split (Not Patient-Level):** As explicitly stated on Page 13 of the paper:  
  *"The datasets were first partitioned at the recording level into training (80%), validation (10%), and testing (10%) subsets."*  
  In ICBHI, individual patients have multiple recordings. Splitting by recording meant that Recording #1 of a patient was in training, while Recording #2 of the same patient was in testing. This leaked patient-specific acoustic fingerprints into the test set, producing an inflated 96.14% accuracy.

---

### 2. Ayappan et al. (*Nature Scientific Reports 2026*)
* **Paper Title:** *Novel deep learning-based optimization framework for the classification of respiratory diseases using lung sound analysis* (*Scientific Reports*, 16:19018).
* **Reference File:** `s41598-026-44936-0.pdf`
* **Dataset Used:** ICBHI 2017 Respiratory Sound Database (Kaggle version).
* **Target Task:** **Type 2: Disease Diagnosis (5 Classes):** `Normal`, `Asthma`, `Pneumonia`, `TB` (Tuberculosis), `COPD`.

#### Preprocessing Pipeline (Raw Audio to 2D Spectrogram & Latents):
1. **Bandpass Filtering:** Applies bandpass filtering to suppress irrelevant high-frequency and low-frequency noise.
2. **Spectrogram & Descriptor Computation:** Slices signals into frames and computes Mel-spectrograms and cepstral descriptors.
3. **Denoising Autoencoder (DAE) Feature Compression:**
   * Passes spectrogram feature maps through a Denoising Autoencoder to extract compact latent representations.

#### AI Model:
* **EBiLSTM-ASBO:** Enhanced Bidirectional LSTM with residual skip connections and gate-level normalization, with hyperparameters tuned via the Average and Subtraction-Based Optimizer (ASBO).

#### Reported Results:
* **Overall Accuracy:** Up to **`94%–96%`**.
* **Class-Wise Precision / Recall (Table 3):**
  * `Normal`: Precision 0.97, Recall 0.98, F1 0.98
  * `Asthma`: Precision 0.95, Recall 0.94, F1 0.95
  * `Pneumonia`: Precision 0.93, Recall 0.92, F1 0.93
  * `TB`: Precision 0.91, Recall 0.90, F1 0.91
  * `COPD`: Precision 0.92, Recall 0.91, F1 0.92

#### The Source of Data Leakage:
* **Kaggle Random Shuffling:** Evaluated on a Kaggle upload of the dataset using random segment shuffling without patient isolation.

---

# MASTER COMPARISON MATRIX ACROSS ALL 9 SYSTEMS

| System / Paper | Input Representation | Sampling Rate | Denoising / Filtering Method | Segmentation Strategy | AI Backbone | Classes Predicted | Split Protocol | Reported Result | Data Leakage? |
| :--- | :---: | :---: | :--- | :--- | :--- | :--- | :--- | :---: | :---: |
| **ADD-RSC** *(INTERSPEECH 2025)* | 2D Mel Spectrogram | 16 kHz | Adaptive Freq Filter (AFF) | Sliced by `.txt` $\rightarrow$ fixed pad | **Diff-AST** (Transformer) | 4 Cycles | Official 60/40 Patient Split | **65.53%** Score | **NO (Zero)** |
| **Patch-Mix AST** *(INTERSPEECH 2023)* | 2D Fbank | 16 kHz | None (raw passband) | Sliced by `.txt` $\rightarrow$ 8.0s fade circular pad | **AST** (ViT-Base) | 4 Cycles & 3 Diseases | Official 60/40 Patient Split | **62.37%** Score | **NO (Zero)** |
| **RespireNet** *(IEEE EMBC 2021)* | 2D Mel+BRC | 4 kHz | 50–1,950 Hz Butterworth | Sliced by `.txt` $\rightarrow$ 7.0s Smart Pad | **ResNet-34** (CNN) | 4 Cycles & Binary COPD | Official 60/40 & 5-Fold Patient | **56.20% – 68.50%** Score | **NO (Zero)** |
| **Our FYP Branch** | 1D Raw Waveform | 16 kHz | High-Pass detrending | Annotation-aware 5.0s chunks | **SincNet+CNN+Mamba3** | 4 Diseases | 70/15/15 Patient-Stratified | **0.8851** AUROC | **NO (Zero)** |
| **EasyNet** *(BSPC 2024)* | 1D Raw Waveform | 4 kHz | None | Blind 3.0s framing | 2-layer **1D-CNN** | Disease vs Normal | Random 3.0s frame split | **99.70%** Acc | **YES (Severe)** |
| **Fraiwan et al.** *(2021/2022)* | 1D Raw Waveform | 4 kHz | `sym5` DWT + 50Hz High-Pass | Blind 5.0s framing | **1D-CNN + BiLSTM** | 6 Diseases | Random 10-fold CV on chunks | **99.62%** Acc | **YES (Severe)** |
| **Ali et al.** *(Sensors 2024)* | 1D Raw Waveform | 4 kHz | None (spectrogram visual check) | Sliced by `.txt` $\rightarrow$ 2.7s $\rightarrow$ 20ms | **1D-CNN** with Skip | 4 Cycles | Micro-slice SMOTE | *Not stated* | **YES (Partial)** |
| **Bowen Han et al.** *(Sensors 2026)* | 2D Mel Spectrogram | 4 kHz | NMF Basis Decomposition | Blind 5.0s snippets (50% overlap) | **CRNN** (CNN+BiGRU+Attn) | 7 Diseases | Recording-level 80/10/10 | **96.14%** Acc | **YES (Recording)** |
| **Ayappan et al.** *(Nature Sci Rep 2026)* | 2D Mel + DAE Latents | Uniform | Bandpass filter + DAE | Frames / Cycles | **EBiLSTM** (BiLSTM+ASBO) | 5 Diseases | Random Kaggle sample split | **~95.00%** Acc | **YES (Severe)** |

---

## 3. The 92-Filename Equipment Issue & Why Our FYP is Immune

* **The Issue:** The original ICBHI dataset had 91–92 filenames with wrong stethoscope brand tags (corrected via `filename_differences.txt`).
* **Why RespireNet Cared:** RespireNet performed device-specific fine-tuning (routing samples by device name), requiring exact device correction.
* **Why Our FYP is Immune:**
  1. Our architecture learns feature representations directly from raw respiratory audio, not device routing.
  2. We split strictly by `patient_id` from `patient_diagnosis.csv`.
  3. The equipment string in our code is used solely for saved file naming on disk, never as an input to the neural network.

---

## 4. Key Takeaways for Your FYP Defense & Viva

1. **How to Defend a 60%–65% Score Against 99% Claims:**  
   *"Published papers reporting $>95\%$ accuracy on ICBHI did not isolate patients—they performed random splits on 3-second or 5-second audio chunks or recordings, allowing the model to memorize individual patient room echo and chest friction. Under the official, leak-free, patient-independent ICBHI challenge benchmark (`ICBHI_challenge_train_test.txt`), the true world-record state-of-the-art across all top peer-reviewed literature (e.g. INTERSPEECH 2023–2025) is **60% to 65.5%**."*
2. **Why Predict 4 Unified Diseases Rather Than All 8:**  
   *"With only 1 Asthma patient and 2 LRTI patients in the 126-patient ICBHI dataset, an 8-class test split is statistically invalid. We unified the classes into 4 actionable triage categories: Healthy, COPD, Pneumonia, and Other Respiratory Abnormalities."*
3. **1D Waveforms vs. 2D Spectrograms:**  
   * **1D Raw Audio:** Maintains exact phase timing and eliminates computational overhead, enabling deployment on battery-powered digital stethoscopes.
   * **2D Spectrograms:** Allows transfer learning from massive ImageNet/AudioSet vision backbones, but requires significant VRAM and higher compute latency.
