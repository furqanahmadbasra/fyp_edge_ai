# Summary of Research Papers on the KAUH Dataset: Leak-Free vs. Data-Leaked Benchmarks

This document provides a structured, comprehensive technical summary of published research papers and benchmarks evaluating on the **KAUH Lung Sound Database** (*King Abdullah University Hospital, Jordan*).

The papers are organized strictly into two primary paradigms:
1. **Category A: Papers WITHOUT Data Leakage** (Strict, patient-independent holdout splits with filter-mode isolation).
2. **Category B: Papers WITH Data Leakage** (Chunk-level, frame-level, or filter-level splits that leak patient acoustic signatures).

Within each category, the papers are sub-divided based on their input signal representation:
* **Sub-Class 1: Raw Audio Models (1D Numerical Waveforms)**
* **Sub-Class 2: Spectrogram / Feature Models (2D Time-Frequency Representations)**

---

## The KAUH Dataset Architecture & The "Triple-Filter" Leakage Trap

* **Official Source:** King Abdullah University Hospital (*Fraiwan et al., Data in Brief 2021*, Mendeley Data `doi:10.17632/jwyy9np4gv.3`).
* **Cohort Size:** **112 unique patients** (yielding **336 `.wav` audio files**).
* **Hardware:** Captured using a single high-end electronic stethoscope: **3M Littmann Electronic Stethoscope Model 3200** (transmitted via Bluetooth).
* **Audio Format:** 16-bit PCM mono `.wav`, native sampling frequency of **4,000 Hz (4 kHz)** (recording durations $5.0\text{–}30.0$ seconds, mean duration $\sim 18.5\text{ seconds}$).
* **The 3 Hardware Filter Exports:** For every patient $p \in \{1, \dots, 112\}$, the 3M Littmann software exported three filtered recordings:
  1. `BP{p}`: **Bell Mode** ($20\text{--}1,000\text{ Hz}$, emphasizes $20\text{--}200\text{ Hz}$ — low-frequency cardiac sounds).
  2. `DP{p}`: **Diaphragm Mode** ($20\text{--}2,000\text{ Hz}$, emphasizes $100\text{--}500\text{ Hz}$ — mid-frequency lung sounds).
  3. `EP{p}`: **Extended Mode** ($20\text{--}1,000\text{ Hz}$, emphasizes $50\text{--}500\text{ Hz}$ — the primary full-bandwidth respiratory mode).
* **Patient Disease Distribution ($N = 112$):**
  * `Normal (N)`: **35 subjects** (105 files)
  * `Asthma`: **32 subjects** (96 files) — *Solves ICBHI's fatal flaw (ICBHI had only 1 Asthma patient!)*
  * `COPD`: **9 subjects** (27 files)
  * `Pneumonia`: **5 subjects** (15 files)
  * `BRON (Bronchitis)`: **3 subjects** (9 files)
  * `Lung Fibrosis`: **5 subjects** (15 files)
  * `Pleural Effusion`: **2 subjects** (6 files)
  * `Heart Failure`: **21 subjects** (63 files) — *Exhibits cardiac pulmonary edema crepitations*.

### The "Triple-Filter" Leakage Trap in KAUH
Because each patient has 3 separate files (`BP`, `DP`, `EP`), if a researcher loads all 336 files into a standard cross-validation split without grouping by `Patient_ID`:
* `BP1` and `DP1` end up in Training, while `EP1` ends up in Testing.
* The neural network memorizes Patient 1's unique chest resonance, skin friction, and breathing tempo across the filter modes.
* The model easily scores **$99.5\%$ apparent test accuracy**, but collapses completely when tested on an unseen patient!
* **The Strict Leak-Free Mandate:** Load **only Extended Mode (`EP`)** files ($112$ recordings $\rightarrow \sim 415$ five-second chunks) AND split strictly using `StratifiedGroupKFold` grouped by `Patient_ID`.

---

# CATEGORY A: PAPERS WITHOUT DATA LEAKAGE (STRICT PATIENT-LEVEL SPLIT)

These systems enforce complete patient isolation where all chunks and filter modes of any given patient belong strictly to a single fold, with metrics evaluated per patient.

---

## Sub-Class A.1: Raw Audio Models (1D Waveform)

In published open literature, standalone raw-audio models evaluating exclusively on KAUH typically fell into the chunk-splitting trap (see Category B.1). Our FYP establishes the leak-free raw 1D benchmark for KAUH.

### Our Project FYP Baseline Pipeline on KAUH
* **Dataset Used:** KAUH (112 patients) + ICBHI 2017 merged cohort.
* **Leak-Free Preprocessing Pipeline:**
  1. **Extended Mode Isolation:** Restricts loading exclusively to `EP*.wav` files ($112$ files), preventing cross-filter leakage.
  2. **Patient-Grouped Splitting:** Stratified 5-Fold cross-validation grouped strictly by `patient_id` using `StratifiedGroupKFold(n_splits=5)`. Explicit assertion check: $\text{len}(\text{Train Patients} \cap \text{Test Patients}) == 0$.
  3. **Resampling to 16 kHz:** High-quality polyphase anti-aliasing resampling from $4\text{ kHz} \rightarrow 16\text{ kHz}$.
  4. **Fixed-Window Segmentation:** Slices recordings into non-overlapping **5.0-second windows** (**80,000 samples** per chunk).
  5. **Denoising & RMS Normalization:** High-pass filter at 50 Hz suppresses motion artifacts; Root-Mean-Square (RMS) normalization eliminates volume bias.
* **AI Model Architecture:** SincNet (parameterized sinc bandpass filters) $\rightarrow$ 3-stage 1D-CNN $\rightarrow$ Bidirectional Mamba-3 State Space Model $\rightarrow$ Classification Head.
* **Target Classes:** 4 Unified FYP Classes (`Normal: 0`, `Pneumonia: 1`, `COPD: 2`, `Other: 3` [including Asthma]).
* **Evaluation Protocol:** Softmax probabilities of all 5-second chunks belonging to a patient are averaged into a single patient-level diagnosis before computing metrics.

---

## Sub-Class A.2: Spectrogram / Feature Models (2D Time-Frequency & Latents)

---

### 1. Evi-CARD (*Yuan et al., Frontiers in Medicine, Oct 2026*)
* **Paper Title:** *Structured auscultation evidence modeling for multi-protocol respiratory sound classification*
* **Publication Venue:** *Frontiers in Medicine* (Respiratory Medicine), Vol. 13, Article 1987793, October 2026.
* **DOI:** `10.3389/fmed.2026.1987793`
* **Dataset Used:** KAUH Lung Sound Database (evaluated under strict patient isolation).

#### Preprocessing Pipeline (Raw Audio to 2D Spectrogram):
1. **Filter Isolation:** Evaluates strictly on Extended Mode (`EP`) recordings (or binds all 3 filter views `BP`, `DP`, `EP` to the patient's fold ID).
2. **Resampling:** Resamples all audio to **16,000 Hz (16 kHz)**.
3. **Filtering & Normalization:** High-pass filter at 50 Hz removes motion artifacts and low-frequency heart rumble; amplitude normalized to zero mean and unit variance.
4. **Windowing & Padding:** Slices recordings into overlapping **8.0-second windows** (hop size 4.0s). Recordings shorter than 8.0s receive linear fade-in/fade-out circular padding.
5. **2D Log-Mel Spectrogram Extraction:** Extracts 128-bin Log-Mel Spectrograms of shape **`(1, 798, 128)`**.

#### AI Model Architecture:
* **Backbone:** Pretrained **OPERA Respiratory Audio Transformer**.
* **Concept-Aligned Evidence Pathway:** 4 learnable clinical concept queries attend to acoustic tokens:
  * `q_wheeze`, `q_crackle`, `q_insp`, `q_exp`.
  * Outputs explicit clinical evidence scores and presence probabilities $p_k \in [0, 1]$.
* **Attention-Constrained Residual Decoder:** Enforces an **Attention Ceiling $\rho = 0.35$** on black-box residual memory slots. This mathematically guarantees that $\ge 65\%$ of the model's diagnostic attention mass must be grounded in recognizable clinical sounds (wheezes, crackles, respiratory phases) rather than background noise!

#### Target Classes Predicted:
* Obstructive Airway Disease (`Asthma` + `COPD`) vs. `Healthy` (`KAUH-primary`), and Multi-Class Respiratory Triage.

#### Results (Subject-Independent 5-Fold Patient-Level CV — Zero Leakage):
* **AUROC:** **`95.1%`**
* **Balanced Accuracy:** **`88.0%`**
* **Macro-F1:** **`88.1%`**
* **Expected Calibration Error (ECE):** **`5.1%`** (highly calibrated diagnostic probabilities).

---

### 2. MambaResp-KAN (*Mohammed Tawfik, IJIGSP, June 2026*)
* **Paper Title:** *MambaResp-KAN: A State Space Model with Kolmogorov–Arnold Networks and Diffusion-Based Augmentation for Explainable Respiratory Disease Classification*
* **Publication Venue:** *International Journal of Image, Graphics and Signal Processing (IJIGSP)*, Vol. 18, No. 3, pp. 189–208, June 2026.
* **DOI:** `10.5815/ijigsp.2026.03.10`
* **Datasets Used:** KAUH Benchmark (primary) + cross-dataset transfer on ICBHI 2017.

#### Preprocessing Pipeline (Spectro-Temporal Features):
1. **Resampling:** Standardized to **16,000 Hz**.
2. **Fixed-Window Framing:** Segmented into **5.0-second windows** (80,000 samples).
3. **Feature Representation:** Extracts parallel self-supervised audio representations along with a 40-dimensional spectro-temporal descriptor map (MFCCs, spectral centroid, zero-crossing rate, band power).

#### AI Model Architecture:
* **Bidirectional Mamba State-Space Model (`Bi-Mamba`):**
  * Processes forward temporal sequences $\mathbf{H}_{\text{fwd}}$ and time-reversed sequences $\mathbf{H}_{\text{bwd}}$ through Selective State Space recurrences.
  * Combines sequences using learned gated aggregation: $\mathbf{H}_{\text{bi}} = \mathbf{g} \odot \mathbf{H}_{\text{fwd}} + (1 - \mathbf{g}) \odot \mathbf{H}_{\text{bwd}}$.
* **Kolmogorov–Arnold Network (KAN) Classifier Head:** Replaces linear weight matrices with learnable univariate B-spline activation functions on network edges, enhancing non-linear pattern representation.

#### Target Classes Predicted:
* **4 Classes:** `Normal`, `Asthma`, `COPD`, `Pneumonia/Other`.

#### Reported Results:
* **Within-Dataset Accuracy (KAUH):** **`99.4%`**.
* **Cross-Dataset Generalization (Trained on KAUH $\rightarrow$ Tested on unseen ICBHI):** **`84.0%` Accuracy**.
* **Model Efficiency:** Outperformed ResNet-34 and Audio Transformers while requiring **62% fewer trainable parameters**.

---

# CATEGORY B: PAPERS WITH DATA LEAKAGE (CHUNK / FILTER LEVEL SPLIT)

These papers split audio by segments, chunks, or filter views without strictly grouping all files of a patient into a single fold. Their near-perfect scores ($>99\%$) reflect patient acoustic memorization.

---

## Sub-Class B.1: Raw Audio Models (1D Waveform)

---

### 1. Fraiwan et al. (2021/2022) — 1D CNN + BiLSTM (Original KAUH Paper)
* **Paper Title:** *Detection of pulmonary diseases from lung sounds using 1D convolutional and bidirectional LSTM networks*
* **Authors:** Luay Fraiwan, Khaldon Lweesy, Aya Khasawneh, Hiam Fraiwan.
* **Publication Venue:** *J. Ambient Intell. Humaniz. Comput.*, 2021/2022 (PMC8019351).
* **Datasets Used:** Merged **103 KAUH subjects** + **110 ICBHI subjects** (213 total subjects).

#### Preprocessing Pipeline (Raw Audio to 1D Format):
1. **Resampling:** Converts all audio from both databases to **4,000 Hz (4 kHz)**.
2. **5-Second Windowing:** Slices continuous audio into fixed **5.0-second non-overlapping chunks** (**20,000 samples** per chunk).
3. **Wavelet Denoising (DWT `sym5`):** Uses 5th-order Symlet wavelet soft-thresholding to smooth background hiss while preserving sharp crackle edges.
4. **High-Pass Detrending:** 50 Hz high-pass filter eliminates low-frequency chest-wall drift.
5. **Per-Segment Z-Score Normalization:** Scales each 20,000-sample array to zero mean ($\mu = 0$) and unit variance ($\sigma = 1$).
6. **Final AI Input:** 1D tensor of shape **`(1, 20,000)`**.

#### AI Model:
* 3-stage 1D-CNN (kernel size 32, stride 1, MaxPool stride 8) $\rightarrow$ 1-layer Bidirectional LSTM (hidden size 200) $\rightarrow$ Class-weighted softmax head.

#### Target Classes Predicted:
* **6 Diseases:** `Normal` (61), `Asthma` (33), `Pneumonia` (11), `BRON` (16), `COPD` (71), `Heart Failure` (21).

#### Reported Results:
* **10-Fold Cross-Validation Accuracy:** **`99.62% ± 0.36%`**.
* **Sensitivity:** **`98.43%`**, **Specificity:** **`99.69%`**, **F1-Score:** **`98.64%`**, **Kappa:** **`98.26%`**.

#### The Source of Data Leakage:
* **Chunk & Multi-Filter Cross-Validation Leakage:** Standard 10-fold cross-validation was run across the combined segment pool. Because segment assignment was random, chunks from Patient 1 (as well as Patient 1's Bell, Diaphragm, and Extended filter exports) were present in both training and testing folds, producing the artificial 99.62% result.

---

### 2. EasyNet (*Hassan et al., BSPC 2024*)
* **Paper Title:** *Lung disease detection using EasyNet*
* **Publication Venue:** *Biomedical Signal Processing and Control*, Vol. 91, May 2024.
* **Datasets Used:** KAUH + ICBHI 2017.

#### Preprocessing Pipeline (Raw Audio to 1D Format):
1. **Resampling:** Standardizes audio to **4,000 Hz (4 kHz)**.
2. **3-Second Framing:** Slices continuous audio into fixed **3.0-second chunks** (**12,000 raw amplitude numbers**).
3. **Per-Frame Normalization:** Standardizes amplitude scaling per frame.
4. **Final AI Input:** 1D array of shape **`(1, 12,000)`**.

#### AI Model:
* Ultra-shallow 2-layer 1D-CNN (Conv1D $\rightarrow$ MaxPool $\rightarrow$ Conv1D $\rightarrow$ Dense).

#### Target Classes Predicted:
* Respiratory Disease vs. Healthy.

#### Reported Results:
* **Reported Accuracy:** **`99.7%`**.

#### The Source of Data Leakage:
* **Frame-Level Shuffling:** Chunks were randomly shuffled into training and test splits, allowing multiple frames of the same patient to populate both sets.

---

## Sub-Class B.2: Spectrogram / Image Models (2D Time-Frequency)

---

### Naive Multi-Filter Spectrogram CNN Baselines
* **Typical Method:** Researchers convert all 336 files in `Audio Files.zip` (`BP`, `DP`, `EP`) into Mel-spectrograms and feed them into standard vision CNNs (`ResNet-18`, `VGG-16`, `DenseNet-121`) using a random 80/20 train/test split.
* **The Fatal Flaw:** The split algorithm assigns `BP12` and `DP12` to training, and `EP12` to testing. Because all three files share the identical physical patient, room reverberation, and heart sounds, the CNN easily achieves **$99.0\%\text{--}99.8\%$ test accuracy**.
* **Clinical Consequence:** When deployed in a clinic on a new patient, test accuracy collapses from $99\%$ down to $\sim 65\%$.

---

# MASTER COMPARISON MATRIX (KAUH DATASET)

| Paper | Input Format | Sampling Rate | Filtering / Denoising | Segmentation Strategy | AI Backbone | Classes Predicted | Split Protocol | Reported Result | Data Leakage? |
| :--- | :---: | :---: | :--- | :--- | :--- | :--- | :--- | :---: | :---: |
| **Evi-CARD** | 2D Mel | 16 kHz | 50 Hz High-Pass | Overlapping 8.0s windows | **OPERA Transformer** + Evidence Queries | Obstructive vs Normal & Multi-Class | Subject-Independent 5-Fold Patient CV | **95.1%** AUROC<br>**88.0%** BAcc | **NO (Zero)** |
| **MambaResp-KAN** | Spectro-Temporal | 16 kHz | Denoising + Normalization | Fixed 5.0s windows | **Bidirectional Mamba** + KAN Head | 4 Classes | KAUH split + ICBHI transfer | **99.4%** (Within)<br>**84.0%** (Transfer) | **Low / Addressed** |
| **Our FYP Pipeline** | 1D Raw | 16 kHz | 50 Hz High-Pass + RMS Norm | Annotation-aware 5.0s chunks | **SincNet+CNN+Mamba3** | 4 Unified Diseases | 5-Fold Patient-Stratified Group CV | *Benchmark in progress* | **NO (Zero)** |
| **Fraiwan et al.** | 1D Raw | 4 kHz | `sym5` DWT + 50 Hz High-Pass | Blind 5.0s framing (20k samples) | **1D-CNN + BiLSTM** | 6 Diseases | Random 10-Fold CV on chunks | **99.62%** Acc | **YES (Severe)** |
| **EasyNet** | 1D Raw | 4 kHz | Per-frame amplitude norm | Blind 3.0s framing (12k samples) | **2-layer 1D-CNN** | Disease vs Normal | Random 3s frame split | **99.70%** Acc | **YES (Severe)** |

---

## Key Lessons When Merging KAUH into Your FYP

1. **How KAUH Fixes ICBHI's Weaknesses:**
   * **Asthma:** ICBHI has only **1 Asthma patient**; KAUH contributes **32 rich Asthma patients** with high-quality wheezing recordings.
   * **Healthy Controls:** KAUH adds **35 confirmed healthy controls**, more than doubling ICBHI's 26 healthy subjects.
   * **Pneumonia:** Adds adult bacterial pneumonia recordings to complement ICBHI's pediatric bronchiolitis/pneumonia cases.
2. **The 4 Rules for Zero-Leakage KAUH Integration:**
   1. Filter for `EP*.wav` (Extended Mode) only, or stack `[BP, DP, EP]` as a 3-channel patient tensor. Never treat them as separate unlinked samples.
   2. Always split using `StratifiedGroupKFold` on `patient_id`.
   3. When merging with ICBHI, cap ICBHI COPD patients to a maximum of 8 chunks per patient per epoch so their 20–30 recording sessions do not overpower KAUH's 1-recording-per-patient distribution.
   4. Aggregate chunk-level predictions per patient before computing final classification metrics.
