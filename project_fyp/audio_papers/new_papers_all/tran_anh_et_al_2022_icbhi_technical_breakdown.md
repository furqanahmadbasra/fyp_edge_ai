# Technical Reproduction Guide: Multi-Task Learning Neural Networks for Breath Sound Detection and Classification in Pervasive Healthcare (Tran-Anh et al., 2022)

> **Critical Verification Notice (Metadata & Scope Corrections)**
> Before implementing this pipeline, note several major discrepancies between the reference metadata provided in your prompt and the **actual verified paper**:
> 1. **Venue, Volume, DOI & PMCID:** The actual paper is published in *Pervasive and Mobile Computing*, **Volume 86, Article 101685** (published online August 27, 2022), with DOI **`10.1016/j.pmcj.2022.101685`**, **PMCID: `PMC9419997`**, and **PMID: `36061371`**—not Volume 87, Article 101694, or `PMC9551100`.
> 2. **Architecture Scope:** The paper evaluates **SincNet-CNN** and **Residual BiLSTM** (alongside a baseline LSTM) as **separate** multi-task neural networks, not a single hybrid "SincNet-CNN + Residual BiLSTM" model.
> 3. **Task & Classes on ICBHI 2017:** The paper does **not** perform binary respiratory disease diagnosis (e.g., COPD vs. Healthy). On ICBHI 2017, it performs **multi-task adventitious lung sound detection and classification**:
>    - **Task 1 (Detection):** Normal vs. Abnormal sound detection.
>    - **Task 2 (Classification):** Sound classification into **normal, crackle, or wheeze**.
> 4. **Headline Results:** The paper reports **83% for classification and 85% for detection** on ICBHI 2017 (not 82.4% binary disease accuracy).
> 5. **Strict Grounding Policy:** Details explicitly verified from the full-text paper (`PMC9419997`) and official GitHub repository (`PTITLab/Multitask-Breath-Sound`) are distinguished from details that could not be verified from retrieved excerpts (marked `"Not reported / Not verified in retrieved excerpts"`). Any suggested implementation defaults are explicitly labeled as **Recommended Default**.

---

## 1. Paper Metadata, Verification & Summary

### Verified Paper Details
| Field | Verified Information | Source |
| :--- | :--- | :--- |
| **Exact Title** | Multi-task learning neural networks for breath sound detection and classification in pervasive healthcare | PMC9419997 |
| **Authors** | Dat Tran-Anh, Nam Hoai Vu, Khanh Nguyen-Trong, Cuong Pham | PMC9419997 / Google Scholar |
| **Publication Year** | 2022 (Published online: August 27, 2022) | PMC9419997 |
| **Journal / Venue** | *Pervasive and Mobile Computing* (Elsevier), Volume 86, Article 101685 | PMC9419997 |
| **DOI** | `https://doi.org/10.1016/j.pmcj.2022.101685` | PMC9419997 |
| **PubMed Central (Full Text)** | `https://pmc.ncbi.nlm.nih.gov/articles/PMC9419997/` (PMCID: `PMC9419997`, PMID: `36061371`) | PMC9419997 |
| **Official GitHub Repository** | `https://github.com/PTITLab/Multitask-Breath-Sound` | Paper Footnote 1 |

### Research Objective & Target Classes
The authors propose an end-to-end pervasive healthcare system using multi-task learning (MTL) neural networks to **jointly detect and classify breath sounds** in real-time hospital monitoring environments. They evaluate their proposed models on two datasets:
1. **BreathSet (authors' custom Vietnamese hospital dataset):**
   - **Detection Task:** Breath vs. Non-breath.
   - **Classification Task:** Breath sound categories (exact label taxonomy on BreathSet: *Not verified in retrieved excerpts*; see `PTITLab/Multitask-Breath-Sound` README).
2. **ICBHI 2017 (public benchmark dataset):**
   - **Detection Task:** Normal vs. Abnormal respiratory sounds.
   - **Classification Task:** Normal, Crackle, or Wheeze. *(Note: How the 4th ICBHI class—"Both Crackle and Wheeze"—is handled or merged is not explicitly detailed in the retrieved excerpts; verify directly in Section 4 / Table 8 of `PMC9419997`.)*

### Main Contributions
- **Multi-Task Learning (MTL) Formulation:** Jointly trains shared-backbone neural networks to simultaneously perform binary sound detection and multi-class breath sound classification.
- **Noise-Resilient Front-End:** Integrates **RNNoise** (operating at 8 kHz) prior to feature extraction/modeling to suppress real-world clinical and ambient noise.
- **Two Lightweight Neural Architectures:** Proposes a modified **SincNet-CNN** (reduced to a single CNN layer after the SincNet layer to accelerate inference) and a **Residual BiLSTM** network.
- **Pervasive Deployment & Custom Dataset:** Introduces the **BreathSet** dataset (29 recordings from Vietnamese hospitals) and demonstrates a real-time clinical monitoring system.

### Known Limitations
- **Non-Standard ICBHI Split:** Instead of the official ICBHI 60/40 patient-disjoint challenge split, the authors use a custom **70:20:10** train/validation/test split. Direct comparison against papers using the official 60/40 split requires caution.
- **Class Mapping Ambiguity on ICBHI:** The paper explicitly describes ICBHI classification as *"normal, crackle, or wheeze"*, whereas the standard ICBHI 4-class benchmark includes a 4th class (*both crackle and wheeze*).
- **Legacy Software Stack:** The official codebase relies on **Python 3.6.9 / 3.7** and **TensorFlow 2.3.0** (`tensorflow-gpu`), which requires adaptation for modern CUDA/PyTorch or TensorFlow 2.15+ environments.

### Paper vs. Repository Attribution
- **Explicitly Reported in Paper (`PMC9419997`):** ICBHI dataset counts (920 recordings, 126 patients, 330 min, 6,898 cycles), 70:20:10 patient-wise split (starting with 4,892 training samples on ICBHI'17), RNNoise 8 kHz / 20 ms Vorbis window / 50% overlap, MFCC outperforming spectrogram by +4% F1-score, modified SincNet-CNN with 1 CNN layer, Adam optimizer with $10^{-4}$ initial learning rate, MSE + Sparse Categorical Cross-Entropy (SCC) + combined SCC-MSE loss, batch size search space (32, 64, 128), TensorFlow 2.3.0 / Python 3.6.9 / Tesla K80 hardware, and 83% classification / 85% detection results on ICBHI'17.
- **Inferred / Verified from Official GitHub Repository (`PTITLab/Multitask-Breath-Sound`):** Repo contains `training_main_lstm.py` for BiLSTM training and Colab Jupyter notebooks inside `Breath-Code/notebooks` for SincNet-CNN training; environment setup uses `conda` with `python=3.7` and `tensorflow-gpu`; BreathSet file structure (29 `.wav` + 29 `.txt` files with 3 columns: Start time, End time, Status); Multitask SincNet is built based on the original SincNet implementation.

---

## 2. Dataset & Preprocessing Pipeline

### A. ICBHI 2017 Dataset & Original Data Format
The paper evaluates on the standard **ICBHI 2017 Respiratory Sound Database**:
- **Scale:** 920 audio recordings from 126 patients, totaling 330 minutes (~5.5 hours) and **6,898 annotated respiratory cycles**.
- **Audio File Format (`.wav`):** Standard ICBHI 2017 recordings have variable durations (10–90 seconds) and heterogeneous sampling rates ranging from **4 kHz to 44.1 kHz** depending on the recording equipment (AKG C417L microphone, 3M Littmann Classic II SE, 3M Littmann 3200, and WelchAllyn Meditron electronic stethoscopes).
- **File Naming Convention:** Each recording filename encodes 5 underscore-separated metadata fields:
  `<PatientID>_<RecordingIndex>_<ChestLocation>_<AcquisitionMode>_<Equipment>.wav`
- **Annotation File Format (`.txt`):** Every `.wav` file has a paired `.txt` file with the identical base filename containing 4 tab-separated columns per row (one row per respiratory cycle):
  1. `start_time` (seconds)
  2. `end_time` (seconds)
  3. `crackles` (`0` = absent, `1` = present)
  4. `wheezes` (`0` = absent, `1` = present)
- **Target Label Mapping in Tran-Anh et al. (2022):**
  - The paper uses **cycle-level acoustic annotations** (not patient-level disease diagnoses from `patient_diagnosis.csv`).
  - **Detection Head (Binary):**
    - `0` = Normal (`crackles == 0` and `wheezes == 0`)
    - `1` = Abnormal (`crackles == 1` or `wheezes == 1`)
  - **Classification Head (Multi-class):**
    - Normal, Crackle, or Wheeze. *(Note: Verify in `Breath-Code/notebooks` whether cycles with `crackles == 1 and wheezes == 1` are dropped, assigned a 4th class, or mapped to one of the abnormal classes.)*

### B. Chronological Data Preparation & Preprocessing Pipeline

Below is the exact chronological preprocessing workflow verified from the paper. Where exact numeric parameters were not recoverable from retrieved text excerpts, they are marked accordingly.

#### Stage 1: Audio Loading & Cycle Extraction
1. **What is done:** Load raw `.wav` recordings and parse paired `.txt` files to slice individual respiratory cycles using `[start_time, end_time]`.
2. **Why it is necessary:** Each 10–90 s recording contains multiple respiratory cycles with distinct adventitious sound labels.
3. **Method:** Pair `.wav` and `.txt` by filename stem; slice waveform `y[int(start * sr) : int(end * sr)]`.
4. **Input $\rightarrow$ Output:** Raw `.wav` (10–90 s, 4–44.1 kHz) $\rightarrow$ 6,898 variable-length 1D cycle waveforms.
5. **Reported Parameters:** Total cycles = 6,898.
6. **Bug Warning:** Always convert `start_time` and `end_time` using the **native** sampling rate prior to resampling, OR resample the full recording first and then slice using the target sampling rate (8 kHz). Mixing the two causes severe temporal misalignment.

#### Stage 2: Resampling to 8 kHz
1. **What is done:** Resample all recordings/cycles to a uniform **8 kHz** sampling rate.
2. **Why it is necessary:** ICBHI recordings span 4 kHz to 44.1 kHz, and the paper's RNNoise module operates specifically on **8 kHz full-range audio input**. Furthermore, adventitious respiratory sounds (crackles ~350–650 Hz, wheezes ~400–1600 Hz) lie well below the 4 kHz Nyquist frequency of an 8 kHz signal.
3. **Method:** Standard audio resampling (e.g., `librosa.resample` or `scipy.signal.resample`).
4. **Input $\rightarrow$ Output:** Variable sample rate waveform $\rightarrow$ 1D float array at `sr = 8000 Hz`.
5. **Reported Parameters:** `target_sr = 8000` Hz.

#### Stage 3: Noise Cancellation via RNNoise
1. **What is done:** Pass the 8 kHz audio through **RNNoise** (a hybrid DSP/GRU-based real-time noise suppression network) to suppress ambient hospital and sensor noise.
2. **Why it is necessary:** Clinical breath recordings contain substantial background speech, room noise, and stethoscope friction artifacts.
3. **Method:** Framing the 8 kHz audio with a **20 ms window**, **50% overlap** (10 ms hop), sliding over a **Vorbis window**.
4. **Input $\rightarrow$ Output:** Noisy 8 kHz 1D waveform $\rightarrow$ Denoised 8 kHz 1D waveform.
5. **Reported Parameters:**
   - Sample rate: `8 kHz`
   - Window size: `20 ms` (160 samples at 8 kHz)
   - Overlap: `50%` (10 ms / 80 samples hop)
   - Window function: `Vorbis window`
6. **Bug Warning:** Standard off-the-shelf `rnnoise` C libraries default to 48 kHz; ensure you use the paper's 8 kHz configuration or resample appropriately around RNNoise if using a 48 kHz wrapper.

#### Stage 4: Length Standardization (Padding / Cropping / Framing)
1. **What is done:** Standardize variable-length respiratory cycles into fixed-duration tensors for mini-batch training.
2. **Reported Parameters:** Exact target cycle duration and padding strategy (zero-padding vs. cyclic repetition) are **Not reported / Not verified in retrieved excerpts**.
3. **Recommended Default (Not in Paper):** For ICBHI 2017, **cyclic sample repetition (tiling)** to a fixed duration of **6.0 seconds** (or 5.0–6.25 s, covering ~95% of cycles) outperforms zero-padding because zero-padding introduces abrupt silence boundaries that models confuse with breath pauses. Check `training_main_lstm.py` and `Breath-Code/notebooks` in the official repo to verify the authors' exact length handling.

#### Stage 5: Feature Extraction (MFCC vs. Spectrogram vs. SincNet Filtering)
1. **What is done:**
   - The authors evaluated feature representations in **Table 5**, finding that switching from **Spectrogram to MFCC** improved the **F1-score by 4%**.
   - In the paper's architecture overview figures, both **Residual BiLSTM** and **SincNet-CNN** are described with RNNoise and MFCC blocks in their front-end pipeline, while SincNet-CNN additionally applies a **SincNet parameterized bandpass filtering layer**.
2. **Reported Parameters:** Exact `n_mfcc`, `n_fft`, `hop_length`, `n_mels`, and whether delta/delta-delta coefficients are appended are **Not reported / Not verified in retrieved excerpts**.
3. **Recommended Default (Not in Paper):** `n_mfcc = 40`, `n_fft = 512`, `hop_length = 160` (20 ms at 8 kHz) or `80` (10 ms at 8 kHz), with per-utterance or dataset-level z-score normalization (computed strictly on the training fold).

#### Stage 6: Data Augmentation & Class Balancing
- **Reported in Paper:** Explicit audio augmentation (e.g., Mixup, SpecAugment, pitch shift) or oversampling/class-weighting formulas are **Not reported / Not verified in retrieved excerpts**.
- **Recommended Default (Not in Paper):** Because ICBHI 2017 is heavily imbalanced (~53% Normal, ~27% Crackle, ~13% Wheeze, ~7% Both), apply class-balanced loss weights or SpecAugment/time-shift **only on the training split** if you observe low Sensitivity ($S_e$).

---

## 3. Data Splitting & Leakage Prevention

### Split Ratio & Granularity
- **Split Ratio:** **70% Training : 20% Validation : 10% Testing**.
- **Split Granularity:** **Strict Patient-Level Split**—patients are partitioned disjointly across train, validation, and test sets so that recordings/cycles from the same patient do not leak across splits.
- **Reported Counts:**
  - **BreathSet:** 2,099 train / 609 validation / 301 test samples from **20 / 4 / 3 patients**.
  - **ICBHI 2017:** **4,892 training samples** (70% of ~6,898 cycles). The exact validation/test cycle counts and exact patient counts (out of 126 total patients) immediately following `"and 4,892"` were truncated in the retrieved excerpt (**Not verified in retrieved excerpts**; expected ~1,380 val / ~626 test cycles across ~88 / ~25 / ~13 patients).
- **Official ICBHI 60/40 Split:** **Not used** as the primary split (the paper uses 70:20:10 instead).
- **Cross-Validation:** **Not reported / Not verified in retrieved excerpts** (appears to be a fixed 70:20:10 hold-out split rather than k-fold CV).

### Leakage Prevention Rule
To prevent patient data leakage on ICBHI 2017:
1. Extract `PatientID` from the first token of every `.wav` filename (`filename.split('_')[0]`).
2. Group all 920 recordings and 6,898 cycles by `PatientID` (126 unique patients).
3. Split the **126 unique PatientIDs** into 70% train / 20% val / 10% test (stratified by cycle class distribution if possible) using `GroupShuffleSplit` or `StratifiedGroupKFold`.
4. Fit any feature scalers (`StandardScaler`) **exclusively on the training set** and apply the learned mean/std to validation and test sets.

---

## 4. Layer-by-Layer Model Architecture & Tensor Flow

The paper proposes and evaluates **two primary multi-task neural architectures** (plus a baseline LSTM). Both share a common multi-task paradigm: a shared feature-extraction backbone followed by **two parallel output heads** (Head 1: Binary Detection; Head 2: Multi-Class Classification).

### Architecture 1: Modified SincNet-CNN (Multi-Task)
According to the paper:
- **Design Rationale:** Standard SincNet uses multiple convolutional layers after the SincNet layer. *"To speed up the computation time, we used a modified version of SincNet-CNN, which has only 1 CNN layer after the SincNet layer"*.
- **Main Components Reported in Paper:**
  1. **Front-End:** RNNoise denoising (8 kHz, 20 ms Vorbis window, 50% overlap). *(Note: Verify in `Breath-Code/notebooks` whether the SincNet layer consumes denoised 1D waveforms directly or MFCC frames, as the paper's caption mentions RNNoise + MFCC while the SincNet text describes filtering the input signal with predefined parameterized sinc bandpass filters.)*
  2. **Layer 1 — SincNet Layer:** Parameterized 1D bandpass filters defined by learnable low and high cutoff frequencies $(f_1, f_2)$ using the sinc function:
     $$g[n, f_1, f_2] = 2 f_2 \operatorname{sinc}(2\pi f_2 n) - 2 f_1 \operatorname{sinc}(2\pi f_1 n)$$
     multiplied by a Hamming window. *(Exact number of sinc filters $N_f$ and filter length $L$: **Not reported / Not verified in retrieved excerpts**; original SincNet defaults are $N_f = 80$, $L = 251$ — **Recommended Default**, check `Breath-Code/notebooks`.)*
  3. **Layer 2 — Single 1D CNN Layer:** Only **1 convolutional layer** follows the SincNet layer (followed by pooling/normalization/activation; exact channel count, kernel size, stride, and activation are **Not reported / Not verified in retrieved excerpts**).
  4. **Multi-Task Classification Heads:** Fully connected (Dense) layers terminating in **Softmax** activations for:
     - **Detection Branch:** 2 output units (Normal vs. Abnormal).
     - **Classification Branch:** 3 output units (Normal, Crackle, Wheeze) (or 4 units if evaluating standard 4-class ICBHI).

#### Conceptual Tensor Flow — Modified SincNet-CNN
```text
Input Audio (8 kHz, denoised via RNNoise)
   Shape: (Batch, T_samples, 1)  [e.g., (B, 48000, 1) for 6s @ 8kHz]
                  |
                  v
+----------------------------------------------------------+
|  SincNet Bandpass Filtering Layer                        |
|  Learnable (f1, f2) bandpass filters + Windowing         |
|  + MaxPool1D + LayerNorm/BatchNorm + Activation          |
|  Shape: (Batch, T_1, C_sinc)   [exact C_sinc: check repo]|
+----------------------------------------------------------+
                  |
                  v
+----------------------------------------------------------+
|  Single 1D CNN Layer (Modified SincNet-CNN)              |
|  Conv1D + Pooling + Normalization + Activation           |
|  Shape: (Batch, T_2, C_cnn)    [exact C_cnn: check repo] |
+----------------------------------------------------------+
                  |
                  v
+----------------------------------------------------------+
|  Flatten / Global Pooling + Shared Dense Layer(s)        |
|  Shape: (Batch, D_shared)                                |
+----------------------------------------------------------+
           |                                |
           v                                v
+-----------------------+        +-------------------------+
|  Detection Head       |        |  Classification Head    |
|  Dense(2) + Softmax   |        |  Dense(3) + Softmax     |
|  (Normal / Abnormal)  |        |  (Normal/Crackle/Wheeze)|
|  Shape: (Batch, 2)    |        |  Shape: (Batch, 3)      |
+-----------------------+        +-------------------------+
```

---

### Architecture 2: Residual BiLSTM (Multi-Task)
According to the paper:
- **Main Components Reported in Paper:**
  1. **Block 1 — RNNoise:** Noise cancellation on 8 kHz audio (20 ms Vorbis window, 50% overlap).
  2. **Block 2 — MFCC Feature Extraction:** Converts denoised audio into a sequence of MFCC feature vectors.
  3. **Blocks 3 & 4 — Residual BiLSTM Stack:** Bidirectional LSTM layers (composed of forward and backward hidden states) augmented with **residual skip connections** to mitigate vanishing gradients and preserve lower-level acoustic features.
  4. **Multi-Task Output Heads:** Shared representation fed into parallel Dense + Softmax heads for Detection and Classification.
- **Unverified Layer Hyperparameters:** Exact number of BiLSTM hidden units per direction, number of stacked residual BiLSTM blocks, dropout rate, and intermediate Dense layer sizes are **Not reported / Not verified in retrieved excerpts** (inspect `training_main_lstm.py` in `PTITLab/Multitask-Breath-Sound`).

#### Conceptual Tensor Flow — Residual BiLSTM
```text
Input Audio (8 kHz) --> RNNoise (20ms Vorbis, 50% overlap)
                              |
                              v
                     MFCC Feature Extractor
               Shape: (Batch, T_frames, N_mfcc)
                              |
                              v
+----------------------------------------------------------+
|  BiLSTM Block 1 (Forward LSTM + Backward LSTM)           |
|  Shape: (Batch, T_frames, 2 * H)                         |
+----------------------------------------------------------+
                  |                       | (Residual Skip)
                  v                       |
+-----------------------------------------v----------------+
|  BiLSTM Block 2 + Residual Addition (x + F(x))           |
|  Shape: (Batch, T_frames, 2 * H)                         |
+----------------------------------------------------------+
                              |
                              v
             Temporal Pooling / Last Hidden State
                      Shape: (Batch, D)
               |                             |
               v                             v
+-----------------------+        +-------------------------+
|  Detection Head       |        |  Classification Head    |
|  Dense(2) + Softmax   |        |  Dense(3) + Softmax     |
|  Shape: (Batch, 2)    |        |  Shape: (Batch, 3)      |
+-----------------------+        +-------------------------+
```

---

## 5. Training Procedure & Hyperparameters

| Hyperparameter / Setting | Value Reported in Paper | Status / Notes |
| :--- | :--- | :--- |
| **Framework & Python** | TensorFlow **2.3.0**, Python **3.6.9** (Repo README specifies `python=3.7`, `tensorflow-gpu`) | Verified |
| **Hardware** | **12 GB NVIDIA Tesla K80 GPU**, Intel 2.3 GHz Xeon CPU | Verified |
| **Optimizer** | **Adam** | Verified |
| **Initial Learning Rate** | **$10^{-4}$** (`0.0001`), described as self-adjusting (via Adam) | Verified |
| **Adam $\beta_1, \beta_2, \epsilon$** | Mentioned in text (exact symbols stripped in snippet; TensorFlow defaults: $\beta_1=0.9, \beta_2=0.999, \epsilon=10^{-7}$) | Partially verified |
| **Loss Functions** | Three loss configurations evaluated: **Mean Squared Error (MSE)**, **Sparse Categorical Cross-Entropy (SCC)** *(spelled "Parse categorical cross entropy" in PMC text)*, and the **average of the two (SCC-MSE loss)** | Verified |
| **Batch Size** | Tuned over **{32, 64, 128}** (exact winning value per model: *Not verified in retrieved excerpts*) | Verified search space |
| **Number of Epochs** | Not reported / Not verified in retrieved excerpts | **Recommended Default:** 50–100 with Early Stopping (patience = 10–15) |
| **Weight Decay / Dropout** | Not reported / Not verified in retrieved excerpts | Check `training_main_lstm.py` & notebooks |
| **Label Encoding** | Integer class indices (implied by **Sparse** Categorical Cross-Entropy) | Verified via loss function |
| **Pretrained Weights** | None (trained from scratch on BreathSet / ICBHI'17, except pretrained RNNoise denoiser) | Verified |

### Multi-Task Loss Formulation
Using Sparse Categorical Cross-Entropy (SCC) and MSE (as reported in the paper):
$$\mathcal{L}_{\text{SCC-MSE}} = \frac{1}{2}\left(\mathcal{L}_{\text{SCC}} + \mathcal{L}_{\text{MSE}}\right)$$
For multi-task learning with Detection ($y_{\text{det}}$) and Classification ($y_{\text{cls}}$) heads:
$$\mathcal{L}_{\text{total}} = \alpha \mathcal{L}_{\text{det}}(\hat{y}_{\text{det}}, y_{\text{det}}) + \beta \mathcal{L}_{\text{cls}}(\hat{y}_{\text{cls}}, y_{\text{cls}})$$
*(Exact task weights $\alpha, \beta$ are not verified in retrieved excerpts; **Recommended Default:** $\alpha = 0.5, \beta = 0.5$ or $1.0, 1.0$.)*

---

## 6. Evaluation Protocol & Reported Results

### Evaluation Metrics Used in the Paper
- **Paper's Reported Metrics:** **Precision, Recall, and F1-score** (plus Confusion Matrices in Table 7 for BreathSet and Table 8 for ICBHI'17).
- **Standard ICBHI Challenge Metrics (for benchmarking your FYP against the wider literature):**
  Although Tran-Anh et al. emphasize Precision/Recall/F1, for your FYP you should **also** compute the official ICBHI 2017 metrics:
  $$\text{Sensitivity } (S_e) = \frac{C_{\text{correct}} + W_{\text{correct}} + B_{\text{correct}}}{C_{\text{total}} + W_{\text{total}} + B_{\text{total}}}$$
  $$\text{Specificity } (S_p) = \frac{N_{\text{correct}}}{N_{\text{total}}}$$
  $$\text{ICBHI Score } (A_S) = \frac{S_e + S_p}{2}$$
  where $N, C, W, B$ denote Normal, Crackle, Wheeze, and Both cycles respectively.

### Verified Results Reported in the Paper
| Experiment / Finding | Reported Result | Source |
| :--- | :--- | :--- |
| **Feature Ablation (Table 5)** | Switching from Spectrogram to **MFCC** increased **F1-score by +4%** | PMC9419997 |
| **ICBHI 2017 — Detection Task (Normal vs. Abnormal)** | **85%** (proposed model) | PMC9419997 |
| **ICBHI 2017 — Classification Task (Normal / Crackle / Wheeze)** | **83%** (proposed model) | PMC9419997 |
| **Per-Model Breakdown (Table 6: LSTM vs. SincNet-CNN vs. Residual BiLSTM)** | Exact cell values not retrieved from PMC HTML table | Inspect Table 6 in `PMC9419997` |
| **ICBHI 2017 Confusion Matrix (Table 8)** | Exact cell values not retrieved from PMC HTML table | Inspect Table 8 in `PMC9419997` |

---

## 7. End-to-End Reproduction Blueprint & Pseudocode

### A. Environment & Dependencies
To reproduce the paper's native setup (or modernize it cleanly in PyTorch):
- **Native Paper Stack (Legacy):** `python==3.7`, `tensorflow-gpu==2.3.0`, `librosa`, `numpy`, `scipy`, `scikit-learn`.
- **Recommended Modern Stack (PyTorch / TensorFlow 2.15+):** `python>=3.10`, `torch>=2.1`, `torchaudio`, `librosa>=0.10`, `soundfile`, `scikit-learn`, `numpy`, `pandas`.

### B. Recommended Project Folder Structure
```text
icbhi-multitask-repro/
├── data/
│   ├── raw/
│   │   ├── audio_and_txt_files/      # 920 .wav + 920 .txt files
│   │   └── patient_diagnosis.csv     # Reference only (not used for sound labels)
│   ├── splits/
│   │   └── patient_split_70_20_10.csv
│   └── processed/                    # Denoised 8kHz cycles & cached MFCCs
├── src/
│   ├── dataset.py                    # Cycle slicing, padding/tiling, PyTorch Dataset
│   ├── preprocessing.py              # Resampling (8kHz), RNNoise wrapper, MFCCs
│   ├── splits.py                     # Strict patient-wise 70/20/10 & official 60/40
│   ├── models/
│   │   ├── sincnet_cnn.py            # Parameterized SincConv1d + 1 CNN + 2 MTL heads
│   │   └── residual_bilstm.py        # Residual BiLSTM + 2 MTL heads
│   ├── losses.py                     # SCC, MSE, and SCC-MSE multi-task loss
│   ├── metrics.py                    # Precision, Recall, F1 + Official ICBHI Se, Sp, Score
│   └── train.py                      # Training, validation, checkpointing
└── evaluate.py                       # Strict held-out test set evaluation
```

### C. Data Linking & Pipeline Pseudocode

#### 1. Patient-Wise Split & Cycle Extraction (`splits.py` & `preprocessing.py`)
```python
def build_icbhi_manifest(raw_dir):
    """
    Input:  Path to folder containing 920 .wav and 920 .txt files
    Output: DataFrame with [patient_id, wav_path, start, end, det_label, cls_label]
    """
    rows = []
    for txt_path in sorted(glob(f"{raw_dir}/*.txt")):
        stem = Path(txt_path).stem
        patient_id = stem.split("_")[0]           # e.g., '101' from '101_1b1_Al_sc_Meditron'
        wav_path = Path(raw_dir) / f"{stem}.wav"
        for start, end, crackle, wheeze in parse_txt(txt_path):
            det_label = 0 if (crackle == 0 and wheeze == 0) else 1
            # Standard 4-class mapping: 0=Normal, 1=Crackle, 2=Wheeze, 3=Both
            # (If replicating exact 3-class text, verify how 'Both' is handled in repo)
            cls_label = 0 if (crackle == 0 and wheeze == 0) else \
                        1 if (crackle == 1 and wheeze == 0) else \
                        2 if (crackle == 0 and wheeze == 1) else 3
            rows.append((patient_id, str(wav_path), start, end, det_label, cls_label))
    return pd.DataFrame(rows, columns=["patient_id", "wav_path", "start", "end", "det_label", "cls_label"])

def patient_wise_split(df, train_ratio=0.70, val_ratio=0.20, test_ratio=0.10, seed=42):
    """
    Guarantees ZERO patient overlap across train, val, and test splits.
    """
    unique_patients = df["patient_id"].unique()
    # Shuffle and partition unique_patients into 70% / 20% / 10%
    # Assert set(train_p).isdisjoint(val_p) and set(train_p).isdisjoint(test_p)
    ...
```

#### 2. Audio Preprocessing & Feature Extraction (`preprocessing.py`)
```python
def preprocess_cycle(wav_path, start_s, end_s, target_sr=8000, target_sec=6.0):
    """
    Input:  wav_path, cycle timestamps in seconds
    Output: denoised_wave (shape: [target_sr * target_sec]),
            mfcc (shape: [T_frames, n_mfcc])
    """
    y, sr = librosa.load(wav_path, sr=None, mono=True)
    cycle = y[int(start_s * sr) : int(end_s * sr)]
    cycle_8k = librosa.resample(cycle, orig_sr=sr, target_sr=target_sr)

    # Apply RNNoise denoising (20ms Vorbis window, 50% overlap at 8kHz)
    denoised = apply_rnnoise_8khz(cycle_8k, win_ms=20, overlap=0.5)

    # Fix length via cyclic repetition (Recommended Default over zero-padding)
    target_len = int(target_sr * target_sec)
    denoised = tile_or_crop(denoised, target_len)

    # Extract MFCCs (Recommended Default: n_mfcc=40, n_fft=512, hop_length=80)
    mfcc = librosa.feature.mfcc(y=denoised, sr=target_sr, n_mfcc=40, n_fft=512, hop_length=80).T
    return denoised, mfcc
```

#### 3. Multi-Task Training Step (`train.py`)
```python
def training_step(model, batch, optimizer, scc_fn, mse_fn):
    """
    batch: (x, y_det, y_cls)
      - x:     (B, T, 1) for SincNet-CNN  OR  (B, T_frames, n_mfcc) for Residual BiLSTM
      - y_det: (B,) integer in {0, 1}
      - y_cls: (B,) integer in {0, 1, 2} (or {0, 1, 2, 3})
    """
    logits_det, logits_cls = model(x)
    probs_det = softmax(logits_det, dim=-1)
    probs_cls = softmax(logits_cls, dim=-1)

    # Paper's SCC-MSE loss: average of Sparse Categorical Cross-Entropy and MSE
    loss_det = 0.5 * (scc_fn(logits_det, y_det) + mse_fn(probs_det, one_hot(y_det, 2)))
    loss_cls = 0.5 * (scc_fn(logits_cls, y_cls) + mse_fn(probs_cls, one_hot(y_cls, num_cls)))
    loss = loss_det + loss_cls

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()
```

---

## 8. Paper vs. Code Discrepancies, Pitfalls & Verification Checklist

### Documented Discrepancies to Verify Locally
1. **Python Version:** Paper reports **Python 3.6.9** (TensorFlow 2.3.0), while the GitHub README instructs `conda create -n breath-env -y python=3.7`.
2. **SincNet-CNN Input Representation:** The paper's Figure caption references RNNoise + MFCC blocks, whereas the SincNet-CNN section describes filtering raw audio signals using parameterized bandpass sinc filters. Inspect the notebooks inside `Breath-Code/notebooks` in `PTITLab/Multitask-Breath-Sound` before coding to confirm the exact input tensor fed into the SincNet layer.
3. **3-Class vs. 4-Class ICBHI Mapping:** The paper states *"classify them as normal, crackle, or wheeze"*. Verify in Table 8 of `PMC9419997` and the repo notebooks how ICBHI cycles labeled with *both* crackles and wheezes (`1, 1`) are handled.

### Top Pitfalls That Ruin ICBHI 2017 Results
1. **Patient Data Leakage:** Splitting at the cycle or recording level causes validation accuracy to skyrocket (>90%) while true patient-generalized test accuracy collapses. Always split strictly by `PatientID`.
2. **Sample Rate Mismatch Before Slicing:** ICBHI `.wav` files vary from 4 kHz to 44.1 kHz. Slicing with a hardcoded sample rate (e.g., assuming 44.1 kHz for all files) silently slices the wrong audio segments and destroys labels.
3. **Zero-Padding Artifacts:** Zero-padding short 1.5 s cycles to 6–8 s creates sharp artificial silence edges that dominate CNN/BiLSTM activations. Use cyclic repetition (tiling) instead.
4. **Severe Class Imbalance Collapse:** Without monitoring per-class recall or $S_e$/$S_p$, models can predict "Normal" almost exclusively and still report ~53%+ accuracy while having near-zero Sensitivity ($S_e$). Always track **both $S_e$ and $S_p$** (and macro F1) every epoch.
5. **Comparing 70:20:10 Against Official 60:40:** The official ICBHI 60/40 test split is notoriously harder (different recording devices/hospitals) than random patient-wise 70:20:10 splits. Report results on **both** if you want your FYP thesis to be bulletproof.

### Pre-Training Verification Checklist
- [ ] Confirmed `len(set(train_patients) & set(val_patients)) == 0` and `len(set(train_patients) & set(test_patients)) == 0`.
- [ ] Confirmed total extracted cycles across all 920 files equals **6,898**.
- [ ] Verified every `.wav` file is loaded with its native `sr` before slicing, then resampled cleanly to **8,000 Hz**.
- [ ] Verified RNNoise runs cleanly at 8 kHz (20 ms window, 50% overlap, Vorbis window) without introducing NaNs or clipping.
- [ ] Confirmed feature normalization statistics (mean/std) are computed **only** on the training split.
- [ ] Inspected `training_main_lstm.py` and `Breath-Code/notebooks` in `PTITLab/Multitask-Breath-Sound` to lock down exact hidden sizes, filter counts, and `Both`-class handling.
- [ ] Verified Adam optimizer starts at `lr=1e-4` with the SCC-MSE multi-task loss.
- [ ] Confirmed evaluation script outputs **Precision, Recall, Macro F1**, **Confusion Matrix**, and **Official ICBHI $S_e$, $S_p$, and Score** strictly on the held-out test set.

---

## 9. Direct Links & Verified References

1. **Full-Text Paper (PubMed Central — Open Access):**
   Dat Tran-Anh, Nam Hoai Vu, Khanh Nguyen-Trong, Cuong Pham (2022). *Multi-task learning neural networks for breath sound detection and classification in pervasive healthcare*. Pervasive and Mobile Computing, Volume 86, Article 101685.
   - PMC Full Text: `https://pmc.ncbi.nlm.nih.gov/articles/PMC9419997/`
   - DOI: `https://doi.org/10.1016/j.pmcj.2022.101685`
   - PMID: `36061371`
2. **Official GitHub Repository (Authors' Code & BreathSet Dataset):**
   - `https://github.com/PTITLab/Multitask-Breath-Sound`
3. **ICBHI 2017 Respiratory Sound Database Reference:**
   - 920 recordings, 126 patients, 6,898 respiratory cycles (330 min / 5.5 hours), sampling rates 4 kHz–44.1 kHz.