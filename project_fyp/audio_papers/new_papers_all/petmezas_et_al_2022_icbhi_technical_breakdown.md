# Technical Reproduction Guide: Automated Lung Sound Classification Using a Hybrid CNN-LSTM Network and Focal Loss Function (Petmezas et al., Sensors 2022)

> **Critical Verification Notice (Metadata & Scope Corrections)**
> Before implementing this pipeline, note several major discrepancies between the reference metadata provided in your prompt and the **actual verified paper** by the ICBHI Challenge Organizing Committee authors (Petmezas, Rocha, Paiva, Maglaveras, et al.):
> 1. **DOI & PMCID Mismatch:** The DOI in your prompt (`10.3390/s22072680`) belongs to an unrelated Raman spectroscopy paper (*Novel Probe for Thermally Controlled Raman Spectroscopy Using Online IR Sensing and Emissivity Measurements*, Calvagna et al., 2022), and `PMC8999818` belongs to an unrelated orthopedics paper (*Dislocation Arthropathy of the Shoulder*, 2022).
> 2. **Actual Verified Paper:** The real 2022 *Sensors* (MDPI) paper by Petmezas, Rocha, Paiva, and Maglaveras on ICBHI 2017 is titled **"Automated Lung Sound Classification Using a Hybrid CNN-LSTM Network and Focal Loss Function"**, published in ***Sensors* 2022, Volume 22, Issue 3, Article 1232** (February 6, 2022), with DOI **`https://doi.org/10.3390/s22031232`**, **PMCID: `PMC8838187`**, and **PMID: `35161977`**.
> 3. **Input Representation & Architecture:** The paper does **not** use a raw 1D-CNN or 1D-CNN+GRU on raw waveforms. It converts 4 kHz respiratory cycles into **2D RGB STFT spectrogram images ($75 \times 50 \times 3$)** using a **Hanning window**, and feeds them into a **Hybrid 2D CNN-LSTM** network trained with **Focal Loss**.
> 4. **Task & Verified Results:** The paper performs **4-class adventitious lung sound classification** (Normal, Crackles, Wheezes, Both) on ICBHI 2017—not disease classification. On the **official 60/40 patient-disjoint split**, it achieves **Sensitivity = 47.37%, Specificity = 82.46%, ICBHI Score = 64.92%, and Accuracy = 73.69%** (far stronger than the 50.2% / 54.8% listed in the prompt).
> 5. **Strict Grounding Policy:** Every detail explicitly verified from `PMC8838187` / `10.3390/s22031232` is reported verbatim. Any low-level layer counts or parameters not recoverable from retrieved text excerpts are explicitly marked `"Not reported / Not verified in retrieved excerpts"`, and any suggested defaults are clearly labeled as **Recommended Default**.

---

## 1. Paper Metadata, Verification & Summary

### Verified Paper Details
| Field | Verified Information | Source |
| :--- | :--- | :--- |
| **Exact Title** | Automated Lung Sound Classification Using a Hybrid CNN-LSTM Network and Focal Loss Function | `PMC8838187` / MDPI |
| **Complete Author List** | Georgios Petmezas, Grigorios-Aris Cheimariotis, Leandros Stefanopoulos, Bruno Rocha, Rui Pedro Paiva, Aggelos K. Katsaggelos, Nicos Maglaveras | `PMC8838187` |
| **Publication Year** | 2022 (Published: February 6, 2022) | `PMC8838187` |
| **Journal / Venue** | *Sensors* (MDPI, Basel, Switzerland), Volume 22, Issue 3, Article 1232 (Special Issue: *Physiological Sound Acquisition and Processing, Volume II*) | `PMC8838187` |
| **DOI** | `https://doi.org/10.3390/s22031232` | Verified |
| **PubMed Central (Full Text)** | `https://pmc.ncbi.nlm.nih.gov/articles/PMC8838187/` (PMCID: `PMC8838187`, PMID: `35161977`) | Verified |
| **Official GitHub Repository** | None linked in the published paper (*Not reported*) | Verified |

### Research Objective & Target Classes
The authors design an automated deep learning system to classify individual respiratory cycles from lung auscultation recordings into **4 adventitious lung sound categories** defined by the ICBHI 2017 Scientific Challenge:
1. **Normal** (3,642 cycles — 52.80%)
2. **Crackles** (1,864 cycles — 27.02%)
3. **Wheezes** (886 cycles — 12.84%)
4. **Both Crackles and Wheezes** (506 cycles — 7.34%)

*Clarification:* This is strictly **cycle-level respiratory sound classification**, not patient-level disease diagnosis (e.g., COPD/Asthma/Pneumonia).

### Main Contributions
- **Hybrid CNN-LSTM Architecture:** Uses a 2D CNN front-end to extract deep time-frequency representations from STFT spectrograms and reduce spatial dimensionality, followed by an LSTM back-end to capture temporal dependencies across the respiratory cycle.
- **Focal Loss for Class Imbalance:** Applies the **Focal Loss (FL)** function to down-weight easy/majority-class examples (Normal) and focus gradient updates on hard/minority adventitious classes (Wheezes and Both).
- **Comprehensive Multi-Protocol Evaluation:** Benchmarks the exact same architecture across **three** patient-aware splitting protocols: (1) Official ICBHI 60/40 split, (2) Interpatient 10-fold cross-validation, and (3) Leave-One-Out cross-validation.
- **Compact, Low-Sample-Rate Pipeline:** Demonstrates that downsampling all ICBHI audio to **4,000 Hz** (preserving the 0–2,000 Hz clinical respiratory band) and standardizing cycles to **2.7 seconds** yields strong generalization.

### Known Limitations
- **Sensitivity–Specificity Gap on Official 60/40 Split:** Specificity reaches **82.46%**, whereas Sensitivity is **47.37%**, highlighting the persistent difficulty of generalizing rare abnormal classes (*Wheezes* and *Both*) to unseen patients and unseen recording devices in the official test set.
- **Cropping Long Cycles to 2.7 s:** Truncating cycles longer than 2.7 s to their first 2.7 s may discard adventitious sounds (especially late-inspiratory crackles or expiratory wheezes) occurring near the end of long breaths.
- **No Official Public Code Repository:** Exact layer-by-layer filter counts and Focal Loss $\alpha, \gamma$ values must be confirmed directly from Section 3 / Table 1 of the full MDPI PDF (`https://www.mdpi.com/1424-8220/22/3/1232`).

---

## 2. Dataset & Preprocessing Pipeline

### A. ICBHI 2017 Dataset & Original Data Format
- **Database:** ICBHI 2017 Respiratory Sound Database, collected by two research teams in Portugal and Greece.
- **Scale:** **5.5 hours** of recordings, **920 `.wav` audio files**, **126 subjects**, and **6,898 manually annotated respiratory cycles**.
- **Class Distribution (Verified):**
  - Normal: **3,642**
  - Crackles: **1,864**
  - Wheezes: **886**
  - Both Crackles and Wheezes: **506**
  - Total: **6,898**
- **Audio Properties:** Variable sampling rates between **4,000 Hz and 44,100 Hz** across 4 recording devices (AKG C417L, Littmann Classic II SE, Littmann 3200, Meditron); variable recording durations (10–90 s); respiratory cycle durations range from **0.2 s to 16 s** with a mean of **2.7 s**.
- **File Pairing & Annotation Format:**
  - Filename format: `<PatientID>_<RecordingIndex>_<ChestLocation>_<AcquisitionMode>_<Equipment>.wav`
  - Paired `.txt` file: 4 tab-separated columns per line (`start_time`, `end_time`, `crackle_flag`, `wheeze_flag`).

### B. Chronological Data Preparation & Preprocessing Pipeline

#### Stage 1: Resampling to 4,000 Hz
1. **What is done:** Resample all 920 `.wav` recordings from their native sampling rates (4 kHz–44.1 kHz) to a uniform **4,000 Hz**.
2. **Why it is necessary:** Harmonizes multi-device recordings and removes high-frequency noise; as the authors state, *"the signal of interest lies below 2000 Hz, [so] it was safe to resample all recordings at 4000 Hz"* (Nyquist frequency = 2,000 Hz).
3. **Input $\rightarrow$ Output:** Native `.wav` (4–44.1 kHz) $\rightarrow$ 1D mono float signal at `sr = 4000 Hz`.
4. **Reported Parameters:** `target_sr = 4000` Hz.

#### Stage 2: Respiratory Cycle Segmentation
1. **What is done:** Slice each resampled 4,000 Hz recording into individual respiratory cycles using the expert-annotated `start_time` and `end_time` timestamps in the paired `.txt` file.
2. **Why it is necessary:** Labels (`Normal`, `Crackle`, `Wheeze`, `Both`) are defined at the individual respiratory cycle level.
3. **Input $\rightarrow$ Output:** 920 continuous recordings $\rightarrow$ **6,898** variable-duration 1D respiratory cycle waveforms (0.2 s to 16 s, average 2.7 s).
4. **Bug Warning:** Since resampling happens *before* slicing in Figure 1 of the paper, multiply `start_time` and `end_time` by `4000` (the post-resampling rate) when indexing the resampled array.

#### Stage 3: Fixed-Duration Standardization (2.7 Seconds)
1. **What is done:** Standardize every cycle to an exact duration of **2.7 seconds** ($2.7 \times 4000 = 10,800$ samples) using a **twofold strategy**:
   - **If duration $> 2.7\text{ s}$:** Crop the signal, **preserving the first 2.7 seconds**.
   - **If duration $< 2.7\text{ s}$:** Expand the signal to 2.7 seconds using **sample padding** (cyclic repetition of the cycle samples, citing [32]).
2. **Why it is necessary:** CNN-LSTM networks require fixed-size input tensors; sample padding avoids artificial zero-padding silence artifacts that distort spectrogram edges.
3. **Input $\rightarrow$ Output:** Variable-length 1D cycle $\rightarrow$ Fixed 1D array of length **10,800 samples** (`2.7 s @ 4 kHz`).
4. **Reported Parameters:** `target_duration = 2.7` s (`10,800` samples at 4 kHz).

#### Stage 4: 2D STFT RGB Spectrogram Transformation
1. **What is done:** Transform each fixed-length 1D respiratory cycle (10,800 samples) into a **2D RGB spectrogram image of size $75 \times 50$ pixels** using the **Short-Time Fourier Transform (STFT)** with a **Hanning window**.
2. **Why it is necessary:** Captures non-stationary time-frequency energy distributions of crackles (short, broadband explosive transients) and wheezes (continuous, narrowband tonal harmonics) in a format suited for 2D CNN feature extraction.
3. **Mathematical Formula:**
   $$\operatorname{STFT}\{x[n]\}(m, \omega) = \sum_{n=-\infty}^{\infty} x[n] w[n - m] e^{-j\omega n}$$
   where $w[\cdot]$ is the **Hanning window**.
4. **Input $\rightarrow$ Output:** 1D waveform `(10800,)` $\rightarrow$ 2D RGB spectrogram image `(75, 50, 3)` (Keras channels-last) or `(3, 75, 50)` (PyTorch channels-first).
5. **Reported Parameters:**
   - Window function: **Hanning window**
   - Output image dimensions: **$75 \times 50$ pixels, RGB (3 channels)**
   - Exact `n_fft` and `hop_length` prior to resizing to $75 \times 50$: *Not reported / Not verified in retrieved excerpts*.
   - **Recommended Default (Not in Paper):** `n_fft = 256` (64 ms at 4 kHz), `hop_length = 128` (50% overlap, 32 ms), colormap `viridis` or `jet` resized to `(75, 50, 3)` and normalized to `[0, 1]`.

---

## 3. Data Splitting & Leakage Prevention

Petmezas et al. (2022) rigorously evaluate their model across **three distinct patient-aware splitting strategies**:

1. **Official ICBHI 60/40 Split:**
   - Uses the official ICBHI 2017 challenge split file (`ICBHI_challenge_train_test.txt`).
   - **Granularity:** Strictly **patient-disjoint** (no patient appears in both the 60% training set and 40% test set).
   - **Scale:** 60% of recordings/patients for training (~4,142 cycles from 79 patients), 40% for testing (~2,756 cycles from 47 patients).
2. **Interpatient 10-Fold Cross-Validation:**
   - Partitions the 126 patients into 10 disjoint folds.
   - In each loop, the model is trained and validated on **9 folds**, then tested on the held-out **10th fold**. Micro-averaged Sensitivity, Specificity, Score, and Accuracy are averaged across all 10 folds.
3. **Leave-One-Out Cross-Validation (LOOCV):**
   - Patient-level leave-one-out evaluation across subjects.

---

## 4. Layer-by-Layer Model Architecture & Tensor Flow

The proposed model is a **Hybrid 2D CNN-LSTM Network** built in Keras (TensorFlow 2.1 backend):
- **CNN Front-End:** Processes the $75 \times 50 \times 3$ RGB STFT spectrogram image through 2D Convolutional + Pooling layers to extract spatial time-frequency feature maps and reduce dimensionality.
- **Reshape / Bridge Layer:** Converts the 2D CNN feature maps into a 1D temporal sequence of feature vectors.
- **LSTM Back-End:** Processes the extracted feature sequence to model long-range temporal dependencies across the 2.7-second respiratory cycle.
- **Regularization & Classification Head:** Applies **Dropout (rate = 0.2)** (verified optimal in Table 2) followed by a **Dense (4 units) + Softmax** classification layer outputting probabilities for the 4 classes (Normal, Crackle, Wheeze, Both).

> *Note on Exact Layer Counts:* The exact per-layer filter counts, kernel sizes, and LSTM hidden unit count from Figure 3 / Table 1 of the paper were not recoverable from the retrieved text snippets (**Not verified in retrieved excerpts**; inspect Figure 3 / Section 3.3 of `https://www.mdpi.com/1424-8220/22/3/1232`). Standard values below are marked as **Recommended Default** where unverified.

### Architecture Flow Diagram (Tensor Shapes in PyTorch Channels-First Format)
```text
Input: 2D RGB STFT Spectrogram (from 2.7s @ 4 kHz, Hanning window)
   Shape: (Batch, 3, 75, 50)
                  │
                  ▼
┌──────────────────────────────────────────────────────────┐
│  2D CNN Feature Extractor (Conv2D + ReLU + MaxPool2D)    │
│  Extracts deep local time-frequency features             │
│  [Exact conv blocks/filters: verify in Fig. 3 of paper]  │
│  Recommended Default: 3 blocks (32 -> 64 -> 128 filters, │
│  3x3 kernels, 2x2 MaxPool)                               │
│  Output Shape: (Batch, C_out, H_out, W_out)              │
└──────────────────────────────────────────────────────────┘
                  │
                  ▼
┌──────────────────────────────────────────────────────────┐
│  Reshape / Time-Axis Flattening                          │
│  Shape: (Batch, T_steps, Feature_Dim)                    │
└──────────────────────────────────────────────────────────┘
                  │
                  ▼
┌──────────────────────────────────────────────────────────┐
│  LSTM Network                                            │
│  Memorizes temporal dependencies across breath cycle     │
│  [Exact LSTM hidden units: verify in Fig. 3 of paper]    │
│  Recommended Default: 128 or 64 units                    │
│  Output Shape: (Batch, H_lstm)                           │
└──────────────────────────────────────────────────────────┘
                  │
                  ▼
┌──────────────────────────────────────────────────────────┐
│  Dropout (rate = 0.2)  [VERIFIED OPTIMAL — Table 2]      │
└──────────────────────────────────────────────────────────┘
                  │
                  ▼
┌──────────────────────────────────────────────────────────┐
│  Fully Connected (Dense) + Softmax                       │
│  Output Shape: (Batch, 4)                                │
│  Classes: [Normal, Crackle, Wheeze, Both]                │
└──────────────────────────────────────────────────────────┘
```

---

## 5. Training Procedure & Hyperparameters

| Hyperparameter / Setting | Verified Value from Paper (`PMC8838187`) | Status / Notes |
| :--- | :--- | :--- |
| **Language & Framework** | **Python 3.7.7**, **Keras** with **TensorFlow 2.1** backend | Verified |
| **Loss Function** | **Focal Loss (FL)** | Verified |
| **Focal Loss Formula** | $\operatorname{FL}(p_t) = -\alpha_t (1 - p_t)^\gamma \log(p_t)$ | Standard FL (exact $\alpha_t, \gamma$ values: *Not verified in retrieved excerpts*; **Recommended Default:** $\gamma = 2.0$, $\alpha = 0.25$ or inverse class frequency) |
| **Learning Rate** | **0.0001** ($10^{-4}$) — verified optimal in Table 3 | Verified |
| **Dropout Rate** | **0.2** — verified optimal in Table 2 | Verified |
| **Optimizer** | **Adam** *(Recommended Default if not explicitly confirmed in snippet)* | Partially verified |
| **Batch Size & Epochs** | *Not verified in retrieved excerpts* | **Recommended Default:** Batch Size `32` or `64`, `50–100` epochs with Early Stopping |
| **Pretrained Weights** | None (trained from scratch on ICBHI 2017 STFT spectrograms) | Verified |

---

## 6. Evaluation Protocol & Reported Results

### Official ICBHI 2017 Evaluation Metrics
Because the dataset is heavily imbalanced, Petmezas et al. compute **micro-averaged** Sensitivity ($S_e$), Specificity ($S_p$), ICBHI Score ($A_S$), and Accuracy:
$$S_e = \frac{C_{\text{correct}} + W_{\text{correct}} + B_{\text{correct}}}{C_{\text{total}} + W_{\text{total}} + B_{\text{total}}}, \quad S_p = \frac{N_{\text{correct}}}{N_{\text{total}}}, \quad \text{ICBHI Score} = \frac{S_e + S_p}{2}$$

### Verified Test Results Reported in Petmezas et al. (2022)
| Evaluation Protocol | Sensitivity ($S_e$) | Specificity ($S_p$) | ICBHI Score ($\frac{S_e + S_p}{2}$) | Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **Official ICBHI 60/40 Split (Patient-Disjoint)** | **47.37%** | **82.46%** | **64.92%** | **73.69%** |
| **Interpatient 10-Fold Cross-Validation** | **52.78%** | **84.26%** | **68.52%** | **76.39%** |
| **Leave-One-Out Cross-Validation (LOOCV)** | **60.29%** | *Not reported in abstract* | *Not reported in abstract* | **74.57%** |

---

## 7. End-to-End Reproduction Blueprint & Pseudocode

### A. Environment & Dependencies
- **Paper's Native Stack:** `python==3.7.7`, `tensorflow==2.1`, `keras`, `librosa`, `scipy`, `numpy`, `scikit-learn`.
- **Recommended Modern Stack (PyTorch):** `python>=3.10`, `torch>=2.1`, `torchaudio`, `librosa>=0.10`, `opencv-python` / `Pillow`, `scikit-learn`, `numpy`, `pandas`.

### B. Recommended Project Folder Structure
```text
petmezas-2022-icbhi-repro/
├── data/
│   ├── raw/
│   │   ├── audio_and_txt_files/          # 920 .wav + 920 .txt files
│   │   └── ICBHI_challenge_train_test.txt # Official 60/40 split file
│   └── spectrograms_75x50/               # Cached 75x50x3 STFT RGB images
├── src/
│   ├── preprocessing.py                  # 4kHz resample, 2.7s crop/sample-pad, STFT RGB
│   ├── dataset.py                        # PyTorch Dataset + Official 60/40 & 10-Fold CV
│   ├── model.py                          # Hybrid 2D CNN-LSTM (Dropout=0.2)
│   ├── focal_loss.py                     # Multi-class Focal Loss implementation
│   ├── metrics.py                        # Official ICBHI Se, Sp, Score, Accuracy
│   └── train.py                          # Training & validation loop (lr=1e-4)
└── evaluate.py                           # Held-out test evaluation + Confusion Matrix
```

### C. Core Implementation Pseudocode

#### 1. Preprocessing: 4 kHz Resample, 2.7 s Crop/Sample-Pad, 75×50 RGB STFT (`preprocessing.py`)
```python
import numpy as np
import librosa
import cv2
from matplotlib import cm

def extract_fixed_cycle(y_4k, start_s, end_s, sr=4000, target_sec=2.7):
    """
    Slices a respiratory cycle from a 4 kHz recording and enforces exact 2.7s length
    (10,800 samples) via first-2.7s cropping or cyclic sample padding.
    """
    start_idx = int(start_s * sr)
    end_idx = int(end_s * sr)
    cycle = y_4k[start_idx:end_idx]
    target_len = int(target_sec * sr)  # 10,800 samples

    if len(cycle) >= target_len:
        return cycle[:target_len]      # Crop preserving the first 2.7s
    else:
        # Cyclic sample padding (tile until >= target_len, then slice)
        repeats = int(np.ceil(target_len / max(len(cycle), 1)))
        return np.tile(cycle, repeats)[:target_len]

def cycle_to_rgb_stft(cycle_4k, n_fft=256, hop_length=128, out_size=(50, 75)):
    """
    Converts 1D 2.7s @ 4kHz cycle into a 75x50 RGB STFT spectrogram image
    using a Hanning window. Output shape: (3, 75, 50) float32 in [0, 1].
    """
    S = np.abs(librosa.stft(cycle_4k, n_fft=n_fft, hop_length=hop_length, window="hann"))
    S_db = librosa.amplitude_to_db(S, ref=np.max)
    # Normalize to [0, 1] and apply RGB colormap
    S_norm = (S_db - S_db.min()) / (S_db.max() - S_db.min() + 1e-8)
    rgb = cm.viridis(S_norm)[:, :, :3]  # (H, W, 3)
    rgb_resized = cv2.resize(rgb, out_size, interpolation=cv2.INTER_AREA)  # (75, 50, 3)
    return np.transpose(rgb_resized, (2, 0, 1)).astype(np.float32)  # (3, 75, 50)
```

#### 2. Multi-Class Focal Loss (`focal_loss.py`)
```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiClassFocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.alpha = alpha  # Optional tensor of shape (4,) for class weighting
        self.gamma = gamma

    def forward(self, logits, targets):
        ce_loss = F.cross_entropy(logits, targets, reduction="none", weight=self.alpha)
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()
```

#### 3. Official ICBHI Metrics (`metrics.py`)
```python
import numpy as np

def compute_icbhi_metrics(y_true, y_pred):
    """
    Classes: 0=Normal, 1=Crackle, 2=Wheeze, 3=Both
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    normal_mask = (y_true == 0)
    abnormal_mask = (y_true != 0)

    sp = np.mean(y_pred[normal_mask] == y_true[normal_mask])
    se = np.mean(y_pred[abnormal_mask] == y_true[abnormal_mask])
    score = 0.5 * (se + sp)
    acc = np.mean(y_pred == y_true)
    return {"Se": se, "Sp": sp, "ICBHI_Score": score, "Accuracy": acc}
```

---

## 8. Paper vs. Code Discrepancies, Pitfalls & Verification Checklist

### Key Discrepancies & Clarifications
1. **Prompt Metadata vs. Actual Paper:** Always cite **Petmezas et al. (2022), *Sensors* 22(3), 1232, DOI: `10.3390/s22031232` (`PMC8838187`)**—never `10.3390/s22072680` or `PMC8999818`.
2. **2D STFT CNN-LSTM vs. Raw 1D-CNN:** The actual paper uses **2D RGB STFT spectrograms ($75 \times 50$)** + **Hybrid CNN-LSTM** + **Focal Loss**, not a raw 1D-CNN.
3. **No Official Repository:** Because no GitHub repo is linked, verify the exact conv filter counts and Focal Loss $\alpha, \gamma$ directly from Figure 3 / Section 3 of the open-access MDPI PDF.

### Common Pitfalls That Ruin ICBHI 2017 Results
1. **Using Zero-Padding Instead of Sample Padding:** Zero-padding short 0.5–1.5 s cycles to 2.7 s creates black dead-space in the STFT spectrogram that degrades Sensitivity ($S_e$). Use cyclic sample padding as the paper does.
2. **Slicing Before Accounting for Native Sample Rate:** Resample the full recording to **4,000 Hz** first, then slice with `int(t * 4000)`.
3. **Using Standard Cross-Entropy Without Focal Loss:** On ICBHI 2017, standard unweighted Cross-Entropy causes the model to over-predict `Normal` (high $S_p$, terrible $S_e$). Focal Loss directly addresses this.
4. **Patient Leakage in 10-Fold CV:** Always use `StratifiedGroupKFold` grouped by `PatientID` for interpatient 10-fold CV—never standard `KFold` over cycles.

### Pre-Training Verification Checklist
- [ ] Verified total extracted cycles = **6,898** (3,642 Normal, 1,864 Crackle, 886 Wheeze, 506 Both).
- [ ] Confirmed all recordings are resampled to **4,000 Hz** before slicing.
- [ ] Confirmed every cycle is exactly **2.7 seconds** (10,800 samples) via first-2.7 s cropping or cyclic sample padding.
- [ ] Confirmed STFT uses a **Hanning window** and produces **$75 \times 50 \times 3$** RGB spectrograms.
- [ ] Confirmed zero patient overlap in both the **official 60/40 split** and **interpatient 10-fold CV**.
- [ ] Configured **Dropout = 0.2**, **Learning Rate = 0.0001**, and **Focal Loss**.
- [ ] Verified evaluation script reports **Sensitivity ($S_e$), Specificity ($S_p$), ICBHI Score ($\frac{S_e + S_p}{2}$), and Accuracy**.

---

## 9. Direct Links & Verified References

1. **Full-Text Paper (Open Access — MDPI & PubMed Central):**
   Georgios Petmezas, Grigorios-Aris Cheimariotis, Leandros Stefanopoulos, Bruno Rocha, Rui Pedro Paiva, Aggelos K. Katsaggelos, and Nicos Maglaveras (2022). *Automated Lung Sound Classification Using a Hybrid CNN-LSTM Network and Focal Loss Function*. *Sensors*, 22(3), 1232.
   - MDPI Full Text & PDF: `https://www.mdpi.com/1424-8220/22/3/1232`
   - DOI: `https://doi.org/10.3390/s22031232`
   - PubMed Central: `https://pmc.ncbi.nlm.nih.gov/articles/PMC8838187/` (`PMC8838187`, `PMID: 35161977`)
2. **ICBHI 2017 Respiratory Sound Database:**
   - `https://bhichallenge.med.auth.gr` (920 recordings, 126 subjects, 6,898 respiratory cycles).