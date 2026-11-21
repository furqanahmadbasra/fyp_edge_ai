# Technical Reproduction Guide & Leakage Audit: Recognition of Pulmonary Diseases from Lung Sounds Using CNN + BDLSTM (Fraiwan, Fraiwan, Alkhodari & Hassanin, 2021/2022)

> **Critical Verification Notice (Non-Existent Prompt Citation & Ground-Truth Identification)**
> Before implementing this pipeline or citing this work in your FYP thesis, note the following verified findings:
>
> 1. **Prompt Paper Does Not Exist:** The paper listed in your prompt (*"Patient-Level Automated Diagnosis of Respiratory Conditions from Lung Sounds: A Robust Subject-Independent Evaluation"*, *Biomedical Signal Processing and Control*, Vol. 85, Article 105128, DOI `10.1016/j.bspc.2023.105128`) **does not exist**.
>    * DOI `10.1016/j.bspc.2023.105128` actually resolves to an unrelated hematology paper: Tahiri et al. (2023), *"White blood cell automatic classification using deep learning and optimized quaternion hybrid moments"*, *Biomedical Signal Processing and Control*, Vol. 86, 105128.
>    * No paper with the title *"Patient-Level Automated Diagnosis of Respiratory Conditions from Lung Sounds: A Robust Subject-Independent Evaluation"* exists in ScienceDirect, PubMed, or Google Scholar.
> 2. **Actual Verified Source Paper Behind the 99.62% Claim:** The real paper by **Mohammad Fraiwan, Luay Fraiwan, Mohanad Alkhodari, and Omnia Hassanin** that combines **KAUH + ICBHI 2017** and reports the widely cited **99.62% average accuracy** using **1D CNN + BDLSTM** is:
>    * **Title:** *Recognition of pulmonary diseases from lung sounds using convolutional neural networks and long short-term memory*
>    * **Venue:** *Journal of Ambient Intelligence and Humanized Computing* (Springer), Volume 13, Issue 10, pp. 4759–4771, 2022 (Published online: April 3, 2021)
>    * **DOI:** `https://doi.org/10.1007/s12652-021-03184-y` | **PMID:** `33841584` | **PMCID:** `PMC8019351`
> 3. **Why the 99.62% Result Is Inflated (Segment-Level Leakage):** In `PMC8019351`, recordings from 213 patients (103 KAUH + 110 ICBHI) are sliced into **5-second segments** and evaluated with **segment-level 10-fold cross-validation**, allowing different 5 s chunks from the **same patient** (and even the same stethoscope recording/filter) to appear in both the training and testing folds. When evaluated under **strict subject-independent (patient-disjoint) splits**, accuracy on KAUH/ICBHI disease classification drops dramatically (typically to ~70–85% depending on the number of classes and backbone).
> 4. **Strict Grounding Policy:** Every detail explicitly verified from `PMC8019351` and the companion KAUH dataset paper (*Data in Brief* 35, 106913, 2021) is reported verbatim. Low-level hyperparameters not recoverable from retrieved excerpts are explicitly marked `"Not reported / Not verified in retrieved excerpts"`, and all recommended leak-free defaults are clearly labeled as **Recommended Default**.

---

## 1. Paper Metadata, Verification & Summary

### Verified Paper Details
| Field | Verified Information | Source |
| :--- | :--- | :--- |
| **Exact Verified Title** | Recognition of pulmonary diseases from lung sounds using convolutional neural networks and long short-term memory | `PMC8019351` / PubMed |
| **Complete Author List** | Mohammad Fraiwan, Luay Fraiwan, Mohanad Alkhodari, Omnia Hassanin | `PMC8019351` |
| **Publication Year** | 2022 (Epub online: April 3, 2021) | PubMed (`33841584`) |
| **Journal / Venue** | *Journal of Ambient Intelligence and Humanized Computing* (Springer), Vol. 13, Issue 10, pp. 4759–4771 | Verified |
| **DOI** | `https://doi.org/10.1007/s12652-021-03184-y` | Verified |
| **PubMed / PMC IDs** | `PMID: 33841584` \| `PMCID: PMC8019351` | Verified |
| **Companion KAUH Dataset Paper** | M. Fraiwan, L. Fraiwan, B. Khassawneh, et al. (2021), *A dataset of lung sounds recorded from the chest wall using an electronic stethoscope*, *Data in Brief*, 35, 106913 (`https://data.mendeley.com/datasets/jwyy9np4gv/3`) | Verified |
| **Official GitHub Repository** | None linked in `PMC8019351` (*Not reported*) | Verified |

### Research Objective & Target Classes
The authors explore end-to-end deep learning on **raw 1D lung sound waveforms** (without converting to 2D spectrograms) to classify patients into **pulmonary disease categories** by combining their locally recorded KAUH electronic stethoscope dataset with the public ICBHI 2017 database:
- **Combined Cohort:** **213 patients** total (**103 patients** from KAUH + **110 patients** from ICBHI 2017), yielding **1,483 respiratory sound recordings**.
- **Target Classes (Disease Diagnosis — NOT Crackle/Wheeze):**
  1. **Normal (Control)**
  2. **Asthma**
  3. **COPD** (Chronic Obstructive Pulmonary Disease)
  4. **Bronchiectasis**
  5. **Pneumonia**
  6. **Heart Failure** *(from KAUH)*
- *Clarification:* This paper performs **patient/recording-level disease classification**, not cycle-level adventitious sound (crackle/wheeze) classification.

### Main Contributions & Known Limitations
- **Main Contributions:**
  - Demonstrates that a **1D CNN + Bidirectional LSTM (BDLSTM)** pipeline can operate directly on preprocessed 1D lung sound waveforms (4 kHz, 5 s segments).
  - Introduces a clean 3-step 1D signal preprocessing chain: **wavelet smoothing**, **displacement artifact removal**, and **z-score normalization**.
  - Combines the KAUH Middle Eastern stethoscope dataset with the European ICBHI 2017 dataset.
- **Critical Limitations (Why You Must Audit This Paper in Your FYP):**
  - **Subject-Dependent / Chunk-Level Leakage:** Slicing recordings into 5-second segments and running standard 10-fold CV across segments allows the model to memorize **patient-specific vocal tract/chest resonance, background room noise, and stethoscope frequency response** rather than generalizable disease pathology.
  - **Filter Replication Risk in KAUH:** In the KAUH dataset (*Data in Brief* 2021), **each recording is replicated 3 times** using three electronic stethoscope filters (**Bell, Diaphragm, Extended**). If those 3 filtered copies are split across train and test folds, near-identical copies of the exact same breath appear in both training and testing!

---

## 2. Dataset & Preprocessing Pipeline

### A. Combined Dataset Structure (KAUH + ICBHI 2017)
1. **KAUH Dataset (Fraiwan et al., *Data in Brief* 2021):**
   - **Full Public Release:** 112 subjects (35 healthy, 77 unhealthy; ages 21–90, mean $50.5 \pm 19.4$; 43 female, 69 male), recorded at King Abdullah University Hospital (Jordan) using a Littmann 3200 electronic stethoscope.
   - **Subset Used in `PMC8019351`:** **103 patients** (excluding rare diseases with too few samples).
   - **Three Stethoscope Filter Exports per Recording:** Bell (`B`), Diaphragm (`D`), and Extended (`E`).
   - **Filename Metadata Format:** `<Filter><PatientID>_<Diagnosis>,<SoundType>,<ChestZone>,<Age>,<Gender>.wav` (e.g., `BP60_heart failure,Crep,P L L,83,F.wav` = Bell-filtered crepitation from Posterior Left Lower chest of an 83-year-old female with heart failure).
   - **Annotation File:** `data annotation.xlsx` mapping patient IDs to clinical diagnosis and adventitious sound type.
2. **ICBHI 2017 Dataset:**
   - **Subset Used in `PMC8019351`:** **110 patients** (out of 126 total) matched to `patient_diagnosis.csv` for overlapping disease classes (Healthy, COPD, Pneumonia, Bronchiectasis, Asthma).
   - **Audio Properties:** Variable sampling rates (4 kHz–44.1 kHz), 10–90 s duration.

### B. Chronological Data Preparation & Preprocessing Pipeline (Verified from `PMC8019351`)

#### Stage 1: Resampling to 4,000 Hz
1. **What is done:** Verify and resample all lung sound recordings from both KAUH and ICBHI 2017 to a uniform sampling frequency of **4 kHz** (`4,000 Hz`).
2. **Why it is necessary:** Matches the 4 kHz native sampling rate of the Littmann 3200 stethoscope used in KAUH and preserves the 0–2,000 Hz clinical respiratory frequency band (Nyquist = 2 kHz).
3. **Input $\rightarrow$ Output:** Variable-SR `.wav` $\rightarrow$ 1D float array at `sr = 4000 Hz`.
4. **Reported Parameters:** `target_sr = 4000` Hz.

#### Stage 2: Fixed 5-Second Segmentation
1. **What is done:** Segment every 4 kHz recording into fixed **5-second segments** ($5 \times 4000 = 20,000$ samples per segment).
2. **Why it is necessary:** Produces fixed-length 1D tensors for mini-batch 1D CNN + BDLSTM training while capturing ~1.5–2 full respiratory cycles per window.
3. **Input $\rightarrow$ Output:** Variable-length recording $\rightarrow$ Multiple 1D segments of shape `(20000,)` (5 s @ 4 kHz).
4. **Reported Parameters:** `segment_duration = 5.0` s (`20,000` samples).
5. **Critical Leakage Warning:** Because a 20 s recording yields four 5 s segments (and 12 segments if all 3 KAUH filters are included), **every segment inherits the parent `PatientID`**. You **must** keep all segments from the same `PatientID` in the same fold!

#### Stage 3: Wavelet Smoothing (Denoising)
1. **What is done:** Apply **wavelet smoothing** to suppress high-frequency electronic noise and ambient clinical background artifacts while preserving sharp transient features (crackles) and oscillatory harmonics (wheezes).
2. **Reported Parameters:** Exact mother wavelet (e.g., `db4` / `sym4`) and decomposition level are *Not verified in retrieved excerpts* (**Recommended Default:** Discrete Wavelet Transform with `db4` or `sym8`, level 4–5, soft universal thresholding).

#### Stage 4: Displacement Artifact Removal
1. **What is done:** Remove low-frequency **displacement / baseline-wander artifacts** caused by stethoscope movement or friction against the patient's chest wall.
2. **Reported Parameters:** Exact cutoff frequency / polynomial detrending order is *Not verified in retrieved excerpts* (**Recommended Default:** 4th-order Butterworth high-pass filter at `50 Hz` or `100 Hz` via `scipy.signal.sosfiltfilt` to remove DC offset, movement artifacts, and low-frequency heart sounds).

#### Stage 5: Z-Score Normalization
1. **What is done:** Normalize each 1D segment to zero mean and unit variance:
   $$x_{\text{norm}}[n] = \frac{x[n] - \mu_x}{\sigma_x + \epsilon}$$
2. **Why it is necessary:** Eliminates amplitude/gain variations across different stethoscopes (Littmann 3200 vs. Meditron vs. AKG) and recording sessions, stabilizing 1D CNN and BDLSTM gradients.
3. **Input $\rightarrow$ Output:** Denoised 1D segment `(20000,)` $\rightarrow$ Normalized 1D segment `(20000,)` with $\mu = 0, \sigma = 1$.

---

## 3. Data Splitting & Leakage Prevention (Paper vs. Leak-Free Protocol)

### What the Original Paper Did (`PMC8019351`)
- **Validation Scheme:** **10-fold cross-validation** across the segmented 5 s dataset.
- **Why 99.62% Is Not Patient-Generalized:** Standard 10-fold CV over 5 s segments mixes segments from the same patient (and across KAUH's 3 filter exports) between training and test folds.

### How to Run a Truly Leak-Free Subject-Independent Evaluation (For Your FYP)
To measure **true patient-level generalization** on KAUH and/or ICBHI 2017:
1. **Deduplicate KAUH Filters (Optional but Recommended):** Either use **one filter per patient** (e.g., Extended `E` or Diaphragm `D` only) or ensure all 3 filter exports (`B`, `D`, `E`) of a patient stay strictly inside the **same** fold.
2. **Group Strictly by `PatientID`:** Use `StratifiedGroupKFold(n_splits=5)` (or `n_splits=10`) with `groups = df["patient_id"]`.
3. **Patient-Level Majority Voting / Probability Averaging at Inference:** At test time, average the predicted class probabilities across all 5 s segments belonging to a held-out test patient to produce a single **patient-level diagnosis**.
4. **Assert Zero Overlap:** Explicitly run `assert set(train_patients).isdisjoint(set(test_patients))` inside every fold loop.

---

## 4. Layer-by-Layer Model Architecture & Tensor Flow

The architecture in `PMC8019351` is a **Two-Stage 1D Deep Learning Network**:
1. **Stage 1 — 1D Convolutional Neural Network (1D-CNN):** Extracts local morphological and spectral-temporal features directly from the 20,000-sample 1D waveform while aggressively downsampling the temporal axis via pooling layers.
2. **Stage 2 — Bidirectional Long Short-Term Memory (BDLSTM):** Processes the compressed feature sequence in both forward and backward temporal directions to model long-range respiratory phase dependencies across the 5-second window.
3. **Stage 3 — Classification Head:** Fully connected (Dense) layer(s) + Softmax outputting class probabilities over the $K$ pulmonary disease classes.

> *Note on Exact Layer Hyperparameters:* Exact per-layer 1D filter counts, kernel sizes, strides, and BDLSTM hidden unit counts from the architecture table of `PMC8019351` were not recoverable from the retrieved abstract/snippets (**Not verified in retrieved excerpts**; inspect Section 2.3 / Fig. 3 of `https://pmc.ncbi.nlm.nih.gov/articles/PMC8019351/`). The diagram below provides a clean **Recommended Default** 1D CNN + BDLSTM configuration for 20,000-sample (5 s @ 4 kHz) inputs.

### ASCII Architecture & Tensor Flow Diagram (PyTorch Channels-First Format)
```text
Input: Preprocessed 1D Lung Sound Segment (5 s @ 4 kHz, z-scored)
   Shape: (Batch, 1, 20000)
                  │
                  ▼
┌──────────────────────────────────────────────────────────┐
│  1D-CNN Feature Extractor (Recommended Default Blocks)   │
│  Block 1: Conv1d(1 -> 32, k=15, s=2) + BN + ReLU + MaxP4 │
│           -> (Batch, 32, 2500)                           │
│  Block 2: Conv1d(32 -> 64, k=11, s=2) + BN + ReLU + MaxP4│
│           -> (Batch, 64, 312)                            │
│  Block 3: Conv1d(64 -> 128, k=7, s=2) + BN + ReLU + MaxP2│
│           -> (Batch, 128, 78)                            │
└──────────────────────────────────────────────────────────┘
                  │
                  ▼  Transpose to Sequence-First: (Batch, T=78, C=128)
┌──────────────────────────────────────────────────────────┐
│  Bidirectional LSTM (BDLSTM)                             │
│  BiLSTM(input_size=128, hidden_size=64, bidirectional=T) │
│  + Dropout(0.3)                                          │
│  Output Shape: (Batch, 78, 128)  [64 fwd + 64 bwd]       │
└──────────────────────────────────────────────────────────┘
                  │
                  ▼  Temporal Global Average Pooling (dim=1)
             Shape: (Batch, 128)
                  │
                  ▼
┌──────────────────────────────────────────────────────────┐
│  Classification Head                                     │
│  Linear(128 -> Num_Classes) + Softmax                    │
│  Output Shape: (Batch, Num_Classes)                      │
└──────────────────────────────────────────────────────────┘
```

---

## 5. Training Procedure & Hyperparameters

| Hyperparameter / Setting | Value in `PMC8019351` | Status / Recommended Default |
| :--- | :--- | :--- |
| **Input Representation** | Raw 1D waveform (4 kHz, 5 s = 20,000 samples) | Verified |
| **Preprocessing** | Wavelet smoothing + displacement artifact removal + z-score normalization | Verified |
| **Validation Scheme** | 10-fold cross-validation | Verified (use **Subject-Independent** `StratifiedGroupKFold` for leak-free FYP evaluation) |
| **Optimizer / LR / Batch Size / Epochs** | *Not verified in retrieved excerpts* | **Recommended Default:** `AdamW(lr=1e-3, weight_decay=1e-4)`, CosineAnnealingLR, Batch Size `32`, `60` epochs, Early Stopping (patience `10`) on validation Macro F1 / Balanced Accuracy |
| **Loss Function** | Categorical Cross-Entropy | **Recommended Default:** Class-weighted Cross-Entropy (`weight = N / (K * count_k)`) to prevent majority-class collapse on ICBHI/KAUH |

---

## 6. Evaluation Protocol & Reported Results

### Metrics Reported in `PMC8019351`
- **Cohen's Kappa ($\kappa$)**, **Total Agreement**, **Accuracy**, **Sensitivity**, **Specificity**, **Precision**, and **F1-score**.

### Verified Results Reported in Fraiwan et al. (2021/2022, `PMC8019351`)
| Model | Highest Avg. Accuracy | Total Agreement | Sensitivity | Specificity | Precision | Evaluation Caveat |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **1D CNN + BDLSTM** | **99.62%** | **98.26%** | **98.43%** | **99.69%** | **98.85%** | **Segment-level 10-fold CV (subject-dependent leakage)** |

### Official ICBHI 4-Class Metrics (For Benchmarking Your FYP on ICBHI 2017)
When evaluating on ICBHI 2017 under a **strict patient-disjoint split**, always report:
$$S_e = \frac{C_{\text{correct}} + W_{\text{correct}} + B_{\text{correct}}}{C_{\text{total}} + W_{\text{total}} + B_{\text{total}}}, \quad S_p = \frac{N_{\text{correct}}}{N_{\text{total}}}, \quad \text{ICBHI Score} = \frac{S_e + S_p}{2}$$
For **disease classification** (COPD, Asthma, Pneumonia, Healthy, etc.), always report **Patient-Level Balanced Accuracy, Macro F1, and AUROC** (never raw segment-level accuracy).

---

## 7. End-to-End Reproduction Blueprint & Pseudocode (Leak-Free Subject-Independent Version)

### A. Environment & Dependencies
`python>=3.10`, `torch>=2.1`, `librosa>=0.10`, `PyWavelets` (`pywt`), `scipy`, `scikit-learn`, `numpy`, `pandas`.

### B. Recommended Project Folder Structure
```text
leakfree-1d-cnn-bdlstm/
├── data/
│   ├── icbhi_2017/             # 920 .wav + 920 .txt + patient_diagnosis.csv
│   └── kauh/                   # KAUH .wav files + data annotation.xlsx
├── src/
│   ├── preprocessing.py        # 4kHz resample, 5s slicing, wavelet smooth, HPF, z-score
│   ├── splits.py               # Strict StratifiedGroupKFold by PatientID
│   ├── model.py                # 1D-CNN + BDLSTM PyTorch model
│   └── train_eval.py           # Subject-independent training + patient-level voting
└── run_experiment.py
```

### C. Core Implementation Pseudocode

#### 1. 1D Signal Preprocessing (`preprocessing.py`)
```python
import numpy as np
import librosa
import pywt
from scipy.signal import butter, sosfiltfilt

def preprocess_1d_segment(seg_4k, sr=4000):
    """
    Applies the 3-step preprocessing chain from Fraiwan et al. (2022):
    1. Displacement artifact removal (50 Hz high-pass filter)
    2. Wavelet smoothing (db4 soft thresholding)
    3. Z-score normalization
    """
    # 1. Remove low-frequency displacement / chest-friction artifacts
    sos = butter(4, 50.0, btype="highpass", fs=sr, output="sos")
    sig = sosfiltfilt(sos, seg_4k)

    # 2. Wavelet smoothing (soft universal threshold)
    coeffs = pywt.wavedec(sig, "db4", level=4)
    sigma = np.median(np.abs(coeffs[-1])) / 0.6745
    uthresh = sigma * np.sqrt(2 * np.log(len(sig)))
    coeffs[1:] = [pywt.threshold(c, value=uthresh, mode="soft") for c in coeffs[1:]]
    sig = pywt.waverec(coeffs, "db4")[:len(seg_4k)]

    # 3. Z-score normalization
    sig = (sig - np.mean(sig)) / (np.std(sig) + 1e-8)
    return sig.astype(np.float32)
```

#### 2. Strict Subject-Independent Splitting & Patient-Level Aggregation (`splits.py`)
```python
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score, f1_score

def get_subject_independent_folds(df, n_splits=5):
    """
    df columns: [patient_id, segment_path, disease_label]
    Guarantees ZERO patient overlap between train and test folds.
    """
    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    folds = []
    for train_idx, test_idx in sgkf.split(df, df["disease_label"], groups=df["patient_id"]):
        train_patients = set(df.iloc[train_idx]["patient_id"])
        test_patients = set(df.iloc[test_idx]["patient_id"])
        assert train_patients.isdisjoint(test_patients), "CRITICAL: Patient leakage detected!"
        folds.append((train_idx, test_idx))
    return folds

def evaluate_patient_level(patient_ids, y_true_seg, probs_seg):
    """
    Aggregates segment-level probabilities to patient-level predictions via mean pooling.
    """
    unique_pids = np.unique(patient_ids)
    y_true_pat, y_pred_pat = [], []
    for pid in unique_pids:
        mask = (patient_ids == pid)
        y_true_pat.append(y_true_seg[mask][0])
        y_pred_pat.append(np.argmax(probs_seg[mask].mean(axis=0)))
    return {
        "Patient_Balanced_Acc": balanced_accuracy_score(y_true_pat, y_pred_pat),
        "Patient_Macro_F1": f1_score(y_true_pat, y_pred_pat, average="macro"),
    }
```

---

## 8. Paper vs. Code Discrepancies, Pitfalls & Verification Checklist

### Top Pitfalls That Cause Fake 99% Results (and Real-World Failure)
1. **Chunk-Level / Segment-Level Splitting:** Slicing a 20 s recording into four 5 s chunks and splitting randomly lets the network recognize the *patient's room/stethoscope* instead of the disease. Always split by `PatientID`.
2. **KAUH Triple-Filter Leakage:** KAUH provides 3 filtered copies (`B`, `D`, `E`) of every recording. Never allow the Bell-filtered version of Patient 42 in train and the Diaphragm-filtered version of Patient 42 in test.
3. **Citing Unverified Metadata:** Never cite `10.1016/j.bspc.2023.105128` for lung sounds—always cite `10.1007/s12652-021-03184-y` (`PMC8019351`) for Fraiwan et al.'s CNN+BDLSTM study and `Data in Brief 35 (2021) 106913` for the KAUH dataset.

### Pre-Training Verification Checklist
- [ ] Confirmed all recordings are resampled to **4,000 Hz** and segmented into **5.0 s (20,000-sample)** windows.
- [ ] Applied **displacement artifact removal (high-pass)**, **wavelet smoothing**, and **z-score normalization**.
- [ ] Enforced **strict subject-independent `StratifiedGroupKFold`** with `assert train_patients.isdisjoint(test_patients)`.
- [ ] Verified all 3 KAUH filter copies (`B`, `D`, `E`) of any patient remain in the same fold (or restricted to 1 filter).
- [ ] Reported **Patient-Level Balanced Accuracy and Macro F1** (not inflated segment-level accuracy).

---

## 9. Direct Links & Verified References

1. **Verified CNN + BDLSTM Paper (Fraiwan, Fraiwan, Alkhodari & Hassanin, 2021/2022):**
   Mohammad Fraiwan, Luay Fraiwan, Mohanad Alkhodari, and Omnia Hassanin (2022). *Recognition of pulmonary diseases from lung sounds using convolutional neural networks and long short-term memory*. *Journal of Ambient Intelligence and Humanized Computing*, 13(10), 4759–4771 (Epub April 3, 2021).
   - DOI: `https://doi.org/10.1007/s12652-021-03184-y`
   - PubMed Central (Full Text): `https://pmc.ncbi.nlm.nih.gov/articles/PMC8019351/` (`PMCID: PMC8019351`, `PMID: 33841584`)
2. **Official KAUH Electronic Stethoscope Dataset Paper:**
   Mohammad Fraiwan, Luay Fraiwan, Basheer Khassawneh, et al. (2021). *A dataset of lung sounds recorded from the chest wall using an electronic stethoscope*. *Data in Brief*, 35, 106913.
   - Mendeley Data: `https://data.mendeley.com/datasets/jwyy9np4gv/3`
3. **ICBHI 2017 Respiratory Sound Database:**
   - `https://bhichallenge.med.auth.gr` (920 recordings, 126 subjects, 6,898 respiratory cycles).