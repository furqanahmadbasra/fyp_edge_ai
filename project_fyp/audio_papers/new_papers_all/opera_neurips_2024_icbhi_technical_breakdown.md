# Technical Reproduction Guide: Towards Open Respiratory Acoustic Foundation Models: Pretraining and Benchmarking — OPERA (Zhang et al., NeurIPS 2024)

> **Critical Verification Notice (Metadata & Scope Corrections)**
> Before implementing this pipeline, note several important discrepancies between the reference metadata provided in your prompt and the **actual verified paper & repository**:
>
> 1. **arXiv ID:** The arXiv ID in your prompt (`2406.19329`) points to an unrelated mathematics paper (*Group gradings on finite-dimensional incidence algebras. II*). The **actual arXiv ID for OPERA** is **`arXiv:2406.16148`** (`https://arxiv.org/abs/2406.16148`).
> 2. **Authors:** The verified authors are **Yuwei Zhang, Tong Xia, Jing Han, Yu Wu, Georgios Rizos, Yang Liu, Mohammed Mosuily, Jagmohan Chauhan, and Cecilia Mascolo** (not "Evelyn Ting Dang, Jiacheng Han, Zhaocheng Liu, et al."—`evelyn0414` is Yuwei Zhang's GitHub handle).
> 3. **Pretraining Scale:** OPERA is pretrained across **5 respiratory audio datasets** (136,000+ samples, ~440 hours: COVID-19 Sounds, UK COVID-19, COUGHVID, ICBHI, and HF Lung)—not 10 datasets. It is benchmarked across **19 downstream respiratory health tasks** spanning additional datasets (Coswara, KAUH, Respiratory@TR, SSBPR, MMlung, NoseMic).
> 4. **Input Representation:** OPERA models are **not** raw 1D waveform models; all three foundation models (**OPERA-CT, OPERA-CE, OPERA-GT**) operate on **2D Mel-spectrograms** (64 Mel filter banks extracted from 16 kHz mono audio).
> 5. **ICBHI 2017 Downstream Task:** In the OPERA benchmark, ICBHI 2017 is evaluated as **Task 7 (T7): Binary COPD vs. Healthy classification** (828 lung sound recordings from 90 patients: 793 COPD / 35 Healthy), evaluated primarily via **AUROC**—not 4-class crackle/wheeze classification with an ICBHI Score of 66.8%.
> 6. **Strict Grounding Policy:** Every detail explicitly verified from `arXiv:2406.16148` and `github.com/evelyn0414/OPERA` is clearly separated from details not recoverable from retrieved excerpts (marked `"Not reported / Not verified in retrieved excerpts"`). Suggested defaults are explicitly labeled as **Recommended Default**.

---

## 1. Paper Metadata, Verification & Summary

### Verified Paper Details

| Field | Verified Information | Source |
| :--- | :--- | :--- |
| **Exact Title** | Towards Open Respiratory Acoustic Foundation Models: Pretraining and Benchmarking | `arXiv:2406.16148` / GitHub |
| **Authors** | Yuwei Zhang, Tong Xia, Jing Han, Yu Wu, Georgios Rizos, Yang Liu, Mohammed Mosuily, Jagmohan Chauhan, Cecilia Mascolo | `arXiv:2406.16148` / BibTeX |
| **Publication Year** | 2024 (arXiv v1: June 23, 2024; v3: November 7, 2024; NeurIPS 2024) | `arXiv:2406.16148` |
| **Venue** | 38th Conference on Neural Information Processing Systems (NeurIPS 2024), Datasets and Benchmarks Track | Paper / Prompt |
| **arXiv Preprint** | `https://arxiv.org/abs/2406.16148` (HTML: `https://arxiv.org/html/2406.16148v3`) | Verified |
| **Official GitHub Repository** | `https://github.com/evelyn0414/OPERA` (MIT License) | Verified |
| **Pretrained Checkpoints** | Available on Zenodo and Hugging Face (auto-downloaded by `src/benchmark/model_util.py`) | GitHub README |

### Research Objective & Target Classes
OPERA (*OPEn Respiratory Acoustic foundation models*) is an open-source pretraining and benchmarking framework designed to learn generalizable respiratory audio representations via self-supervised learning (SSL) on large-scale unlabeled respiratory audio, and transfer them to diverse downstream clinical tasks.

- **Pretraining Corpus (5 Datasets, ~136K samples, ~440 hours):**
  1. **COVID-19 Sounds:** 40,866 induced coughs (2 s crops) + 36,605 deep breaths (8 s crops)
  2. **UK COVID-19:** 19,533 induced coughs (2 s crops) + 20,719 exhalations (4 s crops)
  3. **COUGHVID:** 7,179 induced coughs (2 s crops)
  4. **ICBHI 2017:** 538 stethoscope lung sound recordings (training split only; 8 s crops)
  5. **HF Lung:** 10,554 stethoscope lung sound recordings (8 s crops)
- **Downstream Benchmark (19 Tasks):**
  - **ICBHI 2017 Task (T7):** **Binary disease classification — COPD vs. Healthy** using lung sound recordings (**828 samples from 90 patients: 793 COPD / 35 Healthy**).
  - Other tasks span cough/breath COVID-19 detection, smoker detection (Coswara T8), lung disease classification (KAUH T10, Respiratory@TR T11), breathing rate/lung function estimation, etc.

### Main Contributions
- **Three Open Foundation Models:** Releases pretrained weights and code for **OPERA-CT** (Contrastive Transformer, 31M params), **OPERA-CE** (Contrastive EfficientNet-B0, 4M params), and **OPERA-GT** (Generative Masked Autoencoder ViT + Swin decoder, 21M encoder / 12M decoder).
- **Large-Scale Multi-Modality Respiratory Pretraining:** Unifies microphone-recorded coughs/breaths and stethoscope-recorded lung sounds into a single SSL pipeline.
- **19-Task Open Benchmark:** Demonstrates that respiratory-specific SSL models outperform general-audio foundation models (AudioMAE, CLAP, VGGish) on **16 out of 19 tasks**, including unseen datasets and new modalities.

### Known Limitations
- **Severe Class Imbalance in ICBHI T7:** The COPD vs. Healthy task has **793 COPD vs. 35 Healthy** recordings (~22.6:1 imbalance), making raw accuracy misleading and requiring AUROC or balanced metrics.
- **Pretraining Data Overlap Caution:** ICBHI's training partition (538 recordings) is included in OPERA's SSL pretraining corpus. While labels are not used during SSL, downstream evaluation must strictly respect patient-disjoint splits.
- **Audio-Specific Fine-Tuning Challenges:** The authors explicitly note that standard fine-tuning methods are not tailored for imbalanced, small-sample respiratory spectrograms, and that linear probing is often preferred when labeled downstream data is scarce.

### Paper vs. Repository Attribution
- **Explicitly Reported in Paper (`arXiv:2406.16148`):** 5 pretraining datasets with exact sample counts and crop lengths (ICBHI = 538 recordings, 22.2 s avg duration, 8 s crop), 16 kHz mono resampling, 64 Mel filter banks, 3 model architectures & parameter counts (OPERA-CT 31M, OPERA-CE 4M / 1280-dim, OPERA-GT 21M enc + 12M dec with 70% patch masking), contrastive bilinear similarity loss (COLA-style) and MAE MSE reconstruction loss, and ICBHI Task 7 (COPD / Healthy, 828 samples, 90 patients, 793 / 35).
- **Verified from Official GitHub Repository (`evelyn0414/OPERA`):** Exact feature extraction API (`extract_opera_feature(..., pretrain="operaCT", input_sec=8, dim=768)`), training entrypoints (`cola_pretraining.py`, `mae_pretraining.py`, `scripts/multiple_pretrain.sh`), evaluation scripts (`scripts/benchmark.sh`, `scripts/kauh_eval.sh`, `scripts/copd_eval.sh`), environment setup (`environment.yml`, `prepare_env.sh`, `prepare_code.sh`), and saliency map analysis (`res_analysis/saliency_map.py`).

---

## 2. Dataset & Preprocessing Pipeline

### A. ICBHI 2017 Dataset & Original Data Format
- **Raw ICBHI 2017 Database:** 920 `.wav` lung sound recordings from 126 patients (4 kHz to 44.1 kHz, 10–90 s duration), paired `.txt` respiratory cycle annotations (`start`, `end`, `crackle`, `wheeze`), `patient_diagnosis.csv` (patient-level clinical diagnoses: COPD, Healthy, URTI, Bronchiectasis, Pneumonia, Bronchiolitis, Asthma, LRTI), and the official 60/40 patient-disjoint split file.
- **How OPERA Uses ICBHI 2017:**
  1. **During SSL Pretraining:** Uses **538 full lung sound recordings** (mean duration 22.2 s, range 20.0–65.9 s) without labels, taking **8-second random crops** during training.
  2. **During Downstream Evaluation (Task 7 — COPD vs. Healthy):** Matches `.wav` recordings to `patient_diagnosis.csv` via `PatientID` (first token of filename), filtering to **COPD and Healthy** patients only: **828 recordings from 90 patients (793 COPD / 35 Healthy)**.
  3. **Clarification on Task Type:** OPERA's ICBHI Task 7 is **recording-level / patient-level disease diagnosis (COPD vs. Healthy)** using `patient_diagnosis.csv`, **not** cycle-level adventitious sound (crackle/wheeze) classification. *(Note: If your FYP targets 4-class crackle/wheeze cycle classification on ICBHI 2017, you can still use OPERA's pretrained encoders via `extract_opera_feature` on sliced respiratory cycles!)*

### B. Chronological Data Preparation & Preprocessing Pipeline

#### Stage 1: Audio Loading, Resampling & Mono Conversion
1. **What is done:** Load raw `.wav` audio, resample to **16 kHz**, and merge stereo/multi-channel audio into a **single mono channel**.
2. **Why it is necessary:** Standardizes heterogeneous sampling rates (ICBHI ranges from 4 kHz to 44.1 kHz; COUGHVID/UK COVID-19 are 48 kHz) into a unified acoustic space.
3. **Input $\rightarrow$ Output:** Variable-SR `.wav` $\rightarrow$ 1D float32 mono waveform at `sr = 16000 Hz`.
4. **Reported Parameters:** `target_sr = 16000` Hz, `mono = True`.

#### Stage 2: Mel-Spectrogram Extraction
1. **What is done:** Convert the 16 kHz mono waveform into a 2D log-Mel spectrogram using **64 Mel filter banks**.
2. **Why it is necessary:** All three OPERA backbones (Transformer, EfficientNet-B0, ViT) operate on 2D time-frequency spectrogram representations rather than raw 1D waveforms.
3. **Input $\rightarrow$ Output:** 1D waveform `(T_samples,)` $\rightarrow$ 2D Mel-spectrogram `(T_frames, 64)`.
4. **Reported Parameters:** `n_mels = 64`.
   *(Note: Exact `n_fft`, `win_length`, `hop_length`, and `fmin`/`fmax` are not explicitly printed in the retrieved text snippets—check `src/util.py` in `evelyn0414/OPERA`. **Recommended Default (standard COLA / AudioMAE 16 kHz config):** `n_fft = 1024`, `win_length = 400` (25 ms) or `1024`, `hop_length = 160` (10 ms) or `320` (20 ms), `fmin = 50`, `fmax = 8000`.)*

#### Stage 3: Fixed-Length Cropping / Padding
1. **What is done:** Crop or pad spectrograms to a fixed duration matched to the respiratory modality:
   - **Lung sounds (ICBHI, HF Lung):** **8 seconds** (`input_sec = 8`).
   - **Deep breath:** 8 seconds.
   - **Exhalation:** 4 seconds.
   - **Induced cough:** 2 seconds.
2. **Why it is necessary:** Ensures uniform tensor dimensions for batching and captures multiple breath cycles (an average adult respiratory cycle is ~2.5–3.5 s, so 8 s captures 2–3 full cycles).
3. **Reported Parameters:** `input_sec = 8` for ICBHI lung sounds (verified in both Table 4.1 and GitHub README example `extract_opera_feature(..., input_sec=8)`).
4. **Bug Warning:** For downstream cycle-level ICBHI tasks (where cycles are ~2–4 s), padding short cycles to 8 s with zeros creates large empty spectrogram regions. Use cyclic tiling/repeating or adjust `input_sec` carefully if adapting OPERA to cycle-level classification.

#### Stage 4: Pretraining Augmentations (SSL-Specific)
- **OPERA-CT & OPERA-CE (Contrastive Learning):** Randomly crops **two distinct segments** from the same audio spectrogram to form a **positive pair** $(x, x^+)$; segments from different recordings in the mini-batch serve as **negative pairs** $(x, x^-)$.
- **OPERA-GT (Generative Masked Autoencoder):** Splits the fixed-length spectrogram into non-overlapping 2D patches and **randomly masks 70% of the patches** during pretraining.

---

## 3. Data Splitting & Leakage Prevention

- **Granularity:** **Strict Patient-Level / Subject-Disjoint Splitting** across train, validation, and test sets so that recordings from the same patient never appear in multiple splits.
- **ICBHI Pretraining vs. Downstream Separation:**
  - Table 4.1 lists **538 ICBHI recordings** used in SSL pretraining (corresponding to the official ICBHI 60% training split of 539 recordings).
  - Downstream Task 7 (COPD / Healthy) uses **828 recordings from 90 patients (793 COPD / 35 Healthy)**.
- **Exact Train/Val/Test Split Ratios for Task 7:** Not explicitly printed in the retrieved excerpts (**Not verified in retrieved excerpts**; inspect `datasets/icbhi/` and `src/benchmark/` in `evelyn0414/OPERA` to confirm whether 5-fold patient-wise CV or fixed train/val/test split is used for T7).

---

## 4. Layer-by-Layer Model Architecture & Tensor Flow

OPERA provides **three distinct foundation model architectures**, all taking 2D Mel-spectrograms `(Batch, 1, T_frames, 64)` as input and outputting a fixed-dimensional embedding vector for downstream linear probing or fine-tuning.

### Summary Comparison of the Three OPERA Models

| Model | SSL Paradigm | Backbone Architecture | Trainable Params | Output Feature Dim |
| :--- | :--- | :--- | :--- | :--- |
| **OPERA-CT** | Contrastive (COLA-style) | Hierarchical Token-Semantic Audio Transformer (HTS-AT) | **31M** | **768** (verified in README) |
| **OPERA-CE** | Contrastive (COLA-style) | **EfficientNet-B0** (CNN) | **~4M** | **1280** (verified in paper) |
| **OPERA-GT** | Generative (AudioMAE-style) | **ViT** Encoder + Lightweight **Swin Transformer** Decoder | **21M** (Enc) + **12M** (Dec) | **384 / 768** *(check repo)* |

### 1. OPERA-CT (Contrastive Transformer — 31M Params)
- **Backbone:** Transformer-based audio encoder (HTS-AT variant) trained with contrastive learning.
- **Pretraining Objective:** Bilinear similarity contrastive loss (COLA):
  $$\mathcal{L}_{\text{contrastive}} = -\log \frac{\exp(s(x, x^+))}{\sum_{x' \in \{x^+\} \cup \mathcal{N}} \exp(s(x, x'))}$$
  where $s(x, x')$ is the bilinear similarity between projected representations of two segments from the same spectrogram ($x, x^+$) vs. negative segments from other recordings ($\mathcal{N}$).
- **Downstream Feature Dim:** `768`.

### 2. OPERA-CE (Contrastive EfficientNet — 4M Params)
- **Backbone:** Lightweight **EfficientNet-B0** CNN encoder trained with the same contrastive objective as OPERA-CT.
- **Downstream Feature Dim:** `1280`.
- **Edge AI Relevance:** With only **4M parameters**, OPERA-CE is the most suitable OPERA variant for resource-constrained or edge deployment.

### 3. OPERA-GT (Generative Transformer — 21M Encoder + 12M Decoder)
- **Backbone:** **Vision Transformer (ViT)** encoder (21M params) paired with a lightweight **Swin Transformer** decoder (12M params).
- **Pretraining Objective:** Masked spectrogram reconstruction with **70% random patch masking**, minimizing Mean Squared Error (MSE) over the masked patches:
  $$\mathcal{L}_{\text{gen}} = \frac{1}{|\mathcal{M}|} \sum_{i \in \mathcal{M}} \| \hat{P}_i - P_i \|_2^2$$
- **Downstream Use:** Discard the 12M Swin decoder; use the 21M ViT encoder to extract spectrogram representations.

### Unified Architecture & Downstream Tensor Flow
```text
Raw Lung Audio (.wav, 4–44.1 kHz)
   │
   ▼  Resample to 16 kHz + Mono + 64-bin Log-Mel Spectrogram + 8s Crop
Mel-Spectrogram Tensor
   Shape: (Batch, 1, T_frames, 64)
   │
   ├───────────────────────────────────┬───────────────────────────────────┐
   ▼                                   ▼                                   ▼
┌───────────────────────┐   ┌───────────────────────┐   ┌───────────────────────┐
│  OPERA-CT (31M)       │   │  OPERA-CE (4M)        │   │  OPERA-GT (21M Enc)   │
│  Audio Transformer    │   │  EfficientNet-B0 CNN  │   │  ViT Encoder          │
│  (Contrastive SSL)    │   │  (Contrastive SSL)    │   │  (70% Masked MAE SSL) │
└───────────────────────┘   └───────────────────────┘   └───────────────────────┘
   │                           │                           │
   ▼                           ▼                           ▼
Embedding: (B, 768)         Embedding: (B, 1280)        Embedding: (B, D_gt)
   │                           │                           │
   └───────────────────────────┴───────────────────────────┘
                               │
                               ▼
              ┌─────────────────────────────────┐
              │  Downstream Evaluation Head     │
              │  Option A: Linear Probing       │
              │    (Frozen Encoder + Linear/MLP)│
              │  Option B: End-to-End Finetune  │
              └─────────────────────────────────┘
                               │
                               ▼
                 Logits: (Batch, Num_Classes)
         [e.g., (B, 2) for T7 COPD/Healthy, or (B, 4) for 4-class ICBHI]
```

---

## 5. Training Procedure & Hyperparameters

| Stage / Parameter | Verified Value / Description | Status |
| :--- | :--- | :--- |
| **Pretraining Scripts** | `cola_pretraining.py` (OPERA-CT, OPERA-CE) and `mae_pretraining.py` (OPERA-GT) | Verified (GitHub) |
| **Pretraining Loss** | Bilinear Contrastive Loss (CT/CE); Masked Patch MSE Loss with 70% masking (GT) | Verified (Paper) |
| **Downstream Protocols** | Two protocols evaluated: **(1) Linear Probing** (frozen pretrained encoder + linear classifier) and **(2) End-to-End Fine-Tuning** | Verified (Paper) |
| **Optimizer / LR / Epochs / Batch Size** | Exact numerical values for pretraining and downstream linear probing/fine-tuning are **Not verified in retrieved excerpts** | Inspect `cola_pretraining.py`, `mae_pretraining.py`, and `src/benchmark/linear_eval.py` in `evelyn0414/OPERA` |
| **Recommended Defaults (for Fine-Tuning OPERA on ICBHI)** | AdamW (`lr=1e-4` for head, `1e-5` for backbone; `weight_decay=1e-4`), Cosine Annealing LR schedule, Batch Size `32` or `64`, `50` epochs with Early Stopping on validation AUROC / ICBHI Score, Class-Weighted Cross-Entropy Loss | **Recommended Default** |

---

## 6. Evaluation Protocol & Reported Results

### Evaluation Metrics
- **Primary Benchmark Metric in OPERA:** **AUROC** (Area Under the Receiver Operating Characteristic Curve) is used across the 19 downstream classification tasks (including ICBHI Task 7) because clinical respiratory datasets are heavily imbalanced.
- **Official ICBHI 4-Class Metrics (if adapting OPERA to Crackle/Wheeze classification):**
  $$S_e = \frac{C_{\text{correct}} + W_{\text{correct}} + B_{\text{correct}}}{C_{\text{total}} + W_{\text{total}} + B_{\text{total}}}, \quad S_p = \frac{N_{\text{correct}}}{N_{\text{total}}}, \quad \text{ICBHI Score} = \frac{S_e + S_p}{2}$$

### Verified Results Reported in the Paper
- **Overall Benchmark Performance:** OPERA's pretrained foundation models outperform general-audio pretrained models (AudioMAE, CLAP, VGGish) on **16 out of 19 downstream respiratory health tasks**.
- **Generalization to Unseen Data:** Tasks 8–12 (unseen datasets during pretraining) all achieve **AUROC > 0.68**.
- **Fine-Tuning Gains with Larger Labeled Data:** On Task 12 (7,468 samples), fine-tuning OPERA-CT improves AUROC from **0.781 (linear evaluation)** to **0.994 (fine-tuning)**; on larger labeled sets (6,648 samples), OPERA-GT reaches **0.739 AUROC**.
- **Exact ICBHI Task 7 (COPD / Healthy) Table Cells:** Exact per-model AUROC numbers for T7 in Table 4 / Table 5 were not recoverable from the retrieved text snippets (**Not verified in retrieved excerpts**; see Table 4 & Table 5 of `arXiv:2406.16148v3` or `cks/logs/` in `evelyn0414/OPERA`).

---

## 7. End-to-End Reproduction Blueprint & Pseudocode

### A. Official Installation & Environment Setup (from `evelyn0414/OPERA`)
```bash
git clone https://github.com/evelyn0414/OPERA.git
cd ./OPERA
conda env create --file environment.yml
sh ./prepare_env.sh
source ~/.bashrc
conda init
conda activate audio
sh ./prepare_code.sh
```

### B. Extracting Pretrained OPERA Features on ICBHI 2017 (Official API)
The fastest, highest-leverage way to use OPERA for your FYP is to extract frozen embeddings using the official `extract_opera_feature` utility (which automatically downloads the pretrained checkpoints from Zenodo/HuggingFace):

```python
import numpy as np
from src.benchmark.model_util import extract_opera_feature

# sound_dir_loc: numpy array of absolute/relative paths to your .wav files
# (either full ICBHI recordings for COPD/Healthy, or sliced respiratory cycles for 4-class classification)
sound_dir_loc = np.load("feature/icbhi/sound_dir_loc.npy")

# Extract 768-dim embeddings with OPERA-CT (8-second input window)
opera_ct_features = extract_opera_feature(
    sound_dir_loc,
    pretrain="operaCT",
    input_sec=8,
    dim=768
)
np.save("feature/icbhi/operaCT_feature.npy", np.array(opera_ct_features))

# Optional: Extract lightweight 1280-dim embeddings with OPERA-CE (4M params)
opera_ce_features = extract_opera_feature(
    sound_dir_loc,
    pretrain="operaCE",
    input_sec=8,
    dim=1280
)
np.save("feature/icbhi/operaCE_feature.npy", np.array(opera_ce_features))
```

### C. Downstream Linear Probing / Classification Blueprint
```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, confusion_matrix

def run_linear_probe(X_train, y_train, X_test, y_test):
    """
    Strict patient-disjoint linear probing on frozen OPERA embeddings.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    clf = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",  # Critical for ICBHI class imbalance
        C=1.0
    )
    clf.fit(X_train_scaled, y_train)

    probs = clf.predict_proba(X_test_scaled)
    preds = clf.predict(X_test_scaled)

    if probs.shape[1] == 2:
        auroc = roc_auc_score(y_test, probs[:, 1])
    else:
        auroc = roc_auc_score(y_test, probs, multi_class="ovr", average="macro")

    cm = confusion_matrix(y_test, preds)
    return auroc, cm
```

---

## 8. Paper vs. Code Discrepancies, Pitfalls & Verification Checklist

### Key Discrepancies & Clarifications
1. **Prompt Metadata vs. Actual Paper:** Always cite **`arXiv:2406.16148`** and **Yuwei Zhang et al. (2024)**—not `2406.19329`.
2. **Task 7 vs. 4-Class ICBHI:** OPERA's native ICBHI benchmark task (T7) is **binary COPD vs. Healthy** (828 recordings, 90 patients), not 4-class crackle/wheeze cycle classification. If your FYP targets 4-class cycle classification, slice the 6,898 cycles first, save them as `.wav` files, and pass their paths into `extract_opera_feature`.
3. **Input Modality:** OPERA operates on **16 kHz, 64-bin Mel-spectrograms**, not raw 1D waveforms.

### Common Pitfalls When Reproducing OPERA on ICBHI 2017
1. **Data Leakage Between Train & Test Patients:** Never split recordings or cycles randomly; always split strictly by `PatientID` (or use the official ICBHI 60/40 patient-disjoint split).
2. **Ignoring Class Imbalance:** On ICBHI T7 (793 COPD vs. 35 Healthy), an unweighted classifier can achieve 95.8% accuracy by predicting COPD for every sample while having 0.0 Specificity. Always use `class_weight="balanced"` (or focal/weighted loss) and report **AUROC, Sensitivity, and Specificity**.
3. **Mismatched `input_sec`:** OPERA-CT/CE/GT were pretrained on **8-second** lung sound crops (`input_sec=8`). Using a drastically different window length during inference without matching the model's positional embeddings degrades performance.

### Pre-Training / Evaluation Verification Checklist
- [ ] Cloned `https://github.com/evelyn0414/OPERA` and activated the `audio` conda environment.
- [ ] Verified all ICBHI `.wav` files are resampled to **16 kHz mono** before spectrogram extraction.
- [ ] Confirmed zero patient overlap between training, validation, and test splits.
- [ ] Verified `extract_opera_feature` downloads checkpoints cleanly and outputs `(N, 768)` for `operaCT` or `(N, 1280)` for `operaCE`.
- [ ] Verified `StandardScaler` is fit **only** on the training split.
- [ ] Reported **AUROC** (for T7 COPD/Healthy) and **Sensitivity ($S_e$), Specificity ($S_p$), and ICBHI Score** (if evaluating 4-class crackle/wheeze).

---

## 9. Direct Links & Verified References

1. **Official Paper (arXiv / NeurIPS 2024 Datasets and Benchmarks Track):**
   Yuwei Zhang, Tong Xia, Jing Han, Yu Wu, Georgios Rizos, Yang Liu, Mohammed Mosuily, Jagmohan Chauhan, Cecilia Mascolo (2024). *Towards Open Respiratory Acoustic Foundation Models: Pretraining and Benchmarking*.
   - arXiv Abstract & PDF: `https://arxiv.org/abs/2406.16148`
   - arXiv HTML: `https://arxiv.org/html/2406.16148v3`
2. **Official GitHub Repository (Code, Scripts, Pretrained Checkpoints & Logs):**
   - `https://github.com/evelyn0414/OPERA`
3. **ICBHI 2017 Respiratory Sound Database:**
   - `https://bhichallenge.med.auth.gr` (CC0 License)