# Technical Reproduction Guide: Evi-CARD — Structured Auscultation Evidence Modeling for Multi-Protocol Respiratory Sound Classification (Yuan et al., Frontiers in Medicine 2026)

> **Critical Verification Notice (Metadata & Scope Corrections)**
> Before implementing this pipeline, note several major discrepancies between the reference metadata provided in your prompt and the **actual verified Evi-CARD paper**:
>
> 1. **Actual Paper Identity, Authors, Venue & Date:**
>    - The arXiv ID in your prompt (`arXiv:2404.09454`) belongs to an unrelated CVPR 2024 fairness paper (*Utility-Fairness Trade-Offs and How to Find Them*, Dehdashtian et al., 2024).
>    - **Arka Roy & Udit Satija** are not the authors of Evi-CARD (they authored *RDLINet* and *ILDNet*).
>    - The **actual verified Evi-CARD paper** is titled **"Structured auscultation evidence modeling for multi-protocol respiratory sound classification"**, authored by **Yuan Yuan, Qi Zhang, Yinuo Liu, Yang Chen, and Xiaowei Wang** (Naval Medical University, Shanghai, China), published in ***Frontiers in Medicine*** (Sec. Respiratory Medicine), **Volume 13, Article 1987793**, on **October 20/21, 2026**, with **DOI: `https://doi.org/10.3389/fmed.2026.1987793`**, **PMID: `42985215`**, and **PMCID: `PMC13731408`**.
>
> 2. **Acronym Definition:** **Evi-CARD** stands for **Evidential Concept-Aligned Respiratory Diagnosis** (not "Evidence-Based Computer-Aided Respiratory Disease Diagnosis").
>
> 3. **Task Clarification (KAUH vs. BRACETS vs. ICBHI 2017):**
>    - On **KAUH-primary**, Evi-CARD evaluates **binary Healthy vs. Obstructive (Asthma + COPD)** classification at the patient level (35 Healthy, 32 Asthma, 9 COPD; 36 other cases excluded), achieving **95.1% AUROC, 88.0% Balanced Accuracy, 88.1% Macro F1, and 5.1% ECE**.
>    - The **5-disease classification task** (Healthy, COPD, Asthma, ILD, Pulmonary Infection) is actually **BRACETS A3** (achieving **70.2% Balanced Accuracy**), while **BRACETS A2** is a 3-class task (Healthy, Obstructive, Restrictive; **77.8% Balanced Accuracy**).
>    - **ICBHI 2017** (alongside **HF_Lung_V1** and **SPRSound**) is used in **Stage 1** to train and evaluate the **concept-aligned evidence layer** (predicting **wheeze, crackle, inspiration, and expiration**).
>
> 4. **Strict Grounding Policy:** Every detail explicitly verified from `10.3389/fmed.2026.1987793` (`PMC13731408`) is reported verbatim. Any low-level matrix dimensions or layer counts not recoverable from retrieved excerpts are explicitly marked `"Not reported / Not verified in retrieved excerpts"`, and any suggested implementation defaults are clearly labeled as **Recommended Default**.

---

## 1. Paper Metadata, Verification & Summary

### Verified Paper Details
| Field | Verified Information | Source |
| :--- | :--- | :--- |
| **Exact Title** | Structured auscultation evidence modeling for multi-protocol respiratory sound classification | `10.3389/fmed.2026.1987793` |
| **Framework Name** | **Evi-CARD** (*Evidential Concept-Aligned Respiratory Diagnosis*) | Paper Abbreviations |
| **Complete Author List** | Yuan Yuan, Qi Zhang, Yinuo Liu, Yang Chen, Xiaowei Wang | Frontiers in Medicine / PubMed |
| **Affiliations** | Shanghai Changzheng Hospital, Shanghai Changhai Hospital, and Center for Translational Medicine, Naval Medical University, Shanghai, China | Frontiers in Medicine |
| **Publication Date** | October 20/21, 2026 | Frontiers / PubMed |
| **Journal / Venue** | *Frontiers in Medicine*, Section: Respiratory Medicine, Volume 13, Article 1987793 | Verified |
| **DOI** | `https://doi.org/10.3389/fmed.2026.1987793` | Verified |
| **PubMed / PMC IDs** | `PMID: 42985215` \| `PMCID: PMC13731408` (CC BY 4.0 Open Access) | Verified |
| **Official GitHub Repository** | Not reported in retrieved excerpts *(check Data/Code Availability section of full XML/PDF at `10.3389/fmed.2026.1987793`)* | Verified |

### Research Objective & Target Classes
Conventional deep learning models map respiratory acoustic features directly to disease labels as a black box, providing no explicit access to the clinical auscultation findings (wheezes, crackles, respiratory phases) supporting each prediction. **Evi-CARD** solves this by organizing frozen foundation-model acoustic tokens (**OPERA**) into **structured clinical evidence** before protocol-specific disease decoding:

1. **Stage 1 — Clinical Concept Layer (Trained & Evaluated on ICBHI 2017, HF_Lung_V1, SPRSound):**
   - **4 Target Auscultation Concepts:**
     1. `Wheeze` (adventitious sound)
     2. `Crackle` (adventitious sound)
     3. `Inspiration` (respiratory phase)
     4. `Expiration` (respiratory phase)
   - Because not all datasets annotate all 4 concepts (e.g., ICBHI annotates crackles/wheezes per respiratory cycle, whereas HF_Lung_V1 annotates wheeze, crackle, inspiration, and expiration), **missing concept labels are masked during Stage 1 training**.

2. **Stage 2 — Protocol-Specific Disease Classification (Frozen Evidence Pathway + Disease-Query Decoder):**
   - **KAUH-primary (Binary, Patient-Level):** `Healthy` (35 patients) vs. `Obstructive` (`Asthma` 32 + `COPD` 9 = 41 patients); 36 other KAUH cases excluded.
   - **BRACETS A2 (3-Class, Recording-Level):** `Healthy`, `Obstructive`, `Restrictive` (78 adult participants; 1,097 recordings).
   - **BRACETS A3 (5-Class, Recording-Level):** `Healthy`, `COPD`, `Asthma`, `ILD`, `Pulmonary Infection` (78 adult participants; 1,097 recordings).

### Main Contributions
- **Structured Evidential Architecture (MLQ + ECMB + Gated Residual Memory + CDQD):** Bridges frozen **OPERA** acoustic tokens and clinical disease diagnosis via an explicit concept dictionary for wheeze, crackle, inspiration, and expiration.
- **Handling Concept Incompleteness via Attention-Constrained Residual Memory:** Recognizes that 4 predefined concepts cannot capture all disease-relevant acoustic cues (e.g., diminished breath sounds, vocal resonance, pleural rubs). Pairs the concept pathway with an attention-constrained gated residual memory pathway that preserves complementary acoustic information.
- **Multi-Protocol Adaptability:** Keeps the Stage 1 evidence pathway **frozen** and swaps lightweight protocol-specific **Concept-Guided Disease Query Decoders (CDQD)** for different clinical label taxonomies (binary, 3-class, 5-class) and evaluation granularities (recording-level vs. patient-level).
- **Superior Calibration & Concept Accuracy:** Outperforms acoustic-probe and scalar concept-readout baselines in both concept prediction accuracy and calibration (**ECE = 5.1%** on KAUH-primary) across HF_Lung_V1, SPRSound, and ICBHI.

### Known Limitations (Explicitly Noted by Authors)
- **Not a Strict Scalar Concept Bottleneck:** Because the residual pathway's attention ceiling limits disease-query attention allocated to residual positions *without* strictly bounding their downstream logit contribution, Evi-CARD is not a strict scalar concept bottleneck, and no clinical meaning is assigned to its residual-memory slots.
- **Within-Cohort Cross-Validation Only:** All disease evaluations (BRACETS A2/A3, KAUH-primary) are conducted via within-cohort 5-fold subject-independent cross-validation rather than external-cohort validation across independent hospitals/devices.

---

## 2. Dataset & Preprocessing Pipeline

### A. Datasets & Original Data Format
Evi-CARD integrates **5 public respiratory sound datasets** with distinct roles:

| Dataset | Scale & Structure | Role in Evi-CARD | Labels Used |
| :--- | :--- | :--- | :--- |
| **ICBHI 2017** | 920 `.wav` recordings, 126 patients, 6,898 annotated respiratory cycles (`.txt`: `start`, `end`, `crackle`, `wheeze`; `patient_diagnosis.csv`) | **Stage 1** Concept training & concept evaluation | `wheeze`, `crackle` (missing phase labels masked) + source-side auxiliary disease supervision |
| **HF_Lung_V1** | 261 participants; 9,765 15 s recordings | **Stage 1** Concept training & concept evaluation | `wheeze`, `crackle`, `inspiration`, `expiration` |
| **SPRSound** | Pediatric respiratory sound database (SJTU) | **Stage 1** Concept training & concept evaluation | Adventitious sound concept labels (missing labels masked) |
| **KAUH-primary** | King Abdullah University Hospital stethoscope recordings; 76 included patients (35 Healthy, 32 Asthma, 9 COPD; 36 excluded) | **Stage 2** Disease evaluation (excluded from Stage 1) | Patient-level Binary: `Healthy` vs. `Obstructive` |
| **BRACETS** | 78 adult participants; 1,097 multi-site digital auscultation recordings | **Stage 2** Disease evaluation | Recording-level **A2** (3-class) & **A3** (5-class) |

### B. Chronological Data Preparation & Preprocessing Pipeline

#### Stage 1: Audio Loading & Resampling (OPERA Front-End Compatibility)
1. **What is done:** Load raw `.wav` audio from ICBHI / HF_Lung_V1 / SPRSound / KAUH / BRACETS, convert to mono, and resample to **16 kHz** (required by the frozen OPERA foundation model backbone).
2. **Why it is necessary:** Harmonizes heterogeneous stethoscope sampling rates (4 kHz–44.1 kHz in ICBHI) to match OPERA's pretraining distribution.
3. **Input $\rightarrow$ Output:** Variable-SR `.wav` $\rightarrow$ 1D mono float32 waveform at `16,000 Hz`.

#### Stage 2: Overlapping 8-Second Clip Segmentation
1. **What is done:** Slice each continuous recording into **overlapping 8-second segments** (`clip_duration = 8.0 s`).
2. **Why it is necessary:** Matches OPERA's native 8-second lung sound pretraining window and ensures each segment spans multiple respiratory cycles (~2–3 full breaths).
3. **Concept Label Assignment (Verified in Paper):**
   - *"A concept was marked as present in an 8 s clip when its annotated interval overlapped with the clip. Missing concept labels were masked during training."*
   - For **ICBHI 2017**, iterate over the paired `.txt` respiratory cycle intervals `[start_time, end_time]`. If any cycle overlapping `[clip_start, clip_end]` has `crackle == 1`, set `y_crackle = 1` (else `0`); if any overlapping cycle has `wheeze == 1`, set `y_wheeze = 1` (else `0`). Set `mask_inspiration = 0, mask_expiration = 0` so unannotated respiratory phases do not penalize the loss.
4. **Input $\rightarrow$ Output:** Full recording + `.txt` annotations $\rightarrow$ Overlapping 8 s clips `(128000,)` + 4-dim binary concept vector `y_c` + 4-dim binary validity mask `m_c`.

#### Stage 3: Time-Frequency Spectrogram & Token Stride Alignment
1. **What is done:** Extract Mel-spectrograms for the frozen OPERA backbone using a **64 ms window** and a **32 ms frame shift**.
2. **Token Geometry (Verified in Paper):**
   - *"Along the time axis, each token advances by four frames, giving a **128 ms token stride**; this value is the displacement between adjacent tokens."*
   - For an 8 s (8,000 ms) segment: $\approx 250$ spectrogram frames $\rightarrow$ $\approx 62\text{--}63$ temporal tokens along the time axis.
3. **Reported Parameters:**
   - Window length: `64 ms` (1,024 samples at 16 kHz)
   - Frame shift (hop length): `32 ms` (512 samples at 16 kHz)
   - Token stride: `4 frames = 128 ms`
   - Mel filter banks: `64` (standard OPERA-CT / OPERA-CE front-end)

#### Stage 4: Class Balancing & Augmentation
- **Reported in Paper:** Explicit audio augmentations (e.g., Mixup/SpecAugment) are *Not reported / Not verified in retrieved excerpts* (note that the OPERA backbone is **frozen**, so acoustic features can be pre-extracted once per 8 s segment).
- **Recommended Default (Not in Paper):** Use inverse-frequency class weights or focal/BCE pos-weights in Stage 1 and Stage 2 losses to counter severe class imbalance on ICBHI/KAUH.

---

## 3. Data Splitting & Leakage Prevention

- **Stage 1 vs. Stage 2 Leakage Prevention:**
  - **KAUH-primary is strictly excluded from Stage 1 pretraining**, and the Stage 1 evidence pathway is **completely frozen** before Stage 2 protocol-specific disease training begins.
- **Subject-Independent 5-Fold Cross-Validation (Verified):**
  - **BRACETS A2 & A3:** Subject-independent **5-fold cross-validation** evaluated at the **recording level** (all recordings from a given participant stay in the same fold).
  - **KAUH-primary:** Subject-independent **5-fold cross-validation** evaluated at the **patient level** (pooled out-of-fold evaluation across all 5 folds for Healthy vs. Obstructive).
- **Inner Validation for Early Stopping:**
  - Early stopping in Stage 2 is strictly controlled by an **inner validation split** carved out of the training folds (never using the held-out outer test fold).

---

## 4. Layer-by-Layer Model Architecture & Tensor Flow

Evi-CARD consists of **5 modular stages** stacked on top of a **frozen OPERA** foundation model:

### Module 1: Frozen OPERA Backbone
- Encodes each overlapping 8 s segment into multi-layer acoustic token sequences (128 ms token stride).
- All OPERA weights remain **frozen** throughout Stage 1 and Stage 2.

### Module 2: Multi-Layer Query (MLQ)
- Extracts and adapts token sequences from **multiple selected intermediate and final OPERA layers** (rather than only the final layer).
- Projects each layer-specific token sequence into a shared latent dimension $D$ so downstream concept queries can attend to both low-level spectral transients (crackles) and high-level tonal/phase patterns (wheezes, inspiration/expiration).

### Module 3: Evidential Concept Memory Bank (ECMB)
- Maintains a **learnable concept query set / explicit concept dictionary** corresponding to the 4 clinical auscultation concepts: **`[Wheeze, Crackle, Inspiration, Expiration]`**.
- Uses cross-attention over the MLQ-adapted acoustic tokens to produce:
  1. **Concept-aligned latent evidence vectors** $E_{\text{concept}} \in \mathbb{R}^{4 \times D}$ (capturing diverse acoustic forms of each concept).
  2. **Concept presence probabilities / evidential scores** $\hat{c} \in [0, 1]^4$ together with **learned evidence weights** quantifying the reliability/strength of each concept in the 8 s clip.

### Module 4: Attention-Constrained Gated Residual Memory Pathway
- Because wheeze, crackle, inspiration, and expiration do not exhaust all clinically relevant acoustic cues, a parallel **gated residual memory** extracts $M_{\text{res}}$ complementary latent slots $E_{\text{res}} \in \mathbb{R}^{M_{\text{res}} \times D}$ from the MLQ tokens.
- **Attention Ceiling Constraint:** During disease decoding, an explicit attention ceiling restricts the total attention mass that disease queries can allocate to residual memory positions, ensuring predictions remain anchored to the concept-aligned evidence while still retaining a controlled route for non-concept acoustic cues.

### Module 5: Concept-Guided Disease Query Decoder (CDQD)
- Receives the concatenated evidence matrix $E = [E_{\text{concept}}; E_{\text{res}}] \in \mathbb{R}^{(4 + M_{\text{res}}) \times D}$ weighted by learned evidence weights.
- Maintains **protocol-specific learnable disease queries** $Q_{\text{disease}} \in \mathbb{R}^{K \times D}$ (where $K = 2$ for KAUH-primary, $K = 3$ for BRACETS A2, $K = 5$ for BRACETS A3).
- Cross-attends from $Q_{\text{disease}}$ to the structured evidence matrix $E$ (subject to the residual attention ceiling) and projects to class logits $\hat{y} \in \mathbb{R}^K$.
- **Recording / Patient Aggregation:** Clip-level predictions across overlapping 8 s segments are aggregated to recording-level (BRACETS) or patient-level (KAUH-primary) probabilities.

> *Note on Exact Hidden Dimensions:* Exact values for $D$, $M_{\text{res}}$, number of attention heads, and the residual attention ceiling $\tau$ were not recovered from the retrieved snippets (**Not verified in retrieved excerpts**; inspect Section 2.2 / Table 2 of `https://www.frontiersin.org/journals/medicine/articles/10.3389/fmed.2026.1987793/full`). **Recommended Defaults:** $D = 256$, $M_{\text{res}} = 4$, `num_heads = 4`, residual attention ceiling $\tau = 0.25$.

### ASCII Architecture & Tensor Flow Diagram
```text
Input: Overlapping 8 s Respiratory Audio Segment (16 kHz mono)
   │
   ▼  STFT / Mel-Spectrogram (64 ms window, 32 ms hop -> 128 ms token stride)
┌─────────────────────────────────────────────────────────────────────────┐
│  Frozen OPERA Foundation Model Backbone                                 │
│  Extracts multi-layer acoustic token sequences {H^(l)}                  │
└─────────────────────────────────────────────────────────────────────────┘
   │
   ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  Multi-Layer Query (MLQ) Adaptation                                     │
│  Projects & fuses intermediate + high-level OPERA tokens                │
│  Shape: (Batch, T_tokens, D)                                            │
└─────────────────────────────────────────────────────────────────────────┘
   │                                         │
   ▼                                         ▼
┌─────────────────────────────────────┐   ┌─────────────────────────────────┐
│  Evidential Concept Memory Bank     │   │  Gated Residual Memory Pathway  │
│  (ECMB)                             │   │  Preserves complementary cues   │
│  Learnable Concept Queries (4):     │   │  outside the 4 concepts         │
│  [Wheeze, Crackle, Insp, Exp]       │   │  Shape: (Batch, M_res, D)       │
│  + Learned Evidence Weights         │   └─────────────────────────────────┘
│  -> Concept Probs: (Batch, 4)       │                  │
│  -> Concept Evidence: (Batch, 4, D) │                  │
└─────────────────────────────────────┘                  │
   │                                                     │
   └──────────────────────────┬──────────────────────────┘
                              ▼  Concatenate: E = [E_concept; E_res]
                   Structured Evidence Matrix: (Batch, 4 + M_res, D)
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  Concept-Guided Disease Query Decoder (CDQD)  [Stage 2 — Trainable]     │
│  Learnable Disease Queries Q_disease: (Batch, K, D)                     │
│  Cross-Attention(Q_disease, E) with Residual Attention Ceiling          │
│  -> Protocol-Specific Disease Logits: (Batch, K)                        │
│     [K=2 KAUH-primary | K=3 BRACETS A2 | K=5 BRACETS A3]                │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 5. Training Procedure & Hyperparameters

| Hyperparameter / Setting | Verified Value from Paper (`10.3389/fmed.2026.1987793`) | Status / Notes |
| :--- | :--- | :--- |
| **Backbone Status** | **OPERA frozen** in both Stage 1 and Stage 2 | Verified |
| **Two-Stage Protocol** | **Stage 1:** Train shared evidence pathway (MLQ + ECMB + residual memory) using masked concept supervision + source-side auxiliary disease supervision (KAUH-primary excluded). **Stage 2:** Freeze evidence pathway; train protocol-specific CDQD decoder. | Verified |
| **Learning Rate** | **$1.0 \times 10^{-3}$** | Verified |
| **Weight Decay** | **$1.0 \times 10^{-4}$** | Verified |
| **Batch Size** | **32** | Verified |
| **Max Epochs** | **At most 50 epochs** (Stage 1) / **At most 20 epochs** (Stage 2) | Verified |
| **Early Stopping** | Based on **inner validation** performance | Verified |
| **Random Seed** | **42** (fixed) | Verified |
| **Optimizer** | *Not explicitly printed in snippet* (**Recommended Default:** `AdamW` with `lr=1e-3`, `weight_decay=1e-4`) | Recommended Default |
| **Loss Functions** | **Stage 1:** Masked concept classification/evidential loss (masks missing concept labels per dataset) + auxiliary disease loss. **Stage 2:** Protocol-specific disease classification loss (Cross-Entropy / class-weighted CE). | Verified (exact weighting lambdas: check Section 2.3 of PDF) |

---

## 6. Evaluation Protocol & Reported Results

### Evaluation Metrics Reported in Evi-CARD
- **Disease Classification Metrics:**
  - **AUROC** (Area Under the ROC Curve)
  - **Balanced Accuracy** ($\frac{1}{K}\sum_{k=1}^K \text{Recall}_k$)
  - **Macro F1-Score**
  - **ECE (Expected Calibration Error)** — measures how well predicted probabilities match true empirical accuracy.
- **Concept Layer Metrics (on ICBHI, HF_Lung_V1, SPRSound):**
  - Concept prediction accuracy/AUROC/F1 and **C-ECE (Concept-level Expected Calibration Error)**.
- **Official ICBHI 4-Class Metrics (if adapting Evi-CARD's Stage 1 concept layer to 4-class ICBHI cycle classification):**
  $$S_e = \frac{C_{\text{correct}} + W_{\text{correct}} + B_{\text{correct}}}{C_{\text{total}} + W_{\text{total}} + B_{\text{total}}}, \quad S_p = \frac{N_{\text{correct}}}{N_{\text{total}}}, \quad \text{ICBHI Score} = \frac{S_e + S_p}{2}$$

### Verified Results Reported in Yuan et al. (2026)
| Benchmark / Task | Evaluation Granularity | Balanced Accuracy | AUROC | Macro F1 | ECE |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **KAUH-primary (Healthy vs. Obstructive)** | Patient-level, 5-fold subject-independent CV (pooled OOF) | **88.0%** | **95.1%** | **88.1%** | **5.1%** |
| **BRACETS A2 (3-class: Healthy / Obstructive / Restrictive)** | Recording-level, 5-fold subject-independent CV | **77.8%** | *Check Table 3* | *Check Table 3* | *Check Table 3* |
| **BRACETS A3 (5-class: Healthy / COPD / Asthma / ILD / Pulm. Inf.)** | Recording-level, 5-fold subject-independent CV | **70.2%** | *Check Table 3* | *Check Table 3* | *Check Table 3* |
| **Concept Layer (HF_Lung_V1, SPRSound, ICBHI)** | Concept prediction & calibration | Outperformed all acoustic-probe & scalar concept-readout baselines in accuracy and C-ECE | — | — | Lower C-ECE than baselines |

---

## 7. End-to-End Reproduction Blueprint & Pseudocode

### A. Environment & Dependencies
- **Recommended Stack:** `python>=3.10`, `torch>=2.1`, `torchaudio`, `librosa>=0.10`, `scikit-learn`, `numpy`, `pandas`, plus the official `OPERA` repository (`https://github.com/evelyn0414/OPERA`) for frozen OPERA-CT / OPERA-CE checkpoints.

### B. Recommended Project Folder Structure
```text
evi-card-repro/
├── data/
│   ├── icbhi_2017/                 # 920 .wav + 920 .txt + patient_diagnosis.csv
│   ├── hf_lung_v1/                 # 9,765 15s recordings + 4-concept labels
│   ├── kauh/                       # KAUH stethoscope recordings (Healthy/Asthma/COPD)
│   └── cached_opera_tokens/        # Pre-extracted frozen OPERA multi-layer tokens
├── src/
│   ├── segmentation.py             # Overlapping 8 s clip slicer + interval-overlap concept labels
│   ├── opera_extractor.py          # Frozen OPERA encoder (64 ms win, 32 ms hop, 128 ms stride)
│   ├── models/
│   │   ├── mlq.py                  # Multi-Layer Query token adapter
│   │   ├── ecmb.py                 # Evidential Concept Memory Bank (4 concepts + evidence weights)
│   │   ├── residual_memory.py      # Gated Residual Memory pathway
│   │   └── cdqd.py                 # Concept-Guided Disease Query Decoder (with attention ceiling)
│   ├── train_stage1_concepts.py    # Stage 1: Masked concept + aux disease training (50 epochs)
│   ├── train_stage2_disease.py     # Stage 2: Frozen evidence + CDQD training (20 epochs)
│   └── metrics.py                  # Balanced Acc, AUROC, Macro F1, ECE, C-ECE, ICBHI Se/Sp
└── evaluate_5fold.py               # Subject-independent 5-fold CV + pooled OOF evaluation
```

### C. Core Implementation Pseudocode

#### 1. Overlapping 8 s Segmentation & Masked Concept Labeling on ICBHI (`segmentation.py`)
```python
def slice_icbhi_overlapping_clips(wav_16k, cycle_annotations, sr=16000, clip_sec=8.0, hop_sec=4.0):
    """
    Slices a 16 kHz ICBHI recording into overlapping 8 s segments and assigns
    4-concept labels [wheeze, crackle, inspiration, expiration] + validity mask.
    """
    clip_len = int(clip_sec * sr)
    hop_len = int(hop_sec * sr)
    clips, labels, masks = [], [], []

    for start_sample in range(0, max(1, len(wav_16k) - clip_len + 1), hop_len):
        end_sample = start_sample + clip_len
        t_start, t_end = start_sample / sr, end_sample / sr
        clip = wav_16k[start_sample:end_sample]
        if len(clip) < clip_len:
            clip = np.pad(clip, (0, clip_len - len(clip)), mode="wrap")

        wheeze, crackle = 0.0, 0.0
        for cyc_start, cyc_end, c_flag, w_flag in cycle_annotations:
            # Overlap condition: annotated interval overlaps with [t_start, t_end]
            if cyc_end > t_start and cyc_start < t_end:
                if w_flag == 1: wheeze = 1.0
                if c_flag == 1: crackle = 1.0

        # ICBHI annotates wheeze & crackle, NOT inspiration/expiration -> mask = [1, 1, 0, 0]
        clips.append(clip)
        labels.append([wheeze, crackle, 0.0, 0.0])
        masks.append([1.0, 1.0, 0.0, 0.0])

    return clips, np.array(labels, dtype=np.float32), np.array(masks, dtype=np.float32)
```

#### 2. Masked Concept Loss (Stage 1) & Attention-Constrained CDQD Forward Pass (Stage 2)
```python
import torch
import torch.nn as nn
import torch.nn.functional as F

def masked_concept_bce_loss(concept_logits, concept_targets, concept_mask):
    """
    Computes BCE loss ONLY over annotated concepts (mask == 1), ignoring missing labels.
    Shapes: (Batch, 4)
    """
    bce = F.binary_cross_entropy_with_logits(concept_logits, concept_targets, reduction="none")
    masked_bce = bce * concept_mask
    return masked_bce.sum() / (concept_mask.sum() + 1e-8)

class AttentionConstrainedCDQD(nn.Module):
    def __init__(self, dim=256, num_classes=2, num_concepts=4, residual_ceiling=0.25):
        super().__init__()
        self.num_concepts = num_concepts
        self.residual_ceiling = residual_ceiling
        self.disease_queries = nn.Parameter(torch.randn(1, num_classes, dim) * 0.02)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_head = nn.Linear(dim, 1)

    def forward(self, concept_ev, residual_ev):
        """
        concept_ev:  (B, 4, D)
        residual_ev: (B, M_res, D)
        """
        B, _, D = concept_ev.shape
        E = torch.cat([concept_ev, residual_ev], dim=1)  # (B, 4 + M_res, D)
        Q = self.q_proj(self.disease_queries.expand(B, -1, -1))  # (B, K, D)
        K = self.k_proj(E)
        V = self.v_proj(E)

        attn_logits = torch.matmul(Q, K.transpose(-2, -1)) / (D ** 0.5)
        attn = F.softmax(attn_logits, dim=-1)

        # Enforce attention ceiling on residual positions
        c_attn = attn[:, :, :self.num_concepts]
        r_attn = attn[:, :, self.num_concepts:]
        r_sum = r_attn.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        scale = torch.clamp(self.residual_ceiling / r_sum, max=1.0)
        r_attn_capped = r_attn * scale
        # Renormalize concept attention to keep total attention = 1.0
        c_attn_renorm = c_attn * ((1.0 - r_attn_capped.sum(dim=-1, keepdim=True)) / c_attn.sum(dim=-1, keepdim=True).clamp(min=1e-8))
        attn_constrained = torch.cat([c_attn_renorm, r_attn_capped], dim=-1)

        attended = torch.matmul(attn_constrained, V)  # (B, K, D)
        logits = self.out_head(attended).squeeze(-1)  # (B, K)
        return logits, attn_constrained
```

---

## 8. Paper vs. Code Discrepancies, Pitfalls & Verification Checklist

### Key Clarifications & Pitfalls
1. **Prompt Metadata vs. Real Paper:** Always cite **Yuan et al. (2026), *Frontiers in Medicine* 13:1987793, DOI `10.3389/fmed.2026.1987793` (`PMC13731408`)**—never `arXiv:2404.09454` or Arka Roy / Udit Satija.
2. **Preventing Stage 1 $\rightarrow$ Stage 2 Leakage:** Never include your downstream evaluation cohort (e.g., KAUH-primary) in Stage 1 concept training, and **freeze** the entire Stage 1 evidence pathway before training Stage 2 CDQD.
3. **Masking Unannotated Concepts:** On ICBHI 2017, inspiration/expiration timestamps are not annotated. Treating missing labels as `0` (absent) instead of masking them out will corrupt the ECMB concept dictionary.
4. **Subject-Independent 5-Fold CV:** Always group folds by `PatientID` so overlapping 8 s clips from the same patient never split across train and validation/test folds.
5. **Calibration Monitoring (ECE):** Track Expected Calibration Error (ECE) alongside AUROC and Balanced Accuracy—a well-calibrated model is essential for clinical auscultation decision support.

### Pre-Training Verification Checklist
- [ ] Confirmed frozen **OPERA** backbone extracts tokens at **64 ms window, 32 ms frame shift, 128 ms token stride** over overlapping **8 s segments**.
- [ ] Verified concept overlap labeling marks a concept present when its annotated interval overlaps the 8 s clip, and masks missing concepts (`[1, 1, 0, 0]` for ICBHI).
- [ ] Confirmed **KAUH-primary** is strictly excluded from Stage 1 pretraining.
- [ ] Verified **Stage 1** trains for at most **50 epochs** (`lr=1e-3`, `weight_decay=1e-4`, `batch_size=32`, `seed=42`).
- [ ] Verified **Stage 1 evidence pathway is frozen** before **Stage 2** CDQD training (at most **20 epochs**, inner-validation early stopping).
- [ ] Confirmed subject-independent **5-fold CV** with zero patient overlap across folds.
- [ ] Verified evaluation script outputs **AUROC, Balanced Accuracy, Macro F1, and ECE**.

---

## 9. Direct Links & Verified References

1. **Full-Text Paper (Open Access — Frontiers in Medicine & PubMed Central):**
   Yuan Yuan, Qi Zhang, Yinuo Liu, Yang Chen, and Xiaowei Wang (2026). *Structured auscultation evidence modeling for multi-protocol respiratory sound classification*. *Frontiers in Medicine*, Volume 13, Article 1987793 (Published October 20/21, 2026).
   - Frontiers Full Text: `https://www.frontiersin.org/journals/medicine/articles/10.3389/fmed.2026.1987793/full`
   - DOI: `https://doi.org/10.3389/fmed.2026.1987793`
   - PubMed: `https://pubmed.ncbi.nlm.nih.gov/42985215/` (`PMID: 42985215`, `PMCID: PMC13731408`)
2. **Frozen Backbone Dependency (OPERA):**
   - `https://github.com/evelyn0414/OPERA` (`arXiv:2406.16148`)
3. **ICBHI 2017 Respiratory Sound Database:**
   - `https://bhichallenge.med.auth.gr` (920 recordings, 126 patients, 6,898 respiratory cycles).