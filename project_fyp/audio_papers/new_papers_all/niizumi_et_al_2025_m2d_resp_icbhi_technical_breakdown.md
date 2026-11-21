# Technical Reproduction Guide: Towards Pre-training an Effective Respiratory Audio Foundation Model — M2D+Resp (Niizumi et al., Interspeech 2025)

> **Critical Verification Notice (Metadata & Scope Corrections)**
> Before implementing this pipeline, note several important discrepancies between the reference metadata provided in your prompt and the **actual verified paper (`arXiv:2505.15307`)**:
>
> 1. **Venue:** The paper is **Accepted by Interspeech 2025** (submitted to arXiv on May 21, 2025)—not IEEE SLT 2025.
> 2. **Input Representation & Architecture:** This paper does **not** train a raw 1D waveform masked autoencoder. Instead, it conducts a large-scale empirical study of **21 pre-trained audio foundation models** on the OPERA benchmark and proposes **M2D+Resp**, which builds upon **Masked Modeling Duo (M2D)**—a **2D log-Mel spectrogram ViT-based masked modeling architecture** (80 Mel bins from 16 kHz audio, patch size $16 \times 16$, concatenating all $N_F = 5$ frequency patches into a **3,840-dimensional** representation per time frame).
> 3. **Key Scientific Discovery:** Contrary to the assumption that respiratory foundation models should be pre-trained from scratch on respiratory audio alone, Niizumi et al. prove that **general-audio models pre-trained on AudioSet outperform respiratory-only models (such as OPERA-CT)** because respiratory datasets are $>10\times$ smaller and acoustically monotonic. Further pre-training AudioSet-initialized M2D on **AudioSet + respiratory sound data for 50 epochs** (`M2D+Resp`), while **preserving frequency-wise information** during feature aggregation, establishes a new state-of-the-art on the OPERA benchmark (**0.814 average AUROC** vs. OPERA-CT's **0.733**).
> 4. **ICBHI 2017 Downstream Task:** On the OPERA benchmark (7 publicly available tasks: **T5–T11**), ICBHI 2017 is evaluated as **Task 7 (T7): Binary COPD vs. Healthy classification** (793 COPD / 35 Healthy lung sound recordings) using **AUROC**—not 4-class crackle/wheeze classification with a 65.2% ICBHI Score. *(Note: The same authors separately evaluated frozen M2D on 4-class ICBHI 2017 in their companion April 2025 paper `arXiv:2504.18004`, where frozen M2D (16×4) achieved an ICBHI Score of **59.38%** vs. OPERA-CT's **48.97%**.)*
> 5. **Strict Grounding Policy:** Every detail explicitly verified from `arXiv:2505.15307`, the official repository (`nttcslab/eval-audio-repr`), and the M2D architecture specification is clearly distinguished from parameters not recoverable from retrieved excerpts (marked `"Not reported / Not verified in retrieved excerpts"`). Any suggested implementation defaults are explicitly labeled as **Recommended Default**.

---

## 1. Paper Metadata, Verification & Summary

### Verified Paper Details
| Field | Verified Information | Source |
| :--- | :--- | :--- |
| **Exact Title** | Towards Pre-training an Effective Respiratory Audio Foundation Model | `arXiv:2505.15307v1` |
| **Complete Author List** | Daisuke Niizumi, Daiki Takeuchi, Masahiro Yasuda, Binh Thien Nguyen, Yasunori Ohishi, Noboru Harada | `arXiv:2505.15307v1` |
| **Affiliation** | NTT Communication Science Laboratories, NTT Corporation, Japan | `arXiv:2505.15307v1` |
| **Publication Year** | 2025 (arXiv v1: May 21, 2025; Accepted by Interspeech 2025) | `arXiv:2505.15307v1` |
| **Venue** | Interspeech 2025 (5 pages, 2 figures, 4 tables) | `arXiv:2505.15307v1` |
| **arXiv Link & DOI** | `https://arxiv.org/abs/2505.15307` / `https://doi.org/10.48550/arXiv.2505.15307` | Verified |
| **Official Code Repository** | `https://github.com/nttcslab/eval-audio-repr/tree/main/plugin/OPERA` (EVAR framework) | Paper Footnote 1 |
| **M2D Backbone Repository** | `https://github.com/nttcslab/m2d` (Masked Modeling Duo) | Referenced by Authors |

### Research Objective & Research Questions
The authors investigate why existing respiratory-specific foundation models underperform despite domain-specific pre-training, and establish empirical best practices for pre-training effective respiratory audio foundation models by evaluating **21 audio foundation models** across **7 public OPERA benchmark tasks (T5–T11)**. Their core research questions include:
- **RQ1:** What are the better practices for pre-training effective respiratory audio foundation models? (General AudioSet pre-training vs. respiratory-only pre-training vs. combined AudioSet + respiratory continued pre-training.)
- **RQ2:** How should 2D time-frequency features be aggregated for respiratory audio? (Showing that **preserving frequency-wise information** by concatenating frequency bins—yielding 3,840-d embeddings instead of averaging across frequency—is vital.)
- **RQ3:** Are intermediate transformer layer features effective compared to the final layer? (Evaluated via layer-wise performance analysis in Figures 1 and 2.)

### Main Contributions
1. **Large-Scale Comparative Benchmark (21 Models):** Evaluates 21 general-purpose, speech, and respiratory audio foundation models under a unified OPERA evaluation protocol (Tasks T5–T11).
2. **Proof of General-Audio Superiority Over Small Domain Corpora:** Demonstrates that pre-training on **AudioSet** (~2M diverse audio clips) outperforms pre-training exclusively on smaller, acoustically monotonic respiratory datasets (~136K clips).
3. **M2D+Resp Continued Pre-training Recipe:** Shows that starting from AudioSet-pretrained **M2D** and continuing pre-training for **50 epochs** on a **combined corpus of AudioSet + respiratory sound datasets** achieves a new SOTA average AUROC of **0.814** on the OPERA benchmark (surpassing OPERA-CT's **0.733** by +0.081).
4. **Frequency-Wise Feature Preservation:** Demonstrates that retaining frequency-axis structure during temporal pooling ($N_F \times D = 5 \times 768 = 3,840$ dimensions) is critical for respiratory acoustics, where pathological markers (crackles vs. wheezes vs. COPD airflow) occupy distinct frequency bands.
5. **Open-Source Evaluation Plugin:** Releases the official `plugin/OPERA` evaluation suite inside NTT's **EVAR** (`eval-audio-repr`) repository.

### Known Limitations
- **Evaluation Limited to Public OPERA Tasks (T5–T11):** Only 7 of the 19 OPERA tasks have publicly accessible data without restricted clinical agreements; private COVID-19 Sounds tasks (T1–T4) are excluded.
- **Frozen Feature Extraction Focus:** The benchmark evaluates fixed-weight (frozen) embeddings with downstream linear/MLP probes rather than full end-to-end fine-tuning of the 86M-parameter ViT-Base backbone.
- **High Dimensionality for Edge Deployment:** Concatenating frequency bins yields **3,840-dimensional** embeddings from a ViT-Base (~86M params) encoder, which is significantly heavier than edge-targeted models (like 4M-param OPERA-CE or quantized 1.58-bit CNNs) unless distilled or quantized.

### Paper vs. Repository Attribution
- **Explicitly Reported in Paper (`arXiv:2505.15307`):** 21 audio foundation models evaluated on OPERA Tasks T5–T11 (including ICBHI T7: COPD vs. Healthy, 793 / 35), further pre-training AudioSet-pretrained M2D for **50 epochs** on AudioSet + respiratory data (`M2D+Resp`), average AUROC **0.814** vs. OPERA-CT **0.733**, frequency-wise feature aggregation finding, and layer-wise analysis (Figures 1 & 2).
- **Verified from Official EVAR/M2D Repositories (`nttcslab/eval-audio-repr`, `nttcslab/m2d`) & Companion Literature:** 16 kHz mono resampling, 80-dimensional log-Mel spectrogram, $16 \times 16$ patch size ($N_F = 80 / 16 = 5$ frequency patches), ViT-Base backbone ($D = 768$), frequency-concatenated frame-level output shape `(Batch, T_frames, 3840)` where $3840 = 5 \times 768$, temporal mean pooling to `(Batch, 3840)`, and EVAR's `app/icbhi_sprs` & `plugin/OPERA` evaluation runners.

---

## 2. Dataset & Preprocessing Pipeline

### A. ICBHI 2017 Dataset & Original Data Format
- **Raw ICBHI 2017 Structure:** 920 `.wav` lung sound recordings from 126 patients (sampling rates 4 kHz–44.1 kHz, 10–90 s duration), paired `.txt` cycle annotations (`start`, `end`, `crackle`, `wheeze`), `patient_diagnosis.csv`, and the official 60/40 patient-disjoint split file.
- **How Niizumi et al. (2025) Use ICBHI 2017 (OPERA Task 7):**
  - **Task Name:** `T7` — **COPD vs. Healthy** binary classification on stethoscope lung sounds.
  - **Sample Counts (Verified in Table 1):** **793 COPD / 35 Healthy** recordings (total **828 recordings** from 90 patients).
  - **Label Matching:** Recording filenames (`<PatientID>_<RecordingIndex>_<ChestLocation>_<Mode>_<Equipment>.wav`) are matched via `PatientID` to `patient_diagnosis.csv`. Only patients diagnosed with `COPD` or `Healthy` are retained for T7.
  - **Clarification on Task Type:** In `arXiv:2505.15307`, ICBHI T7 is **recording-level disease classification (COPD vs. Healthy)**, not cycle-level crackle/wheeze classification. *(If your FYP targets 4-class crackle/wheeze classification on ICBHI 2017, use the exact same M2D+Resp preprocessing and feature extractor on sliced respiratory cycles, as done in NTT's EVAR `app/icbhi_sprs`.)*

### B. Chronological Data Preparation & Preprocessing Pipeline

#### Stage 1: Audio Loading, Mono Conversion & Resampling to 16 kHz
1. **What is done:** Load raw `.wav` audio, convert to mono, and resample to **16,000 Hz**.
2. **Why it is necessary:** M2D (and AudioSet-pretrained ViT backbones) require a fixed 16 kHz sampling rate so that the Mel filter bank bins correspond to consistent physical frequency bands across all recordings and stethoscopes.
3. **Input $\rightarrow$ Output:** Native `.wav` (4–44.1 kHz) $\rightarrow$ 1D float32 mono waveform at `sr = 16000 Hz`.
4. **Reported Parameters:** `target_sr = 16000` Hz, `mono = True`.

#### Stage 2: Log-Mel Spectrogram Extraction (80 Mel Bins)
1. **What is done:** Transform the 16 kHz mono waveform into a 2D **80-dimensional log-Mel spectrogram**.
2. **Why it is necessary:** M2D is a 2D Vision Transformer operating on time-frequency spectrogram patches rather than raw 1D waveforms.
3. **Method:** Compute STFT magnitude, project onto 80 Mel filter banks, and apply logarithmic compression ($\log(S + \epsilon)$).
4. **Input $\rightarrow$ Output:** 1D waveform `(T_samples,)` $\rightarrow$ 2D log-Mel spectrogram `(80, T_frames)` (frequency $\times$ time).
5. **Reported / Verified M2D Parameters:**
   - `sample_rate = 16000` Hz
   - `n_mels = 80`
   - Standard M2D STFT config (from `nttcslab/m2d`): `n_fft = 400` (25 ms window), `hop_length = 160` (10 ms hop, i.e., 100 frames/sec), `f_min = 50` Hz, `f_max = 8000` Hz.

#### Stage 3: Dataset-Level / Clip-Level Normalization
1. **What is done:** Standardize the log-Mel spectrogram using mean and standard deviation ($\frac{X - \mu}{\sigma}$).
2. **Why it is necessary:** Stabilizes ViT patch projection gradients and removes recording-gain differences across electronic stethoscopes (Littmann vs. Meditron vs. AKG).
3. **Bug Warning:** During downstream evaluation, compute normalization statistics strictly on the training split (or use per-clip/global M2D pretraining stats as implemented in `nttcslab/m2d`'s `runtime.encode()`).

#### Stage 4: Fixed-Length Windowing & Patchification
1. **What is done:** During M2D pre-training, spectrograms are cropped to fixed-length windows (standard M2D uses **6-second** / 608-frame or **2-second** / 208-frame crops) and divided into non-overlapping **$16 \times 16$** 2D patches (or $16 \times 4$ for higher temporal resolution).
2. **Patch Geometry (for $16 \times 16$ patches on 80 Mel bins):**
   - Frequency patches: $N_F = \frac{80}{16} = 5$
   - Time patches: $N_T = \lfloor \frac{T_{\text{frames}}}{16} \rfloor$
   - Total patches per clip: $N = N_F \times N_T$
3. **During Downstream Inference:** Arbitrary-length recordings (e.g., 8 s or full ICBHI recordings) are processed by the ViT encoder (with interpolated positional embeddings or chunked encoding), yielding frame-level representations of shape `(Batch, N_T, 3840)`.

---

## 3. Data Splitting & Leakage Prevention

- **Benchmark Protocol:** Follows the exact **OPERA benchmark** evaluation protocol (`plugin/OPERA` in `nttcslab/eval-audio-repr`) across Tasks T5–T11.
- **Granularity:** **Strict Patient-Level / Subject-Disjoint Splits** inherited from OPERA so that recordings from the same patient never appear in both training and test sets.
- **ICBHI T7 (COPD vs. Healthy):** 828 recordings (793 COPD / 35 Healthy) partitioned strictly by patient.
- **Pretraining Data Leakage Prevention:** When further pre-training `M2D+Resp` on AudioSet + respiratory datasets, only unlabeled pretraining splits are used (matching OPERA's pretraining corpus construction), keeping downstream test patients held out.
- **Multi-Seed / Cross-Validation Reporting:** Results in Tables 2, 3, and 4 are reported as **mean $\pm$ standard deviation** across multiple runs/folds (e.g., `0.627 ± 0.009` on T5).

---

## 4. Layer-by-Layer Model Architecture & Tensor Flow

### Core Backbone: Masked Modeling Duo (M2D)
Unlike standard AudioMAE (which reconstructs raw spectrogram pixels in input space), **M2D (Masked Modeling Duo)** learns representations in **latent feature space** using a **Siamese online–target (momentum) encoder pair**:

1. **Patch Embedding:** A 2D convolution (`Conv2d(1, 768, kernel_size=(16, 16), stride=(16, 16))`) splits the `(1, 80, T)` log-Mel spectrogram into $N_F \times N_T$ patches ($N_F = 5$), projecting each patch into a $D = 768$ dimensional token, then adds 2D sinusoidal/learnable positional embeddings.
2. **Random Masking (Pre-training Only):** Randomly splits patches into:
   - **Visible patches** (fed to the **Online Encoder** — ViT-Base: 12 Transformer blocks, 12 attention heads, $D = 768$, MLP ratio 4).
   - **Masked patches** (fed **only** to the **Target Momentum Encoder** — an EMA copy of the Online Encoder, stop-gradient).
   - Standard M2D masking ratio: **70%** masked / 30% visible.
3. **Predictor Network (Pre-training Only):** A lightweight Transformer decoder/predictor takes the Online Encoder's visible representations + learnable `[MASK]` tokens and predicts the Target Encoder's latent representations for the masked patches.
4. **Pre-training Loss (Latent Feature MSE):**
   $$\mathcal{L}_{\text{M2D}} = \frac{1}{|\mathcal{M}|} \sum_{i \in \mathcal{M}} \left\| \operatorname{Norm}(\hat{z}_i) - \operatorname{Norm}(z^{\text{target}}_i) \right\|_2^2$$
   where $\operatorname{Norm}(\cdot)$ is L2-normalization (or LayerNorm) over the feature dimension.
5. **Frequency-Wise Feature Aggregation (Critical Discovery of Niizumi et al., 2025):**
   - After passing a spectrogram through the frozen ViT-Base Online Encoder, the output token grid has shape `(Batch, N_F, N_T, 768)` where $N_F = 5$.
   - **Standard (Suboptimal) Pooling:** Averaging over both frequency and time gives `(Batch, 768)`—which destroys frequency-band localization.
   - **M2D+Resp (Optimal) Aggregation:** **Concatenate along the frequency axis first** to preserve frequency-wise information:
     $$(Batch, N_F=5, N_T, 768) \xrightarrow{\text{Concat freq}} (Batch, N_T, 5 \times 768 = 3840)$$
     Then apply **temporal mean pooling** across $N_T$ to obtain the final clip-level embedding:
     $$(Batch, N_T, 3840) \xrightarrow{\text{Mean over } T} (Batch, 3840)$$

### ASCII Architecture & Tensor Flow Diagram (M2D+Resp Inference & Downstream Probing)
```text
Raw Lung Sound (.wav, 4–44.1 kHz)
   │
   ▼  Resample to 16 kHz Mono + 80-bin Log-Mel Spectrogram (n_fft=400, hop=160)
Log-Mel Spectrogram
   Shape: (Batch, 1, 80, T_frames)    [e.g., (B, 1, 80, 800) for 8s audio]
   │
   ▼  2D Patch Embedding: Conv2d(1 -> 768, kernel=16x16, stride=16x16) + PosEmb
Patch Tokens
   Shape: (Batch, N_F=5, N_T=50, 768)  --> Flattened: (Batch, 250, 768)
   │
   ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  M2D+Resp Online Encoder (ViT-Base, Frozen during Linear Eval)          │
│  12 Transformer Blocks | 12 Attention Heads | Hidden Dim D = 768        │
│  Pre-trained on AudioSet + Further Pre-trained 50 Epochs on             │
│  AudioSet + Respiratory Sound Datasets                                  │
└─────────────────────────────────────────────────────────────────────────┘
   │
   ▼  Reshape back to 2D Time-Frequency Grid
Encoded Grid: (Batch, N_F=5, N_T, 768)
   │
   ▼  FREQUENCY-WISE CONCATENATION (Key Finding: Preserves Frequency Info!)
Frame-Level Embeddings: (Batch, N_T, 3840)   [5 frequency patches × 768]
   │
   ▼  Temporal Mean Pooling (dim=1)
Clip-Level Embedding: (Batch, 3840)
   │
   ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  Downstream Classifier (Linear / MLP Probe — OPERA Benchmark Protocol)  │
│  e.g., Linear(3840 -> Num_Classes) or 2-layer MLP                       │
└─────────────────────────────────────────────────────────────────────────┘
   │
   ▼
Output Logits: (Batch, Num_Classes)
   [e.g., (B, 2) for ICBHI T7 COPD/Healthy, or (B, 4) for 4-class ICBHI]
```

---

## 5. Training Procedure & Hyperparameters

| Stage / Parameter | Verified Value from Paper (`arXiv:2505.15307`) & M2D | Status / Notes |
| :--- | :--- | :--- |
| **Initialization** | AudioSet-pretrained **M2D** (ViT-Base, ~86M params) | Verified |
| **Further Pre-training Data (`M2D+Resp`)** | **AudioSet + Respiratory sound datasets** combined | Verified |
| **Further Pre-training Duration** | **50 epochs** | Verified |
| **Pre-training Objective** | M2D Latent Masked Modeling MSE Loss (Online vs. Momentum Target Encoder) | Verified |
| **Downstream Evaluation Protocol** | OPERA benchmark linear/MLP probing on frozen **3,840-d** embeddings | Verified |
| **Pre-training Optimizer / LR / Batch Size** | Exact values for the 50-epoch continued pre-training run are *Not verified in retrieved excerpts* | **Recommended Default (standard M2D):** AdamW, `lr=3e-4` (or `1e-4` for continued pre-training), cosine decay, weight decay `0.05`, batch size `256`/`512`, EMA decay `0.999` |
| **Downstream Probe Hyperparameters** | Follow `plugin/OPERA` in `nttcslab/eval-audio-repr` | **Recommended Default:** Logistic Regression / Linear layer with `StandardScaler`, `class_weight="balanced"`, or Adam (`lr=1e-3`, 50 epochs) |

---

## 6. Evaluation Protocol & Reported Results

### Evaluation Metrics
- **OPERA Benchmark (T5–T11, including ICBHI T7 COPD/Healthy):** **AUROC** (Area Under the ROC Curve), averaged across tasks to compute the overall benchmark score.
- **Official ICBHI 4-Class Metrics (if applying M2D+Resp to 4-class Crackle/Wheeze cycle classification):**
  $$S_e = \frac{C_{\text{correct}} + W_{\text{correct}} + B_{\text{correct}}}{C_{\text{total}} + W_{\text{total}} + B_{\text{total}}}, \quad S_p = \frac{N_{\text{correct}}}{N_{\text{total}}}, \quad \text{ICBHI Score} = \frac{S_e + S_p}{2}$$

### Verified Results Reported in `arXiv:2505.15307`
| Model / Configuration | Pre-training Data | OPERA Avg. AUROC (T5–T11) | Key Takeaway |
| :--- | :--- | :--- | :--- |
| **OPERA-CT** (Former SOTA) | Respiratory only (~136K clips) | **0.733** | Underperforms general AudioSet models due to small, monotonic pre-training data |
| **M2D** (Off-the-shelf) | AudioSet only (~2M clips) | *> 0.733 (exact cell: check Table 2)* | General AudioSet pre-training beats respiratory-only pre-training |
| **M2D+Resp** (Proposed SOTA) | AudioSet + Respiratory (50 epochs) | **0.814** | **+0.081 AUROC** over OPERA-CT; new SOTA on OPERA benchmark |

*Note on Exact Table Cells:* Exact per-task columns for T5–T11 (including the exact T7 COPD AUROC cell) in Tables 2, 3, and 4 were not fully recoverable from the search snippets (**Not verified in retrieved excerpts**; inspect Tables 2–4 directly in `https://arxiv.org/pdf/2505.15307`).

---

## 7. End-to-End Reproduction Blueprint & Pseudocode

### A. Official Repository Setup (`nttcslab/eval-audio-repr` + `nttcslab/m2d`)
```bash
# 1. Clone NTT's EVAR evaluation framework (includes plugin/OPERA)
git clone https://github.com/nttcslab/eval-audio-repr.git
cd eval-audio-repr
pip install -r requirements.txt

# 2. Clone M2D for pre-trained weights and feature extraction
git clone https://github.com/nttcslab/m2d.git
```

### B. Recommended Project Folder Structure for Your FYP
```text
m2d-resp-icbhi-fyp/
├── data/
│   ├── icbhi_raw/                     # 920 .wav + 920 .txt + patient_diagnosis.csv
│   └── icbhi_cycles/                  # Sliced 6,898 cycles (if doing 4-class task)
├── pretrained/
│   └── m2d_vit_base-80x608p16x16.pth  # AudioSet or M2D+Resp checkpoint
├── src/
│   ├── extract_m2d_features.py        # 16kHz -> 80-Mel -> M2D -> 3840-d embeddings
│   ├── splits.py                      # Strict patient-wise split / Official 60-40
│   ├── train_probe.py                 # Linear / MLP probe with class balancing
│   └── metrics.py                     # AUROC + Official ICBHI Se, Sp, Score
└── evaluate.py                        # Held-out test evaluation
```

### C. Core Implementation Pseudocode (Preserving Frequency-Wise 3,840-d Features)
```python
import torch
import librosa
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

def extract_m2d_clip_embedding(wav_path, m2d_runtime, target_sr=16000):
    """
    Loads audio at 16 kHz mono and extracts M2D's frequency-preserved 3,840-d
    clip-level embedding (5 frequency patches x 768 ViT-Base dim).
    """
    wav, _ = librosa.load(wav_path, sr=target_sr, mono=True)
    batch_audio = torch.tensor(wav, dtype=torch.float32).unsqueeze(0)  # (1, T_samples)

    with torch.no_grad():
        # m2d_runtime.encode() computes 80-bin log-Mel, runs ViT-Base,
        # and concatenates the 5 frequency patches -> (1, T_frames, 3840)
        frame_level = m2d_runtime.encode(batch_audio)
        # Temporal mean pooling ONLY (never pool over frequency!)
        clip_level = torch.mean(frame_level, dim=1)  # (1, 3840)

    return clip_level.squeeze(0).cpu().numpy()

def evaluate_icbhi_t7_probe(X_train, y_train, X_test, y_test):
    """
    Patient-disjoint linear evaluation on 3,840-d M2D+Resp embeddings.
    """
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train)
    X_te = scaler.transform(X_test)

    clf = LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0)
    clf.fit(X_tr, y_train)

    probs = clf.predict_proba(X_te)[:, 1]
    auroc = roc_auc_score(y_test, probs)
    return auroc
```

---

## 8. Paper vs. Code Discrepancies, Pitfalls & Verification Checklist

### Key Clarifications & Discrepancies
1. **Prompt Metadata vs. Actual Paper:** Always cite **Niizumi et al., Interspeech 2025 (`arXiv:2505.15307`)**, and describe it accurately as **M2D+Resp (2D log-Mel spectrogram Masked Modeling Duo)**—not a raw 1D waveform MAE.
2. **Frequency-Wise Pooling vs. Global Average Pooling:** Many standard ViT implementations average all $N_F \times N_T$ tokens into a 768-d vector. Doing this on respiratory audio **destroys frequency-band cues** and significantly drops AUROC. Always concatenate the $N_F = 5$ frequency patches into **3,840 dimensions** before averaging over time.
3. **Noisy Stethoscope Data Caveat:** As Niizumi et al. also highlight in their companion April 2025 paper (`arXiv:2504.18004`), ICBHI 2017 contains heavy background noise and heart sounds; if frozen embeddings plateau on 4-class ICBHI, **unfreezing/fine-tuning** the last few ViT blocks with a low learning rate (`1e-5`) helps suppress non-respiratory noise.

### Pre-Training / Evaluation Verification Checklist
- [ ] Confirmed audio is resampled to **16,000 Hz mono** before Mel-spectrogram extraction.
- [ ] Confirmed **80 Mel filter banks** and **$16 \times 16$** patch size ($N_F = 5$).
- [ ] Verified frame-level encoder output has shape `(Batch, N_T, 3840)` (frequency-concatenated, NOT 768-d).
- [ ] Confirmed strict **patient-disjoint** train/val/test splits (zero `PatientID` overlap).
- [ ] Fit `StandardScaler` exclusively on training embeddings.
- [ ] Used `class_weight="balanced"` (critical for ICBHI T7's 793 COPD vs. 35 Healthy imbalance).
- [ ] Reported **AUROC** (for T7 COPD/Healthy) and **Sensitivity ($S_e$), Specificity ($S_p$), and ICBHI Score** (if evaluating 4-class crackle/wheeze).

---

## 9. Direct Links & Verified References

1. **Primary Paper (Interspeech 2025 / arXiv):**
   Daisuke Niizumi, Daiki Takeuchi, Masahiro Yasuda, Binh Thien Nguyen, Yasunori Ohishi, and Noboru Harada (2025). *Towards Pre-training an Effective Respiratory Audio Foundation Model*. Accepted by Interspeech 2025.
   - arXiv Abstract & PDF: `https://arxiv.org/abs/2505.15307`
   - arXiv HTML: `https://arxiv.org/html/2505.15307v1`
   - DOI: `https://doi.org/10.48550/arXiv.2505.15307`
2. **Official Evaluation Code Repository (NTT EVAR — OPERA Plugin):**
   - `https://github.com/nttcslab/eval-audio-repr/tree/main/plugin/OPERA`
3. **M2D (Masked Modeling Duo) Backbone Repository:**
   - `https://github.com/nttcslab/m2d`
4. **Companion NTT Paper on 4-Class ICBHI 2017 with M2D:**
   - Daisuke Niizumi et al. (2025). *Assessing the Utility of Audio Foundation Models for Heart and Respiratory Sound Analysis*. `https://arxiv.org/abs/2504.18004`