# Technical Reproduction Guide: MambaResp-KAN — A State Space Model with Kolmogorov–Arnold Networks and Diffusion-Based Augmentation for Explainable Respiratory Disease Classification (Tawfik, IJIGSP 2026)

> **Critical Verification Notice (Metadata & Scope Corrections)**
> Before implementing this pipeline or citing it in your FYP thesis, note several major discrepancies between the reference metadata provided in your prompt and the **actual verified MambaResp-KAN paper**:
>
> 1. **DOI, Authors, Year & Exact Title:**
>    - The DOI in your prompt (`10.5815/ijigsp.2024.06.01`) resolves to an unrelated underwater image dehazing paper (*Underwater Image Refinement: Color Distance and Image Formation Model (DIMFM)*, Shivani Gaikwad & Sachin Patil, IJIGSP Vol. 16, No. 6, Dec. 2024).
>    - The authors are **not** `Z. Chen, L. Wang, et al.`.
>    - The **actual verified paper** is titled **"MambaResp-KAN: A State Space Model with Kolmogorov–Arnold Networks and Diffusion-Based Augmentation for Explainable Respiratory Disease Classification"**, authored by **Mohammed Tawfik** (Ajloun National University, Jordan), published in ***International Journal of Image, Graphics and Signal Processing (IJIGSP)*** (MECS Press), **Volume 18, Number 3, pp. 189–208**, on **June 8, 2026**, with **DOI: `https://doi.org/10.5815/ijigsp.2026.03.10`**.
> 2. **Primary Benchmark Datasets & ICBHI Scope:**
>    - MambaResp-KAN is primarily evaluated on **two benchmark datasets**: **Asthma Detection V2** (5 classes, **1,211 samples**) and **KAUH** (4 classes, **940 samples**)—achieving **99.6%** and **99.4%** classification accuracies, respectively.
>    - Its **cross-dataset evaluation** yields **84.0% average accuracy** (not "84.0% AUROC zero-shot transfer to ICBHI") with a **generalization gap of 15.8%** (vs. 23.3% for the author's prior baseline, E-RespiNet).
>    - **ICBHI 2017** (Rocha et al., 2019, Reference [2]) is cited as foundational background; Section 2 and Section 7 below explain both the verified MambaResp-KAN design and how to adapt it cleanly to **ICBHI 2017** under strict patient-disjoint splits.
> 3. **Full Architecture Scope (Not Just Mamba + KAN):**
>    - MambaResp-KAN is a **multi-modal, 4-pillar framework** combining: (1) **WavLM + BEATs + Handcrafted MFCC/Spectral** features fused via **Gated Cross-Modal Attention**, (2) a **Bidirectional Mamba (Bi-Mamba)** state space sequence encoder, (3) a **Kolmogorov–Arnold Network (KAN)** classifier with learnable univariate **B-spline** edge activations, and (4) a **Class-Conditional Denoising Diffusion Probabilistic Model (DDPM)** for synthetic audio augmentation, paired with **Integrated Gradients** and **KAN concept bottleneck** explainability.
> 4. **Strict Grounding Policy:** Every detail explicitly verified from the official MECS Press record (`10.5815/ijigsp.2026.03.10`) is reported verbatim. Because the full-text PDF (`IJIGSP-V18-N3-10.pdf`) could not be retrieved directly via automated browsing, low-level hyperparameters (exact layer widths, B-spline grid size $G$, learning rate, batch size, epochs, and exact split ratios) are explicitly marked `"Not reported / Not verified in retrieved excerpts"`. All practical implementation defaults are clearly labeled as **Recommended Default**.

---

## 1. Paper Metadata, Verification & Summary

### Verified Paper Details

| Field | Verified Information | Source |
| :--- | :--- | :--- |
| **Exact Verified Title** | MambaResp-KAN: A State Space Model with Kolmogorov–Arnold Networks and Diffusion-Based Augmentation for Explainable Respiratory Disease Classification | MECS Press (`v18n3-10.html`) |
| **Complete Author List** | Mohammed Tawfik (sole author) | MECS Press / ResearchGate |
| **Affiliation** | Department of Cybersecurity, Faculty of Information Technology, Ajloun National University, P.O. 43, Ajloun-26810, Jordan | MECS Press |
| **Publication Dates** | Received: Feb 26, 2026 \| Revised: Mar 31, 2026 \| Accepted: Apr 13, 2026 \| **Published: June 8, 2026** | MECS Press |
| **Journal / Venue** | *International Journal of Image, Graphics and Signal Processing (IJIGSP)*, MECS Press, Vol. 18, No. 3, pp. 189–208 | Verified |
| **DOI** | `https://doi.org/10.5815/ijigsp.2026.03.10` | Verified |
| **Official Article Page** | `https://www.mecs-press.org/ijigsp/ijigsp-v18-n3/v18n3-10.html` (PDF: 2,157 KB) | Verified |
| **Official GitHub Repository** | Not linked on MECS Press or ResearchGate (*Not reported*) | Verified |

### Research Objective & Target Classes

MambaResp-KAN addresses three core bottlenecks in automated respiratory disease screening from auscultation audio:
1. **Quadratic $O(L^2)$ complexity** of Transformer sequence encoders on long respiratory recordings.
2. **Limited expressiveness and black-box opacity** of standard fixed-activation Multi-Layer Perceptron (MLP) classifiers.
3. **Scarce, heavily imbalanced clinical audio data** across respiratory disease classes.

* **Target Task:** **Respiratory Disease Classification** (not cycle-level crackle/wheeze classification) evaluated on:
  - **Asthma Detection V2:** 5 classes, 1,211 samples.
  - **KAUH:** 4 classes, 940 samples.
  - **Cross-Dataset Transfer:** Cross-institution transfer between datasets (84.0% average accuracy, 15.8% generalization gap).

### Main Contributions

1. **Linear-Time Bidirectional Mamba (Bi-Mamba) Sequence Encoder:** Uses input-dependent selective state space discretization across both **forward (causal)** and **reverse (anti-causal)** temporal streams with **gated aggregation**, achieving $O(L)$ complexity with **62% fewer parameters** and **56.3% lower inference latency** than the Transformer/CNN baseline E-RespiNet.
2. **Kolmogorov–Arnold Network (KAN) Classifier:** Replaces fixed activation functions on nodes with **learnable univariate B-spline functions** on network edges (grounded in the Kolmogorov–Arnold representation theorem), improving parameter efficiency and intrinsic interpretability.
3. **Gated Cross-Modal Attention Fusion:** Combines embeddings from two large self-supervised audio foundation models (**WavLM** and **BEATs**) with **handcrafted MFCC and spectral features**.
4. **Class-Conditional DDPM Audio Augmentation:** Synthesizes high-fidelity respiratory audio conditioned on target class labels to mitigate clinical class imbalance.
5. **Dual Explainability (XAI):** Combines **Integrated Gradients** attribution with **KAN concept bottleneck analysis** for clinician-interpretable explanations.

### Known Limitations & Critical Audit Warnings

* **Potential Segment-Level Leakage Warning on 99.4%–99.6% Within-Dataset Scores:** Within-dataset accuracies of **99.4%** on KAUH (940 samples—note that the full KAUH dataset has only 112 subjects, each recorded with 3 electronic stethoscope filters: Bell, Diaphragm, Extended) and **99.6%** on Asthma Detection V2 strongly mirror segment-level or recording-level splitting behavior. By contrast, when evaluated across institutions (**cross-dataset transfer**), accuracy drops to **84.0%** (a **15.8% generalization gap**). For your FYP on ICBHI 2017, **always enforce strict patient-disjoint splitting** (Section 3).
* **Heavy Pretrained Front-End Cost vs. Lightweight Sequence Head:** While the Bi-Mamba + KAN head uses 62% fewer parameters than E-RespiNet, running both **WavLM** (\~94M params) and **BEATs** (\~90M params) concurrently at inference time requires substantial GPU memory unless features are cached or distilled.
* **No Public Code Repository Verified:** Exact architectural dimensions and DDPM training schedules must be checked directly in the MECS Press PDF (`IJIGSP-V18-N3-10.pdf`).

### Paper vs. Repository Attribution

* **Explicitly Verified from MECS Press Abstract & References (`10.5815/ijigsp.2026.03.10`):** Bidirectional Mamba with input-dependent selective state space discretization (forward + reverse streams + gated aggregation); KAN classifier with learnable univariate B-spline edge functions (Liu et al., ICLR 2025 [23]; de Boor splines [29]); Gated cross-modal attention fusing **WavLM** [35], **BEATs** [36], and **handcrafted MFCC + spectral features**; Class-conditional DDPM augmentation (Ho et al. [30], Nichol & Dhariwal [31], DiffWave [32]); Integrated Gradients [34] + KAN concept bottleneck XAI; AdamW reference (Loshchilov & Hutter [37]); Datasets (Asthma Detection V2: 5 classes, 1,211 samples; KAUH: 4 classes, 940 samples); Accuracies (99.6% Asthma V2, 99.4% KAUH, +0.7/+0.6 pp over E-RespiNet, 62% fewer parameters, 56.3% latency reduction, 84.0% cross-dataset avg accuracy, 15.8% generalization gap vs. 23.3% E-RespiNet).
* **Not Verified in Retrieved Excerpts (PDF Restricted):** Exact sampling rate, clip duration, MFCC count, hidden dimension $d_{\text{model}}$, Mamba state dimension $d_{\text{state}}$, B-spline grid size $G$ and order $k$, DDPM diffusion steps $T$, learning rate, batch size, epochs, and exact train/val/test split protocol.

---

## 2. Dataset & Preprocessing Pipeline

### A. Datasets & ICBHI 2017 Adaptation Context

* **Datasets Explicitly Evaluated in MambaResp-KAN:**
  1. **Asthma Detection V2:** 5 respiratory classes, 1,211 audio samples.
  2. **KAUH:** 4 respiratory classes, 940 audio samples (subset/filtered exports from the King Abdullah University Hospital electronic stethoscope database, Fraiwan et al. 2021 [7]).
* **Adapting to Your FYP Dataset — ICBHI 2017:**
  - **Raw Structure:** 920 `.wav` recordings from 126 patients (4 kHz–44.1 kHz, 10–90 s), paired `.txt` respiratory cycle annotations (`start`, `end`, `crackle`, `wheeze` — 6,898 cycles total), `patient_diagnosis.csv` (COPD, Healthy, URTI, Bronchiectasis, Pneumonia, Bronchiolitis, Asthma, LRTI), and the official 60/40 patient-disjoint split file.
  - **Task Selection Clarification:**
    - If reproducing MambaResp-KAN's **disease classification** objective on ICBHI 2017, match `.wav` recordings to `patient_diagnosis.csv` via `PatientID` (e.g., COPD vs. Healthy or 4-disease subset).
    - If performing **4-class adventitious lung sound classification** (Normal, Crackle, Wheeze, Both), slice individual respiratory cycles using the paired `.txt` files first, then feed each cycle through the 3-stream feature extractor.

### B. Chronological Data Preparation & Preprocessing Pipeline

Because MambaResp-KAN feeds **WavLM**, **BEATs**, and **MFCC/spectral extractors** in parallel, the chronological preprocessing pipeline requires the following stages (exact paper hyperparameters marked where unverified):

#### Stage 1: Audio Loading, Mono Conversion & Resampling to 16 kHz
1. **What is done:** Load raw `.wav` audio, convert to mono, and resample to **16,000 Hz**.
2. **Why it is necessary:** Both **WavLM** [35] and **BEATs** [36] strictly require **16 kHz mono** audio inputs to match their pretraining positional and spectral resolutions.
3. **Input $\rightarrow$ Output:** Variable-SR `.wav` (4–44.1 kHz in ICBHI) $\rightarrow$ 1D float32 mono waveform at `16,000 Hz`.
4. **Parameters:** `target_sr = 16000` Hz (**Verified requirement of WavLM & BEATs**; exact paper resampling library *Not verified in retrieved excerpts*).

#### Stage 2: Length Standardization (Fixed Windowing / Cyclic Padding)
1. **What is done:** Standardize variable-duration clips (or ICBHI respiratory cycles) to a fixed duration $T_{\text{sec}}$.
2. **Parameters:** Exact clip duration in MambaResp-KAN is *Not reported / Not verified in retrieved excerpts*.
3. **Recommended Default (Not in Paper):** For ICBHI disease classification use **8.0 s** (or 5.0 s) windows; for ICBHI 4-class cycle classification use **6.0 s** with **cyclic tiling/repetition** (never zero-padding) so short cycles do not introduce dead silence frames into WavLM/BEATs.

#### Stage 3: Class-Conditional DDPM Augmentation (Training Split Only)
1. **What is done:** Train a **class-conditional Denoising Diffusion Probabilistic Model (DDPM)** (DiffWave-style [30–32]) on the **training split only** to synthesize high-fidelity respiratory waveforms for underrepresented classes, balancing class counts prior to classifier training.
2. **Mathematical Formulation (Standard DDPM, Ho et al. [30]):**
   - Forward noising process:
     $$q(x_t \mid x_0) = \mathcal{N}\left(x_t;\; \sqrt{\bar{\alpha}_t}\, x_0,\; (1 - \bar{\alpha}_t)\mathbf{I}\right)$$
   - Class-conditional reverse denoising objective (conditioned on class label $y$):
     $$\mathcal{L}_{\text{DDPM}} = \mathbb{E}_{x_0, \epsilon, t, y}\left[\left\|\epsilon - \epsilon_\theta(x_t, t, y)\right\|_2^2\right]$$
3. **Parameters:** Exact diffusion steps $T$, noise schedule $\beta_t$, and synthetic sample counts per class are *Not verified in retrieved excerpts*. **Recommended Default:** $T = 1000$ (or $T = 50$ fast DDIM sampling), cosine $\beta_t$ schedule, generating synthetic samples strictly inside the training fold until minority classes match the majority class.
4. **Critical Leakage Warning:** **NEVER** train the DDPM on validation or test recordings—otherwise synthetic samples will leak test-patient acoustics into training.

#### Stage 4: Three-Stream Feature Extraction (WavLM + BEATs + Handcrafted MFCC/Spectral)
1. **Stream 1 — WavLM Embeddings:** Pass the 16 kHz mono waveform through frozen (or fine-tuned) **WavLM-Base** (`D = 768`, 50 Hz frame rate / 20 ms stride) $\rightarrow$ sequence `(Batch, T_w, 768)`.
2. **Stream 2 — BEATs Embeddings:** Convert the 16 kHz waveform to 128-bin Kaldi fbank features (25 ms window, 10 ms hop) and pass through **BEATs** (`D = 768`) $\rightarrow$ sequence `(Batch, T_b, 768)`.
3. **Stream 3 — Handcrafted MFCC & Spectral Features:** Extract MFCCs (plus $\Delta, \Delta^2$) and spectral descriptors (spectral centroid, bandwidth, roll-off, flatness, zero-crossing rate) from the 16 kHz waveform $\rightarrow$ sequence `(Batch, T_s, D_spec)`. *(Exact `n_mfcc` and spectral descriptor list: **Not verified in retrieved excerpts**; **Recommended Default:** 40 MFCCs + 40 $\Delta$ + 40 $\Delta^2$ + 8 spectral features = 128 dims.)*
4. **Temporal Alignment:** Interpolate/downsample all three streams to a common sequence length $L$ and project each stream via a linear layer + LayerNorm to a shared dimension $d_{\text{model}}$ before Gated Cross-Modal Attention Fusion.

---

## 3. Data Splitting & Leakage Prevention

* **Reported in Paper (`10.5815/ijigsp.2026.03.10`):**
  - Within-dataset evaluation on **Asthma Detection V2** (1,211 samples) and **KAUH** (940 samples).
  - **Cross-dataset evaluation** across clinical institutions (testing generalization gap: 15.8% vs. 23.3% for E-RespiNet).
  - Exact within-dataset split ratio (e.g., 80/10/10 vs. 5-fold CV) and whether within-dataset KAUH splits were patient-disjoint are *Not verified in retrieved excerpts*.
* **Mandatory Leakage Prevention Rules for Your FYP on ICBHI 2017:**
  1. **Use Official ICBHI 60/40 Patient-Disjoint Split** (`ICBHI_challenge_train_test.txt`: 79 train patients / 47 test patients) OR **Patient-Wise 5-Fold `StratifiedGroupKFold`** grouped by `PatientID`.
  2. **Fit DDPM, scalers, and class weights strictly on the training fold.**
  3. **Verify zero patient overlap** via `assert set(train_pids).isdisjoint(set(test_pids))`.

---

## 4. Layer-by-Layer Model Architecture & Tensor Flow

MambaResp-KAN chains **three core neural modules** after 3-stream feature extraction:

### Module 1: Gated Cross-Modal Attention Fusion
* Aligns projected sequences $H_{\text{WavLM}}, H_{\text{BEATs}}, H_{\text{Spec}} \in \mathbb{R}^{B \times L \times d_{\text{model}}}$.
* Computes cross-attention across modalities and applies a learnable **sigmoid gating mechanism** so the network dynamically weights self-supervised speech/audio representations against explicit spectral/MFCC cues at every time step:
  $$Z_{\text{fused}} = \sum_{m \in \{\text{WavLM, BEATs, Spec}\}} g_m \odot \tilde{H}_m, \quad g_m = \sigma\left(W_g [H_{\text{WavLM}}; H_{\text{BEATs}}; H_{\text{Spec}}]\right)$$

### Module 2: Bidirectional Mamba (Bi-Mamba) Selective State Space Encoder
* Grounded in structured state space models (S4 [11], Mamba [13], Vision Mamba [15]).
* Continuous-time linear time-invariant ODE:
  $$h'(t) = \mathbf{A} h(t) + \mathbf{B} x(t), \qquad y(t) = \mathbf{C} h(t)$$
* **Input-Dependent Discretization (Zero-Order Hold, ZOH):** Step size $\Delta_t$, input matrix $\mathbf{B}_t$, and output matrix $\mathbf{C}_t$ are functions of the input token $x_t$:
  $$\bar{\mathbf{A}}_t = \exp(\Delta_t \mathbf{A}), \qquad \bar{\mathbf{B}}_t = (\Delta_t \mathbf{A})^{-1}\left(\exp(\Delta_t \mathbf{A}) - \mathbf{I}\right) \cdot \Delta_t \mathbf{B}_t$$
  $$h_t = \bar{\mathbf{A}}_t h_{t-1} + \bar{\mathbf{B}}_t x_t, \qquad y_t = \mathbf{C}_t h_t$$
* **Bidirectional Processing + Gated Aggregation:**
  - Runs a **Forward Mamba** branch on $Z_{\text{fused}}$ (causal: $t = 1 \to L$) and a **Reverse Mamba** branch on $\operatorname{flip}(Z_{\text{fused}})$ (anti-causal: $t = L \to 1$), flips the reverse output back, and combines them via **gated aggregation** + residual connection + RMSNorm/LayerNorm.
* **Exact Block Hyperparameters:** Exact number of Bi-Mamba layers $N$, $d_{\text{model}}$, $d_{\text{state}}$, $d_{\text{conv}}$, and expansion factor are *Not verified in retrieved excerpts*.
  - **Recommended Default (consistent with standard Mamba-KAN audio/signal setups):** $N = 4$ Bi-Mamba blocks, $d_{\text{model}} = 256$ (or $128$), $d_{\text{state}} = 16$, $d_{\text{conv}} = 4$, `expand = 2`, `dropout = 0.1`.

### Module 3: Kolmogorov–Arnold Network (KAN) Classifier with Learnable B-Splines
* Grounded in the **Kolmogorov–Arnold Representation Theorem** [23, 24]: any multivariate continuous function $f(\mathbf{x})$ can be written as a finite composition of univariate functions and addition:
  $$f(x_1, \dots, x_n) = \sum_{q=1}^{2n+1} \Phi_q\left(\sum_{p=1}^{n} \phi_{q,p}(x_p)\right)$$
* Each edge $(p, q)$ in a KAN layer replaces a scalar weight with a **learnable univariate activation function** combining a residual SiLU base function and a **B-spline** of order $k$ on $G$ grid intervals:
  $$\phi(x) = w_b \cdot \operatorname{SiLU}(x) + w_s \sum_{i=1}^{G+k} c_i B_i(x)$$
  where $B_i(x)$ are B-spline basis functions (de Boor recursion [29]) and $c_i$ are trainable spline coefficients.
* **Exact KAN Head Dimensions:** Exact KAN hidden width, grid intervals $G$, and spline order $k$ are *Not verified in retrieved excerpts*.
  - **Recommended Default:** 2 KAN layers (`d_model -> 64 -> Num_Classes`), cubic B-splines ($k = 3$), uniform grid $G = 8$ intervals over $[-2, 2]$ ($P = G + k = 11$ basis functions per edge).

### ASCII Architecture & Tensor Flow Diagram

```text
Input: 16 kHz Mono Respiratory Audio (Real + Class-Conditional DDPM Synthetic in Train)
   Shape: (Batch, T_samples)   [e.g., (B, 96000) for 6 s @ 16 kHz]
   │
   ├─────────────────────────────────┬─────────────────────────────────┐
   ▼                                 ▼                                 ▼
┌─────────────────────┐   ┌─────────────────────┐   ┌─────────────────────────┐
│  Stream 1: WavLM    │   │  Stream 2: BEATs    │   │  Stream 3: Handcrafted  │
│  SSL Audio Encoder  │   │  Acoustic Tokenizer │   │  MFCC + Spectral Feats  │
│  (B, T_w, 768)      │   │  (B, T_b, 768)      │   │  (B, T_s, D_spec)       │
└─────────────────────┘   └─────────────────────┘   └─────────────────────────┘
   │                                 │                                 │
   ▼  Temporal Alignment to L + Linear Projections to d_model          ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  Gated Cross-Modal Attention Fusion                                          │
│  Fuses WavLM + BEATs + Handcrafted Spectral Embeddings                       │
│  Output Shape: (Batch, L, d_model)   [Recommended Default: d_model = 256]    │
└──────────────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  Bidirectional Mamba (Bi-Mamba) Encoder (N Stacked Blocks, O(L) Complexity)  │
│    ├── Forward Selective SSM Stream  (Causal: t = 1 -> L)                    │
│    └── Reverse Selective SSM Stream  (Anti-Causal: t = L -> 1)               │
│    └── Gated Aggregation + Residual + RMSNorm                                │
│  Output Shape: (Batch, L, d_model)                                           │
└──────────────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼  Global Average / Attention Pooling over L
                      Pooled Representation: (Batch, d_model)
                                     │
                                     ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  Kolmogorov–Arnold Network (KAN) Classifier Head                             │
│  Learnable Univariate B-Spline Activations on Edges (G=8, k=3 cubic default) │
│  Layer 1: KANLinear(d_model -> 64)                                           │
│  Layer 2: KANLinear(64 -> Num_Classes)                                       │
│  Output Logits: (Batch, Num_Classes)                                         │
└──────────────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼
   [Explainability Branch: Integrated Gradients + KAN Concept Bottleneck Analysis]
```

---

## 5. Training Procedure & Hyperparameters

| Hyperparameter / Setting | Verified Status in `10.5815/ijigsp.2026.03.10` | Recommended Default (for ICBHI 2017 FYP) |
| :--- | :--- | :--- |
| **Optimizer** | **AdamW** (Loshchilov & Hutter 2019 explicitly cited as Ref [37]) | `AdamW(lr=1e-3, betas=(0.9, 0.999), weight_decay=1e-4)` |
| **LR Scheduler** | *Not verified in retrieved excerpts* | `CosineAnnealingLR` decaying to `1e-5` (5-epoch warmup) |
| **Loss Function** | *Not verified in retrieved excerpts* | Class-weighted Cross-Entropy (or Focal Loss) + optional KAN spline L1/entropy regularization ($\lambda_{\text{kan}} = 10^{-4}$) |
| **Batch Size** | *Not verified in retrieved excerpts* | `32` or `64` |
| **Epochs & Early Stopping** | *Not verified in retrieved excerpts* | `60–100` epochs, Early Stopping (patience = 12) on validation ICBHI Score / Macro F1 |
| **Gradient Clipping** | *Not verified in retrieved excerpts* | `max_norm = 1.0` (critical for Mamba & B-spline stability) |
| **Pretrained Backbones** | **WavLM** [35] and **BEATs** [36] | Freeze WavLM & BEATs initially to cache embeddings and save VRAM; optionally unfreeze top 2 layers with `lr=1e-5` |
| **Data Augmentation** | **Class-conditional DDPM** respiratory audio synthesis | Train DDPM strictly on training split only (or use lightweight SpecAugment + Mixup as a fast FYP baseline before adding DDPM) |

---

## 6. Evaluation Protocol & Reported Results

### Verified Results Reported in Tawfik (IJIGSP 2026, `10.5815/ijigsp.2026.03.10`)

| Benchmark / Evaluation Setting | MambaResp-KAN | Prior SOTA (E-RespiNet) | Relative Gain / Efficiency |
| :--- | :--- | :--- | :--- |
| **Asthma Detection V2** (5 classes, 1,211 samples) | **99.6%** Accuracy | 98.9% Accuracy | **+0.7 pp** |
| **KAUH** (4 classes, 940 samples) | **99.4%** Accuracy | 98.8% Accuracy | **+0.6 pp** |
| **Cross-Dataset Transfer** (Across clinical institutions) | **84.0%** Avg. Accuracy | ~75.5% (implied by gap) | **Generalization gap: 15.8%** (vs. **23.3%** for E-RespiNet) |
| **Model Efficiency** | — | — | **62% fewer parameters** & **56.3% lower inference latency** |

### Official ICBHI 2017 Metrics (Required for Your FYP Benchmarking)

When evaluating your reproduced MambaResp-KAN on **ICBHI 2017** under the **official 60/40 patient-disjoint split**, always compute and report:

$$S_e = \frac{C_{\text{correct}} + W_{\text{correct}} + B_{\text{correct}}}{C_{\text{total}} + W_{\text{total}} + B_{\text{total}}}, \qquad S_p = \frac{N_{\text{correct}}}{N_{\text{total}}}, \qquad \text{ICBHI Score} = \frac{S_e + S_p}{2}$$

For disease diagnosis tasks (e.g., COPD vs. Healthy or multi-disease), also report **Patient-Level Balanced Accuracy, Macro F1, and AUROC**.

---

## 7. End-to-End Reproduction Blueprint & Pseudocode

### A. Environment & Dependencies

* **Required Libraries:** `python>=3.10`, `torch>=2.1` (CUDA 11.8/12.1+), `torchaudio`, `transformers` (for WavLM), `mamba-ssm` + `causal-conv1d` (Linux/CUDA required for fast selective scan; pure-PyTorch fallback works on Windows/CPU), `librosa>=0.10`, `captum` (for Integrated Gradients XAI), `scikit-learn`, `numpy`, `pandas`.

### B. Recommended Project Folder Structure

```text
mambaresp-kan-icbhi-fyp/
├── data/
│   ├── icbhi_raw/                   # 920 .wav + 920 .txt + patient_diagnosis.csv + official split
│   └── cached_features/             # Pre-extracted WavLM, BEATs, and MFCC/spectral tensors
├── src/
│   ├── preprocessing.py             # 16 kHz mono resample, cycle slicing, MFCC + spectral feats
│   ├── extract_ssl.py               # Frozen WavLM + BEATs feature extraction
│   ├── diffusion_aug.py             # Optional class-conditional DDPM (train split only!)
│   ├── models/
│   │   ├── gated_fusion.py          # Gated Cross-Modal Attention Fusion
│   │   ├── bi_mamba.py              # Bidirectional Mamba encoder with gated aggregation
│   │   ├── kan_layer.py             # B-spline Kolmogorov-Arnold Network classifier head
│   │   └── mambaresp_kan.py         # Full unified end-to-end model
│   ├── xai_analysis.py              # Integrated Gradients (Captum) + KAN spline plotting
│   ├── metrics.py                   # Official ICBHI Se, Sp, Score + Balanced Acc + AUROC
│   └── train.py                     # AdamW + CosineAnnealing + grad clipping + early stopping
└── evaluate.py                      # Strict patient-disjoint test evaluation
```

### C. Core PyTorch Blueprint (`bi_mamba.py` & `kan_layer.py`)

#### 1. Bidirectional Mamba Block with Gated Aggregation (`bi_mamba.py`)
```python
import torch
import torch.nn as nn
from mamba_ssm import Mamba  # Requires CUDA; use pure-PyTorch SSM fallback on CPU/Windows

class BiMambaBlock(nn.Module):
    def __init__(self, d_model=256, d_state=16, d_conv=4, expand=2, dropout=0.1):
        super().__init__()
        self.norm = nn.RMSNorm(d_model)
        self.fwd_mamba = Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.bwd_mamba = Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.gate = nn.Linear(d_model * 2, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        x: (Batch, L, d_model)
        """
        h = self.norm(x)
        # Forward (causal) stream
        y_fwd = self.fwd_mamba(h)
        # Reverse (anti-causal) stream
        y_bwd = torch.flip(self.bwd_mamba(torch.flip(h, dims=[1])), dims=[1])
        # Gated aggregation
        g = torch.sigmoid(self.gate(torch.cat([y_fwd, y_bwd], dim=-1)))
        y = g * y_fwd + (1.0 - g) * y_bwd
        return x + self.dropout(y)
```

#### 2. B-Spline Kolmogorov–Arnold Network (KAN) Layer (`kan_layer.py`)
```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class KANLinear(nn.Module):
    """
    Learnable univariate B-spline edge activations + SiLU residual base.
    """
    def __init__(self, in_features, out_features, grid_size=8, spline_order=3, grid_range=(-2.0, 2.0)):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order

        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = (torch.arange(-spline_order, grid_size + spline_order + 1) * h + grid_range[0])
        self.register_buffer("grid", grid.expand(in_features, -1).contiguous())

        self.base_weight = nn.Parameter(torch.empty(out_features, in_features))
        self.spline_weight = nn.Parameter(torch.empty(out_features, in_features, grid_size + spline_order))
        nn.init.kaiming_uniform_(self.base_weight, a=5**0.5)
        nn.init.normal_(self.spline_weight, mean=0.0, std=0.02)

    def b_splines(self, x):
        # x: (Batch, in_features) -> (Batch, in_features, grid_size + spline_order)
        x = x.unsqueeze(-1)
        bases = ((x >= self.grid[:, :-1]) & (x < self.grid[:, 1:])).to(x.dtype)
        for k in range(1, self.spline_order + 1):
            left = (x - self.grid[:, :-(k + 1)]) / (self.grid[:, k:-1] - self.grid[:, :-(k + 1)] + 1e-8)
            right = (self.grid[:, k + 1:] - x) / (self.grid[:, k + 1:] - self.grid[:, 1:-k] + 1e-8)
            bases = left * bases[:, :, :-1] + right * bases[:, :, 1:]
        return bases

    def forward(self, x):
        base_out = F.linear(F.silu(x), self.base_weight)
        splines = self.b_splines(x)  # (B, in_features, P)
        spline_out = torch.einsum("bip,oip->bo", splines, self.spline_weight)
        return base_out + spline_out
```

---

## 8. Paper vs. Code Discrepancies, Pitfalls & Verification Checklist

### Key Discrepancies & Practical Pitfalls

1. **Citation Correction:** Always cite **Mohammed Tawfik (2026), *IJIGSP*, Vol. 18, No. 3, pp. 189–208, DOI: `10.5815/ijigsp.2026.03.10`**—never `10.5815/ijigsp.2024.06.01` or `Z. Chen, L. Wang, et al.`.
2. **Do Not Fall for 99.4% Within-KAUH Expectations on ICBHI 2017:** Under strict patient-disjoint evaluation on ICBHI 2017 (especially the official 60/40 split), realistic SOTA 4-class ICBHI Scores sit around **60%–68%** (and binary disease AUROC around **80%–90%**). If your ICBHI validation accuracy jumps to 98%+, immediately audit for patient or DDPM data leakage.
3. **DDPM Leakage Prevention:** If you include class-conditional DDPM augmentation, train the diffusion model **exclusively on the training fold**—never on the full dataset prior to splitting.
4. **Input Range Normalization Before KAN:** B-splines are defined on a finite knot grid (e.g., `[-2, 2]`). Always apply `LayerNorm` or `RMSNorm` (or `tanh` scaling) right before the `KANLinear` layers so feature activations stay inside the spline support grid!

### Pre-Training Verification Checklist

- [ ] Resampled all ICBHI `.wav` audio to **16,000 Hz mono** (matching WavLM and BEATs requirements).
- [ ] Confirmed strict **patient-disjoint split** (`assert set(train_pids).isdisjoint(set(test_pids))`) before extracting stats or training any DDPM augmentation.
- [ ] Aligned temporal lengths of **WavLM**, **BEATs**, and **MFCC/spectral** streams prior to Gated Cross-Modal Attention Fusion.
- [ ] Placed `RMSNorm`/`LayerNorm` immediately before every `KANLinear` layer so inputs stay within the B-spline grid `[-2, 2]`.
- [ ] Enabled gradient clipping (`max_norm=1.0`) with **AdamW** optimizer.
- [ ] Verified evaluation script outputs **Official ICBHI $S_e$, $S_p$, and Score** (for 4-class sound classification) and **Patient-Level Balanced Accuracy & AUROC** (for disease diagnosis) strictly on the held-out test split.

---

## 9. Direct Links & Verified References

1. **Primary Paper (MECS Press — IJIGSP, June 2026):**
   Mohammed Tawfik (2026). *MambaResp-KAN: A State Space Model with Kolmogorov–Arnold Networks and Diffusion-Based Augmentation for Explainable Respiratory Disease Classification*. *International Journal of Image, Graphics and Signal Processing (IJIGSP)*, Vol. 18, No. 3, pp. 189–208.
   - Official Article Page: `https://www.mecs-press.org/ijigsp/ijigsp-v18-n3/v18n3-10.html`
   - DOI: `https://doi.org/10.5815/ijigsp.2026.03.10`
   - ResearchGate Record: `https://www.researchgate.net/publication/406418378_MambaResp-KAN_A_State_Space_Model_withKolmogorov-Arnold_Networks_and_DiffusionBased_Augmentation_for_Explainable_RespiratoryDisease_Classification`
2. **Core Architectural Dependencies Cited in Paper:**
   - **Mamba:** A. Gu & T. Dao (COLM 2024), *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*.
   - **KAN:** Z. Liu et al. (ICLR 2025), *KAN: Kolmogorov–Arnold Networks*.
   - **WavLM:** S. Chen et al. (IEEE JSTSP 2022), *WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing*.
   - **BEATs:** S. Chen et al. (ICML 2023), *BEATs: Audio Pre-Training with Acoustic Tokenizers*.
   - **ICBHI 2017 Database:** B. M. Rocha et al. (*Physiological Measurement*, 2019), `https://bhichallenge.med.auth.gr`.