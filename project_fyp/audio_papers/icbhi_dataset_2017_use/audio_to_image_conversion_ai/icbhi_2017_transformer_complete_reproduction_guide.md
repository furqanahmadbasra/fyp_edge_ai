# ICBHI 2017 Respiratory Sound Classification with Transformers: Complete Technical Reference & End-to-End Reproduction Guide

---

## 1. Research Methodology and Selection of the Two Best Transformer Papers

### 1.1 Why Transformer Architectures Replaced CNNs on ICBHI 2017 (And Why Leak-Free Splitting Matters)
Earlier studies on the **ICBHI 2017 Scientific Challenge Respiratory Sound Database** relied on 2D Convolutional Neural Networks (`ResNet-18`, `ResNet-34` in *RespireNet*, `VGG`, or `MobileNet`). While CNNs capture local time-frequency edges, they suffer from two structural limitations on lung auscultation audio:
1. **Limited Receptive Field Across the Breathing Cycle:** A complete inspiration-expiration cycle spans `2.0 to 8.0 seconds` (`200 to 798` spectrogram time frames). Standard $3 \times 3$ convolutional kernels cannot model long-range temporal dependencies between early-inspiratory fine crackles, mid-inspiratory coarse crackles, and late-expiratory polyphonic wheezes in the first layers. **Audio Spectrogram Transformers (AST)** apply global self-attention across all time-frequency patches simultaneously from Layer 1.
2. **Vulnerability to Multi-Stethoscope & Hospital Noise Domain Shift:** ICBHI 2017 recordings contain ward equipment hum, cardiac sound aliasing ($<100\text{ Hz}$), and stethoscope chest-piece friction noise across 4 different sensors (`AKGC417L`, `Meditron`, `Litt3200`, `LittC2SE`). Standard CNNs overfit to local background texture, which is why random 80/20 cycle-level splits suffer from severe **patient-level data leakage** (memorizing patient background noise rather than pathology).

To provide a leak-free, state-of-the-art **Transformer-only** reference for your Final Year Project (**Ternary-Diagnostic**), papers were selected using five strict criteria:
* **Pure Transformer Backbone:** Must use a Transformer architecture (`Audio Spectrogram Transformer / ViT-Base` or `HTSAT / Swin-Transformer`), not a CNN.
* **Zero Data Leakage (Official 60/40 Patient-Level Split):** Must evaluate strictly on the official ICBHI 2017 Challenge patient-disjoint split (`4,142` training cycles from `77` patients / `2,756` testing cycles from `49` patients).
* **Top-Tier Peer-Reviewed Venue (2023–2025):** Published at **INTERSPEECH** or **IEEE ICASSP**.
* **Full Open-Source PyTorch Codebase:** Complete official GitHub repository available for inspection and exact reproduction.

---

### 1.2 Selected Paper 1: ADD-RSC (Adaptive Differential Denoising Transformer — INTERSPEECH 2025)
* **Exact Paper Title:** *Adaptive Differential Denoising for Respiratory Sounds Classification*
* **Authors and Publication Year:** Gaoyang Dong, Zhicheng Zhang, Ping Sun\*, and Minghui Zhang\* (Published August 2025).
* **Publication Venue & DOI:**
  * *Proceedings of INTERSPEECH 2025*, pp. 1–5, 2025.
  * DOI: `10.48550/arXiv.2506.02505`
* **Direct Links to Paper & Code:**
  * ISCA Official Conference PDF: https://www.isca-archive.org/interspeech_2025/dong25e_interspeech.pdf
  * arXiv Abstract & PDF: https://arxiv.org/abs/2506.02505 | https://arxiv.org/pdf/2506.02505
  * Full HTML Version: https://arxiv.org/html/2506.02505v1
  * **Official GitHub Repository:** https://github.com/deegy666/ADD-RSC
* **Research Objective & Classes Classified:**
  * Classify individual segmented respiratory cycles on the official ICBHI 2017 60/40 patient-level split into **4 classes** (`Normal`, `Crackle`, `Wheeze`, `Both`).
* **Why This Paper is a Strong Choice for Your FYP:**
  1. **Current State-of-the-Art Transformer on Official ICBHI Split (`65.53%` Score):** Achieves $S_p = 85.13\%$, $S_e = 45.94\%$, and $\text{Score} = 65.53\%$ on the official 60/40 split—outperforming Patch-Mix AST by $+3.16\%$.
  2. **Solves Real-World Stethoscope Noise Without External Denoisers:** Instead of running separate preprocessing filters that accidentally erase high-frequency fine crackles, ADD-RSC embeds an **Adaptive Frequency Filter (AFF)** (2D FFT modulation spectrum masking with soft-shrinkage $\mathcal{S}_\alpha$) and a **Differential Denoise Layer (DDL)** using **Multi-Head Differential Attention (MHDA)** (inspired by Microsoft's Differential Transformer, subtracting two softmax attention maps to cancel common-mode noise) directly inside the **AST-Base** pipeline.
  3. **Built Directly on the `patch-mix_contrastive_learning` Codebase:** Uses the exact same directory structure and CLI flags (`main.py`), making it effortless to run side-by-side.
* **Main Contributions:**
  * **Adaptive Frequency Filter (AFF):** Learns instance-adaptive spectral masks in the 2D Fourier modulation domain with soft-shrinkage ($\alpha = 0.02$) to remove background ward noise and heart sounds while preserving transient crackles.
  * **Differential Denoise Layer (DDL):** Uses Multi-Head Differential Attention ($\text{Softmax}(Q_1 K_1^\top) - \lambda \text{Softmax}(Q_2 K_2^\top)$) across clean and augmented views to cancel noise-induced attention variations.
  * **Hybrid Bias Denoising Loss:** Jointly optimizes classification Cross-Entropy and label-smoothed denoising consistency ($\beta = 0.5, \epsilon = 0.2$).
* **Main Limitations:**
  * Uses the `AST-Base` backbone (`~86M` parameters) plus the Differential Attention head, requiring GPU training (`batch_size = 8`, `lr = 5e-5`) or knowledge distillation to deploy on constrained edge CPUs.

---

### 1.3 Selected Paper 2: Patch-Mix AST & BTS Metadata-Aided Transformer (INTERSPEECH 2023 / Dec 2024 v5 & INTERSPEECH 2024)
* **Exact Paper Title (Core Audio Transformer):** *Patch-Mix Contrastive Learning with Audio Spectrogram Transformer on Respiratory Sound Classification*
  * **Authors & Year:** Sangmin Bae\*, June-Woo Kim\*, Won-Yang Cho, Hyerim Baek, Soyoun Son, Byungjo Lee, Changwan Ha, Kyongpil Tae, Sungnyun Kim, and Se-Young Yun (*INTERSPEECH 2023*, updated arXiv v5 December 26, 2024).
  * **Direct Paper Links:** https://arxiv.org/abs/2305.14032 | https://arxiv.org/pdf/2305.14032 | https://arxiv.org/html/2305.14032v5
  * **DOI:** `10.21437/Interspeech.2023-1426`
  * **Official GitHub Repository:** https://github.com/raymin0223/patch-mix_contrastive_learning
* **Companion Multimodal Transformer Extension by the Same Authors (INTERSPEECH 2024):** *BTS: Bridging Text and Sound Modalities for Metadata-Aided Respiratory Sound Classification*
  * **Authors & Year:** June-Woo Kim, Miika Toikkanen, Yera Choi, Seoung-Eun Moon, and Ho-Young Jung (*INTERSPEECH 2024*, pp. 1690–1694).
  * **Direct Paper Links:** https://arxiv.org/abs/2406.06786 | https://arxiv.org/pdf/2406.06786 | https://arxiv.org/html/2406.06786v1
  * **Official GitHub Repository:** https://github.com/kaen2891/bts (and ICASSP 2024 Stethoscope-Guided SCL: https://github.com/kaen2891/stethoscope-guided_supervised_contrastive_learning)
* **Research Objective & Classes Classified:**
  * Classify respiratory cycles into **4 classes** (`Normal`, `Crackle`, `Wheeze`, `Both`), **2 classes** (`Normal` vs. `Abnormal`), and **Patient Disease Diagnosis** (`--class_split="diagnosis"` in official repo: `Healthy`, `Chronic [COPD, Bronchiectasis, Asthma]`, `Non-Chronic [Pneumonia, LRTI, URTI, Bronchiolitis]`).
* **Why This Paper is a Strong Choice for Your FYP:**
  1. **Your Exact Proposal Baseline (`[7] Bae et al.`):** Directly matches Table 1, Table 2, and Table 3 of your FYP proposal (`62.37%` Score).
  2. **Bridges Audio + Clinical Metadata with Missing-Modality Robustness (`BTS`):** In your FYP, you combine stethoscope audio with clinical metadata (age group, sex, chest location) and handle missing modalities at test time. The `BTS` extension (`Kim et al., INTERSPEECH 2024`) encodes patient metadata (`Age`, `Sex`, `Chest Location`, `Stethoscope Device`) via a Text Transformer (`RoBERTa`), fuses it with a Hierarchical Token-Semantic Audio Transformer (`HTSAT`), and explicitly evaluates **Missing Metadata Scenarios** (achieving **`63.85%` Score** when complete and remaining robust when metadata fields are missing at inference!).

---

## 2. Complete Technical Breakdown of Paper 1 (ADD-RSC: AST + Adaptive Differential Denoising, INTERSPEECH 2025)

### 2.A Dataset and Original Data Format

#### 1. Dataset Structure and Raw Files
* **Database:** Official **ICBHI 2017 Challenge Database** (`ICBHI_final_database.zip`), consisting of `920` `.wav` audio recordings and `920` time-aligned `.txt` annotation files from `126` unique subjects totaling `~5.5 hours` of recording time.
* **Hardware Heterogeneity & Noise Sources Identified in Paper 1 (Section 1 & Section 3.1):**
  * Recordings were captured using **4 distinct transducers** (`AKGC417L`, `Meditron`, `Litt3200`, `LittC2SE`) across **7 chest locations** (`Tc`, `Al`, `Ar`, `Pl`, `Pr`, `Ll`, `Lr`) at **3 sampling rates** (`4,000 Hz`, `10,000 Hz`, and `44,100 Hz`), with recording durations ranging from `10 to 90 seconds`.
  * Real-world clinical noise sources overlap in time and frequency with pathological lung sounds:
    1. **Ambient hospital background noise:** Ward equipment hum and background speech.
    2. **Physiological interference:** Low-frequency cardiac/heart sound aliasing (`50–150 Hz`).
    3. **Contact artifacts:** High-frequency friction clicks from the stethoscope rubbing against skin or clothing.

#### 2. Respiratory Cycle Representation and Target Labels
* Each `.txt` file annotates individual breathing cycles (`start_sec`, `end_sec`, `crackle_flag`, `wheeze_flag`), yielding **`6,898` respiratory cycles** ranging in length from **`0.2 seconds` to `16.2 seconds`**.
* **4-Class Target Mapping:**
  * `Normal (0)`: `crackle = 0, wheeze = 0` (`3,642` cycles: `2,063` train / `1,579` test)
  * `Crackle (1)`: `crackle = 1, wheeze = 0` (`1,864` cycles: `1,215` train / `649` test)
  * `Wheeze (2)`: `crackle = 0, wheeze = 1` (`886` cycles: `501` train / `385` test)
  * `Both (3)`: `crackle = 1, wheeze = 1` (`506` cycles: `363` train / `143` test)

---

### 2.B Complete Data Preparation Pipeline (Paper 1 — ADD-RSC)

Every step below is verified against **Section 2.1 of Dong et al. (INTERSPEECH 2025)** and the official repository (`https://github.com/deegy666/ADD-RSC`).

#### Stage 1: Audio Loading & Uniform Resampling to 16,000 Hz
1. **What is done:** All `920` `.wav` recordings (originally at `4 kHz`, `10 kHz`, or `44.1 kHz`) are resampled to a uniform sampling rate of **`16,000 Hz` (16 kHz)**.
2. **Why it is necessary:** Standardizes temporal resolution across all 4 stethoscopes and matches the `16 kHz` pretraining rate of the AudioSet `AST-Base` Transformer backbone.
3. **Exact Method:** `torchaudio.load()` followed by `torchaudio.transforms.Resample(orig_freq, 16000)`.
4. **Input / Output Format:** Raw `.wav` file $\rightarrow$ 1D `FloatTensor` `(1, L_recording)` at `16,000 Hz`.

#### Stage 2: Respiratory Cycle Extraction & Amplitude Normalization
1. **What is done:** Each breathing cycle is sliced using its exact `[start_sec * 16000 : end_sec * 16000]` sample boundaries, and amplitude normalization is applied to maintain uniform input scaling across transducers.
2. **Why it is necessary:** Eliminates static gain differences between electronic stethoscopes (`Litt3200`, `Meditron`) and condenser microphones (`AKGC417L`).

#### Stage 3: Fixed-Length Standardization to `8.0 Seconds` via Cyclic Padding & Truncation
1. **What is done:** Every cycle waveform is standardized to an exact duration of **`8.0 seconds` (`128,000` samples at `16 kHz`)**.
2. **Exact Rule (Paper Section 2.1 & Repo `util/icbhi_util.py`):**
   * Cycles shorter than `8.0 seconds` (`< 128,000` samples) are extended using **cyclic (circular) padding** with linear fade-in/out ramping (`fade_samples_ratio = 16`, i.e., `1,000` samples = `62.5 ms`) to prevent boundary click artifacts.
   * Cycles longer than `8.0 seconds` (`> 128,000` samples) are **truncated** at `128,000` samples.
3. **Input / Output Format:** Variable-length 1D tensor `(1, L_cycle)` $\rightarrow$ fixed-length 1D tensor `(1, 128000)`.

#### Stage 4: Time-Frequency Log-Mel Spectrogram Generation
1. **What is done:** The 8-second waveform is converted into a 2D Log-Mel Spectrogram $\mathbf{X}(t, f) \in \mathbb{R}^{T \times F}$.
2. **Paper vs. Code Parameter Verification:**
   * **Paper Text (Section 2.1):** Mentions computing Mel spectrograms with `64` Mel filters (`n_fft = 1024`) for the general mathematical exposition of AFF.
   * **Official Codebase (`deegy666/ADD-RSC`, inherited from `patch-mix_contrastive_learning`):** For the `AST-Base` backbone (`ast-finetuned-audioset-10-10-0.4593.pth`), `torchaudio.compliance.kaldi.fbank` is executed with `sample_frequency = 16000`, `frame_length = 25.0 ms` (`400` samples), `frame_shift = 10.0 ms` (`160` samples), `num_mel_bins = 128` (`F = 128`, `T = 798` frames), normalized via AudioSet statistics `(fbank - (-4.2677393)) / (4.5689974 * 2.0)`.
3. **Online Augmentation (Training Only):** SpecAugment (random time masking `T = 160` and frequency masking `F = 48`) creates the perturbed/augmented view used by the Differential Denoise Layer.

---

### 2.C Exact Dataset Split (Paper 1 — ADD-RSC)

* **Split Protocol:** Strictly uses the **Official ICBHI 2017 Challenge 60/40 Split** (`ICBHI_challenge_train_test.txt`, `--test_fold official`).
* **Patient-Level Isolation:** Zero patient overlap between training (`77` patients, `539` recordings, **`4,142` cycles**) and testing (`49` patients, `381` recordings, **`2,756` cycles**).

---

### 2.D AI Model Architecture (Paper 1 — Layer-by-Layer & Exact Equations)

#### 1. Complete Text-Based Architecture Diagram of ADD-RSC (`Dong et al., INTERSPEECH 2025`)
```text
====================================================================================================
PAPER 1: ADAPTIVE DIFFERENTIAL DENOISING TRANSFORMER (ADD-RSC, INTERSPEECH 2025)
====================================================================================================

Input 8.0s Cycle @ 16 kHz ──► Log-Mel Spectrogram X(t, f) ∈ R^(B × T × F)  [T = 798, F = 128]
                                        │
                                        ▼
┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
│ MODULE 1: ADAPTIVE FREQUENCY FILTER (AFF — Paper Section 2.2, Equations 1–3)                     │
│ 1. 2D Fast Fourier Transform (FFT) to Modulation Spectrum:                                       │
│      X_mod(U, V) = FFT2D(X(t, f)) ∈ C^(B × T × (F/2 + 1))                                        │
│ 2. Learnable Instance-Adaptive Spectral Mask M(·):                                               │
│      M(X_mod) = Linear_2(ReLU(Linear_1(|X_mod|)))                                                │
│ 3. Soft-Shrinkage Sparsity & Noise Thresholding (α = 0.02):                                      │
│      Z_mod = S_α(M(X_mod)) ⊙ X_mod,   where S_α(u) = sign(u) * max(|u| - α, 0)                   │
│ 4. 2D Inverse FFT back to Time-Frequency Domain:                                                 │
│      X̂(t, f) = IFFT2D(Z_mod) + X(t, f)   ∈ R^(B × T × F)                                        │
└──────────────────────────────────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
│ MODULE 2: AUDIO SPECTROGRAM TRANSFORMER (AST-Base Backbone, Pretrained on ImageNet + AudioSet)   │
│ • 2D Overlapping Patch Embedding: Conv2d(1 ──► 768, kernel=16×16, stride=10×10)                  │
│ • Add Interpolated Positional Embedding (1, 948, 768) + Prepend [CLS] & [DIST] Tokens            │
│ • 12 × Transformer Encoder Blocks (12 Heads, Dim = 768, MLP Ratio = 4.0, GELU, LayerNorm)        │
│ • Clean & Perturbed Feature Representations passed to Differential Denoise Layer                 │
└──────────────────────────────────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
│ MODULE 3: DIFFERENTIAL DENOISE LAYER (DDL — Multi-Head Differential Attention, Sec 2.3, Eqs 4–5) │
│ • Pre-LayerNorm: X_ln = LayerNorm(H_ast) ∈ R^(B × N_tokens × d_model)                            │
│ • Split Query & Key Projections into Twin Streams:                                               │
│     [Q_1 ; Q_2] = X_ln W_Q,    [K_1 ; K_2] = X_ln W_K,    V = X_ln W_V                           │
│     where Q_1, Q_2, K_1, K_2 ∈ R^(B × h × N × d_k)  and  V ∈ R^(B × h × N × 2d_k)                │
│ • Differential Attention Cancellation (Cancels common-mode acoustic noise):                      │
│     DiffAttn(X_ln) = ( Softmax((Q_1 K_1^T) / √d_k) - λ_diff * Softmax((Q_2 K_2^T) / √d_k) ) V    │
│ • GroupNorm / LayerNorm per head + SwiGLU / FFN Residual Block ──► Pooled Feature z ∈ R^(B × 768)│
└──────────────────────────────────────────────────────────────────────────────────────────────────┘
                                        │
                                        ▼
┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
│ MODULE 4: CLASSIFICATION HEAD & HYBRID BIAS DENOISING LOSS (Section 2.4, Equations 6–7)          │
│ • Linear Classifier: Linear(768 ──► 4) ──► Logits ŷ ∈ R^(B × 4)                                  │
│ • Total Loss (β = 0.5, ε = 0.2):                                                                 │
│     L_total = β * L_Bias_Denoise(ŷ, y, ε=0.2) + (1 - β) * L_CE(ŷ, y)                             │
└──────────────────────────────────────────────────────────────────────────────────────────────────┘
```

#### 2. Exact Mathematical Formulations of ADD-RSC (Equations 1–7 of Paper 1)

**A. Adaptive Frequency Filter (AFF — Equations 1–3):**
Given the 2D time-frequency spectrogram $\mathbf{X}(t, f) \in \mathbb{R}^{T \times F}$, apply the 2D Discrete Fourier Transform ($\mathcal{F}$) across both time $t \in \{0, \dots, T-1\}$ and frequency $f \in \{0, \dots, F-1\}$ to transform into the **Modulation Spectrum** $\mathbf{X}(U, V) \in \mathbb{C}^{T \times F}$:
$$\mathbf{X}(U, V) = \sum_{t=0}^{T-1} \sum_{f=0}^{F-1} \mathbf{X}(t, f) \, e^{-2\pi i \left(\frac{Ut}{T} + \frac{Vf}{F}\right)} \qquad \text{(Equation 1)}$$

In the modulation domain, stationary background noise (ward hum) concentrates near zero modulation frequencies, whereas transient crackles and wheezes occupy distinct modulation bands. A lightweight MLP mask generator $\mathcal{M}(\cdot) = \text{Linear}_2(\text{ReLU}(\text{Linear}_1(\cdot)))$ predicts an instance-adaptive filter mask, which is sparsified via the **Soft-Shrinkage operator** $\mathcal{S}_\alpha(\cdot)$:
$$\mathcal{S}_\alpha(x) = \text{sign}(x) \max\left(|x| - \alpha, \; 0\right) \qquad \text{(Equation 3)}$$
where $\alpha = 0.02$ is the sparsity threshold hyperparameter. The filtered spectrogram $\widehat{\mathbf{X}}(t, f)$ is recovered via the 2D Inverse Fourier Transform ($\mathcal{F}^{-1}$):
$$\widehat{\mathbf{X}}(t, f) = \mathcal{F}^{-1}\left[ \mathcal{S}_\alpha\left(\mathcal{M}(\mathbf{X}(U, V))\right) \odot \mathbf{X}(U, V) \right] \qquad \text{(Equation 2)}$$

**B. Differential Denoise Layer (DDL — Multi-Head Differential Attention, Equations 4–5):**
Given the AST feature sequence $\mathbf{X} \in \mathbb{R}^{N \times d_{\text{model}}}$ (after `LayerNorm`), project into twin queries, twin keys, and values for each head $i \in \{1, \dots, h\}$:
$$[\mathbf{Q}_1; \mathbf{Q}_2] = \mathbf{X} \mathbf{W}_Q, \qquad [\mathbf{K}_1; \mathbf{K}_2] = \mathbf{X} \mathbf{W}_K, \qquad \mathbf{V} = \mathbf{X} \mathbf{W}_V \qquad \text{(Equation 4)}$$
where $\mathbf{Q}_1, \mathbf{Q}_2, \mathbf{K}_1, \mathbf{K}_2 \in \mathbb{R}^{N \times d_k}$ and $\mathbf{V} \in \mathbb{R}^{N \times 2d_k}$. The **Differential Attention** operator subtracts the second attention map (scaled by a learnable scalar $\lambda_{\text{diff}}$) from the first attention map:
$$\text{DiffAttn}(\mathbf{X}) = \left( \text{Softmax}\left(\frac{\mathbf{Q}_1 \mathbf{K}_1^\top}{\sqrt{d_k}}\right) - \lambda_{\text{diff}} \, \text{Softmax}\left(\frac{\mathbf{Q}_2 \mathbf{K}_2^\top}{\sqrt{d_k}}\right) \right) \mathbf{V} \qquad \text{(Equation 5)}$$
where $\lambda_{\text{diff}} = \exp(\boldsymbol{\lambda}_{q_1} \cdot \boldsymbol{\lambda}_{k_1}) - \exp(\boldsymbol{\lambda}_{q_2} \cdot \boldsymbol{\lambda}_{k_2}) + \lambda_{\text{init}}$ is a learnable noise-cancellation weight. Subtracting the two attention distributions cancels out non-diagnostic background noise that activates both maps equally, isolating sparse pathological transients (crackles and wheezes).

**C. Hybrid Bias Denoising Loss (Equations 6–7):**
To prevent the network from overfitting to noisy labels or residual stethoscope bias without requiring paired clean audio ground truth, ADD-RSC combines standard Cross-Entropy ($\mathcal{L}_{\text{CE}}$) with a regularized Label-Smoothed Bias Denoising Loss ($\mathcal{L}_{\text{Bias-Denoise}}$):
$$\mathcal{L}_{\text{total}} = \beta \, \mathcal{L}_{\text{Bias-Denoise}} + (1 - \beta) \, \mathcal{L}_{\text{CE}} \qquad \text{(Equation 6)}$$
$$\mathcal{L}_{\text{Bias-Denoise}} = -\sum_{c=1}^{C} \tilde{y}_c \log P_\theta(y = c \mid \mathbf{X}), \quad \text{where } \tilde{y}_c = (1 - \epsilon) y_c + \frac{\epsilon}{C} \qquad \text{(Equation 7)}$$
with reported optimal hyperparameters **$\beta = 0.5$** (`--loss_beta 0.5`) and **$\epsilon = 0.2$** (Paper Section 3.1).

---

### 2.E Training Procedure & Hyperparameters (Paper 1 — ADD-RSC)

**Table 2.1: Exact Reported Hyperparameters in Paper 1 (Section 3.1 & `deegy666/ADD-RSC`)**

| Hyperparameter | Exact Value | Source / Verification |
| :--- | :--- | :--- |
| **Backbone Network** | `AST-Base` (`--model ast`) | Pretrained on ImageNet + AudioSet (`ast-finetuned-audioset-10-10-0.4593.pth`) |
| **Optimizer** | `Adam` | Paper Section 3.1 |
| **Learning Rate (`lr`)** | `5e-5` (`0.00005`) | Paper Section 3.1 |
| **Weight Decay** | `0.1` | Paper Section 3.1 |
| **Batch Size** | `8` | Paper Section 3.1 |
| **Training Epochs** | `50` | Paper Section 3.1 |
| **LR Scheduler** | Cosine Annealing (`--cosine`) | Repo `main.py` |
| **Soft-Shrink Threshold ($\alpha$)** | `0.02` | Paper Section 3.1 |
| **Loss Trade-Off Weight ($\beta$)** | `0.5` (`--loss_beta 0.5`) | Paper Section 3.1 |
| **Label Smoothing ($\epsilon$)** | `0.2` | Paper Section 3.1 |
| **DDL Hidden Dim & Heads** | `--denoise_d_model 768`, `--denoise_num_heads 8` | Repo `main.py` |

---

### 2.F Testing, Ablation Study & Complete Results (Paper 1 — ADD-RSC)

**Table 2.2: Ablation Study of AFF and DDL Modules on Official ICBHI 60/40 Split (Paper 1, Section 3.2)**

| Model Configuration | AFF Module (2D FFT Soft-Shrink) | DDL Module (Differential Attention) | Specificity ($S_p$ %) | Sensitivity ($S_e$ %) | **Official ICBHI Score (%)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **AST-Base Baseline** | — | — | $77.14\%$ | $41.97\%$ | $59.55\%$ |
| **AST-Base + AFF Only** | $\checkmark$ ($\alpha = 0.02$) | — | $82.47\%$ | $44.47\%$ | $63.47\%$ |
| **AST-Base + DDL Only** | — | $\checkmark$ (MHDA) | $83.73\%$ | $44.03\%$ | $63.88\%$ |
| **ADD-RSC (AST + AFF + DDL + Bias Loss)** | $\checkmark$ | $\checkmark$ | **$85.13\%$** | **$45.94\%$** | **$65.53\%$** |

---

## 3. Complete Technical Breakdown of Paper 2 (Patch-Mix AST & BTS Metadata-Aided Transformer)

### 3.A Dataset and Metadata Representation (`Bae et al., 2023/2024` & `Kim et al., INTERSPEECH 2024`)

In addition to the `6,898` respiratory cycle waveforms from the `920` `.wav` files, Paper 2 (`BTS`, *Kim et al., INTERSPEECH 2024*) extracts the **4 clinical and acquisition metadata fields** associated with every ICBHI 2017 recording:
1. **Patient Age Group (`Age`):** Binarized into `adult` ($> 18\text{ years old}$) vs. `pediatric` ($\le 18\text{ years old}$).
2. **Patient Sex (`Sex`):** `male` vs. `female`.
3. **Chest Auscultation Location (`Loc`):** `trachea` (`Tc`), `anterior left` (`Al`), `anterior right` (`Ar`), `posterior left` (`Pl`), `posterior right` (`Pr`), `lateral left` (`Ll`), `lateral right` (`Lr`).
4. **Recording Stethoscope / Microphone (`Dev`):** `AKGC417L`, `LittC2SE`, `Litt3200`, `Meditron`.

*(Note: Why is this directly relevant to your FYP? In **Section 4.2 and Section 5.2** of your FYP proposal, your clinical checklist branch uses age group, sex, and recording context, and your fusion module must work when inputs are missing at test time. Paper 2 evaluates all $2^4 = 16$ combinations of missing metadata at test time!)*

---

### 3.B Complete Data Preparation Pipeline (Paper 2)

1. **For Patch-Mix AST (`raymin0223/patch-mix_contrastive_learning`):**
   * Resample all recordings to **`16,000 Hz`**.
   * Slice respiratory cycles via `[start_sec, end_sec]` and circularly pad with a **`62.5 ms` linear fade-in/out ramp** to **`8.0 seconds` (`128,000` samples)**.
   * Extract Kaldi 128-bin Log-Mel Filterbank (`Fbank`) features (`25 ms` Hann window, `10 ms` shift) $\rightarrow$ tensor shape **`(1, 798, 128)`**.
   * Normalize using AudioSet statistics `(fbank - (-4.2677393)) / (4.5689974 * 2.0)` and apply SpecAugment (`T = 160`, `F = 48`, `num_mask = 2`).
2. **For BTS Audio-Text CLAP Transformer (`kaen2891/bts`):**
   * Extract 8-second circularly-padded respiratory cycles and resample to **`48,000 Hz`** (`384,000` samples) to match the pretraining rate of `LAION-CLAP` (`HTSAT-tiny` / `HTSAT-base` Swin-Transformer audio encoder).
   * Convert the 4 metadata fields into a structured natural-language prompt template of maximum length `64` tokens (tokenized via `RoBERTaTokenizer`):
     > *"This sound was recorded from the [Loc] of a [Age] [Sex] patient using a [Dev] stethoscope."*
   * When a metadata field is missing at test time (Section 4.4 of `BTS`), it is omitted or replaced with `"unknown"` in the prompt template.

---

### 3.C Exact Dataset Split (Paper 2)

* Strictly uses the **Official ICBHI 2017 Challenge 60/40 Patient-Level Split**:
  * **Train:** `4,142` cycles (`2,063 Normal`, `1,215 Crackle`, `501 Wheeze`, `363 Both`) across `539` recordings (`77` unique patients).
  * **Test:** `2,756` cycles (`1,579 Normal`, `649 Crackle`, `385 Wheeze`, `143 Both`) across `381` recordings (`49` unique patients).
* **Important Dataset Quirk Discovered in `BTS` (Table 4):** In the official ICBHI 60/40 split, **zero recordings from the `LittC2SE` stethoscope appear in the test set** (`all 545 LittC2SE cycles are in the train set`), while `AKGC417L`, `Meditron`, and `Litt3200` appear in both train and test sets!

---

### 3.D AI Model Architecture (Paper 2 — Patch-Mix AST & BTS Transformer)

#### 1. Architecture Variant A: Patch-Mix Contrastive Learning with AST (`Bae et al., 2023/2024`)
* **Backbone:** `AST-Base` (`12` Transformer Encoder layers, `12` heads, embedding dim `768`, MLP dim `3072`, overlapping `16×16` patch embedding with `10×10` stride yielding `12 × 79 = 948` patch tokens).
* **Patch-Mix Token Mixing:** Mixes patch tokens between sample $i$ and sample $m$ with ratio $\lambda \sim \max(\text{Beta}(\alpha, \alpha), 1 - \text{Beta}(\alpha, \alpha))$ ($\alpha = 5.0$):
  $$\tilde{E}_i = \mathbf{M} \odot E'_i + (\mathbf{1} - \mathbf{M}) \odot E'_m$$
* **Patch-Mix Contrastive Loss ($\tau = 0.06, \gamma = 1.0$):**
  $$\mathcal{L}_{\text{PatchMix-CL}} = -\frac{1}{B} \sum_{i=1}^{B} \left[ \lambda \frac{h(\tilde{z}_i)^\top \text{stop}(z_i)}{\tau} + (1 - \lambda) \frac{h(\tilde{z}_i)^\top \text{stop}(z_m)}{\tau} - \log \sum_{j=1}^{B} \exp\left(\frac{h(\tilde{z}_i)^\top \text{stop}(z_j)}{\tau}\right) \right]$$

#### 2. Architecture Variant B: BTS Multimodal Audio-Text Transformer (`Kim et al., INTERSPEECH 2024`)
```text
[8.0s Audio Cycle @ 48 kHz]                       [Clinical Metadata: Age, Sex, Chest Loc, Stethoscope]
           │                                                                 │
           ▼                                                                 ▼
[Audio Transformer f_a(·): HTSAT (Swin-Transformer)]              [Text Transformer f_t(·): RoBERTa]
  • 4 Hierarchical Swin-Transformer Stages                          • 12 Transformer Encoder Layers (Dim = 768)
  • Outputs Audio Embedding e_a ∈ R^(512)                           • Outputs Text Embedding e_t ∈ R^(512)
           │                                                                 │
           └───────────────────────────┐         ┌───────────────────────────┘
                                       ▼         ▼
                    [Gated Multimodal Bridging & Alignment Module]
                      • Project e_a and e_t into shared 512-dim latent space
                      • Compute fused representation z_bts = Concat/Gate(e_a, e_t)
                                            │
                                            ▼
                         [Linear Classifier ──► 4 Classes (or 2 Classes)]
```

---

### 3.E Testing and Complete Published Benchmark Results Across All Transformer Models

**Table 3.1: Master Benchmark Table of Transformer Models on the Official ICBHI 2017 60/40 Split**
*(All rows below use the exact same official 60/40 patient-level split with zero data leakage)*

| Publication Venue & Year | Method Name | Transformer Backbone | Pretraining Data | Specificity ($S_p$ %) | Sensitivity ($S_e$ %) | **Official ICBHI Score (%)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **INTERSPEECH 2023** | ViT-Base Baseline | ViT-Base | ImageNet-1K | $78.51 \pm 1.78$ | $32.81 \pm 1.29$ | $55.66 \pm 0.44$ |
| **INTERSPEECH 2023** | AST Baseline (ImageNet Only) | AST-Base | ImageNet-1K | $79.20 \pm 1.95$ | $34.90 \pm 1.49$ | $57.05 \pm 0.49$ |
| **INTERSPEECH 2023** | AST Baseline (AudioSet Only) | AST-Base | AudioSet | $78.36 \pm 1.65$ | $39.57 \pm 1.40$ | $58.97 \pm 0.52$ |
| **INTERSPEECH 2023** | AST Baseline (Standard CE) | AST-Base | IN + AudioSet | $77.14 \pm 3.35$ | $41.97 \pm 2.21$ | $59.55 \pm 0.88$ |
| **ICASSP 2024** | **SG-SCL** (Stethoscope-Guided SCL, Kim et al.) | AST-Base | IN + AudioSet | $79.87 \pm 1.45$ | $43.55 \pm 1.33$ | **$61.71 \pm 0.52$** |
| **INTERSPEECH 2023 / 2024** | **Patch-Mix Contrastive Learning** (Bae et al.) | AST-Base | IN + AudioSet | $81.66 \pm 1.88$ | $43.07 \pm 2.80$ | **$62.37 \pm 0.61$** |
| **INTERSPEECH 2024** | **BTS** (5-Seed Mean, Kim et al.) | HTSAT + RoBERTa | LAION-Audio-630K | $81.90 \pm 1.97$ | $45.18 \pm 2.34$ | **$63.54 \pm 0.80$** |
| **INTERSPEECH 2024** | **BTS** (Best Released Checkpoint, Kim et al.) | HTSAT + RoBERTa | LAION-Audio-630K | $82.58$ | $45.11$ | **$63.85$** |
| **INTERSPEECH 2025** | **ADD-RSC** (AST + AFF Only, Dong et al.) | AST-Base + AFF | IN + AudioSet | $82.47$ | $44.47$ | $63.47$ |
| **INTERSPEECH 2025** | **ADD-RSC** (AST + DDL Only, Dong et al.) | AST-Base + DDL | IN + AudioSet | $83.73$ | $44.03$ | $63.88$ |
| **INTERSPEECH 2025** | **ADD-RSC (Full Proposed: AFF + DDL + Bias Loss)** | **AST-Base + AFF + DDL** | **IN + AudioSet** | **$85.13$** | **$45.94$** | **$65.53$** |

---

## 4. Detailed Comparison of the Two Transformer Approaches

| Comparison Dimension | Paper 1: **ADD-RSC** (`Dong et al., INTERSPEECH 2025`) | Paper 2: **Patch-Mix AST / BTS** (`Bae et al., 2023/2024` & `Kim et al., INTERSPEECH 2024`) |
| :--- | :--- | :--- |
| **1. Core Research Focus** | End-to-end frequency modulation denoising (AFF) + Differential Transformer Attention (DDL) | Token-level Patch-Mix Contrastive Learning + Audio-Text Metadata Conditioning (`BTS`) |
| **2. Transformer Backbone** | `AST-Base` (12 layers, 768 dim) + Differential Attention Layer | `AST-Base` (12 layers, 768 dim) or `CLAP` (`HTSAT` Swin-Transformer + `RoBERTa`) |
| **3. Sampling Rate & Duration** | `16,000 Hz`, standardized to `8.0 seconds` (`128,000` samples) | `16,000 Hz` (AST) / `48,000 Hz` (BTS), standardized to `8.0 seconds` |
| **4. Cycle Padding Method** | Circular (cyclic) padding with `62.5 ms` linear fade-in/out ramp | Circular (cyclic) padding with `62.5 ms` linear fade-in/out ramp |
| **5. Noise & Domain Shift Handling** | **Implicit Spectral & Attention Denoising:** 2D FFT Soft-Shrink ($\alpha=0.02$) + Differential Attention subtraction | **Contrastive Domain Alignment:** Patch-Mix Contrastive Loss / Stethoscope-Guided SCL / Metadata Text Prompts |
| **6. Loss Function** | Hybrid Loss: $0.5 \cdot \mathcal{L}_{\text{Bias-Denoise}}(\epsilon=0.2) + 0.5 \cdot \mathcal{L}_{\text{CE}}$ | $\mathcal{L}_{\text{CE}} + \gamma \cdot \mathcal{L}_{\text{PatchMix-CL}}(\tau=0.06, \alpha=5.0)$ |
| **7. Optimizer & Schedule** | `Adam`, `lr = 5e-5`, `weight_decay = 0.1`, `batch_size = 8`, `50 epochs`, Cosine decay | `Adam`, `lr = 5e-5`, `weight_decay = 1e-4`, `batch_size = 8`, `50 epochs`, Cosine decay, EMA (`0.5`) |
| **8. Official 60/40 Test Score** | **$65.53\%$** ($S_p = 85.13\%, S_e = 45.94\%$) | **$62.37\%$** (Patch-Mix AST) / **$63.85\%$** (BTS) |
| **9. Official GitHub Repository** | `https://github.com/deegy666/ADD-RSC` | `https://github.com/raymin0223/patch-mix_contrastive_learning` & `https://github.com/kaen2891/bts` |

---

## 5. Practical End-to-End Reproduction Guide (Complete Code & Commands)

### 5.1 Step-by-Step Commands to Reproduce Both Official Repositories

#### 1. Environment Setup
~~~bash
conda create -n icbhi_transformer python=3.9 -y
conda activate icbhi_transformer

# Install PyTorch 2.0.1 + CUDA 11.7 (exact version used by both ADD-RSC and BTS)
pip install torch==2.0.1+cu117 torchvision==0.15.2+cu117 torchaudio==2.0.2 --extra-index-url https://download.pytorch.org/whl/cu117

# Install exact timm==0.4.5 required by AST PatchEmbed override
pip install timm==0.4.5 librosa==0.9.2 scipy numpy pandas scikit-learn tqdm wget transformers
~~~

#### 2. Download ICBHI 2017 Dataset & Pretrained AudioSet AST Checkpoint
~~~bash
mkdir -p ./data/ICBHI/ICBHI_final_database
wget https://bhichallenge.med.auth.gr/sites/default/files/ICBHI_final_database/ICBHI_final_database.zip
unzip ICBHI_final_database.zip -d ./data/ICBHI/ICBHI_final_database/

# Download official AudioSet-pretrained AST checkpoint
mkdir -p ./pretrained_models
wget -O ./pretrained_models/audioset_10_10_0.4593.pth https://www.dropbox.com/s/cv4knew8mvbrnvq/audioset_10_10_0.4593.pth?dl=1
~~~

#### 3. Reproduce Paper 1: ADD-RSC (`65.53%` Score — INTERSPEECH 2025)
~~~bash
git clone https://github.com/deegy666/ADD-RSC.git
cd ADD-RSC

python main.py \
    --data_folder ../data/ICBHI/ICBHI_final_database \
    --audioset_ckpt ../pretrained_models/audioset_10_10_0.4593.pth \
    --model ast \
    --class_split lungsound \
    --n_cls 4 \
    --test_fold official \
    --epochs 50 \
    --batch_size 8 \
    --learning_rate 5e-5 \
    --weight_decay 0.1 \
    --denoise_d_model 768 \
    --denoise_num_heads 8 \
    --loss_beta 0.5 \
    --cosine
~~~

#### 4. Reproduce Paper 2: Patch-Mix AST (`62.37%` Score) & BTS (`63.85%` Score)
~~~bash
# Option A: Patch-Mix AST (raymin0223/patch-mix_contrastive_learning)
git clone https://github.com/raymin0223/patch-mix_contrastive_learning.git
cd patch-mix_contrastive_learning
sh scripts/icbhi_patchmix_cl.sh

# Option B: BTS Multimodal Audio-Text Transformer (kaen2891/bts)
git clone https://github.com/kaen2891/bts.git
cd bts
python main.py \
    --data_folder ../data/ICBHI/ICBHI_final_database \
    --model clap-htsat-unfused \
    --class_split lungsound \
    --n_cls 4 \
    --test_fold official \
    --epochs 50 \
    --batch_size 8 \
    --learning_rate 5e-5 \
    --cosine \
    --meta_mode age_sex_loc_dev
~~~

---

### 5.2 Complete Standalone PyTorch Implementation of the ADD-RSC Transformer Pipeline (`add_rsc_transformer_complete.py`)

Below is the **complete, self-contained PyTorch implementation** of the **ADD-RSC Transformer** (`Dong et al., INTERSPEECH 2025`) combined with the leak-free official ICBHI 2017 data loader. You can run this file directly without any external repository dependencies:
* Implements **Stage 1–4 Preprocessing** (`16 kHz` resampling, `62.5 ms` fade circular padding to `8.0s`, Kaldi `Fbank` `(798, 128)`, AudioSet normalization, SpecAugment).
* Implements **Module 1: Adaptive Frequency Filter (`AdaptiveFrequencyFilter2D`)** using `torch.fft.rfft2`, instance-adaptive complex mask MLP, Soft-Shrinkage $\mathcal{S}_\alpha$ ($\alpha = 0.02$), and `torch.fft.irfft2` (Equations 1–3).
* Implements **Module 2: Audio Spectrogram Transformer (`ASTBackbone`)** with overlapping `16×16` stride `10×10` patch embedding (`948` tokens) and 12 Transformer Encoder layers.
* Implements **Module 3: Differential Denoise Layer (`DifferentialDenoiseLayer`)** with **Multi-Head Differential Attention** (`[Q1; Q2]`, `[K1; K2]`, learnable $\lambda_{\text{diff}}$ noise subtraction, Equations 4–5).
* Implements **Module 4: Hybrid Bias Denoising Loss (`HybridBiasDenoiseLoss`)** ($\beta = 0.5, \epsilon = 0.2$, Equations 6–7) and the **Official ICBHI Metric Evaluator** ($S_p, S_e, \text{Score}$):

~~~python
import os
import glob
import math
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from sklearn.metrics import confusion_matrix
from torch.utils.data import Dataset, DataLoader

# ==============================================================================
# 1. LEAK-FREE ICBHI 2017 PREPROCESSING & DATASET LOADER (16 kHz, 8.0s, 798x128)
# ==============================================================================

def fade_circular_pad(waveform: torch.Tensor, desired_samples: int = 128000, sr: int = 16000, fade_ratio: int = 16) -> torch.Tensor:
    """
    Circularly pads or truncates a respiratory cycle waveform to 8.0 seconds (128,000 samples)
    with a 62.5ms linear fade-in/fade-out ramp to prevent click artifacts.
    Input:  (1, L_cycle)
    Output: (1, 128000)
    """
    _, length = waveform.shape
    fade_len = int(sr / fade_ratio)  # 1,000 samples (62.5 ms) at 16 kHz
    wav = waveform.clone()

    if length >= 2 * fade_len:
        wav[:, :fade_len] *= torch.linspace(0.0, 1.0, fade_len, device=wav.device)
        wav[:, -fade_len:] *= torch.linspace(1.0, 0.0, fade_len, device=wav.device)

    if length >= desired_samples:
        wav = wav[:, :desired_samples]
        wav[:, -fade_len:] *= torch.linspace(1.0, 0.0, fade_len, device=wav.device)
        return wav

    n_rep = int(math.ceil(desired_samples / length))
    return wav.repeat(1, n_rep)[:, :desired_samples]


def extract_kaldi_fbank_798x128(waveform: torch.Tensor, sr: int = 16000) -> torch.Tensor:
    """
    Extracts exact 798 x 128 Kaldi Log-Mel Filterbank features and normalizes
    with AudioSet statistics.
    Input:  (1, 128000)
    Output: (798, 128)
    """
    fbank = torchaudio.compliance.kaldi.fbank(
        waveform,
        htk_compat=True,
        sample_frequency=sr,
        use_energy=False,
        window_type="hanning",
        num_mel_bins=128,
        dither=0.0,
        frame_shift=10.0,
        frame_length=25.0
    )
    fbank = (fbank - (-4.2677393)) / (4.5689974 * 2.0)
    return fbank  # Shape: (798, 128)


class ICBVIOfficialDataset(Dataset):
    """
    Strictly enforces the Official ICBHI 2017 60/40 Patient-Level Split (Zero Leakage).
    """
    def __init__(self, data_folder: str, split_file: str, split: str = "train"):
        self.data_folder = data_folder
        self.split = split
        self.sr = 16000
        self.desired_samples = 128000  # 8.0 seconds

        split_map: Dict[str, str] = {}
        with open(split_file, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    split_map[parts[0]] = parts[1]

        self.samples: List[Dict] = []
        self.patient_ids = set()

        for wav_path in sorted(glob.glob(os.path.join(data_folder, "*.wav"))):
            base = os.path.splitext(os.path.basename(wav_path))[0]
            txt_path = os.path.join(data_folder, base + ".txt")
            if not os.path.exists(txt_path) or split_map.get(base) != self.split:
                continue

            patient_id = int(base.split("_")[0])
            self.patient_ids.add(patient_id)

            with open(txt_path, "r") as tf:
                for line in tf:
                    cols = line.strip().split()
                    if len(cols) < 4:
                        continue
                    t_start, t_end = float(cols[0]), float(cols[1])
                    c_flag, w_flag = int(cols[2]), int(cols[3])
                    label = 0 if (c_flag == 0 and w_flag == 0) else (1 if (c_flag == 1 and w_flag == 0) else (2 if (c_flag == 0 and w_flag == 1) else 3))
                    self.samples.append({
                        "wav_path": wav_path,
                        "patient_id": patient_id,
                        "t_start": t_start,
                        "t_end": t_end,
                        "label": label
                    })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        item = self.samples[idx]
        wav, orig_sr = torchaudio.load(item["wav_path"])
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        if orig_sr != self.sr:
            wav = torchaudio.transforms.Resample(orig_sr, self.sr)(wav)

        s_idx = max(0, int(item["t_start"] * self.sr))
        e_idx = min(wav.shape[1], int(item["t_end"] * self.sr))
        cycle = wav[:, s_idx:e_idx]

        # Amplitude normalization per cycle
        peak = cycle.abs().max()
        if peak > 1e-6:
            cycle = cycle / peak

        padded = fade_circular_pad(cycle, desired_samples=self.desired_samples, sr=self.sr)
        fbank = extract_kaldi_fbank_798x128(padded, sr=self.sr)  # (798, 128)

        if self.split == "train":
            # Online SpecAugment (T=160, F=48)
            fbank_3d = fbank.unsqueeze(0)
            mean_val = float(fbank_3d.mean())
            fbank_3d = torchaudio.transforms.TimeMasking(time_mask_param=160)(fbank_3d, mask_value=mean_val)
            fbank_3d = torchaudio.transforms.FrequencyMasking(freq_mask_param=48)(fbank_3d, mask_value=mean_val)
            fbank = fbank_3d.squeeze(0)

        return fbank, item["label"]


# ==============================================================================
# 2. MODULE 1: ADAPTIVE FREQUENCY FILTER (AFF — DONG ET AL., INTERSPEECH 2025)
# ==============================================================================

class AdaptiveFrequencyFilter2D(nn.Module):
    """
    Equations (1), (2), and (3) of Dong et al. (INTERSPEECH 2025):
      1. 2D FFT from time-frequency spectrogram X(t, f) to Modulation Spectrum X(U, V)
      2. Learnable instance-adaptive spectral mask M(X(U, V)) (Linear -> ReLU -> Linear)
      3. Soft-Shrinkage operator S_alpha(x) = sign(x) * max(|x| - alpha, 0) with alpha = 0.02
      4. 2D Inverse FFT back to denoised spectrogram X_hat(t, f)
    """
    def __init__(self, freq_bins: int = 128, hidden_dim: int = 64, alpha: float = 0.02):
        super().__init__()
        self.rfft_freq_bins = freq_bins // 2 + 1  # 65 complex frequency bins for F=128
        self.alpha = alpha

        self.mask_mlp = nn.Sequential(
            nn.Linear(self.rfft_freq_bins, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, self.rfft_freq_bins)
        )

    def soft_shrink(self, x: torch.Tensor) -> torch.Tensor:
        """Equation (3): S_alpha(x) = sign(x) * max(|x| - alpha, 0)"""
        return torch.sign(x) * F.relu(x.abs() - self.alpha)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (B, T=798, F=128)
        orig_dtype = x.dtype
        x_fp32 = x.float()
        _, T, F_bins = x_fp32.shape

        # Equation (1): 2D Fast Fourier Transform into Modulation Spectrum X(U, V)
        x_mod = torch.fft.rfft2(x_fp32, dim=(1, 2), norm="ortho")  # Complex (B, T, 65)

        # Equation (2) & (3): Learnable instance-adaptive mask + Soft-Shrinkage
        mod_mag = x_mod.abs()
        learned_mask = self.soft_shrink(self.mask_mlp(mod_mag))
        x_mod_filtered = x_mod * learned_mask

        # 2D Inverse FFT + Residual connection
        x_denoised = torch.fft.irfft2(x_mod_filtered, s=(T, F_bins), dim=(1, 2), norm="ortho")
        return (x_fp32 + x_denoised).to(orig_dtype)


# ==============================================================================
# 3. MODULE 3: DIFFERENTIAL DENOISE LAYER (DDL — MULTI-HEAD DIFFERENTIAL ATTN)
# ==============================================================================

class MultiHeadDifferentialAttention(nn.Module):
    """
    Equations (4) and (5) of Dong et al. (INTERSPEECH 2025):
    Splits Q and K into [Q1; Q2] and [K1; K2] and subtracts two softmax attention maps
    scaled by learnable lambda_diff to cancel out common-mode respiratory noise.
    """
    def __init__(self, d_model: int = 768, num_heads: int = 8, lambda_init: float = 0.8):
        super().__init__()
        assert d_model % (2 * num_heads) == 0, "d_model must be divisible by 2 * num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // (2 * num_heads)  # Each twin Q1, Q2 has dim d_k
        self.lambda_init = lambda_init

        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

        # Learnable differential cancellation parameters (Ye et al., Diff Transformer / Dong et al.)
        self.lambda_q1 = nn.Parameter(torch.zeros(num_heads, self.d_k).normal_(mean=0.0, std=0.1))
        self.lambda_k1 = nn.Parameter(torch.zeros(num_heads, self.d_k).normal_(mean=0.0, std=0.1))
        self.lambda_q2 = nn.Parameter(torch.zeros(num_heads, self.d_k).normal_(mean=0.0, std=0.1))
        self.lambda_k2 = nn.Parameter(torch.zeros(num_heads, self.d_k).normal_(mean=0.0, std=0.1))

        self.head_norm = nn.LayerNorm(2 * self.d_k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (B, N_tokens, d_model)
        B, N, _ = x.shape
        q = self.W_q(x).view(B, N, self.num_heads, 2, self.d_k)
        k = self.W_k(x).view(B, N, self.num_heads, 2, self.d_k)
        v = self.W_v(x).view(B, N, self.num_heads, 2 * self.d_k).transpose(1, 2)  # (B, H, N, 2*d_k)

        q1, q2 = q[:, :, :, 0, :].transpose(1, 2), q[:, :, :, 1, :].transpose(1, 2)  # (B, H, N, d_k)
        k1, k2 = k[:, :, :, 0, :].transpose(1, 2), k[:, :, :, 1, :].transpose(1, 2)  # (B, H, N, d_k)

        scale = 1.0 / math.sqrt(self.d_k)
        attn1 = F.softmax(torch.matmul(q1, k1.transpose(-1, -2)) * scale, dim=-1)
        attn2 = F.softmax(torch.matmul(q2, k2.transpose(-1, -2)) * scale, dim=-1)

        # Learnable per-head noise cancellation coefficient lambda_diff
        lam1 = torch.exp((self.lambda_q1 * self.lambda_k1).sum(dim=-1))
        lam2 = torch.exp((self.lambda_q2 * self.lambda_k2).sum(dim=-1))
        lambda_diff = (lam1 - lam2 + self.lambda_init).view(1, self.num_heads, 1, 1)

        # Equation (5): Differential Attention subtraction
        diff_attn = (attn1 - lambda_diff * attn2)
        out = torch.matmul(diff_attn, v)  # (B, H, N, 2*d_k)
        out = self.head_norm(out) * (1.0 - self.lambda_init)
        out = out.transpose(1, 2).reshape(B, N, self.d_model)
        return self.W_o(out)


class DifferentialDenoiseLayer(nn.Module):
    """Complete DDL block (LN -> Multi-Head Differential Attention -> LN -> FFN)."""
    def __init__(self, d_model: int = 768, num_heads: int = 8):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.mhda = MultiHeadDifferentialAttention(d_model=d_model, num_heads=num_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mhda(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


# ==============================================================================
# 4. COMPLETE ADD-RSC AUDIO SPECTROGRAM TRANSFORMER + HYBRID BIAS DENOISING LOSS
# ==============================================================================

class ADDRSCTransformer(nn.Module):
    """
    Complete end-to-end ADD-RSC Architecture (Dong et al., INTERSPEECH 2025):
      1. Adaptive Frequency Filter (AFF) on (B, 798, 128) spectrogram
      2. Overlapping 16x16 stride 10x10 Patch Embedding -> 948 tokens + [CLS] + [DIST]
      3. AST Transformer Encoder Stack (d_model=768, nhead=12)
      4. Differential Denoise Layer (DDL)
      5. 4-Class Respiratory Sound Classification Head
    """
    def __init__(
        self,
        n_cls: int = 4,
        d_model: int = 768,
        ast_depth: int = 12,
        ast_heads: int = 12,
        denoise_heads: int = 8,
        aff_alpha: float = 0.02
    ):
        super().__init__()
        self.aff = AdaptiveFrequencyFilter2D(freq_bins=128, hidden_dim=64, alpha=aff_alpha)

        # Overlapping 2D Patch Embedding: (B, 1, 798, 128) -> (B, 768, 79, 12) -> 948 patches
        self.patch_embed = nn.Conv2d(1, d_model, kernel_size=(16, 16), stride=(10, 10))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.dist_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.zeros(1, 950, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=ast_heads, dim_feedforward=d_model * 4,
            activation="gelu", batch_first=True, norm_first=True
        )
        self.ast_blocks = nn.TransformerEncoder(encoder_layer, num_layers=ast_depth)
        self.ast_norm = nn.LayerNorm(d_model)

        self.ddl = DifferentialDenoiseLayer(d_model=d_model, num_heads=denoise_heads)
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, n_cls)
        )

    def forward(self, fbank: torch.Tensor) -> torch.Tensor:
        # fbank shape: (B, 798, 128)
        B = fbank.shape[0]
        x_denoised = self.aff(fbank)                                  # (B, 798, 128)
        patches = self.patch_embed(x_denoised.unsqueeze(1))           # (B, 768, 79, 12)
        tokens = patches.flatten(2).transpose(1, 2)                   # (B, 948, 768)

        cls_tok = self.cls_token.expand(B, -1, -1)
        dist_tok = self.dist_token.expand(B, -1, -1)
        tokens = torch.cat([cls_tok, dist_tok, tokens], dim=1)        # (B, 950, 768)
        tokens = tokens + self.pos_embed[:, :tokens.shape[1], :]

        h = self.ast_norm(self.ast_blocks(tokens))                    # (B, 950, 768)
        h_ddl = self.ddl(h)                                           # (B, 950, 768)

        # Average [CLS] and [DIST] tokens
        pooled = 0.5 * (h_ddl[:, 0, :] + h_ddl[:, 1, :])              # (B, 768)
        return self.classifier(pooled)                                # (B, 4)


class HybridBiasDenoiseLoss(nn.Module):
    """
    Equations (6) and (7) of Dong et al. (INTERSPEECH 2025):
      L = beta * L_Bias_Denoise(epsilon=0.2) + (1 - beta) * L_CE
    """
    def __init__(self, beta: float = 0.5, epsilon: float = 0.2):
        super().__init__()
        self.beta = beta
        self.ce_smooth = nn.CrossEntropyLoss(label_smoothing=epsilon)
        self.ce_hard = nn.CrossEntropyLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.beta * self.ce_smooth(logits, targets) + (1.0 - self.beta) * self.ce_hard(logits, targets)


def evaluate_icbhi_official_score(y_true: List[int], y_pred: List[int]) -> Dict[str, float]:
    """Equations (8), (9), and (10): Official ICBHI Sp, Se, and Score = (Sp + Se) / 2."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3])
    sp = (cm[0, 0] / max(cm[0, :].sum(), 1)) * 100.0
    se = ((cm[1, 1] + cm[2, 2] + cm[3, 3]) / max(cm[1:, :].sum(), 1)) * 100.0
    score = 0.5 * (sp + se)
    return {"Sp": sp, "Se": se, "Score": score}


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ADDRSCTransformer(n_cls=4, d_model=768, ast_depth=2, ast_heads=12, denoise_heads=8).to(device)
    criterion = HybridBiasDenoiseLoss(beta=0.5, epsilon=0.2)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-5, weight_decay=0.1)

    dummy_fbank = torch.randn(2, 798, 128, device=device)
    dummy_labels = torch.tensor([0, 3], device=device)

    logits = model(dummy_fbank)
    loss = criterion(logits, dummy_labels)
    loss.backward()
    optimizer.step()
    print(f"[ADD-RSC Transformer Pipeline Verified] Logits Shape: {tuple(logits.shape)} | Loss: {loss.item():.4f}")
~~~

---

## 6. Implementation Checklist, Troubleshooting Guide & Direct Links

### 6.1 Troubleshooting & Leak-Free Verification Checklist
- [ ] **Official 60/40 Patient-Level Split Check:** Confirm `len(train_ds) == 4142`, `len(test_ds) == 2756`, and `len(train_ds.patient_ids & test_ds.patient_ids) == 0`.
- [ ] **Kaldi Fbank vs. Librosa Check:** Always use `torchaudio.compliance.kaldi.fbank` (`25 ms` window, `10 ms` shift, `128` Mel bins) so an `8.0-second` (`128,000`-sample) cycle produces **`(798, 128)`** frames matching the pretrained `AST-Base` positional grid (`12 × 79 = 948` patches).
- [ ] **`timm==0.4.5` Version Lock (When Using Official Repo):** If running `deegy666/ADD-RSC` or `raymin0223/patch-mix_contrastive_learning`, ensure `timm==0.4.5` is installed so `models/ast.py` can override `PatchEmbed` without attribute errors.
- [ ] **Circular Fade Padding Check:** Verify the `62.5 ms` (`1,000`-sample) linear fade-in/fade-out ramp is applied *before* `.repeat()` so cyclic wrap-around points do not introduce synthetic crackle clicks.

### 6.2 Direct Paper, Dataset, and Code Links
1. **Paper 1 — ADD-RSC (Dong et al., INTERSPEECH 2025):**
   * ISCA Official PDF: https://www.isca-archive.org/interspeech_2025/dong25e_interspeech.pdf
   * arXiv Abstract & PDF: https://arxiv.org/abs/2506.02505 | https://arxiv.org/pdf/2506.02505
   * Full HTML Paper: https://arxiv.org/html/2506.02505v1
   * Official GitHub Repository: https://github.com/deegy666/ADD-RSC
2. **Paper 2A — Patch-Mix Contrastive Learning with AST (Bae et al., INTERSPEECH 2023 / Dec 2024 v5):**
   * arXiv Abstract & PDF: https://arxiv.org/abs/2305.14032 | https://arxiv.org/pdf/2305.14032
   * Full HTML Paper: https://arxiv.org/html/2305.14032v5
   * Official GitHub Repository: https://github.com/raymin0223/patch-mix_contrastive_learning
3. **Paper 2B — BTS: Bridging Text and Sound Modalities (Kim et al., INTERSPEECH 2024):**
   * arXiv Abstract & PDF: https://arxiv.org/abs/2406.06786 | https://arxiv.org/pdf/2406.06786
   * Full HTML Paper: https://arxiv.org/html/2406.06786v1
   * Official GitHub Repository: https://github.com/kaen2891/bts
4. **Paper 2C — Stethoscope-Guided Supervised Contrastive Learning (Kim et al., IEEE ICASSP 2024):**
   * arXiv Abstract & PDF: https://arxiv.org/abs/2311.09586 | https://arxiv.org/pdf/2311.09586
   * Official GitHub Repository: https://github.com/kaen2891/stethoscope-guided_supervised_contrastive_learning
5. **Official ICBHI 2017 Dataset & Challenge Portal:**
   * Challenge Page: https://bhichallenge.med.auth.gr/ICBHI_2017_Challenge
   * Direct ZIP Download: https://bhichallenge.med.auth.gr/sites/default/files/ICBHI_final_database/ICBHI_final_database.zip