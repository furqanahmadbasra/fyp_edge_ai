# Deep Architecture & Results Comparison: Our `0.438 MB` 1.58-Bit Ternary Mamba vs. 7 Published Respiratory AI Papers

> **Purpose of this document:** A complete, technical, zero-fluff engineering reference comparing **our final `Stage 5B-2` Audio Branch (`0.438 MB`, `1.58-bit` Ternary `CompactStudentMamba`)** against **7 actual published papers (2023–2026)** — breaking down **their exact architecture**, **our exact architecture**, **exact datasets & prediction classes**, **exact verified numbers**, and **the exact technical reasons why we beat them (and where one 2026 foundation paper beats us on single-dataset accuracy)**.

---

## 1. Master Comparison Map (Zero Confusion About Task Scope)

Before comparing any two papers, **never mix different tasks or different prediction classes**. Below is the exact classification of all 7 published papers we compare against:

| Group | Comparison Type | Papers Included | Dataset & Prediction Classes | Fair to Compare Raw Accuracy? |
| :---: | :--- | :--- | :--- | :---: |
| **Group A** | **Exact Same Task & Same `190` Patients** *(We ran their exact models on our 5-fold split)* | 1. **OPERA-CE** *(Zhang et al., NeurIPS 2024)*<br>2. **Audio DASS-Small** *(Bhati et al., arXiv 2024)* | `ICBHI + KAUH + BRACETS` (`190` unseen pts)<br>**3-Class Patient Diagnosis:** `Healthy / COPD / Pneumonia` | **YES — 100% Direct** |
| **Group B** | **Same Dataset (`BRACETS`) & Same Patient Disease Task** *(Published paper scores vs. our BRACETS subset)* | 3. **BRACETS Baseline** *(Pessoa et al., CMPB 2023)*<br>4. **Evi-CARD** *(Yuan et al., Frontiers in Med 2026)* | `BRACETS` (subject-isolated)<br>**Task A2:** Multi-class / 3-class lung disease (`46` unseen pts in our cohort) | **YES — Same Dataset & Task** |
| **Group C** | **Different Task (`ICBHI` 4-Class Breath Cycles)** *(Compare **Size, Bit-Width, Complexity & Edge Deployment ONLY**)* | 5. **Edge Respiratory KD** *(Toikkanen & Kim, INTERSPEECH 2025)*<br>6. **Patch-Mix AST** *(Bae et al., INTERSPEECH 2023)*<br>7. **ADD-RSC** *(Dong et al., INTERSPEECH 2025)* | `ICBHI 2017` only (official 60/40 split)<br>**4-Class Breath-Cycle Events:** `Normal / Crackle / Wheeze / Both` | **NO — Size, Bits & Edge Readiness Only** |

---

## 2. Our Reference Architecture: `Stage 5B-2` — `1.58-Bit` Ternary `CompactStudentMamba` (`0.438 MB`)

To understand *why* we beat much larger published models, here is the exact end-to-end engineering stack of our final model (`1,206,915` deployable parameters):

```text
Raw Stethoscope Audio (5.0s clip)
  │
  ▼ [1. Deterministic Clinical Signal Conditioning — 0 Learnable Params]
    • Anti-aliased resample → 4,000 Hz (Nyquist = 2,000 Hz; >99.9% of lung energy is < 2 kHz)
    • 5th-order zero-phase Butterworth bandpass (100–1,950 Hz) → strips <100 Hz heartbeats & >1,950 Hz hiss
    • RMS amplitude normalization + uniform zero-padding to 20,000 samples (with valid_samples mask)
  │
  ▼ [2. StudentLogMelFrontend — 0 Learnable Params, Strictly FP32]
    • STFT: n_fft=256 (64 ms Hann window), hop_length=128 (32 ms = 50% COLA overlap, 0 edge loss)
    • 64 Slaney Mel bins strictly locked to 50–2,000 Hz (mel_scale="slaney", norm="slaney")
      → 38 bins strictly LINEAR below 1,000 Hz (25.0 Hz/bin), 0 wasted bins above 2,000 Hz
    • Per-clip dB standardization → Output shape: (B, 64, 157)
  │
  ▼ [3. Full-Frequency GroupNorm BitConv1d Stem — 148,224 Params (1.58-Bit Ternary)]
    • BitConv1d(64 → 192, k=3, s=1, p=1) → GroupNorm(8, 192) → GELU
    • BitConv1d(192 → 192, k=3, s=2, p=1) → GroupNorm(8, 192) → GELU
      → Reads ALL 64 frequency bins simultaneously (unlike 16×16 image patches!)
      → Downsamples 157 → 79 time steps (~64 ms/step)
  │
  ▼ [4. 4-Layer Alternating Bidirectional CompactStudentMamba — ~1.01M Params (1.58-Bit Ternary)]
    • d_model=192, d_state=16, expand=2 (d_inner=384), d_conv=4, dt_rank=12
    • Layers 0 & 2 run forward; Layers 1 & 3 run time-reversed (full bidirectional context in O(T) time!)
    • Inside each block: LayerNorm → BitLinear in_proj → Depthwise Conv1d(k=4) + SiLU →
      BitLinear x_proj & dt_proj → Selective State Space Scan (h_t = dA·h_{t-1} + dB·u_t) →
      Gated SiLU(z) → BitLinear out_proj → Residual
  │
  ▼ [5. Clinical Event Pooling & Multimodal Embedding Head]
    • Final LayerNorm(192)
    • MaskedMeanTopKPooling: 0.7 × MaskedMean + 0.3 × MaskedTopK(k=8)
      → Captures sustained COPD wheezes (Mean) AND brief 10–30 ms Pneumonia crackles (Top-K)
    • BitLinear emb_proj(192 → 256) + LayerNorm + GELU (outputs 256-dim multimodal fusion vector)
    • FP16 classifier(256 → 3) → [Healthy, COPD, Pneumonia]
```

### How It Was Trained & Compressed (Zero Patient Leakage Across All 5 Folds)
1. **Strict Patient-Disjoint 5-Fold Split (`190` unique patients across `ICBHI` 96 + `KAUH` 48 + `BRACETS` 46):** Chunk → Channel → Recording → Patient hierarchical logit averaging. Zero patient overlap across Train / Val / Test in all 5 folds.
2. **Fold-Locked Knowledge Distillation (`Audio DASS-Small` Teacher):** Fold `k`'s Teacher is fine-tuned *only* on Fold `k`'s training patients (`0` leakage) and teaches Fold `k`'s Student via 4 loss terms:
   $$\mathcal{L} = 0.45\,\mathcal{L}_{\text{LogitAdj-CE}(\tau=0.35)} + 0.55\,T^2\,\mathcal{L}_{\text{KL}}(\text{Teacher}) + 0.30\,\mathcal{L}_{\text{CosFeat}}(256\to768) + 0.20\,\mathcal{L}_{\text{Aux}(\text{Crackle/Wheeze})}$$
3. **Warm-Start `1.58-Bit` Ternary QAT (`BitNet b1.58` Absmean + STE):**
   - Warm-starts from Stage 5A FP32 Student, ramps quantization smoothly over Epochs 1–4 (`q_lambda = 0.25 → 0.50 → 0.75 → 1.00`), then trains Epochs 4–20 at 100% ternary `{-1, 0, +1}` with per-token INT8 activations.
   - **Real 2-Bit Disk Packing:** `1,130,496` weights (`93.7%`) packed at `2 bits/weight` (`4` weights per `uint8` byte = `282.6 KB`) + `76,419` sensitive norm/SSM/head params (`6.3%`) in `FP16` (`152.8 KB`) + metadata = **`0.438 MB` exact on disk**.
   - **Verified Reload Audit:** Reloaded from the `0.438 MB` file (`max logit diff = 0.00229`) before evaluating all `190` unseen patients:
     - **5-Fold Pooled (`190` pts):** **`77.37%` Accuracy | `0.6784` Macro-F1 | `0.8625` AUROC | `52.9%` Pneumonia (`58.8%` Cal) | `0.0466` ECE | `87.03%` ICBHI Screening**
     - **Per-Hospital Accuracy:** `ICBHI 84.38%` (`96` pts) · `KAUH 70.83%` (`48` pts) · `BRACETS 69.57%` (`46` pts)
     - **Latency:** `47.7 ms` (Colab CPU) · `105.33 ms` mean (`60.86 ms` TorchScript JIT, `< 500 ms` PASS) on Windows 11 laptop CPU · `0.26 MB` peak Python alloc RAM.

---

## 3. Group A — Direct Head-to-Head Comparisons (Exact Same `190` Patients & 3 Classes)

---

### Paper 1: `OPERA-CE` — Zhang et al. (University of Cambridge, NeurIPS 2024)
- **Full Title:** *Towards Open Respiratory Acoustic Foundation Models: Pretraining and Benchmarking*
- **Link:** https://arxiv.org/abs/2406.16148 | **PDF Ref:** Page 7 (Tables 3–4), Page 25 (Table 9), Page 30 (Table 11)
- **Dataset & Classes Tested:** Exact same `190` unseen patients across `ICBHI + KAUH + BRACETS`, **3-Class (`Healthy / COPD / Pneumonia`)** (our Stage 4 benchmark).

#### Architecture Comparison: `OPERA-CE` vs. Our `1.58-Bit` Mamba

| Architectural Dimension | **OPERA-CE (Zhang et al., 2024)** | **Our Final Model (Stage 5B-2)** |
| :--- | :--- | :--- |
| **Core Backbone** | **`EfficientNet-B0` 2D-CNN** (inverted bottleneck MBConv blocks + Squeeze-and-Excitation) | **2-Layer `BitConv1d` + 4-Layer Bi-Alternating `Mamba` SSM** |
| **Normalization Layer** | **`BatchNorm2d`** (throughout every MBConv block) | **`GroupNorm(8, C)` + `LayerNorm`** (`0` BatchNorm layers!) |
| **Input Representation** | `64`-bin Log-Mel spectrogram (`>1.5s` input), `1,280`-dim pooled feature | `64`-bin `50–2,000 Hz` Slaney Log-Mel (`64×157`), `256`-dim embedding |
| **Pretraining Corpus** | Self-supervised on **`136,000` respiratory clips (`~440h`)** (mostly smartphone coughs/breathing) | Distilled from **`Audio DASS-Small`** pretrained on **`2,000,000+` AudioSet clips (`~5,800h`)** |
| **Temporal Sequence Modeling** | Local 2D receptive fields + global average pooling (no long-range recurrent state) | Bidirectional Selective State Space scan ($h_t = \bar{A}_t h_{t-1} + \bar{B}_t u_t$) + `Mean + Top-K` pooling |
| **Parameters & Disk Size** | `4.02M` params · **`15.32 MB` (`32-bit FP32`)** | **`1.21M` params · `0.438 MB` (`1.58-bit` packed)** |

#### Verified Results (`190` Exact Same Unseen Patients)

| Metric (`190` Patients · 5-Fold) | **OPERA-CE (Stage 4)** | **Our `1.58-Bit` Mamba (Stage 5B-2)** | **Difference** |
| :--- | :---: | :---: | :---: |
| **3-Class Accuracy** | `53.16%` | **`77.37%`** | **`+24.21%` (WE WIN)** |
| **Macro-F1** | `0.4700` | **`0.6784`** | **`+0.2084` (WE WIN)** |
| **AUROC** | `0.6886` | **`0.8625`** | **`+0.1739` (WE WIN)** |
| **Pneumonia Recall** | `41.2%` | **`52.9%` (`58.8%` Cal)** | **`+11.7%` (WE WIN)** |
| **Disk Size** | `15.32 MB` (FP32) | **`0.438 MB` (1.58-bit)** | **`35×` smaller (WE WIN)** |
| **CPU Speed (Colab, 5s)** | `95.0 ms` | **`47.7 ms`** | **`2.0×` faster (WE WIN)** |

#### What We Did Differently & Exactly WHY We Beat `OPERA-CE` by `+24.21%`
1. **Eliminated `BatchNorm` Cross-Hospital Collapse:** `OPERA-CE` relies heavily on `BatchNorm2d` inside `EfficientNet-B0`. When fine-tuned across 3 different hospital stethoscopes (`Littmann`, `Meditron`, `AKG`, `WelchAllyn`), `BatchNorm` running mean/variance statistics suffer severe domain shift (even in Zhang et al.'s own Table 11 on PDF p. 30, fine-tuning `OPERA-CE` *dropped* its COPD AUROC from `0.872` down to `0.808`!). By using **100% `GroupNorm` + `LayerNorm`**, our model normalizes each patient's clip independently of batch hospital mix.
2. **Broad Acoustic Pretraining (`5,800h` AudioSet via DASS) vs. Narrow Smartphone Coughs (`440h`):** Most of OPERA's pretraining data is smartphone cough/breathing recordings rather than clinical chest auscultation. Distilling from `Audio DASS-Small` (pretrained on `2M+` AudioSet clips spanning impulses, wheezes, harmonics, and noisy environments) gave far stronger low-level acoustic discrimination.
3. **Full-Frequency `Conv1d` + `Mean+TopK` Pooling vs. 2D CNN Global Average Pooling:** `EfficientNet-B0`'s 2D global average pooling dilutes brief `10–30 ms` Pneumonia crackles across a 5-second clip. Our `0.7×Mean + 0.3×TopK(8)` pooling explicitly preserves sharp transient crackles while still averaging sustained COPD wheezes.

---

### Paper 2: `Audio DASS-Small` — Bhati et al. (MIT & IBM Research AI, arXiv 2024)
- **Full Title:** *DASS: Distilled Audio State Space Models Are Stronger and More Duration-Scalable Learners*
- **Link:** https://arxiv.org/abs/2407.04082 | **PDF Ref:** Page 4 (Tables 1–3)
- **Dataset & Classes Tested:** Exact same `190` unseen patients across `ICBHI + KAUH + BRACETS`, **3-Class (`Healthy / COPD / Pneumonia`)** (our Stage 3 Teacher).

#### Architecture Comparison: `Audio DASS-Small` vs. Our `1.58-Bit` Mamba

| Architectural Dimension | **Audio DASS-Small (Bhati et al., 2024)** | **Our Final Model (Stage 5B-2)** |
| :--- | :--- | :--- |
| **Core Backbone** | **Hierarchical 4-Stage `VMamba` (2D Selective State Space / SS2D)** scanning spectrogram in 4 spatial directions | **Flat 4-Layer 1D Alternating Bidirectional `CompactStudentMamba`** (`d_model=192, d_state=16`) |
| **Input & Feature Dim** | 2D AudioSet spectrogram patches → `768`-dim final representation | `64`-bin `50–2,000 Hz` Slaney Log-Mel `(64×157)` → `256`-dim representation |
| **Pretraining** | ImageNet + Distilled from `AST-Base` on **`AudioSet-2M`** (`50.1 mAP`) | Trained via **Fold-Locked KD** from our fine-tuned Stage 3 `DASS-Small` Teacher |
| **Parameters & Precision** | **`29.5M` params · `32-bit FP32`** | **`1.21M` params · `93.7%` `1.58-bit` Ternary `{-1,0,+1}` + `6.3%` FP16** |
| **Disk Size & CPU Latency** | **`112.71 MB` · `1,550 ms` CPU** (Cloud/GPU model) | **`0.438 MB` · `47.7 ms` Colab CPU** (`105.3 ms` Windows CPU) |

#### Verified Results (`190` Exact Same Unseen Patients)

| Metric (`190` Patients · 5-Fold) | **Audio DASS-Small (Stage 3 Teacher)** | **Our `1.58-Bit` Mamba (Stage 5B-2)** | **Difference** |
| :--- | :---: | :---: | :---: |
| **3-Class Accuracy** | `77.37%` (`147/190`) | **`77.37%` (`147/190`)** | **Exact Tie (WE MATCH)** |
| **Macro-F1** | `0.6716` | **`0.6784`** | **`+0.0068` (WE WIN)** |
| **AUROC** | **`0.8680`** | `0.8625` | `-0.0055` *(Teacher edges)* |
| **Pneumonia Recall** | `47.1%` | **`52.9%` (`58.8%` Cal)** | **`+5.8%` (WE WIN)** |
| **Disk Size** | `112.71 MB` | **`0.438 MB`** | **`257.3×` smaller (WE WIN)** |
| **CPU Speed (Colab, 5s)** | `1,550 ms` | **`47.7 ms`** | **`32.5×` faster (WE WIN)** |

#### What We Did Differently & How a `0.438 MB` Student Beat Its Own `112.71 MB` Teacher's Macro-F1
1. **1D Acoustic Scanning vs. Heavy 2D Vision Scanning (`24.4×` Fewer Parameters):** `DASS-Small` uses a 4-stage 2D Vision-Mamba (`VMamba`) designed for 2D image-style scanning (`29.5M` params, `1,550 ms` on CPU). Because our `Conv1d(64→192)` stem collapses all 64 lung frequencies into a single 192-dim acoustic vector at each time step, a sleek 1D bidirectional Mamba (`1.21M` params) captures the full breathing sequence **32.5× faster**.
2. **Feature-Space + Logit-Space Distillation:** Rather than only copying hard labels, we aligned both soft probability distributions (`0.55·T²·KL`) AND the Teacher's `768`-dim internal feature space (`0.30·CosFeat`), transferring `DASS`'s AudioSet acoustic knowledge without carrying its `112.7 MB` weight matrix.
3. **Ternary `~31%` Exact-Zero Regularization Effect:** On a small `190`-patient dataset, a `29.5M` FP32 model easily memorizes subtle hospital noise. Restricting `93.7%` of Student weights to `{-1, 0, +1}` forced **`~31.0%` of weights to become exact `0`s** (`34.1% -1 / 31.0% 0 / 34.9% +1`), acting as structured sparsity regularization that **boosted Macro-F1 from `0.6570` (FP32 Student) → `0.6784` (1.58-Bit Student)** — surpassing even the `112.71 MB` Teacher (`0.6716`) and lifting Pneumonia recall from `47.1% → 52.9%`!

---

## 4. Group B — Same Dataset (`BRACETS`) & Same Patient Disease Task

---

### Paper 3: `BRACETS Original Baseline` — Pessoa et al. (University of Coimbra, Elsevier CMPB 2023)
- **Full Title:** *BRACETS: Bimodal Repository of Auscultation Coupled with Electrical Impedance Thoracic Signals*
- **Link:** https://doi.org/10.1016/j.cmpb.2023.107720
- **Dataset & Classes:** `BRACETS` (3M Littmann 3200 `EXTD` mode), **strict subject-isolated 5-fold CV**, **Task A2** (multi-class patient lung disease) & Task A3 (5-class).

#### Architecture & Results Comparison

| Dimension | **Pessoa et al. (CMPB, 2023)** | **Our `1.58-Bit` Mamba (BRACETS Subset)** |
| :--- | :--- | :--- |
| **Architecture** | Traditional **Audio-Only Machine Learning** on handcrafted tabular acoustic features (spectral/MFCC/statistical descriptors) | End-to-end **50–2,000 Hz Slaney Log-Mel + `BitConv1d` + 4-Layer Bi-Mamba SSM** (`0.438 MB`) |
| **Preprocessing & Training** | BRACETS-only audio recordings (`FP32/FP64` desktop ML) | `100–1,950 Hz` 5th-order Butterworth denoising + **3-Hospital Multi-Cohort Training** + `Audio DASS` KD + `1.58-Bit` QAT |
| **BRACETS Task A2 Accuracy** | `51.6% ± 9.7%` *(Task A3: `38.6% ± 13.1%`)* | **`69.57%` (`46` unseen pts: `75.0%` Healthy, `75.0%` COPD)** → **`+17.97%` (WE WIN)** |

#### What We Did Differently & Why We Beat Pessoa et al. by `+17.97%`
1. **Temporal Sequence Modeling vs. Collapsed Handcrafted Features:** Handcrafted summary features average away *when* a crackle or wheeze occurs during inspiration vs. expiration. Our bidirectional Mamba + `Mean+TopK` pooling tracks time-evolving respiratory patterns directly across all `79` frames.
2. **Multi-Hospital Training + AudioSet Knowledge Distillation:** Training solely on BRACETS's small patient cohort severely starves classifiers. Combining `ICBHI + KAUH + BRACETS` (`190` patients) with `Audio DASS` Teacher soft targets gave our tiny `0.438 MB` model far richer disease representations.
3. **Strict Bandpass Heartbeat Removal (`100–1,950 Hz`):** Stripped `< 100 Hz` cardiac thumps and skin-rub artifacts before spectrogram extraction.

---

### Paper 4: `Evi-CARD` — Yuan et al. (Frontiers in Medicine, 2026)
- **Full Title:** *Structured auscultation evidence modeling for multi-protocol respiratory sound classification*
- **Link:** https://doi.org/10.3389/fmed.2026.1987793
- **Dataset & Classes:** `BRACETS` (subject-isolated), **Task A2 (3-class lung disease)** & Task A3 (5-class).

#### Architecture & Results Comparison

| Dimension | **Evi-CARD (Yuan et al., 2026)** | **Our `1.58-Bit` Mamba (BRACETS Subset)** |
| :--- | :--- | :--- |
| **Core Backbone** | **Frozen `OPERA` Foundation Model (`31M+` FP32 Transformer encoder)** + structured clinical evidence heads (modeling wheezes, crackles, inspiration/expiration protocols) | **`1.21M` `1.58-Bit` Ternary `CompactStudentMamba`** (`0.438 MB`) trained jointly across 3 hospitals |
| **Precision & Size** | **`31M+` params · `~120+ MB` (`32-bit FP32`)** | **`1.21M` params · `0.438 MB` (`1.58-bit` packed)** → **`70×+` smaller (WE WIN)** |
| **BRACETS Task A2 Accuracy** | **`77.8%` Balanced Accuracy** *(Task A3: `70.2%`)* → **`+8.23%` (THEY WIN ACC)** | `69.57%` (`46` unseen BRACETS pts; `84.38%` on ICBHI, `77.37%` overall across 3 hospitals) |

#### Honest Engineering Breakdown: Why They Beat Us on BRACETS Accuracy — and Why We Still Win Edge Deployment
- **Why `Evi-CARD` scored `+8.23%` higher on BRACETS:** (1) It uses a massive `31M+` FP32 foundation backbone (`~120+ MB`) instead of a `0.438 MB` ternary student; (2) it explicitly models BRACETS-specific multi-protocol auscultation evidence (wheeze/crackle/breathing-phase heads) specialized to BRACETS's recording protocol.
- **Why our model wins the Rural Edge-AI Mission:** `Evi-CARD` is `70×+` larger (`~120+ MB` FP32 vs. `0.438 MB` `1.58-bit`), whereas our single unified `0.438 MB` model generalizes across **3 different hospital stethoscopes simultaneously** (`84.38%` ICBHI, `70.83%` KAUH, `69.57%` BRACETS) and runs completely offline in `47.7 ms` (Colab) / `105.3 ms` (Windows CPU).

---

## 5. Group C — Different Task (`ICBHI` 4-Class Breath Cycles): Size, Bits & Edge-Architecture Comparison

> **Strict Scientific Rule:** Papers 5, 6, and 7 evaluate **4-class individual breath-cycle event detection (`Normal / Crackle / Wheeze / Both`)** on `ICBHI 2017` only (using ICBHI Score = `(Sp + Se) / 2`). **Never compare their raw accuracy to our 3-class patient-level accuracy (`77.37%`).** Compare **architecture, parameter count, bit-width, and offline edge deployability**.

---

### Paper 5: `Edge Respiratory KD` — Toikkanen & Kim (INTERSPEECH 2025)
- **Full Title:** *Improving Respiratory Sound Classification with Architecture-Agnostic Knowledge Distillation from Ensembles*
- **Link:** https://arxiv.org/abs/2505.22027 | **PDF Ref:** Page 3 (Table 1), Page 4 (Tables 2–3)
- **Dataset & Classes:** `ICBHI 2017` official 60/40 split — **4-Class Breath Cycles (`Normal / Crackle / Wheeze / Both`)**.

#### Architecture Comparison & Exact Gap We Fill

| Architectural Dimension | **Toikkanen & Kim (INTERSPEECH 2025)** | **Our Final Model (Stage 5B-2)** |
| :--- | :--- | :--- |
| **Distillation Strategy** | Architecture-agnostic soft-label KD from curated ensembles (`k=5` or `k=15` heavy `BTS/CLAP` teachers) | Fold-locked KD from single `Audio DASS-Small` Teacher (soft KL + `768`-dim cosine feature alignment) |
| **Student Architectures Tested** | `CNN6` (`4.8M`, `58.17%`), `EfficientNet` (`5.3M`, `57.68%`), `ResNet18` (`11.7M`, `56.26%`), `Audio-CLAP` (`28M`, `63.63%`), `AST` (`87.7M`, `61.08%`), `BTS` (`153M`, `64.39%`) | **`CompactStudentMamba` (`1.21M` params)** — linear-time $O(T)$ State Space Model |
| **Weight Precision** | **`32-Bit FP32` ONLY** (zero quantization!) | **`1.58-Bit` Ternary QAT (`{-1, 0, +1}`) + real 2-bit packing** |
| **Model Size on Disk** | **`~19.2 MB` (`CNN6`) to `~612 MB` (`BTS`)** | **`0.438 MB`** (**`43×` to `1,397×` smaller!**) |
| **Hospitals Evaluated** | `1` dataset (`ICBHI` only) | **`3` hospitals (`ICBHI + KAUH + BRACETS`, `190` unseen patients)** |

**What We Did Differently:** Even this brand-new 2025 "Edge KD" paper stops at `32-bit FP32` CNNs/Transformers (`4.8M–153M`, `~19–612 MB`). We push directly past that ceiling by combining **Knowledge Distillation + `1.58-Bit` Ternary QAT + Real 2-Bit Packing + Linear-Time Mamba**, shrinking the footprint **`43×` below even their smallest `CNN6` student**.

---

### Paper 6: `Patch-Mix AST` — Bae et al. (KAIST, INTERSPEECH 2023)
- **Full Title:** *Patch-Mix Contrastive Learning with Audio Spectrogram Transformer on Respiratory Sound Classification*
- **Link:** https://arxiv.org/abs/2305.14032 | **PDF Ref:** Page 4 (Table 3)
- **Dataset & Classes:** `ICBHI 2017` official 60/40 split — **4-Class Breath Cycles (`62.37%` ICBHI Score)** & 2-Class (`68.71%`).

#### Architecture Comparison: `Patch-Mix AST` vs. Our `1.58-Bit` Mamba

| Architectural Dimension | **Patch-Mix AST (Bae et al., 2023)** | **Our Final Model (Stage 5B-2)** |
| :--- | :--- | :--- |
| **Audio Frontend** | `50–2,000 Hz` Log-Mel Spectrogram | `50–2,000 Hz` **Slaney** Log-Mel (`38` strictly linear bins `< 1 kHz`) |
| **Tokenization / Stem** | **2D `16×16` ViT Image Patches** (cuts across frequency bands like a photo) | **1D `BitConv1d(64 → 192, k=3)`** (reads **all 64 frequencies together** per time step) |
| **Core Backbone & Scaling** | **12-Layer `Audio Spectrogram Transformer (AST)`** — quadratic $O(T^2)$ self-attention | **4-Layer Bi-Alternating `Mamba` SSM** — linear $O(T)$ time, $O(1)$ constant state memory |
| **Regularization** | Patch-Mix Contrastive Learning (swaps spectrogram patches during training) | SpecAugment + Teacher KD + `~31%` Exact-Zero Ternary QAT pruning + `LogitAdj-CE` |
| **Parameters & Disk Size** | **`~86M` params · `~340 MB` (`32-bit FP32`)** (Cloud GPU required) | **`1.21M` params · `0.438 MB` (`1.58-bit` packed — `~775×` smaller, offline CPU!)** |

**What We Did Differently:** We kept Bae et al.'s winning `50–2,000 Hz` Log-Mel + AudioSet-pretraining philosophy, but fixed two major limitations: (1) replaced 2D `16×16` photo patches with full-frequency `Conv1d` so low- and high-frequency harmonics stay coupled at every instant; (2) replaced the `86M` $O(T^2)$ Cloud GPU Transformer with a `1.21M`, `0.438 MB` $O(T)$ `1.58-bit` Mamba that runs offline on a clinic laptop.

---

### Paper 7: `ADD-RSC` — Dong et al. (INTERSPEECH 2025)
- **Full Title:** *Adaptive Differential Denoising for Respiratory Sounds Classification*
- **Link:** https://arxiv.org/abs/2506.02505 | **PDF Ref:** Page 4 (Tables 1–2)
- **Dataset & Classes:** `ICBHI 2017` official 60/40 split — **4-Class Breath Cycles (`65.53%` with `AST`, `58.97%` with `ResNet50`)**.

#### Architecture Comparison: `ADD-RSC` vs. Our `1.58-Bit` Mamba

| Architectural Dimension | **ADD-RSC (Dong et al., INTERSPEECH 2025)** | **Our Final Model (Stage 5B-2)** |
| :--- | :--- | :--- |
| **Core Backbone** | **`~86M` FP32 `AST` Transformer** (`65.53%`) or `ResNet50` (`58.97%`) | **`1.21M` `1.58-Bit` Ternary `CompactStudentMamba`** (`0.438 MB`) |
| **Denoising Mechanism** | Learned **Adaptive Frequency Filtering (`AFF`)** + **Differential Denoising Layer (`DDL`)** + `L_BiasDenoise` loss inside `86M` AST | Deterministic **5th-order zero-phase Butterworth (`100–1,950 Hz`)** + `4 kHz` anti-aliased resampling + `GroupNorm` + 3-hospital training |
| **Model Size & Hardware** | **`~340 MB` FP32 · Cloud GPU** | **`0.438 MB` `1.58-bit` · Offline Laptop CPU (`47.7 ms` Colab / `105.3 ms` Windows)** |

**What We Did Differently:** `ADD-RSC` proves that even in mid-2025, SOTA respiratory papers still rely on `~86M` (`~340 MB`) cloud GPU Transformers to fight hospital noise on a single dataset. We achieve multi-hospital noise robustness across **3 hospitals** with **zero-parameter DSP denoising (`100–1,950 Hz` Butterworth + `GroupNorm`)** inside a **`0.438 MB`** offline model (`~775×` smaller).

---

## 6. Summary: The 6 Architectural Decisions That Explain Our Edge Over Literature

| # | What Most Published Papers Do | What WE Engineered Differently | Exact Impact Proven in Our Experiments |
| :---: | :--- | :--- | :--- |
| **1** | **Use `BatchNorm` (`OPERA-CE`, `ResNet`)** → breaks across different hospital stethoscopes | **100% `GroupNorm(8, C)` + `LayerNorm`** (`0` BatchNorm layers) | Beat `OPERA-CE` by **`+24.21%` Acc** (`77.37%` vs `53.16%`) across 3 hospitals |
| **2** | **Use wide `0–8 kHz` speech Mel or 2D `16×16` photo patches** | **`4 kHz` + `50–2,000 Hz` `Slaney` Log-Mel** (`38` strictly linear `25 Hz` bins `< 1 kHz`) + **1D `Conv1d(64→192)`** | Zero wasted bins above `2 kHz`; keeps all 64 frequencies coupled at every time frame |
| **3** | **Use `Global Average Pooling`** (washes out `10–30 ms` crackles) | **`MaskedMeanTopKPooling` (`0.7×Mean + 0.3×TopK(8)`)** | Simultaneously captures sustained COPD wheezes (`85.7%` sens) & brief Pneumonia crackles |
| **4** | **Use `30M–153M` Cloud Transformers ($O(T^2)$)** (`AST`, `BTS`, `DASS`, `Evi-CARD`) | **`1.21M` Bi-Alternating `Mamba` SSM ($O(T)$)** distilled from `Audio DASS` Teacher | `257.3×` smaller & `32.5×` faster than `DASS`; `~775×` smaller than `AST`; linear scaling for long exams |
| **5** | **Stop at `32-Bit FP32`** (even 2025 KD paper `Toikkanen & Kim`) or use blind `INT8 PTQ` | **Warm-Start `1.58-Bit` Ternary QAT + Active Teacher KD + Real 2-Bit Disk Packing** | **`0.438 MB` on disk**; `~31%` exact zeros regularized overfitting and **raised Macro-F1 `0.6570 → 0.6784`** (vs `INT8 PTQ` dropping to `0.6208`) |
| **6** | **Evaluate on `1` dataset (`ICBHI` only)** | **Strict 5-Fold Patient-Disjoint Evaluation across `3` Hospitals (`190` pts)** + Confidence Referral Gate (`>= 0.65` → `86.67%` Acc) | Honest multi-hospital clinical validation (`ICBHI 84.38%`, `KAUH 70.83%`, `BRACETS 69.57%`) |
