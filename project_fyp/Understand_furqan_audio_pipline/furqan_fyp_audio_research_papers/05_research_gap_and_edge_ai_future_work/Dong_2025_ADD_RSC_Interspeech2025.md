# Paper Guide: ADD-RSC (Interspeech 2025) — The Cloud-Heavy SOTA Reality in Lung Audio

## 1. Paper Info
- **Title:** Adaptive Differential Denoising for Respiratory Sounds Classification (ADD-RSC)
- **Authors:** Gaoyang Dong, Zhicheng Zhang, Ping Sun, Minghui Zhang (Nanchang University, Fudan University & 1st Affiliated Hospital of Nanchang University)
- **Venue / Year:** INTERSPEECH 2025 / arXiv (`2506.02505`) — Official patient-disjoint 60/40 ICBHI split (`0` patient leakage; `65.53%` ICBHI Score)
- **Official Link:** https://arxiv.org/abs/2506.02505
- **Local PDF Copy:** [Dong_2025_ADD_RSC_Interspeech2025.pdf](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/furqan_fyp_audio_research_papers/05_research_gap_and_edge_ai_future_work/Dong_2025_ADD_RSC_Interspeech2025.pdf)
- **Role in Our FYP:** **2025 Cloud-SOTA Reality Check** showing that even brand-new Interspeech 2025 lung-sound papers still rely on heavy cloud Transformer backbones (`~86M` params) and single-dataset ICBHI setups — proving the **real-world clinical Edge-AI gap** remains wide open for our FYP!

---

## 2. What This Paper Did (In Simple English)
Hospital and clinic lung recordings are notoriously noisy (heartbeats, stethoscope rub, room chatter, different recording hardware). Dong et al. (Interspeech 2025) proposed **ADD-RSC (Adaptive Differential Denoising)** to help respiratory models ignore background noise and focus on true disease signals:
1. **Input Representation:** Uses `Log-Mel` spectrograms focused on clinical respiratory frequencies — again confirming Mel-domain spectrograms remain the 2025 gold standard for noisy clinical lung audio.
2. **Noise-Robust Feature Extraction:** Introduces an adaptive differential denoising module before/inside a large pretrained **Audio Spectrogram Transformer (`AST`)** backbone to suppress stethoscope/ambient interference.
3. **Result & Limitation:** Achieves strong accuracy on ICBHI 2017 — **but** relies on a heavy `~86M`-parameter cloud Transformer (`>300 MB` FP32) requiring GPU compute, and explicitly points to real-world **noise generalization & practical deployment** as ongoing challenges for clinical respiratory AI.

---

## 3. Why We Read It & How Our FYP Addresses Its Limitations
Reading Interspeech 2025 papers like `ADD-RSC` alongside `Toikkanen & Kim (2025)` gives us a crystal-clear picture of **where the entire research field stands right now**:
1. **Acoustic Front-End Consensus (2023–2025):** From `RespireNet (2021)` → `Patch-Mix AST (2023)` → `OPERA (2024)` → `ADD-RSC (2025)`, the clinical respiratory community overwhelmingly converges on **band-limited `50–2,000 Hz` Log-Mel spectrograms** (not raw end-to-end waveforms) because hospital stethoscope noise destroys raw-waveform models on small cohorts.
2. **The Unsolved Rural Deployment Bottleneck:** Even in **2025**, top lung-sound papers still ship **`~86M`-parameter (`~340 MB`) GPU Transformers** evaluated mostly on single-hospital data. A rural Basic Health Unit (BHU) in Pakistan cannot buy a cloud GPU subscription or rely on unstable internet to run a `340 MB` audio Transformer — especially alongside Chest X-ray and clinical tabular models.
3. **How Our FYP Solves Both:**
   - **Noise & Multi-Hospital Robustness without a 340 MB Cloud Model:** We combine strict `100–1,950 Hz` zero-phase Butterworth denoising (removing `<100 Hz` heartbeat/rub and `>1,950 Hz` hiss), `4 kHz` anti-aliased resampling, `50–2,000 Hz` Slaney Log-Mel, and multi-hospital training across **3 distinct cohorts (`ICBHI`, `KAUH`, `BRACETS`)** with **zero patient leakage**.
   - **True Sub-Megabyte Offline Edge AI:** We distill a `112.71 MB` `Audio DASS` Teacher into a **`0.438 MB` `1.58-bit` Ternary Mamba** running in **`47.7 ms` on a plain CPU** — leaving >99% of RAM/compute free for our multimodal Vision & Tabular branches!

---

## 4. Key Takeaway for FYP Defense
**Defense Soundbite:** *"Even brand-new Interspeech 2025 respiratory papers (`ADD-RSC`, `65.53%` on 4-class breath-cycle event detection) confirm two things: first, band-limited Log-Mel spectrograms remain the gold standard for noisy lung acoustics; second, SOTA models still depend on heavy `~86M` cloud Transformers. Our FYP bridges this exact rural-deployment gap on our 3-class multi-hospital patient-diagnosis task (`Healthy / COPD / Pneumonia` across `190` unseen patients), proving that a `0.438 MB` `1.58-bit` Ternary Mamba can achieve `77.37%` 3-class accuracy, `0.6784` Macro-F1, and `87.03%` patient-level ICBHI Healthy-vs-Diseased screening completely offline in `47.7 ms` on a standard CPU."*


---

## 5. Original Paper Benchmarks & Exact PDF Page Numbers

> **Source PDF:** `Dong_2025_ADD_RSC_Interspeech2025.pdf` (`5` pages)

### Table 1 — Comparison with State-of-the-Art Methods on ICBHI 2017 (Official 60/40 Split, 4-Class) (**PDF Page 4**)

| Category | Model | Sp (%) | Se (%) | ICBHI Score (%) ↑ |
|---|---|---:|---:|---:|
| CNN | LungRN+NL [25] | 63.20 | 41.32 | 52.26 |
| CNN | RespireNet [3] | 72.30 | 40.10 | 56.20 |
| CNN | Wang et al. (Splice) [7] | 70.40 | 40.20 | 55.30 |
| CNN | StochNorm [26] | 78.86 | 36.40 | 57.63 |
| CNN | CoTuning [26] | 79.34 | 37.24 | 58.29 |
| CNN | Chang et al. [27] | 69.92 | 35.85 | 52.89 |
| CNN | SCL [28] | 75.95 | 39.15 | 57.55 |
| **CNN** | **ADD-RSC — Ours (ResNet50)** | **83.76** | **34.18** | **58.97** |
| Transformer | AFT on Mixed-500 [5] | 80.72 | 42.86 | 61.79 |
| Transformer | AST Fine-tuning [9] | 77.14 | 41.97 | 59.55 |
| Transformer | Patch-Mix CL [9] | 81.66 | 43.07 | 62.37 |
| Transformer | M2D [29] | 81.51 | 45.08 | 63.29 |
| Transformer | DAT [8] | 77.11 | 42.50 | 59.81 |
| Transformer | SG-SCL [8] | 79.87 | 43.55 | 61.71 |
| Transformer | RepAugment [4] | 82.47 | 40.55 | 61.51 |
| Transformer | BTS [30] | 81.40 | 45.67 | 63.54 |
| Transformer | MVST [31] | 80.60 | 44.39 | 62.50 |
| Transformer | LungAdapter [32] | 80.43 | 44.37 | 62.40 |
| Transformer | CycleGuardian [33] | 82.06 | 44.47 | 63.26 |
| **Transformer** | **ADD-RSC — Ours (AST, ~86M FP32)** | **85.13** | **45.94** | **65.53** |

### Table 2 — Ablation Study on ICBHI 2017 (AST Backbone) (**PDF Page 4**)

| Variant | Sp (%) | Se (%) | ICBHI Score (%) ↑ |
|---|---:|---:|---:|
| w/ AFF | 82.47 | 44.47 | 63.47 |
| w/ DDL | 83.73 | 44.03 | 63.88 |
| w/ AFF + DDL | 84.41 | 44.78 | 64.60 |
| w/ AFF + L_BiasDenoise | 83.76 | 44.62 | 64.19 |
| w/ DDL + L_BiasDenoise | 84.54 | 44.32 | 64.43 |
| **Full ADD-RSC (AFF + DDL + L_BiasDenoise)** | **85.13** | **45.94** | **65.53** |
