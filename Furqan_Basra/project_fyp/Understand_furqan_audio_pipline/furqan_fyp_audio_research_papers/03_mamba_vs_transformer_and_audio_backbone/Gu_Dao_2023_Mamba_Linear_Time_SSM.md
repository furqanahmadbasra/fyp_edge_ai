# Paper Guide: Mamba — Linear-Time Sequence Modeling with Selective State Spaces

## 1. Paper Info
- **Title:** Mamba: Linear-Time Sequence Modeling with Selective State Spaces
- **Authors:** Albert Gu, Tri Dao
- **Venue / Year:** arXiv (2023) / COLM 2024
- **Official Link:** https://arxiv.org/abs/2312.00752
- **Local PDF Copy:** [Gu_Dao_2023_Mamba_Linear_Time_SSM.pdf](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/furqan_fyp_audio_research_papers/03_mamba_vs_transformer_and_audio_backbone/Gu_Dao_2023_Mamba_Linear_Time_SSM.pdf)
- **Role in Our FYP:** Core sequence backbone architecture of our `CompactStudentMamba` (used in Stage 5A FP32, Stage 5B-1 INT8, and our final Stage 5B-2 `1.58-bit` Ternary Edge model).

---

## 2. What This Paper Did (In Simple English)
Before Mamba, **Transformers** were the default architecture for sequence data (text, speech, audio). However, Transformers have one major bottleneck: **Self-Attention compares every time step with every other time step**, which costs $O(T^2)$ compute and memory as the sequence length $T$ grows.

Gu & Dao introduced **Mamba**, a **Selective State Space Model (S6)** that replaces quadratic attention with a smart, continuous-time recurrent state:
1. **Linear-time scaling ($O(T)$):** Instead of building a giant $T \times T$ attention matrix, Mamba updates a compact hidden state $h_t$ step-by-step across time, using constant memory per step.
2. **Input-dependent selection (The "Selective" part):** Older state-space models used fixed rules for remembering/forgetting. Mamba makes its state matrices ($\Delta, B, C$) **dependent on the current input**, so the model can dynamically choose to **remember** important bursts (like a brief crackle or wheeze) and **ignore** silent gaps or stethoscope friction noise.
3. **Local + Long-Range fusion:** Inside every Mamba block, a short depthwise `Conv1d` captures immediate local context, followed by the selective state scan (`SSM`) for long-range temporal memory across the entire clip, gated by a multiplicative SiLU branch.

---

## 3. Why We Read It & How We Used It in Our Final Pipeline
Lung auscultation recordings are **continuous time-series signals** (5.0 seconds per chunk, spanning 1–2 full breathing cycles). A respiratory model needs to connect **short acoustic events** (crackles lasting `5–20 ms`, wheezes lasting `100–400 ms`) across the full inhalation–exhalation cycle while running **fast on a low-power CPU** in a rural clinic.

In our `CompactStudentMamba` (`1.21M` parameters):
- Our `Conv1d` front-end compresses the `50–2,000 Hz` Slaney Log-Mel spectrogram into a compact sequence of `63` time steps (`D = 256` channels).
- Then **4 stacked Mamba / Bi-Mamba blocks** sweep across those `63` steps in linear $O(T)$ time.
- Crucially, Mamba's **inductive bias** (local depthwise `Conv1d` + continuous decaying state memory) gives strong regularization on small clinical datasets (`190` patients across 3 hospitals), whereas a pure Transformer needs far more training data to avoid overfitting.

---

## 4. Key Takeaway / Comparison Against Our FYP
When we ran a **strict apples-to-apples clean `4 kHz` comparison** between our `CompactStudentMamba` and a parameter-matched `1.21M` Transformer (`Transformer v2`, same `50–2,000 Hz` Slaney Log-Mel + same `Conv1d` stem, 3-fold `112` unseen patients):

| Model (Clean `4 kHz`, Matched `1.21M` Params) | Accuracy (3-Fold `112` Pts) | Macro-F1 | AUROC | Cross-Fold Stability |
|---|---:|---:|---:|---|
| **Transformer v2 (Scratch, `1.21M`)** | `72.32%` | `0.6467` | `0.8144` | Unstable (Fold 2 crashed to `60.0%` Acc, `19` Pneumonia false positives) |
| **Student Mamba FP32 (Stage 5A, `1.21M`)** | `79.46%` | `0.7184` | `0.8465` | Consistent across all folds (`+7.14%` Acc, `+0.0717` F1) |
| **Final 1.58-Bit Ternary Mamba (Stage 5B-2, `0.438 MB`)** | **`80.36%`** | **`0.7072`** | **`0.8600`** | **Best overall (`77.37%` Acc / `0.6784` F1 across all `190` patients in `47.7 ms` CPU!)** |

**Defense Soundbite:** *"We chose Mamba over a Transformer because lung sounds are continuous temporal signals on a small `190`-patient clinical cohort. Mamba gives $O(T)$ linear scaling, strong built-in temporal inductive bias, better multi-hospital stability than a matched Transformer, and compresses cleanly down to `0.438 MB` in `1.58-bit` ternary precision."*


---

## 5. Original Paper Benchmarks & Exact PDF Page Numbers

> **Source PDF:** `Gu_Dao_2023_Mamba_Linear_Time_SSM.pdf` (`36` pages)  
> *Additional tables: **Page 11** (Tables 1–2: Selective Copying & Induction Heads), **Page 12** (Table 3: Zero-Shot Language Benchmarks), **Pages 16–17** (Tables 6–10: SSM Architecture Ablations).*

### Table 4 — SC09 Audio Waveform Generation Benchmark (**PDF Page 15**)

| Model | Params | NLL ↓ | FID ↓ | IS ↑ | mIS ↑ | AM ↓ |
|---|---:|---:|---:|---:|---:|---:|
| SampleRNN | 35.0M | 2.042 | 8.96 | 1.71 | 3.02 | 1.76 |
| WaveNet | 4.2M | 1.925 | 5.08 | 2.27 | 5.80 | 1.47 |
| SaShiMi | 5.8M | 1.873 | 1.99 | 5.13 | 42.57 | 0.74 |
| WaveGAN | 19.1M | — | 2.03 | 4.90 | 36.10 | 0.80 |
| DiffWave | 24.1M | — | 1.92 | 5.26 | 51.21 | 0.68 |
| DiffWave + SaShiMi | 23.0M | — | 1.42 | 5.94 | 69.17 | 0.59 |
| **Mamba (Small)** | **6.1M** | **1.852** | **0.94** | **6.26** | **88.54** | **0.52** |
| **Mamba (Large)** | **24.3M** | **1.860** | **0.67** | **7.33** | **144.9** | **0.36** |

### Table 5 — SC09 Audio Backbone Ablation at 6M Parameters (**PDF Page 15**)
*Note: Transformers (`MHA+MLP`) could not even be run on the outer 16,000-step audio blocks due to quadratic $O(T^2)$ memory/compute limits.*

| Outer Block | Center Block | NLL ↓ | FID ↓ | IS ↑ | mIS ↑ | AM ↓ |
|---|---|---:|---:|---:|---:|---:|
| S4+MLP | MHA+MLP (Transformer) | 1.859 | 1.45 | 5.06 | 47.03 | 0.70 |
| S4+MLP | S4+MLP | 1.867 | 1.43 | 5.42 | 53.54 | 0.65 |
| S4+MLP | Mamba | 1.859 | 1.42 | 5.71 | 56.51 | 0.64 |
| Mamba | MHA+MLP (Transformer) | 1.850 | 1.37 | 5.63 | 58.23 | 0.62 |
| Mamba | S4+MLP | 1.853 | 1.07 | 6.05 | 73.34 | 0.55 |
| **Mamba** | **Mamba** | **1.852** | **0.94** | **6.26** | **88.54** | **0.52** |
