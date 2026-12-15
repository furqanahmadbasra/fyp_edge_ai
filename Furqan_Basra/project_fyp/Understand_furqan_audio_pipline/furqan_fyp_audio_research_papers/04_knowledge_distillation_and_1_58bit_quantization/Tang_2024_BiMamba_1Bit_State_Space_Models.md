# Paper Guide: Bi-Mamba — Towards Accurate 1-Bit / Ternary State Space Models

## 1. Paper Info
- **Title:** Bi-Mamba: Towards Accurate 1-Bit State Space Models
- **Authors:** Shengkun Tang, Liqun Ma, Haonan Li, Mingjie Sun, Zhiqiang Shen (MBZUAI & Carnegie Mellon University)
- **Venue / Year:** Published in *Transactions on Machine Learning Research (TMLR)* (09/2025) / arXiv (Nov 2024)
- **Official Link:** https://arxiv.org/abs/2411.11843
- **Local PDF Copy:** [Tang_2024_BiMamba_1Bit_State_Space_Models.pdf](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/furqan_fyp_audio_research_papers/04_knowledge_distillation_and_1_58bit_quantization/Tang_2024_BiMamba_1Bit_State_Space_Models.pdf)
- **Role in Our FYP:** Direct architectural bridge proving **Mamba State Space Models can be quantized to 1-bit / 1.58-bit without breaking recurrent state dynamics** — and highlighting our exact **novelty gap** (applying ultra-low-bit Mamba to **clinical respiratory audio**, not just text LLMs!).

---

## 2. What This Paper Did (In Simple English)
`BitNet b1.58` (Ma et al., 2024) was originally tested only on **Transformers**. Researchers worried that quantizing **Mamba State Space Models** down to 1-bit or 1.58-bit might destroy their sensitive recurrent state equations ($A, B, C, \Delta$), causing numerical explosions or severe accuracy loss.

Tang et al. solved this by designing **Bi-Mamba**, studying how to safely quantize Mamba linear projections (`in_proj`, `x_proj`, `dt_proj`, `out_proj`) to extreme low-bit precision (`1-bit` / `1.58-bit`):
1. **Keep sensitive state parameters & norms in higher precision:** While the heavy matrix projections (which hold **>90% of all weights**) are quantized to ultra-low-bit `{-1, +1}` or `{-1, 0, +1}`, small critical parameters like the state decay matrix `A_log`, skip parameter `D`, and `RMSNorm` scales stay in FP16/FP32 (`<7%` of total parameters) to keep the recurrent state completely stable!
2. **Use Knowledge Distillation / QAT:** Training ultra-low-bit Mamba with QAT (not naive post-training quantization) allows the remaining projections to adapt smoothly around the discretized weights.
3. **Result:** Ultra-low-bit Mamba achieves **~90% memory reduction** while retaining accuracy close to full-precision Mamba on language modeling benchmarks.

---

## 3. Why We Read It & How We Used It in Our Final Pipeline
We followed **the exact mixed-precision safety design** of `Bi-Mamba` when building our Stage 5B-2 `1.58-Bit` Ternary `CompactStudentMamba`:
- **Quantized to `1.58-bit` Ternary `{-1, 0, +1}` (`93.7%` of parameters):** Every heavy `Conv1d` layer in the stem (`BitConv1d`) and every heavy linear projection inside all 4 Mamba blocks (`BitLinear`: `in_proj`, `x_proj`, `dt_proj`, `out_proj`).
- **Kept in FP16/FP32 (`6.3%` of parameters):** `RMSNorm` gains, Mamba's sensitive recurrent decay `A_log` / skip `D` parameters, the tiny `3`-class final classifier head, and per-layer `Absmean` scale scalars $\gamma$.
- **Why this mattered:** When we tried naive Post-Training Quantization (`Stage 5B-1` Dynamic INT8), Macro-F1 dropped (`0.6570 → 0.6208`). When we followed `Bi-Mamba` + `BitNet b1.58` QAT with Teacher KD (`Stage 5B-2`), our `0.438 MB` ternary Mamba **achieved `0.6784` Macro-F1 (`+0.0214` ABOVE FP32!)** with zero numerical instability across all 5 folds!

---

## 4. Key Takeaway / Comparison Against Our FYP
- **What `Bi-Mamba` did:** Proved ultra-low-bit Mamba works on **text LLMs** (`780M–2.7B` parameters).
- **The Gap Our FYP Fills:** `Bi-Mamba` was **never tested on medical audio or clinical lung auscultation**, nor combined with a `50–2,000 Hz` Slaney Log-Mel stem and an AudioSet-pretrained `DASS` Teacher for sub-megabyte rural healthcare!
- **Our FYP Contribution:** We successfully brought **`1.58-bit` Ternary Mamba** to **multi-hospital clinical respiratory diagnosis (`ICBHI + KAUH + BRACETS`)**, proving a **`0.438 MB`** ternary SSM can match a `112.71 MB` cloud Audio Teacher at **`47.7 ms`** CPU latency.


---

## 5. Original Paper Benchmarks & Exact PDF Page Numbers

> **Source PDF:** `Tang_2024_BiMamba_1Bit_State_Space_Models.pdf` (`25` pages, *TMLR 09/2025*)

### Table 1 — Proportional Parameter Distribution Across Mamba-2 Modules (%) (**PDF Page 4**)
*Directly justifies why quantizing `In_Proj` + `Out_Proj` (~90%+ of weights) while keeping `A`, `D`, `Δ_bias`, and `LN` (~0.03%) in FP16 achieves massive compression safely.*

| Model | Size | Embedding | LN | Δ_bias | A | D | Conv1d | **In Proj.** | **Out Proj.** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Mamba-2 | 780M | 9.901% | 0.029% | 0.0003% | 0.0003% | 0.0003% | 0.102% | **60.936%** | **29.031%** |
| Mamba-2 | 1.3B | 7.664% | 0.022% | 0.0002% | 0.0002% | 0.0002% | 0.078% | **62.270%** | **29.964%** |
| Mamba-2 | 2.7B | 4.763% | 0.018% | 0.0002% | 0.0002% | 0.0002% | 0.064% | **64.115%** | **31.039%** |

### Table 3 — Zero-Shot Accuracy & Perplexity at 780M Scale (Text LLMs) (**PDF Page 7**)

| Method | Arch | Size | Avg. Zero-Shot Acc (%) ↑ | Wiki2 PPL ↓ | PTB PPL ↓ | C4 PPL ↓ |
|---|---|---:|---:|---:|---:|---:|
| Mamba-2 (FP16) | Mamba | 780M | **52.5** | **11.8** | **20.0** | **16.5** |
| SqueezeLLM-3bit | Mamba | 780M | 49.6 | 15.5 | 25.3 | 21.2 |
| GPTQ-3bit | Mamba | 780M | 42.6 | 152.5 | 192.5 | 186.0 |
| SqueezeLLM-2bit | Mamba | 780M | 39.1 | 141.7 | 216.3 | 323.4 |
| GPTQ-2bit | Mamba | 780M | 35.2 | 1.6e+8 | 1.3e+8 | 7.3e+7 |
| BiLLM (1-bit) | Mamba | 780M | 38.1 | 1.8e+4 | 2.4e+4 | 1.5e+4 |
| BitNet-1.58bit | Transformer | 700M | 44.3 | — | — | — |
| OneBit | Mamba | 780M | 45.1 | 26.3 | 39.6 | 27.4 |
| **Bi-Mamba (1-bit)** | **Mamba** | **780M** | **45.3±0.16** | **13.4±0.12** | **32.4±0.10** | **14.5±0.12** |

### Table 7 — Storage Efficiency of Bi-Mamba (**PDF Page 12**)

| Model | Params | Storage Size | Compression Reduction |
|---|---:|---:|---:|
| Mamba-2 (FP16) | 780M | 1.45 GB | — |
| Bi-Mamba (InProj only) | 780M | 0.63 GB | 56.5% |
| **Bi-Mamba (Full)** | **780M** | **0.22 GB** | **84.8%** |
| Mamba-2 (FP16) | 1.3B | 2.50 GB | — |
| Bi-Mamba (InProj only) | 1.3B | 1.01 GB | 59.6% |
| **Bi-Mamba (Full)** | **1.3B** | **0.33 GB** | **86.8%** |
| Mamba-2 (FP16) | 2.7B | 5.03 GB | — |
| Bi-Mamba (InProj only) | 2.7B | 2.01 GB | 60.0% |
| **Bi-Mamba (Full)** | **2.7B** | **0.55 GB** | **89.0%** |

### Table 8 — Real CPU Resource Consumption on Mac M4 Pro (2.7B Model) (**PDF Page 12**)

| Model | Params | Memory ↓ | Throughput (Tokens/s) ↑ | Energy / 128 Tokens ↓ |
|---|---:|---:|---:|---:|
| Mamba-2-16bit | 2.7B | 5.03 GB | 24.59±2.26 | 148.4 J |
| **Bi-Mamba** | **2.7B** | **1.04 GB (4.8× less)** | **77.81±1.81 (3.16× faster)** | **44.9 J (3.3× less)** |
