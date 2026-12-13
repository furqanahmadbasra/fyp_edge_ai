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
