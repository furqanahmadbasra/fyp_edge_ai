# Paper Guide: BitNet b1.58 — The Era of 1-Bit / 1.58-Bit Ternary Neural Networks

## 1. Paper Info
- **Title:** The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits
- **Authors:** Shuming Ma, Hongyu Wang, Lingxiao Ma, Lei Wang, Wenhui Wang, Shaohan Huang, Li Dong, Ruiping Wang, Jilong Xue, Furu Wei (Microsoft Research)
- **Venue / Year:** arXiv (2024)
- **Official Link:** https://arxiv.org/abs/2402.17764
- **Local PDF Copy:** [Ma_2024_BitNet_b1_58_Ternary_LLM.pdf](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/furqan_fyp_audio_research_papers/04_knowledge_distillation_and_1_58bit_quantization/Ma_2024_BitNet_b1_58_Ternary_LLM.pdf)
- **Role in Our FYP:** **Exact mathematical recipe for our Stage 5B-2 `1.58-Bit` Ternary Quantization-Aware Training (QAT)** — `Absmean` ternary weight quantization `{-1, 0, +1}`, per-token INT8 activation quantization, and Straight-Through Estimator (STE) — which gives our FYP its name (**"Ternary-Diagnostic"**)!

---

## 2. What This Paper Did (In Simple English)
Standard neural networks store every weight as a 32-bit floating-point number (`FP32`, 4 bytes per weight) and require millions of expensive floating-point multiplications (`a * b`).

Microsoft Research showed that you can constrain **every weight in a neural network to just THREE values: `{-1, 0, +1}`** — which carries $\log_2(3) \approx 1.58$ bits of information — and **match full FP16/FP32 accuracy**!
- **Why `{-1, 0, +1}` instead of `{-1, +1}` (pure 1-bit)?** Adding **`0`** gives the model explicit **feature filtering** (it can turn irrelevant neurons completely off!), preventing the severe accuracy collapse of pure binary models.
- **Why is it revolutionary for Edge Hardware?** Multiplying an activation $x$ by `-1`, `0`, or `+1` requires **ZERO floating-point multiplications** — only cheap **integer addition and subtraction** (`+x`, `0`, `-x`)! This drastically cuts memory bandwidth, storage size, latency, and battery/energy consumption on low-cost CPUs and edge chips.
- **How it trains (`Absmean` + STE):**
  1. Compute the mean absolute value of a layer's weights: $\gamma = \frac{1}{nm}\sum |W_{ij}|$.
  2. Scale and round every weight to `{-1, 0, +1}`: $\tilde{W} = \text{RoundClip}(W / (\gamma + \epsilon), -1, 1)$.
  3. Quantize activations per-token to signed `INT8` (`[-128, 127]`) using `Absmax` scaling.
  4. During backpropagation, use a **Straight-Through Estimator (STE)** so gradients flow smoothly through the non-differentiable rounding step to update latent FP32 master weights during training — then throw away the FP32 weights and pack only the `{-1, 0, +1}` integers for deployment!

---

## 3. Why We Read It & How We Used It in Our Final Pipeline
`BitNet b1.58` is the **exact quantization engine** inside our **Stage 5B-2** notebook (`stage5b_part2_ternary_1_58bit_student_mamba_5fold_colab_pipeline.ipynb`):
- We built custom **`BitLinear`** and **`BitConv1d`** layers implementing `BitNet b1.58`'s exact `Absmean` weight quantization `{-1, 0, +1}` + `RMSNorm` + `Absmax` INT8 activation quantization + STE.
- **Warm-Start + Gradual Lambda Ramp:** Instead of quantizing abruptly from random weights, we warm-started from our Stage 5A FP32 Student Mamba and ramped the quantization strength $q_\lambda$: `0.25 → 0.50 → 0.75 → 1.00` over Epochs 1–4, then trained purely in `100%` ternary (`q_lambda = 1.0`) for Epochs 5–20 under Teacher KD!
- **Real 2-Bit Packed Edge Storage (Not Fake FP32 Simulation!):** We packed **4 ternary weights per byte (`uint8`)** alongside per-layer FP16 $\gamma$ scales, saving a real **`0.438 MB`** binary checkpoint on disk — and evaluated all `190` unseen patients strictly by **reloading and unpacking from that real `0.438 MB` file**!
- **Verified Weight Distribution:** Across all 5 folds, **`93.7%` of all parameters** are strictly ternary with a healthy, balanced **`~34% (-1) / 31% (0) / 35% (+1)`** distribution (zero dead layers!).

---

## 4. Key Takeaway / Comparison Against Our FYP
| Precision Stage (All `190` Unseen Patients, 5-Fold Clean `4 kHz`) | Real Disk Size | Compression vs Teacher | Accuracy | Macro-F1 | AUROC | Pneu Sens |
|---|---:|---:|---:|---:|---:|---:|
| **Teacher (`Audio DASS-Small`, FP32)** | `112.71 MB` | `1×` | `77.37%` | `0.6716` | `0.8680` | `47.1%` |
| **Student FP32 (Stage 5A)** | `4.66 MB` | `24.2×` | `75.26%` | `0.6570` | `0.8492` | `52.9%` |
| **Student Dynamic INT8 PTQ (Stage 5B-1)** | `1.75 MB` | `64.4×` | `70.00%` | `0.6208` | `0.8411` | `64.7%` |
| **FINAL Student 1.58-Bit Ternary QAT (Stage 5B-2)** | **`0.438 MB`** | **`257.3×`** | **`77.37%`** | **`0.6784`** | **`0.8625`** | **`52.9%` (`58.8%` Cal)** |

**Defense Soundbite:** *"Post-training INT8 quantization dropped our Student's Macro-F1 by `-3.62%` (`0.6570 → 0.6208`). By switching to Microsoft's `BitNet b1.58` Quantization-Aware Training with Knowledge Distillation, our model shrank to a real **`0.438 MB`** packed file (`257×` smaller than the Teacher) AND actually **improved** Macro-F1 to **`0.6784`** — proving that `1.58-bit` ternary weights act as a powerful anti-overfitting regularizer on clinical lung audio!"*


---

## 5. Original Paper Benchmarks & Exact PDF Page Numbers

> **Source PDF:** `Ma_2024_BitNet_b1_58_Ternary_LLM.pdf` (`8` pages)  
> *Additional figures: **Page 4** (Figure 2: Latency/Memory scaling up to 70B — up to `4.10×` faster & `7.16×` less memory), **Page 5** (Figure 3: `71.4×` lower arithmetic energy / `18.6×–41.2×` lower end-to-end energy at 7nm).*

### Table 1 — Perplexity, Memory & Latency: LLaMA FP16 vs. BitNet b1.58 (**PDF Page 3**)

| Model | Size | Memory (GB) ↓ | Latency (ms) ↓ | Perplexity (PPL) ↓ |
|---|---:|---:|---:|---:|
| LLaMA LLM (FP16) | 700M | 2.08 (1.00×) | 1.18 (1.00×) | 12.33 |
| **BitNet b1.58** | **700M** | **0.80 (2.60×)** | **0.96 (1.23×)** | 12.87 |
| LLaMA LLM (FP16) | 1.3B | 3.34 (1.00×) | 1.62 (1.00×) | 11.25 |
| **BitNet b1.58** | **1.3B** | **1.14 (2.93×)** | **0.97 (1.67×)** | 11.29 |
| LLaMA LLM (FP16) | 3B | 7.89 (1.00×) | 5.07 (1.00×) | 10.04 |
| **BitNet b1.58** | **3B** | **2.22 (3.55×)** | **1.87 (2.71×)** | **9.91** |
| **BitNet b1.58** | **3.9B** | **2.38 (3.32×)** | **2.11 (2.40×)** | **9.62** |

### Table 2 — Zero-Shot End-Task Accuracy (%) (**PDF Page 3**)

| Model | Size | ARCe | ARCc | HS | BQ | OQ | PQ | WGe | **Avg. ↑** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LLaMA LLM (FP16) | 700M | 54.7 | 23.0 | 37.0 | 60.0 | 20.2 | 68.9 | 54.8 | 45.5 |
| BitNet b1.58 | 700M | 51.8 | 21.4 | 35.1 | 58.2 | 20.0 | 68.1 | 55.2 | 44.3 |
| LLaMA LLM (FP16) | 1.3B | 56.9 | 23.5 | 38.5 | 59.1 | 21.6 | 70.0 | 53.9 | 46.2 |
| BitNet b1.58 | 1.3B | 54.9 | 24.2 | 37.7 | 56.7 | 19.6 | 68.8 | 55.8 | 45.4 |
| LLaMA LLM (FP16) | 3B | 62.1 | 25.6 | 43.3 | 61.8 | 24.6 | 72.1 | 58.2 | 49.7 |
| **BitNet b1.58** | **3B** | 61.4 | 28.3 | 42.9 | 61.5 | 26.6 | 71.5 | 59.3 | **50.2** |
| **BitNet b1.58** | **3.9B** | 64.2 | 28.7 | 44.2 | 63.5 | 24.2 | 73.2 | 60.5 | **51.2** |

### Table 3 — 70B Throughput Comparison (**PDF Page 4**)

| Model | Size | Max Batch Size ↑ | Throughput (tokens/s) ↑ |
|---|---:|---:|---:|
| LLaMA LLM (FP16) | 70B | 16 (1.0×) | 333 (1.0×) |
| **BitNet b1.58** | **70B** | **176 (11.0×)** | **2,977 (8.9×)** |

### Table 4 — 2-Trillion Token Training Comparison (**PDF Page 5**)

| Model | Tokens | Winogrande | PIQA | SciQ | LAMBADA | ARC-easy | **Avg. ↑** |
|---|---:|---:|---:|---:|---:|---:|---:|
| StableLM-3B (FP16) | 2T | 64.56 | 76.93 | 90.75 | 66.09 | 67.78 | 73.22 |
| **BitNet b1.58 3B** | **2T** | **66.37** | **78.40** | **91.20** | **67.63** | **68.12** | **74.34** |
