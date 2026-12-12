# How Our 1.58-Bit Ternary Quantization (`Stage 5B`) & Clinic Deployment Works (Complete Simple-English Guide)

- **Stage 5B Part 1 Notebook (8-Bit PTQ Baseline):** [stage5b_part1_int8_ptq_student_mamba_5fold_colab_pipeline.ipynb](file:///D:/0_fyp/project_fyp/audio_pipeline/final_organized_ipynb_pipelines/ipynb_files_our_fyp_pipline/stage5b_part1_int8_ptq_student_mamba_5fold_colab_pipeline.ipynb)
- **Stage 5B Part 2 Notebook (FINAL 1.58-Bit QAT + KD):** [stage5b_part2_ternary_1_58bit_student_mamba_qat_5fold_colab_pipeline.ipynb](file:///D:/0_fyp/project_fyp/audio_pipeline/final_organized_ipynb_pipelines/ipynb_files_our_fyp_pipline/stage5b_part2_ternary_1_58bit_student_mamba_qat_5fold_colab_pipeline.ipynb)
- **Final Deployable File on Disk:** `best_ternary_1_58bit_audio_encoder_packed.pt` (**`0.438 MB`** real packed 2-bit file!)
- **Verified 5-Fold Unseen Results (`190` patients, evaluated AFTER reloading `0.438 MB` file from disk!):** **`77.37%` Acc | `0.6784` Macro-F1 (#1 Overall!) | `0.8625` AUROC | `52.9%` Pneumonia | `87.03%` ICBHI | `47.7 ms` CPU**

> **Purpose of this guide:** Teach you **step by step, in plain English**, how we shrink our **`4.66 MB` 32-bit FP32 Student Mamba** down to a real **`0.438 MB` 1.58-bit ternary file** (`10.63×` smaller than FP32, `257.3×` smaller than the Teacher), **how the math of `{-1, 0, +1}` works inside PyTorch**, how real 2-bit bit-packing works, and **how the final rural clinic app runs it and passes its `256`-dim embedding to our multimodal fusion layer!**

---

## 1. What Does "1.58-Bit Ternary" Actually Mean in Simple English?

- A normal **32-bit FP32** neural network stores every weight as a 32-bit decimal number (like `0.3847291`, `-1.2094812`). Every weight takes **4 bytes (32 bits)** of memory and requires expensive floating-point multiplications (`*`).
- A **1.58-bit Ternary (`BitNet b1.58`)** network restricts every weight to **ONLY 3 possible values:** **`-1`, `0`, or `+1`**!
  - Why is it called **1.58-bit**? Because $\log_2(3) = \mathbf{1.585\text{ bits}}$ of information per weight!
  - Why is it awesome for edge hardware? Multiplying by `-1`, `0`, or `+1` needs **ZERO floating-point multiplications** — `+1` just adds, `-1` just subtracts, and `0` skips the calculation completely!
  - And on disk, we pack **4 ternary values into 1 single `uint8` byte** (`2 bits` per weight → `16×` raw weight shrinkage!).

---

## 2. Step 1 (Baseline): Why We Tested Blind 8-Bit INT8 PTQ First (`Stage 5B Part 1`)

Before doing 1.58-bit QAT, we ran a standard **Dynamic INT8 Post-Training Quantization (`PTQ`)** baseline across all 5 folds (`190` patients) with **zero retraining**:
- **How it works:** Takes each Stage 5A FP32 checkpoint (`4.66 MB`), calls PyTorch's `quantize_dynamic(..., {nn.Linear}, dtype=torch.qint8)`, and rounds every `Linear` matrix from 32-bit to 8-bit integers (`-128..+127`).
- **What we got:** **`1.75 MB`** (`2.66×` smaller), **`32.9 ms`** CPU — **but** Accuracy dropped `-5.26%` (`75.26% → 70.00%`) and Macro-F1 dropped `-3.62%` (`0.6570 → 0.6208`) because the weights were never retrained to compensate for rounding error!
- **Takeaway:** Blind PTQ was too large (`1.75 MB > 1 MB` audio budget) and lost accuracy. That proved why we needed **Quantization-Aware Training (`QAT`) + Teacher Distillation** for 1.58-bit!

---

## 3. Step 2 (FINAL): How 1.58-Bit Ternary QAT + KD Works Inside `TernaryStudentMamba` (`Stage 5B Part 2`)

### A. Which Layers Are Quantized to 1.58-Bit `{-1, 0, +1}` vs. Kept in FP16?
Out of our **`1,206,915`** deployable parameters:
- **`1,130,496` parameters (`93.7%` of the entire model!) → 1.58-Bit Ternary `{-1, 0, +1}`** inside **`BitLinear`** and **`BitConv1d`**:
  - Both stem `Conv1d` layers (`64 → 192` and `192 → 192`)
  - All 4 Mamba blocks' heavy linear projections (`in_proj`, `x_proj`, `dt_proj`, `out_proj`)
  - The `emb_proj` (`192 → 256`) multimodal projection layer
- **Only `76,419` tiny sensitive parameters (`6.3%`) → Compact `FP16` (`2` bytes each):**
  - `LayerNorm` / `GroupNorm` scale & bias, depthwise `conv1d` (`k=4`), Mamba SSM decay vectors (`A_log`, `D`), and the tiny final 3-class `classifier (256 → 3)` (`771` params).
  - *Why keep those tiny `6.3%` in FP16?* Standard `BitNet b1.58` best practice: quantizing `LayerNorm` or the final 3-logit output layer hurts accuracy badly while saving almost zero bytes!

### B. Exact Forward-Pass Math Inside `BitLinear` / `BitConv1d` (Absmean + Per-Token INT8 Activations)
During every forward pass, a `BitLinear` layer converts its shadow FP32 weights $W$ into ternary `{-1, 0, +1}` in 3 simple lines of math:
1. **Compute average magnitude (scale factor):**
   $$\gamma = \text{mean}(|W|)$$
2. **Round to `{-1, 0, +1}`:**
   $$W_q = \text{clamp}\!\Big(\text{round}\!\left(\frac{W}{\gamma + \epsilon}\right),\; -1,\; +1\Big)$$
   - Any weight smaller than `0.5 * gamma` snaps to exact **`0`** (pruning noisy weights automatically!).
   - Larger positive weights snap to **`+1`**; larger negative weights snap to **`-1`**.
3. **Rescale back by $\gamma$ & quantize activations $X$ to 8-bit (`INT8`, `-127..+127` per token):**
   - $W_{\text{eff}} = \gamma \cdot W_q$
   - $X_q = \text{round}\!\left(\frac{127 \cdot X}{\max(|X|)}\right) \cdot \frac{\max(|X|)}{127}$

### C. How Backpropagation Works — The Straight-Through Estimator (`STE`)
- `round()` has a flat gradient of **`0`** almost everywhere, so normal backpropagation would freeze training!
- **The `STE` Trick:**
  ```python
  W_ste = W + (W_eff - W).detach()
  ```
  - **Forward pass:** Uses the exact ternary value `W_eff` (made strictly from `{-1, 0, +1}`!).
  - **Backward pass:** `.detach()` hides the `round()` jump, so gradients flow **straight through** to update the shadow FP32 weights `W`! That way the network smoothly *learns* which weights should be `-1`, `0`, or `+1`!

### D. Warm-Start + 4-Epoch Gradual Ramp (`q_lambda`) + Active Teacher KD (`20` Epochs/Fold)
1. **Warm-Start From Stage 5A FP32 Student:** Instead of random weights, Fold `k` starts from Fold `k`'s already-trained Stage 5A FP32 checkpoint (`strict=True`, `0` leakage!).
2. **4-Epoch Gradual Ramp (Proposal Table 7 Stability Fix):**
   - `Epoch 1`: `q = 0.25` (`25%` ternary + `75%` FP32)
   - `Epoch 2`: `q = 0.50`
   - `Epoch 3`: `q = 0.75`
   - `Epochs 4–20`: **`q = 1.00` (`100%` PURE TERNARY!)** — Best checkpoints are **only eligible starting at Epoch >= 4** (`q == 1.0`)!
3. **Active Teacher Knowledge Distillation During QAT:**
   - Every QAT batch optimizes:
     $$\mathcal{L} = 0.45\,\mathcal{L}_{\text{LogitAdj-CE}} + 0.55\,T^2\,\mathcal{L}_{\text{KL}}(\text{Teacher}) + 0.30\,\mathcal{L}_{\text{CosFeat}}(\text{Teacher}) + 0.20\,\mathcal{L}_{\text{Aux}}$$
   - The frozen `Audio DASS` Teacher keeps guiding the ternary Student so quantization never distorts the disease boundary!
   - **Bonus Regularization Effect:** Across all 5 folds, weights naturally converged to a super-healthy **`~34.1% (-1) / 31.0% (0) / 34.9% (+1)`** split — those `~31%` exact zeros regularized our `190`-patient dataset and **boosted Macro-F1 from `0.6570` (FP32) → `0.6784` (1.58-Bit)!**

---

## 4. Step 3: Real 2-Bit Disk Packing (`0.438 MB`) & Reload Verification!

Many papers *fake* quantization by keeping weights in 32-bit `.pth` files (`4.66 MB`). **We did REAL 2-bit disk packing:**
1. **Drop Training-Only Heads:** Delete `concept_head` (`514` params) and `kd_feat_proj` (`197,376` params) + delete all shadow FP32 weights!
2. **Map `{-1, 0, +1}` → `{0, 1, 2}` (2 bits per weight) & Pack 4 Weights Per Byte (`uint8`):**
   - `byte = (w0 << 0) | (w1 << 2) | (w2 << 4) | (w3 << 6)`
   - Plus 1 single `float16` scale $\gamma$ per layer!
3. **Real Verified File Size on Disk:**
   - `1,130,496` ternary weights ÷ `4` = **`282.6 KB`**
   - `76,419` FP16 small params × `2` = **`152.8 KB`**
   - PyTorch header + scales = **`~2.6 KB`**
   - **Exact Measured Disk Size:** **`0.438 MB`** (`10.63×` smaller than `4.66 MB` FP32 Student, **`257.3×` smaller** than `112.71 MB` Teacher)!
4. **Strict Reload Audit (`pack_reload_max_logit_diff = 0.00229`):**
   - For EVERY fold (`1–5`), we saved the `0.438 MB` packed file to disk, **reloaded it from scratch into a fresh model**, verified outputs matched to `0.0023` logit difference, and ran all `190` unseen test patients **strictly through the reloaded `0.438 MB` file**!

---

## 5. Step 4: How the Final Rural Clinic App Runs It (End-to-End Inference & Multimodal Fusion)

At deployment time in a rural Pakistani clinic (normal offline CPU laptop, **NO internet, NO GPU, NO `Audio DASS` Teacher!**):

```text
1. Doctor records 5s lung breath on digital stethoscope (or uploads .wav)
        │
        ▼  Exact Stage 1 Clean Preprocessing (< 5 ms CPU):
           Mono -> DC remove -> 4,000 Hz resample -> 100-1,950 Hz Butterworth bandpass -> RMS norm -> 20,000 samples
        │
        ▼  Load 0.438 MB file (best_ternary_1_58bit_audio_encoder_packed.pt) ONCE at app startup
        │
        ▼  Single-Clip CPU Inference (47.7 ms total!):
           Slaney Log-Mel (64x157) -> Ternary Stem (79x192) -> 4x Ternary Mamba -> MaskedMeanTopKPooling
        │
        ├──► Output 1: 256-Dim Audio Embedding -> Sent to Team Multimodal Fusion (with Hassaan's X-Ray 256-d + Ahmed's Text 256-d!)
        │
        └──► Output 2: Standalone Audio Probabilities -> [P(Healthy), P(COPD), P(Pneumonia)]
```

### Final Verification Against Proposal Table 3
- **Size:** **`0.438 MB`** (`< 1 MB` & `10.63×` compression) — **PASS!**
- **CPU Speed:** **`47.7 ms`** (`< 500 ms` budget — `10.5×` faster!) — **PASS!**
- **Macro-F1 vs FP32:** **`0.6784`** vs `0.6570` (**`+2.14%` GAIN**, limit `<= 5%` drop!) — **PASS!**
- **Pneumonia Recall vs FP32:** **`52.9%`** vs `52.9%` (**`0.0%` drop**, limit `<= 3%` drop!) — **PASS!**
