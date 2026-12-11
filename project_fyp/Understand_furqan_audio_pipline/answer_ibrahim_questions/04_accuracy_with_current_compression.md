# 4. Accuracy With Current Compression (How Quantization Affects Size, Speed & Clinical Performance)

> **Purpose of this guide:** Present all verified 5-fold results (`190` completely unseen patients, `0` patient leakage) across **every compression stage** — from our `112.71 MB` Teacher down to our **`0.438 MB` 1.58-Bit Ternary Student** — and explain in simple words **WHY 8-bit PTQ dropped accuracy while 1.58-bit QAT+KD actually IMPROVED it!**

---

## 1. Master 4-Way Compression Results Table (All 190 Unseen Patients, 5-Fold Pooled, Argmax)

Source: [stage5b_part2_final_4way_thesis_report.txt](file:///D:/0_fyp/project_fyp/audio_pipeline/code/audio/output_of_runnings/stage5b_part2_ternary_1_58bit_5fold_results_2026_12_09_09_59/stage5b_part2_final_4way_thesis_report.txt)

| Model Stage | Precision & Method | Real Disk Size | Compression vs. FP32 / Teacher | CPU Speed (5s Clip) | Overall Accuracy | **Pooled Macro-F1** | Pooled AUROC (Mean Fold) | Pneumonia Recall (`17` pts) | Official ICBHI Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Teacher** (`Audio DASS`, `29.5M`) | FP32 Pretrained | `112.71 MB` | — | `> 1,500 ms` *(FAIL)* | `77.37%` (`147/190`) | `0.6716` | `0.8680` | `47.1%` (`8/17`) | `88.24%` |
| **2. FP32 Student** (`Stage 5A`, `1.21M`) | FP32 + KD | `4.66 MB` | `1×` / `24.2×` | **`34.0 ms`** *(PASS)* | `75.26%` (`143/190`) | `0.6570` | `0.8492` (`0.8656`) | **`52.9%`** (`9/17`) | `83.19%` |
| **3. INT8 Student** (`Stage 5B-1`) | 8-Bit Dynamic **PTQ** *(no retraining)* | `1.75 MB` | `2.66×` / `64.4×` | **`32.9 ms`** *(PASS)* | `70.00%` (`133/190`) | `0.6208` | `0.8411` (`0.8559`) | **`64.7%`** (`11/17`) | `85.11%` |
| **4. 1.58-Bit Ternary** (`Stage 5B-2`) | **Ternary QAT + KD** *(Packed 2-Bit)* | **`0.438 MB`** | **`10.63×` / `257.3×`!** | **`47.7 ms`** *(PASS)* | **`77.37%`** (`147/190`) | **`0.6784`** *(**#1 BEST!**)* | **`0.8625`** (**`0.8822`**) | **`52.9%`** (`9/17` Arg / `58.8%` Cal) | **`87.03%`** |

*(For reference: our earlier 32-bit From-Scratch Mamba-3 in Run 14 was `7.30 MB`, `1,151.1 ms` CPU, `74.61%` Acc, `0.5698` Macro-F1, `0.8344` AUROC, and only `23.5%` Pneumonia recall!)*

---

## 2. Proposal Table 3 Verification Checklist (Every Single Target PASSED!)

| Proposal Requirement | Target | Our Final 1.58-Bit Ternary Result | Status |
| :--- | :---: | :---: | :---: |
| **Model Size on Disk** | `< 1 MB` (Audio share of `< 4 MB` system) | **`0.438 MB`** (verified unpacked 2-bit file!) | **PASS** |
| **Compression vs. FP32 Student** | `>= 10×` | **`10.63×`** (`257.3×` vs. `112.7 MB` Teacher!) | **PASS** |
| **CPU Inference Latency (5s clip)** | `< 500 ms` | **`47.7 ms`** (`10.5×` faster than budget!) | **PASS** |
| **Macro-F1 Drop vs. FP32 Student** | `<= 5.0%` drop | **`+2.14%` GAIN** (`0.6570 → 0.6784`!) | **PASS** |
| **Pneumonia Sensitivity Drop vs. FP32** | `<= 3.0%` drop | **`0.0%` drop** (`52.9% → 52.9%` Arg; `58.8%` Cal!) | **PASS** |
| **Patient Leakage Audit** | `0` overlap across Train/Val/Test | **`0` overlap (`190/190` unique unseen pts)** | **PASS** |

---

## 3. Detailed Breakdown of Our Final `0.438 MB` 1.58-Bit Ternary Model

### A. Per-Class Performance (All 190 Unseen Patients, Argmax)
| Class | Patients | Sensitivity (Caught) | Specificity (Ruled Out) | Precision | Class F1 | Confusion Matrix Row `[Pred H, C, P]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Healthy** | `68` | **`80.88%`** (`55/68`) | **`87.70%`** (`107/122`) | `78.57%` | **`0.7971`** | `[55, 5, 8]` |
| **COPD** | `105` | **`79.05%`** (`83/105`) | **`90.59%`** (`77/85`) | **`91.21%`** | **`0.8469`** | `[10, 83, 12]` |
| **Pneumonia** | `17` | **`52.94%`** (`9/17`) | **`88.44%`** (`153/173`) | `31.03%` | **`0.3913`** | `[5, 3, 9]` |
| **Overall / Macro** | **`190`** | **`77.37%` Acc** | — | — | **`0.6784`** | **AUROC = `0.8625`** |

### B. Per-Fold Consistency (Evaluated Directly From the Unpacked `0.438 MB` 2-Bit File)
| Fold | Unseen Pts | Disk Size | Ternary Weight Split (`-1 / 0 / +1`) | Accuracy | Macro-F1 | AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fold 1** | `37` | `0.438 MB` | `34.3% / 31.0% / 34.7%` | **`86.49%`** | **`0.8322`** | **`0.9369`** |
| **Fold 2** | `40` | `0.438 MB` | `34.0% / 31.0% / 35.0%` | **`85.00%`** | **`0.7716`** | **`0.9259`** |
| **Fold 3** | `35` | `0.438 MB` | `34.3% / 31.0% / 34.7%` | `68.57%` | `0.4957` | `0.7782` |
| **Fold 4** | `40` | `0.438 MB` | `34.1% / 31.1% / 34.8%` | `70.00%` | `0.6500` | `0.8952` |
| **Fold 5** | `38` | `0.438 MB` | `34.0% / 31.1% / 34.9%` | `76.32%` | `0.6306` | `0.8751` |
| **Mean ± SD** | **`190`** | **`0.438 MB`** | **`~34% / 31% / 35%`** | **`77.28%`** | **`0.6760 ± 0.117`** | **`0.8822 ± 0.057`** |

### C. Cross-Hospital Breakdown (`1.58-Bit Ternary`)
- **ICBHI (`96` pts):** **`84.38%`** (`81/96`) — Healthy `76.9%`, COPD `90.6%`, Pneumonia `50.0%` | **Official ICBHI Disease Score = `87.03%`** (`Se = 97.1%`, `Sp = 76.9%`).
- **KAUH (`48` pts):** **`70.83%`** (`34/48`) — Healthy `85.3%`, Pneumonia **`80.0%` (`4/5`)**, COPD `11.1%` (`1/9`, due to tiny KAUH COPD count).
- **BRACETS (`46` pts):** **`69.57%`** (`32/46`) — Healthy `75.0%`, COPD `75.0%`, Pneumonia `33.3%`.

---

## 4. Simple Explanation: How Compression Affected Performance (And WHY 1.58-Bit Beat BOTH 8-Bit AND 32-Bit!)

This is the #1 question people ask: **"How can a `0.438 MB` 1.58-bit model beat a `1.75 MB` 8-bit model AND even beat the `4.66 MB` 32-bit model?!"**

### Why 8-Bit Dynamic PTQ Dropped (`0.6570 → 0.6208` Macro-F1, `75.26% → 70.00%` Acc)
- **What PTQ does:** **Post-Training Quantization (PTQ)** takes the already-trained 32-bit weights and **blindly rounds them to 8-bit integers with ZERO retraining**.
- **What went wrong:** Because the model never got to adjust to the rounding errors, slight shifts in logits pushed borderline Healthy/COPD patients across the Pneumonia boundary — causing Healthy sensitivity to drop (`73.5% → 61.8%`) and KAUH COPD to collapse (`0/9`), even though Pneumonia sensitivity rose (`64.7%`).
- **Lesson:** Blind rounding without retraining always pays an accuracy penalty (`-3.62%` Macro-F1) and only achieves `2.66×` compression (`1.75 MB`).

### Why 1.58-Bit Ternary QAT + KD Actually IMPROVED Performance (`0.6570 → 0.6784` Macro-F1, `75.26% → 77.37%` Acc!)
Four deliberate engineering choices made 1.58-bit ternary work extraordinarily well:
1. **Quantization-Aware Training (QAT), NOT Blind Rounding:** During training, `93.7%` of weights (`1,130,496` params in `BitLinear` and `BitConv1d`) are quantized to `{-1, 0, +1}` in the forward pass while the Straight-Through Estimator (STE) updates shadow FP32 weights in the backward pass. The network *learns* how to be accurate using only `{-1, 0, +1}`!
2. **Gradual 4-Epoch Warmup (`0.25 → 0.50 → 0.75 → 1.00`):** Instead of shocking the weights into ternary on Epoch 1 (which can cause model collapse), we blended ternary strength smoothly over Epochs 1–4, then trained at **100% pure ternary (`q = 1.0`)** for Epochs 5–20.
3. **Teacher Knowledge Distillation Kept Active During QAT:** At every QAT step, the frozen `Audio DASS` Teacher kept guiding the ternary Student via soft probabilities (`55% KL`) + `768`-d feature alignment (`30% CosFeat`), preventing quantization noise from warping the decision boundary.
4. **Built-In Ternary Regularization (`~31%` Exact Zeros!):** Look at the weight distribution table above: across every single fold, **`~31%` of weights became exact `0`** (`34%` `-1`, `31%` `0`, `35%` `+1`). On a small `190`-patient medical dataset, 32-bit FP32 weights have billions of decimal values and can slightly overfit training patients. Restricting weights to `{-1, 0, +1}` acts like a strong **built-in regularizer**, improving Healthy sensitivity (`73.5% → 80.9%`), Precision across all 3 classes, Macro-F1 (`+2.14%`), and AUROC (`+1.33%`)!
5. **Real 2-Bit Disk Packing:** After QAT, shadow 32-bit weights are discarded and `4` ternary weights are bit-packed into every single `uint8` byte (`0.438 MB` real file!). The tiny `13.7 ms` CPU overhead vs FP32 (`47.7 ms` vs `34.0 ms`) is just Python unpacking of 2-bit weights into RAM — still **10× faster than our `< 500 ms` target**!

---

## 5. 30-Second Summary to Explain Out Loud
> *"We compared two compression methods across all 190 unseen patients. Blind 8-bit Post-Training Quantization (no retraining) shrank the model to 1.75 MB (2.66×) but dropped Macro-F1 by 3.62% (to 0.6208) due to uncompensated rounding error. In contrast, our final 1.58-bit Ternary model used gradual Quantization-Aware Training combined with Teacher Knowledge Distillation, packing 93.7% of weights into `{-1, 0, +1}` inside a real 0.438 MB file (10.63× smaller than FP32, 257× smaller than the Teacher). Because ~31% exact zeros act as strong regularization on small medical data, our 0.438 MB model actually beat 32-bit FP32 — hitting 77.37% accuracy, 0.6784 Macro-F1, 0.8625 AUROC, 52.9% Pneumonia sensitivity (0% drop), and 87.03% ICBHI score in just 47.7 ms on CPU."*
