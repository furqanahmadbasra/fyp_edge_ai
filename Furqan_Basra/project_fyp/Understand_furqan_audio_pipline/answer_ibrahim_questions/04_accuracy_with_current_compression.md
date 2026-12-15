# 4. Accuracy With Current Compression (How Quantization Affects Size, Speed & Clinical Performance)

> **Purpose of this guide:** Present all verified **clean `4 kHz` 5-fold results (`190` completely unseen patients, `0` patient leakage)** across **every compression stage** — from our `112.71 MB` Teacher down to our **`0.438 MB` 1.58-Bit Ternary Student** — and explain honestly **why 8-bit PTQ dropped accuracy while 1.58-bit QAT+KD actually improved it!**

---

## 1. Master Compression Results Table (**3-Class `Healthy/COPD/Pneumonia`**, All `190` Unseen Patients on Our **Final Clean `4 kHz` Dataset — NOT `16 kHz`**, 5-Fold Pooled, Argmax)

Source: [stage5b_part2_final_4way_thesis_report.txt](file:///D:/0_fyp/project_fyp/audio_pipeline/final_organized_ipynb_pipelines/outputs_of_those_ipynb_files/outputs_our_fyp_pipline/stage5b_part2_ternary_1_58bit_5fold_results_2026_12_09_09_59/stage5b_part2_final_4way_thesis_report.txt)

| Model Stage (`5 Folds`, `190` Unseen Patients, **3-Class**, Clean `4 kHz`) | Precision & Training Method | Real Disk Size | Compression vs. FP32 / Teacher | CPU Speed (5s) | Overall Accuracy | **Pooled Macro-F1** | Pooled AUROC (Mean Fold) | Pneumonia Recall (`17` pts) | Official ICBHI Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. `Mamba v2` Scratch** *(Our `1.21M` Mamba, **NO Teacher / NO Distillation**)* | Full Precision (`32-Bit FP32`), **From Scratch** | `4.66 MB` | `1×` / `24.2×` | **`23.1 ms`** *(PASS)* | `72.11%` (`137/190`) | `0.5693` *(Cal `0.6242`)* | `0.8448` (`0.8548`) | `17.6%` (`3/17` Arg / `52.9%` Cal) | — |
| **2. `Audio DASS-Small`** *(Parent / Teacher Pretrained Mamba, `29.5M`)* | Full Precision (`32-Bit FP32`), Pretrained (`2M+` AudioSet) | `112.71 MB` | — | `> 1,500 ms` *(FAIL)* | `77.37%` (`147/190`) | `0.6716` | **`0.8680`** | `47.1%` (`8/17`) | **`88.24%`** |
| **3. `Stage 5A` FP32 Student** *(Our `1.21M` Mamba, **Distilled**)* | Full Precision (`32-Bit FP32`) + **Knowledge Distillation** | `4.66 MB` | `1×` / `24.2×` | `34.0 ms` *(PASS)* | `75.26%` (`143/190`) | `0.6570` | `0.8492` (`0.8656`) | `52.9%` (`9/17`) | `83.19%` |
| **4. `Stage 5B-1` 8-Bit Student** *(Our `1.21M` Mamba, **INT8**)* | **8-Bit (`INT8`)** Dynamic **PTQ** *(no retraining)* | `1.75 MB` | `2.66×` / `64.4×` | `32.9 ms` *(PASS)* | `70.00%` (`133/190`) | `0.6208` | `0.8411` (`0.8559`) | **`64.7%`** (`11/17`) | `85.11%` |
| **5. `Stage 5B-2` 1.58-Bit Ternary (FINAL)** *(Our `1.21M` Mamba)* | **1.58-Bit Ternary (`{-1,0,+1}`)** QAT + **Distillation** *(2-Bit Packed)* | **`0.438 MB`** | **`10.63×` / `257.3×`!** | **`47.7 ms`** *(PASS)* | **`77.37%`** (`147/190`) | **`0.6784`** *(**#1 BEST!**)* | `0.8625` (**`0.8822`**) | `52.9%` (`9/17` Arg / `58.8%` Cal) | **`87.03%`** |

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

### A. Per-Class Performance (All `190` Unseen Patients, Argmax)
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
- **ICBHI (`96` pts):** **`84.38%` 3-class exact accuracy** (`81/96`) — Healthy `76.9%`, COPD `90.6%`, Pneumonia `50.0%` | **Secondary Patient-Level ICBHI Screening Score (`Healthy` vs. `Diseased`) = `87.03%`** (`Se = 97.1%`, `Sp = 76.9%` — *note: patient-level disease screening, distinct from 4-class cycle-level sound-event scores in ICBHI literature*).
- **KAUH (`48` pts):** **`70.83%`** (`34/48`) — Healthy `85.3%`, Pneumonia **`80.0%` (`4/5`)**, COPD `11.1%` (`1/9`, due to having only `9` total KAUH COPD patients across the whole dataset).
- **BRACETS (`46` pts):** **`69.57%`** (`32/46`) — Healthy `75.0%`, COPD `75.0%`, Pneumonia `33.3%`.

### D. Confidence Honesty (`ECE = 0.0466`) & `"Not Sure → Refer to Doctor"` Safety Gate
- **Expected Calibration Error (`10-bin ECE`):** **`0.0466`** on Raw `1.58-Bit` Softmax (`T = 1.0`, beating OOF Temp-Scaling `0.0565` and `Mamba v2` Scratch `0.0587`!).
- **Selective Referral Gate (`max(prob) < 0.65` → `UNCERTAIN_REFER_TO_DOCTOR`):** Diagnoses **`135/190` (`71.0%`)** confident patients at **`86.67%` Accuracy and `0.7452` Macro-F1**, while safely referring the `55` ambiguous patients (whose raw accuracy was only `54.55%`) to a human doctor!

---

## 4. Honest Trade-Offs & Why `1.58-Bit QAT + KD` Beat BOTH `8-Bit PTQ` AND `32-Bit FP32`

### Honest Notes We Openly Accept
1. **CPU speed (`47.7 ms` vs `32.9 ms` INT8 / `34.0 ms` FP32):** Our `0.438 MB` 1.58-bit model takes `13.7 ms` more than FP32 in Python simply because PyTorch unpacks the 2-bit packed bytes before matrix multiplication — still **`10.5×` faster than our `< 500 ms` limit!**
2. **Pneumonia recall (`52.9%` Arg / `58.8%` Cal vs. INT8's `64.7%`):** INT8 PTQ caught 2 more Pneumonia cases (`11/17`), **but** only because uncompensated rounding noise shifted Healthy/COPD logits toward Pneumonia — crashing Healthy recall from `73.5% → 61.8%` and overall Accuracy to `70.00%`. With only `17` Pneumonia patients across 3 hospitals, `52.9%–58.8%` sensitivity with `88.4%` specificity is far safer and better balanced.

### Why `1.58-Bit QAT + KD` Actually Improved Over `32-Bit FP32` (`0.6570 → 0.6784` Macro-F1!)
1. **Gradual Quantization-Aware Training (NOT Blind Rounding):** Starting from Stage 5A FP32 weights, we ramped ternary strength smoothly over Epochs `1–4` (`0.25 → 1.00`), then trained `93.7%` of weights (`1,130,496` params) strictly in `{-1, 0, +1}` + INT8 activations using Straight-Through Estimation (`STE`).
2. **Teacher Guidance Kept Active During QAT:** Soft Teacher targets (`55% KL`) + `768`-d feature alignment (`30% CosFeat`) prevented quantization noise from drifting the decision boundary.
3. **Built-In Ternary Regularization (`~31%` Exact Zeros):** Across every fold, `~31%` of weights naturally became exact `0` (`34% -1 / 31% 0 / 35% +1`). On a small `190`-patient dataset, this sparse ternary constraint stopped overfitting and boosted Healthy sensitivity (`73.5% → 80.9%`), Accuracy (`+2.11%`), Macro-F1 (`+2.14%`), and AUROC (`+1.33%`)!
4. **Real 2-Bit Disk Packing:** Shadow FP32 weights are discarded after QAT, `4` ternary weights are packed per byte (`0.438 MB` real file), reloaded from disk, and verified directly on all `190` unseen patients.

---

## 5. 30-Second Summary to Explain Out Loud
> *"Across all 190 unseen patients on our clean 4 kHz dataset, blind 8-bit Post-Training Quantization shrank the model to 1.75 MB (2.66×) but dropped Accuracy by 5.3% and Macro-F1 by 3.6% (to 0.6208) due to uncompensated rounding error. In contrast, our final 1.58-bit Ternary model used gradual Quantization-Aware Training with Audio DASS Teacher Distillation, packing 93.7% of weights into `{-1, 0, +1}` inside a real 0.438 MB file (10.63× smaller than FP32, 257× smaller than the Teacher). Thanks to ~31% exact-zero regularization and Teacher guidance, our 0.438 MB model actually beat 32-bit FP32 — achieving 77.37% Accuracy, 0.6784 Macro-F1, 0.8625 AUROC, 52.9% Pneumonia recall (0% drop), and 87.03% ICBHI score in 47.7 ms on laptop CPU."*
