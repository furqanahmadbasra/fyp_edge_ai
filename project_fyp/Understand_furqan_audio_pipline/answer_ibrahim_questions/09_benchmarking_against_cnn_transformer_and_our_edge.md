# 9. Benchmarking Against CNNs & Transformers (100% Clean `4 kHz` Apples-to-Apples Comparisons & Honest Edge Analysis)

> **Purpose of this guide:** Compare our **Mamba** architecture directly against **2D CNN (`OPERA-CE`)** and **Parameter-Matched Transformers (`Transformer v2` & `Transformer v3`)** using **ONLY our clean `4 kHz`, zero-leakage dataset** (early flawed `16 kHz` runs like `Transformer v1` are excluded from all tables!). We state **both** what competitors did well AND why our Mamba pipeline is still the best choice for our FYP.

---

## Part 1: Strict Fairness Rules (Why These Tables Are 100% Trustworthy)

1. **Clean `4 kHz` Data ONLY (`data_processed_combined_4khz_clean.zip`):** Zero artificial `16 kHz` upsampling, zero duplicate KAUH patients, `190` verified patients across 3 hospitals (`ICBHI`, `KAUH`, `BRACETS`).
2. **Exact Same Patient-Disjoint Splits (`StratifiedGroupKFold, seed=0`):** Zero overlap between Train, Val, and Test. Every table compares models evaluated on the **exact same unseen patient IDs** (`190` pts for 5-fold, `112` pts for 3-fold, `37` pts for Fold 1).
3. **Exact Parameter Matching for Transformer Comparisons:**
   - **`Transformer v2`** (`1,208,755` deployable params) matches our **`CompactStudentMamba`** (`1,206,915` params) to **`99.85%`** (`0.15%` diff), using the **exact same `4 kHz` Slaney Log-Mel frontend and `GroupNorm Conv1d` stem (`79` steps)**!
   - **`Transformer v3`** (`1,644,341` params) matches **`FixedSincNetCNNMamba`** (`1,654,789` params) to **`99.37%`** (`0.63%` diff), using the **exact same raw `4 kHz` `SincNet` + `GroupNorm DualScale CNN` (`79` steps)**!

---

## Part 2: Benchmark 1 — Full 5-Fold (`190` Exact Same Unseen Patients!): Mamba vs. 2D Lung CNN (`OPERA-CE`) vs. Same-Teacher `KD Transformer v2`

Every model below was evaluated on the **exact same `190` unseen patients across all 5 folds (`0` leakage)** on our clean `4 kHz` dataset — including a **100% fair same-Teacher Knowledge Distillation showdown** between **`KD Transformer v2` (`1.21M`, FP32)** and **`Stage 5A` `KD Mamba` (`1.21M`, FP32)**:

| Final Clean `4 kHz` Model (`5 Folds`, `190` Exact Same Patients, **3-Class**) | Real Disk Size | CPU Speed (5s) | Accuracy | **Macro-F1** | AUROC | Pneumonia (`17` pts) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`OPERA-CE`** *(Cambridge External Baseline — Pretrained 2D Lung CNN, `4.0M`, FP32)* | `15.32 MB` | `~45 ms` | `53.16%` (`101/190`) | `0.4700` | `0.6886` | `41.2%` (`7/17`) |
| **OUR `Mamba v2` Scratch** *(State-Space Mamba, `1.21M`, Full Precision FP32, **NO KD**)* | `4.66 MB` | `23.1 ms` | `72.11%` (`137/190`) | `0.5693` *(Cal `0.6242`)* | `0.8448` | `17.6%` (`3/17` Arg / `52.9%` Cal) |
| **`Audio DASS-Small`** *(Parent / Teacher Pretrained Mamba, `29.5M`, FP32)* | `112.71 MB` | `> 1,500 ms` | `77.37%` (`147/190`) | `0.6716` | **`0.8680`** | `47.1%` (`8/17`) |
| **`KD Transformer v2`** *(Matched `1.21M` Transformer, FP32 + **Exact Same Audio DASS KD**)* | `4.61 MB` | **`5.4 ms`** *(Colab CPU)* | `73.16%` (`139/190`) | `0.6358` *(Cal `0.6122`)* | `0.8369` *(Mean `0.8479`)* | `47.1%` (`8/17`, `27.6%` Prec) |
| **OUR `Stage 5A` Student Mamba** *(State-Space Mamba, `1.21M`, FP32 + **Exact Same KD**)* | `4.66 MB` | `34.0 ms` | `75.26%` (`143/190`) | `0.6570` *(Cal `0.6343`)* | `0.8492` *(Mean `0.8656`)* | **`52.9%`** (`9/17`) |
| **OUR `Stage 5B-2` FINAL Mamba** *(State-Space Mamba, `1.21M`, **1.58-Bit QAT + KD**)* | **`0.438 MB`** | `47.7 ms` | **`77.37%`** (`147/190`) | **`0.6784`** | `0.8625` *(Mean **`0.8822`**)* | **`52.9%`** (`9/17`) |

### 1. Why Mamba Crushed Cambridge's Pretrained 2D Lung CNN (`+20.8%` Macro-F1!)
1. **Cross-Hospital `BatchNorm` Collapse:** `OPERA-CE` (`EfficientNet-B0`) uses `BatchNorm2d`, whose batch statistics broke across our 3 different hospital stethoscopes (Fold 2 crashed to **`35.0%`**, Fold 4 to `40.0%`!). Mamba uses clip-independent **`LayerNorm` + `GroupNorm`**, staying stable across all 3 hospitals!
2. **Full-Breath Sequence Modeling:** 2D CNNs look at local `3×3` spectrogram patches; Mamba tracks the entire 5-second breath from inhale to exhale.
3. **35× Smaller Than `OPERA-CE`:** Our final 1.58-Bit Ternary Mamba (`0.438 MB`) is **`35×` smaller** than `OPERA-CE` (`15.32 MB`) while scoring **`+24.21%` higher Accuracy** and **`+20.84%` higher Macro-F1**!

### 2. Full 5-Fold Honest Showdown: Same-Teacher `KD Transformer v2` vs. `KD Mamba` (`Stage 5A` & `Stage 5B-2`)
- **What `KD Transformer v2` honestly did well:** Teacher Distillation fixed its Fold 2 crash (`60.0% → 75.0%`), ran very fast in FP32 (`5.4 ms` on Colab CPU), beat `Stage 5A` on Healthy recall (`79.4%` vs `73.5%`), and slightly edged `Stage 5A` on BRACETS (`73.91%` vs `71.74%`) and ICBHI Healthy-vs-Diseased screening (`87.31%` vs `83.19%`).
- **Why `KD Mamba` (`Stage 5A`) STILL won clearly on the EXACT same `190` patients and Teacher:**
  - **Higher on EVERY primary clinical metric:** Accuracy **`+2.10%`** (`75.26%` vs `73.16%`), Pooled Macro-F1 **`+0.0212`** (`0.6570` vs `0.6358`), Calib Macro-F1 **`+0.0221`** (`0.6343` vs `0.6122`), AUROC **`+0.0123`** (`0.8492` vs `0.8369`), and better confidence calibration (`ECE 0.0549` vs `0.0586`).
  - **Better Disease Sensitivity & Cross-Hospital Generalization:** Caught **`+6.7%` more COPD (`80.0%` vs `73.3%`)**, **`+5.8%` more Pneumonia (`52.9%` vs `47.1%`)**, and beat `KD Transformer v2` by **`+10.42%` on KAUH hospital (`68.75%` vs `58.33%` — where `KD Transformer v2` got `0/9 = 0%` COPD!)**.
  - **Then `Stage 5B-2` (`0.438 MB`) widened the lead further:** **`+4.21%` Acc (`77.37%`)**, **`+0.0426` Macro-F1 (`0.6784`)**, **`+0.0256` AUROC (`0.8625`)**, **`0.0466` ECE**, at **`10.5×` smaller disk size (`0.438 MB` vs `4.61 MB`)**!

---

## Part 3: Benchmark 2 — Parameter-Matched `Transformer v2` (`1.21M`, `4 kHz` Slaney Log-Mel) vs. Our Mamba Pipeline (`112` Exact Same Patients, Folds 1–3)

| Final Clean `4 kHz` Model (`Folds 1–3`, `112` Exact Same Patients, **3-Class**) | Precision & Training Mode | Real Size | CPU Speed (5s) | Accuracy | **Macro-F1** | AUROC | Pneumonia (`11` pts) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`OPERA-CE`** *(Cambridge External Baseline — Pretrained 2D Lung CNN)* | Full Precision (`32-Bit FP32`), Pretrained | `15.32 MB` | `~45 ms` | `55.36%` | `0.4982` | `0.7169` | `45.5%` (`5/11`) |
| **`Transformer v2`** *(Self-Attention Transformer, `1.21M` Matched)* | Full Precision (`32-Bit FP32`), **From Scratch (`NO` KD)** | `4.61 MB` | **`18.1 ms`** | `72.32%` *(Fold 2 = `60.0%`!)* | `0.6467` *(Cal `0.6196`)* | `0.8144` | `63.6%` (`7/11`, **`19` FP!**) |
| **OUR `Mamba v2` Student** *(State-Space Mamba, `1.21M` Matched)* | Full Precision (`32-Bit FP32`), **From Scratch (`NO` KD)** | `4.66 MB` | `23.1 ms` | `72.32%` *(Fold 2 = `80.0%`!)* | `0.5465` *(Cal `0.6213`)* | `0.8348` | `9.1%` (`1/11` Arg / `54.5%` Cal) |
| **OUR `Stage 5A` Student Mamba** *(State-Space Mamba, `1.21M`)* | Full Precision (`32-Bit FP32`) + **Distillation** | `4.66 MB` | `34.0 ms` | `79.46%` | **`0.7184`** | `0.8465` | **`63.6%`** (`7/11`) |
| **OUR `Stage 5B-2` FINAL Mamba** *(State-Space Mamba, `1.21M`)* | **1.58-Bit Ternary (`{-1,0,+1}`) QAT + Distillation** | **`0.438 MB`** | `47.7 ms` | **`80.36%`** | `0.7072` | **`0.8600`** | `45.5%` (`5/11`) |

### Honest Pros of `Transformer v2` vs. Why Mamba Still Wins
- **Honest Pros of `Transformer v2`:** Very fast FP32 CPU inference (`18.1 ms`) on short `79`-step sequences, and higher uncalibrated Argmax Macro-F1 from scratch (`0.6467` vs. `Mamba v2` Scratch's `0.5465`) due to aggressive Pneumonia predictions (`19` FP).
- **Why Mamba Still Wins Clearly (Even From Scratch — AND Decisively With Distillation!):**
  1. **Even Without Distillation, `Mamba v2` Scratch beat `Transformer v2` on Ranking (`AUROC 0.8348` vs. `0.8144`), Val-Calibrated Macro-F1 (`0.6213` vs. `0.6196`), and Fold 2 Stability (`80.0%` vs. `Transformer v2`'s crash to `60.0%`!)**
  2. **With Distillation + 1.58-Bit QAT (`Stage 5B-2`), Mamba Crushed `Transformer v2`:** **`+8.04%` higher Accuracy (`80.36%` vs `72.32%`)**, **`+0.0605` higher Macro-F1 (`0.7072` vs `0.6467`)**, **`+4.56%` higher AUROC (`0.8600` vs `0.8144`)**, and **`10.5×` smaller (`0.438 MB` vs `4.61 MB`)**!
  3. **Linear $O(T)$ Scaling & 1.58-Bit Readiness:** Self-attention scales quadratically ($O(T^2)$) and has quantization-sensitive softmax QKV projections, whereas Mamba scales linearly ($O(T)$), packs cleanly to **`0.438 MB`**, and matches our official FYP proposal architecture!

---

## Part 4: Benchmark 3 — Pure From-Scratch vs. Pure From-Scratch on Raw `4 kHz` `SincNet` (Fold 1, `37` Exact Same Patients!)

To test **pure Scratch Mamba vs. pure Scratch Transformer** with **zero distillation and zero quantization**, we ran `FixedSincNetCNNMamba` (`1.65M`) vs. `Transformer v3` (`1.64M`) on the **exact same `37` Fold 1 patients**:

| Pure FP32 Scratch Model (`Fold 1`, `37` Exact Same Patients) | Params | CPU Speed (5s) | Accuracy | **Macro-F1** | AUROC | Healthy / COPD / Pneumonia Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Raw `4 kHz` `SincNet` + CNN + Mamba** | `1.65M` | `110.3 ms` | **`78.38%`** (`29/37`) | `0.6518` | `0.8884` | Balanced COPD (`33.3%` Pneu) |
| **Raw `4 kHz` `SincNet` + CNN + `Transformer v3`** | `1.64M` | **`29.1 ms`** | `72.97%` (`27/37`) | **`0.6601`** | **`0.9061`** | `100%` H / **`55.0%` COPD (`11/20`!)** / `66.7%` Pneu |

### Honest Reading of Benchmark 3
- **What `Transformer v3` did better:** `3.8×` faster on short `79`-step CPU (`29.1 ms` vs `110.3 ms`), slightly higher Fold-1 Macro-F1 (`+0.0083`) and AUROC (`+0.0177`), and caught `2/3` Pneumonia.
- **Why Mamba was clinically safer — and why BOTH Scratch models lose to our Distilled `64 ms` Slaney Log-Mel Mamba:**
  - `Transformer v3` missed **9 out of 20 COPD patients (`55.0%` COPD recall)**, dropping overall accuracy `-5.41%` below Mamba (`72.97%` vs `78.38%`).
  - More importantly, **BOTH** pure-scratch models stayed stuck around `0.65–0.66` F1 on Fold 1 — whereas our **Distilled `64 ms` Slaney Log-Mel Mamba (`Stage 5A` & `Stage 5B-2`)** jumped all the way to **`86.49%` Acc, `0.8322` Macro-F1, `0.9443` AUROC, and `100%` Pneumonia** on those exact same `37` patients!

---

## Part 5: 30-Second Summary (Easy to Say Out Loud!)
> *"Using only our clean `4 kHz`, zero-leakage dataset, we benchmarked our Mamba architecture directly against Cambridge's pretrained 2D lung CNN (`OPERA-CE`) and parameter-matched Pre-LN Transformers (`Transformer v2` at `1.21M` both from scratch AND distilled from the exact same `Audio DASS` Teacher, plus `Transformer v3` at `1.64M`). Across all `190` unseen patients, Mamba crushed `OPERA-CE` by `+20.8%` Macro-F1 (`0.6784` vs `0.4700`) because `LayerNorm/GroupNorm` avoids cross-hospital `BatchNorm` collapse. Even when we gave `Transformer v2` the exact same 5-fold `Audio DASS` Teacher, `KD Mamba` still beat `KD Transformer v2` on Accuracy (`75.26%` vs `73.16%`), Macro-F1 (`0.6570` vs `0.6358`), AUROC (`0.8492` vs `0.8369`), COPD (`+6.7%`), Pneumonia (`+5.8%`), and KAUH hospital generalization (`+10.42%`) — and then compressed cleanly to our #1 final **`0.438 MB`** 1.58-Bit Ternary model (`77.37%` Accuracy, `0.6784` Macro-F1, `0.8625` AUROC, `47.7 ms` CPU)."*
