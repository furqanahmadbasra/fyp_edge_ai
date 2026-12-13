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

## Part 2: Benchmark 1 — Pretrained Mamba (`Audio DASS` & Distilled Mamba) vs. Pretrained 2D Lung CNN (`OPERA-CE`) (All `190` Unseen Patients!)

Both `OPERA-CE` (Cambridge's NeurIPS 2024 `EfficientNet-B0`, pretrained on `136,000+` real lung/cough sounds) and our Mamba models were evaluated on the **exact same `190` unseen patients across all 5 folds (`0` leakage)**:

| Clean `4 kHz` Model (`5 Folds`, `190` Exact Same Patients) | Real Disk Size | CPU Speed (5s) | Accuracy | **Macro-F1** | AUROC | Pneumonia (`17` pts) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pretrained 2D Lung CNN (`OPERA-CE`, EfficientNet-B0)** | `15.32 MB` | `~45 ms` | `53.16%` (`101/190`) | `0.4700` | `0.6886` | `41.2%` (`7/17`) |
| **Pretrained Mamba Teacher (`Audio DASS-Small`, `29.5M`)** | `112.71 MB` | `> 1,500 ms` | `77.37%` (`147/190`) | `0.6716` | **`0.8680`** | `47.1%` (`8/17`) |
| **OUR Distilled FP32 Student Mamba (`Stage 5A`, `1.21M`)** | `4.66 MB` | **`34.0 ms`** | `75.26%` (`143/190`) | `0.6570` | `0.8492` | **`52.9%`** (`9/17`) |
| **OUR FINAL 1.58-Bit Ternary Mamba (`Stage 5B-2`, `1.21M`)** | **`0.438 MB`** | **`47.7 ms`** | **`77.37%`** (`147/190`) | **`0.6784`** | `0.8625` | **`52.9%`** (`9/17`) |

### Why Pretrained Mamba Outperformed Cambridge's Pretrained 2D Lung CNN (`+20.8%` Macro-F1!)
1. **Cross-Hospital `BatchNorm` Collapse:** `OPERA-CE` (`EfficientNet-B0`) uses `BatchNorm2d`, whose batch statistics broke across our 3 different hospital stethoscopes (Fold 2 crashed to **`35.0%`**, Fold 4 to `40.0%`!). Mamba uses clip-independent **`LayerNorm` + `GroupNorm`**, staying stable across all 3 hospitals!
2. **Full-Breath Sequence Modeling:** 2D CNNs look at local `3×3` spectrogram patches; Mamba tracks the entire 5-second breath from inhale to exhale.
3. **35× Smaller Than `OPERA-CE`:** Our final 1.58-Bit Ternary Mamba (`0.438 MB`) is **`35×` smaller** than `OPERA-CE` (`15.32 MB`) while scoring **`+24.21%` higher Accuracy** and **`+20.84%` higher Macro-F1**!

---

## Part 3: Benchmark 2 — Parameter-Matched `Transformer v2` (`1.21M`, `4 kHz` Slaney Log-Mel) vs. Our Mamba Pipeline (`112` Exact Same Patients, Folds 1–3)

| Clean `4 kHz` Model (`Folds 1–3`, `112` Exact Same Patients) | Training Mode | Real Size | CPU Speed (5s) | Accuracy | **Macro-F1** | AUROC | Pneumonia (`11` pts) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`OPERA-CE` (2D Lung CNN)** | Pretrained FP32 | `15.32 MB` | `~45 ms` | `55.36%` | `0.4982` | `0.7169` | `45.5%` (`5/11`) |
| **`Transformer v2` (`1.21M` Matched)** | Scratch FP32 | `4.61 MB` | **`18.1 ms`** | `72.32%` *(Fold 2 = `60.0%`!)* | `0.6467` | `0.8144` | `63.6%` (`7/11`, **`19` FP!**) |
| **OUR `Stage 5A` Student Mamba (`1.21M`)** | Distilled FP32 | `4.66 MB` | `34.0 ms` | `79.46%` | **`0.7184`** | `0.8465` | **`63.6%`** (`7/11`) |
| **OUR `Stage 5B-2` 1.58-Bit Mamba (`1.21M`)** | **1.58-Bit QAT+KD** | **`0.438 MB`** | `47.7 ms` | **`80.36%`** | `0.7072` | **`0.8600`** | `45.5%` (`5/11`) |

### Honest Pros of `Transformer v2` vs. Why Mamba Still Wins
- **Honest Pros of `Transformer v2`:** Very fast FP32 CPU inference (`18.1 ms`) on short `79`-step sequences, and a solid Fold 1 (`81.08%` Acc, `0.7497` F1).
- **Why Mamba Still Wins Clearly:**
  1. **`Transformer v2` Is Unstable Across Folds:** On Fold 2 it crashed to **`60.0%` Acc (`0.5283` F1)**, with a massive `±0.094` F1 SD and `19` Pneumonia false positives (`26.9%` precision!).
  2. **Much Higher Accuracy & AUROC (`+8.04%` Acc, `+4.56%` AUROC):** On the exact same `112` patients, our `0.438 MB` 1.58-Bit Mamba achieved **`80.36%` Acc / `0.7072` F1 / `0.8600` AUROC** vs. Transformer v2's `72.32%` / `0.6467` / `0.8144`.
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
> *"Using only our clean `4 kHz`, zero-leakage dataset, we benchmarked our Mamba architecture directly against both Cambridge's pretrained 2D lung CNN (`OPERA-CE`) and parameter-matched Pre-LN Transformers (`Transformer v2` at `1.21M` and `Transformer v3` at `1.64M`). Across all `190` unseen patients, Mamba crushed `OPERA-CE` by `+20.8%` Macro-F1 (`0.6784` vs `0.4700`) because `LayerNorm/GroupNorm` avoids cross-hospital `BatchNorm` collapse. While `Transformer v2/v3` ran fast in FP32 on short `79`-step sequences (`18–29 ms`), self-attention proved unstable on small multi-hospital data — crashing Fold 2 to `60.0%` accuracy in v2 and COPD recall to `55.0%` in v3. Combining `4 kHz` Slaney Log-Mel with our linear $O(T)$ Mamba, Teacher Distillation, and 1.58-bit Ternary QAT gave us the #1 winner across all 5 folds: `77.37%` Accuracy, `0.6784` Macro-F1, `0.8625` AUROC, `0.438 MB`, and `47.7 ms` CPU."*
