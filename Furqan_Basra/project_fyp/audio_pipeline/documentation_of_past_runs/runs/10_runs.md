# Run 10 Report (Notebook Execution Run 15 — Best Mamba-3 Run): 3-Fold Patient-Disjoint `1+2+4` Benchmark, Peak `0.8896` AUROC & `60%` Calibrated Pneumonia Recall

**Document Type:** Run Analysis & Retrospective  
**Archive File:** `D:\0_fyp\project_fyp\audio_pipeline\document\runs\10_runs.md` *(Documents our best overall Mamba-3 notebook execution, logged as **Run 15**)*  
**Execution Timestamp:** `2026-11-30` (`notebook_updated_at: 2026-11-30 09:09:19 PKT`, `completed_at: 2026-11-30 05:24:02`)  
**Hardware Environment:** Google Colab `Tesla T4` (`cuda`, PyTorch FP32, Official Mamba-3 + GPU Parallel Associative Scan)  
**Artifact Storage Location:** [`fyp_audio_mamba3_complete_results_11_30_10_27_am\`](file:///D:/0_fyp/project_fyp/audio_pipeline/code/audio/output_of_runnings/fyp_audio_mamba3_complete_results_11_30_10_27_am/)

---

## 1. Executive Summary

This experiment stands as our **strongest overall Mamba-3 run** across probability separation, calibrated rare-class Pneumonia detection, and compute efficiency on the leak-free multi-center `1+2+4` cohort (**ICBHI + KAUH + BRACETS**, no `TR`):

1. **Best Class Separation (AUROC) Achieved:** Reached **`0.8896` Pooled AUROC** and **`0.8957 ± 0.0197` Mean Fold AUROC** across **113 completely unseen out-of-fold patients** (`3` folds), beating Run 11 (`0.8107` / `0.8324`), Run 12 (`0.8580`), Run 13 (`0.8489`), Run 14 (`0.8344`), Compact v2 (`0.8060`), and Transformer v1 (`0.8586`).
2. **Highest Minority-Class Pneumonia Recall (`60.00%`):** With validation-calibrated thresholding ($\tau^*$), Pneumonia sensitivity jumped to **`6 / 10` (`60.00%`, `F1 = 0.3529`, `Calibrated Macro-F1 = 0.6648`)** — triple the calibrated Pneumonia recall of our Transformer v1 baseline (`20.00%`). Even under strict Argmax, Mamba-3 detected Pneumonia across **all three hospitals** (`1/3` BRACETS, `1/3` ICBHI, `1/4` KAUH).
3. **Strong 3-Fold Argmax & 2-Fold Consistency:** Achieved **`78.76%` Pooled Argmax Accuracy (`89 / 113`)** and **`0.6526` Argmax Macro-F1** across all 113 patients. On the matching `Folds 1+2` subset (`77` patients), it reached **`83.12%` Acc / `0.7155` Macro-F1 / `0.9075` AUROC** — up `+5.20%` over Run 11 (`77.92%`).
4. **30% Faster Than Matched-Param Transformer:** Completed all 3 folds in **`70.0 min` total** (`~23.3 min/fold`) vs. `99.4 min` (`~33.1 min/fold`) for our parameter-matched `1.93M` Transformer v1 on the exact same `Tesla T4` GPU.

---

## 2. System Architecture, Dataset Splits & Training Configuration

### 2.1 Complete Model Architecture (`1,913,349` Params | `7.30 MB` FP32)
*Sources: [model_parameters_size.txt](file:///D:/0_fyp/project_fyp/audio_pipeline/code/audio/output_of_runnings/fyp_audio_mamba3_complete_results_11_30_10_27_am/model_parameters_size.txt), [run_config_and_summary.txt](file:///D:/0_fyp/project_fyp/audio_pipeline/code/audio/output_of_runnings/fyp_audio_mamba3_complete_results_11_30_10_27_am/run_config_and_summary.txt)*

```text
Raw 1D Audio Waveform: 16 kHz, 5.0 s [B, 1, 80000]
                         │
                         ▼
  SincNet (80 Learnable Bandpass Filters: 80.2 – 2199.0 Hz) + ChunkNorm  [320 params]
                         │
                         ▼
  DualScale CNN (Fast k=3 + Slow k=9) + 1x1 Fusion + Linear Proj        [271,104 params]
                         │
                         ▼
  4 × Mamba-3 Residual Blocks (GPU Parallel Associative Scan)           [1,640,640 params]
                         │
                         ▼
  MaskedMeanTopKPooling → Dropout(0.2) → Main (3) + Aux Concept (2)     [1,285 params]
```

* **Total Trainable Parameters:** **`1,913,349`** (`7.30 MB` FP32)
* **Backend:** `Official Mamba3 + GPU Parallel Associative Scan (Active)`
* **SincNet Band Range (Initial & Post-Training):** `80.2 Hz - 2199.0 Hz`
* **Overall Saved Best Checkpoint:** [best_audio_mamba3_model.pth](file:///D:/0_fyp/project_fyp/audio_pipeline/code/audio/output_of_runnings/fyp_audio_mamba3_complete_results_11_30_10_27_am/best_audio_mamba3_model.pth) (`fold_3`, Epoch 23, `ValScore = 0.8396`)

### 2.2 Training Configuration & Patient-Disjoint 3-Fold Splits
*Sources: [run_config_and_summary.json](file:///D:/0_fyp/project_fyp/audio_pipeline/code/audio/output_of_runnings/fyp_audio_mamba3_complete_results_11_30_10_27_am/run_config_and_summary.json), [dataset_and_hospital_breakdown.txt](file:///D:/0_fyp/project_fyp/audio_pipeline/code/audio/output_of_runnings/fyp_audio_mamba3_complete_results_11_30_10_27_am/dataset_and_hospital_breakdown.txt)*

* **Hyperparameters:** `eval_mode = cv`, `folds_run = [1, 2, 3]`, `epochs = 25`, `batch_size = 16`, `learning_rate = 1e-4`, `weight_decay = 0.1`, `label_smoothing = 0.05`, `aux_concept_weight = 0.2`, **`warmup_epochs = 8`**, `seed = 42`.
* **Zero Patient Leakage Verified:**

| Fold | Runtime | Best Ep | Train (`pts` / `chunks`) | Validation (`pts` / `chunks`) | Unseen Test (`pts` / `chunks`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **Fold 1** | `23.6 min` | `Ep 10` | `116` (`40H / 66C / 10P`) / `4,484` | `40` (`15H / 21C / 4P`) / `1,579` | `37` (`14H / 20C / 3P`) / `1,385` |
| **Fold 2** | `23.1 min` | `Ep 15` | `117` (`44H / 63C / 10P`) / `4,435` | `36` (`10H / 23C / 3P`) / `1,434` | `40` (`15H / 21C / 4P`) / `1,579` |
| **Fold 3** | `23.3 min` | `Ep 23` | `116` (`44H / 61C / 11P`) / `4,413` | `41` (`15H / 23C / 3P`) / `1,601` | `36` (`10H / 23C / 3P`) / `1,434` |
| **Total Test** | **`70.0 min`** | — | — | — | **`113` unseen pts (`4,398` chunks)** |

---

## 3. Complete Training Progression Across Folds 1–3
*Source: [training_results.txt](file:///D:/0_fyp/project_fyp/audio_pipeline/code/audio/output_of_runnings/fyp_audio_mamba3_complete_results_11_30_10_27_am/training_results.txt)*

| Fold | Ep 01 `TrLoss → VaLoss` | Best Checkpoint Epoch | Best Val Macro-F1 | Best Val AUROC | Best Val Score | Best Val Recalls `[H, C, P]` | End Ep 25 `TrLoss / ValScore` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fold 1** | `10.9747 → 1.4784` | **Ep 10** | `0.6632` | `0.8610` | `0.8016` | `[0.87, 0.71, 0.50]` | `0.2807` / `0.7453` |
| **Fold 2** | `11.6227 → 0.8151` | **Ep 15** *(also strong Ep 11 `0.8271`)* | `0.7081` | `0.8812` | `0.8292` | `[0.80, 0.78, 0.67]` | `0.3359` / `0.7693` |
| **Fold 3** | `6.3373 → 1.1669` | **Ep 23** *(earlier peaks Ep 11 `0.8354`, Ep 18 `0.8362`)* | `0.6979` | `0.9003` | **`0.8396`** | `[0.80, 0.91, 0.33]` | `0.2824` / `0.8375` |

*Notable training behavior:* Epoch 1 `TrLoss` exhibited an initial transient spike (`6.34–11.62`) before dropping cleanly below `1.34` by Epoch 2, after which `warmup_epochs = 8` prevented premature checkpoint selection during noisy warmup epochs (`Ep 2–7`).

---

## 4. Final Unseen Test Evaluation (`113` Patients Across 3 Folds)
*Sources: [final_unseen_test_results.txt](file:///D:/0_fyp/project_fyp/audio_pipeline/code/audio/output_of_runnings/fyp_audio_mamba3_complete_results_11_30_10_27_am/final_unseen_test_results.txt), [patient_predictions_report.txt](file:///D:/0_fyp/project_fyp/audio_pipeline/code/audio/output_of_runnings/fyp_audio_mamba3_complete_results_11_30_10_27_am/patient_predictions_report.txt)*

### 4.1 Per-Fold Unseen Test Breakdown

| Fold | Best Ep | Pts | Argmax Acc | Argmax Macro-F1 | AUROC | Calib `tau*` | Calib Acc | Calib Macro-F1 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fold 1** | `Ep 10` | `37` | **`83.78%`** | **`0.7460`** | **`0.9144`** | `0.31` | `72.97%` | `0.6409` |
| **Fold 2** | `Ep 15` | `40` | **`82.50%`** | `0.6823` | **`0.9041`** | `0.37` | `82.50%` | **`0.7294`** |
| **Fold 3** | `Ep 23` | `36` | `69.44%` | `0.4954` | `0.8685` | `0.11` | `69.44%` | `0.6016` |
| **Mean ± SD** | — | — | `78.57%` | `0.6413 ± 0.1063` | **`0.8957 ± 0.0197`** | — | — | **`0.6573 ± 0.0535`** |

### 4.2 Pooled Out-of-Fold Metrics (`113` Unseen Patients)

* **Section A — Pooled Standard Argmax:**
  * **Overall Accuracy:** **`78.76%`** (`89 / 113` patients) | **Macro-F1:** **`0.6526`** | **AUROC:** **`0.8896`**
  * Per-Class Breakdown:
    | Class | n | Sens | Spec | Prec | F1 | `TP/FP/FN/TN` | CM Row `[H, C, P]` |
    |---|---:|---:|---:|---:|---:|---|---|
    | **Healthy** | 39 | `87.18%` | `89.19%` | `80.95%` | `0.8395` | `34/8/5/66` | `[34, 3, 2]` |
    | **COPD** | 64 | `81.25%` | `85.71%` | `88.14%` | `0.8455` | `52/7/12/42` | `[5, 52, 7]` |
    | **Pneumonia** | 10 | `30.00%` | `91.26%` | `25.00%` | `0.2727` | `3/9/7/94` | `[3, 4, 3]` |

* **Section B — Pooled Val-Calibrated ($\tau^*$) — Recommended Rule:**
  * **Overall Accuracy:** `75.22%` (`85 / 113` patients) | **Macro-F1:** **`0.6648`** | **AUROC:** **`0.8896`**
  * Per-Class Breakdown:
    | Class | n | Sens | Spec | Prec | F1 | `TP/FP/FN/TN` | CM Row `[H, C, P]` |
    |---|---:|---:|---:|---:|---:|---|---|
    | **Healthy** | 39 | `76.92%` | `93.24%` | `85.71%` | `0.8108` | `30/5/9/69` | `[30, 3, 6]` |
    | **COPD** | 64 | `76.56%` | `89.80%` | `90.74%` | `0.8305` | `49/5/15/44` | `[3, 49, 12]` |
    | **Pneumonia** | 10 | **`60.00%`** | `82.52%` | `25.00%` | **`0.3529`** | **`6/18/4/85`** | `[2, 2, 6]` |

### 4.3 Cross-Hospital Accuracy & Pneumonia Patient Ledger

* **Cross-Hospital Argmax (`113` Patients):**
  * **BRACETS:** **`23/26 (88.46%)`** — Healthy `5/6 (83.33%)`, COPD `17/17 (100.00%)`, Pneumonia `1/3 (33.33%)`
  * **ICBHI:** **`46/53 (86.79%)`** — Healthy `11/13 (84.62%)`, COPD `34/37 (91.89%)`, Pneumonia `1/3 (33.33%)`
  * **KAUH:** **`20/34 (58.82%)`** — Healthy `18/20 (90.00%)`, COPD **`1/10 (10.00%)`**, Pneumonia `1/4 (25.00%)`

* **All `10` Unseen Pneumonia Test Patients:**
  * **Argmax Correct (`3/10`):** `BRACETS_061` (`P=0.4320`), `KAUH_036` (`P=0.6027`), ICBHI `135` (`P=0.5602`).
  * **Val-Calibrated Additional Catches (`+3` → `6/10` total):** `BRACETS_071` (`P=0.3925 > 0.37`), `BRACETS_060` (`P=0.3356 > 0.11`), `KAUH_041` (`P=0.2625 > 0.11`).
  * **Missed Under Both Rules (`4/10`):** `KAUH_069`, ICBHI `140`, ICBHI `191`, `KAUH_018`.

---

## 5. Key Takeaways & Remaining Bottlenecks

1. **Why Run 15 Is Our Best Mamba-3 Configuration:** Keeping `batch_size = 16`, restoring `warmup_epochs = 8`, and avoiding Run 14's overly aggressive `max_patient_ratio = 16.0` + spectral tilt boosted `Folds 1+2` accuracy from `72.73%` (Run 14) / `74.03%` (Run 13) / `77.92%` (Run 11) all the way up to **`83.12%` (`F1 = 0.7155`, `AUROC = 0.9075`)** and achieved our all-time highest **`0.8896` 3-fold AUROC** and **`60%` calibrated Pneumonia recall**.
2. **Primary Remaining Failures:**
   * **Fold 3 KAUH COPD Collapse:** KAUH COPD recall was only `1/10` (`10.00%`) under Argmax, dragging Fold 3 down to `69.44%` Acc (`F1 = 0.4954`).
   * **Precision Trade-off on Calibrated Thresholds:** Raising Pneumonia sensitivity to `60%` (`6/10`) increased Pneumonia false positives (`FP = 18`), holding calibrated accuracy at `75.22%` vs. `78.76%` Argmax.
3. **Post-Run-15 Comparison:** Subsequent ablation testing with a compact `457,877`-param Mamba-3 (`Compact v2`) dropped to `73.50%` Acc / `0.8060` AUROC, while a `1,928,405`-param Pre-LN Transformer Encoder (`Transformer v1`) beat Argmax Accuracy (`80.53%`, `0.6710` F1) and KAUH COPD (`4/10`) at the cost of lower AUROC (`0.8586`), collapsed calibrated Pneumonia recall (`20%`), and `42%` slower GPU training (`99.4 min`).
