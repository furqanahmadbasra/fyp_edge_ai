# All Actual `SincNet` Numbers (Verified From Saved Run Logs & Checkpoints)

> **Purpose:** A single, clean reference containing **ONLY our actual `SincNet` runs** across the entire project — both our **clean `4 kHz` Fixed `SincNet` ablations** (valid, zero-leakage) and our **historical `16 kHz` `SincNet` prototypes** (for context only). Every number below comes directly from saved output logs and `.pth` checkpoints on disk.

---

## 1. Quick Summary Table (All 5 Recorded `SincNet` Runs)

| Run Name | Sampling Rate | Backbone | Scope / Split | Params (FP32 Size) | Accuracy (Arg) | Macro-F1 (Arg) | AUROC | Pneumonia Recall | CPU Speed (Colab) | Status |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Fixed `4 kHz` `SincNet` + Mamba** *(Valid Clean Run `17_44`)* | `4 kHz` | `DualScaleCNN` + 4-Layer Mamba | **Fold 1** (`37` pts) | `1,654,789` (`6.31–6.35 MB`) | **`78.38%`** (`29/37`) | **`0.6518`** | `0.8884` | `33.33%` (`1/3`) | `110.3 ms` | **Clean Valid** |
| **2. Fixed `4 kHz` `SincNet` + `Transformer v3`** *(Valid Clean Run `07_14`)* | `4 kHz` | `DualScaleCNN` + Transformer | **Fold 1** (`37` pts) | `~1.64M` (`6.26–6.27 MB`) | `72.97%` (`27/37`) | **`0.6601`** | **`0.9061`** | **`66.67%`** (`2/3`) *(COPD `55%`)* | `29.1 ms` | **Clean Valid** |
| **3. First `4 kHz` `SincNet` + Mamba Attempt** *(Crashed Run `16_59`)* | `4 kHz` | `DualScaleCNN` + 4-Layer Mamba | **Fold 1** (`37` pts) | `1,654,789` | `43.24%` (`16/37`) *(Cal `67.57%`)* | `0.4037` *(Cal `0.5940`)* | `0.8102` | `33.33%` (`1/3`) | `51.3 ms` | **NaN at Ep 4** *(Dropped)* |
| **4. Old `16 kHz` `SincNet` + Mamba** *(Run 14 — Historical)* | `16 kHz` *(4× upsampled)* | `SincNet (k=251)` + CNN + Mamba | **5-Fold Avg** | — | `74.61%` | `0.5698` | `0.8344` | `23.5%` | `1,151.1 ms` | **Old `16 kHz`** *(Excluded)* |
| **5. Old `16 kHz` `SincNet` + `Transformer v1`** *(3-Fold — Historical)* | `16 kHz` *(4× upsampled)* | 3-Layer Transformer (`nhead=4`) | **3 Folds** (`113` pts) | `1,928,405` (`7.36 MB`) | `80.53%` (`91/113`) | `0.6710` | `0.8586` | `30.00%` (`3/10`) | — | **Old `16 kHz`** *(Excluded)* |

---

## 2. Clean `4 kHz` Fixed `SincNet` Runs (Valid, Zero Leakage, From Scratch FP32, NO KD)

### Run 1 — Fixed `4 kHz` `SincNet + DualScaleCNN + Mamba` (`2026_12_10_17_44`)
- **Output Folder:** [ablation_fixed_sincnet_4khz_fold1_scratch_results_2026_12_10_17_44](file:///D:/0_fyp/project_fyp/audio_pipeline/final_organized_ipynb_pipelines/outputs_of_those_ipynb_files/outputs_comparison_pipline/ablation_fixed_sincnet_4khz_fold1_scratch_results_2026_12_10_17_44/final_unseen_test_results.txt)
- **Notebook:** [ablation_fixed_sincnet_cnn_mamba_4khz_fold1_scratch.ipynb](file:///D:/0_fyp/project_fyp/audio_pipeline/final_organized_ipynb_pipelines/ipynb_file_comparison_pipline/ablation_fixed_sincnet_cnn_mamba_4khz_fold1_scratch.ipynb)
- **NFR Report:** [11_sincnet_mamba_fold1_nfr.txt](file:///D:/0_fyp/project_fyp/nfr_benchmark_suite/reports/11_sincnet_mamba_fold1_nfr.txt)
- **Run Setup:** Fold 1 (`37` unseen patients: `14` Healthy, `20` COPD, `3` Pneumonia) · `35` epochs · Best Epoch **`18/35`** (`ValScore = 0.7955`) · `SINCNET_LR = 2e-3`, Backbone `lr = 1e-3`, `FP32`-protected `FixedSincConv1d` · **Zero `NaN`s**.
- **Exact Parameter Breakdown:** `1,654,789` total (`6.31 MB` weights / `6.351 MB` `.pth` on disk):
  - `FixedSincConv1d`: `128` params (`64` filters, `k=251`, `50–1,950 Hz`, `Δf = 15.94 Hz`)
  - `GroupNormDualScaleFrontend`: `583,040` params (`k=3 || k=9`, strides `4, 2, 2` → `79` steps)
  - `4-Layer Bidirectional Mamba`: `1,019,904` params
  - `Norms / Embedding / Heads`: `51,717` params
- **Speed:** **`110.3 ms`** (`110.34 ms`) on Colab CPU *(Local Windows NFR run: `SKIPPED`)*
- **SincNet Cutoff Movement (Before → After):**
  - `Mean |d_low| = 24.01 Hz` (max **`128.83 Hz`**) | `Mean |d_high| = 23.64 Hz` (max **`126.06 Hz`**)
  - Average filter bandwidth sharpened from `58.30 Hz → 53.83 Hz` (`12/64` filters narrowed `> 10 Hz`).

**Exact Fold 1 Unseen Test Results (`37` Patients — Argmax = Val-Calibrated `tau* = 0.38`):**

| Class | Sensitivity (Recall) | Specificity | Precision | F1 | TP / FP / FN / TN | Confusion Matrix Row |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Healthy** (`14` pts) | `85.71%` | `86.96%` | `80.00%` | `0.8276` | `12 / 3 / 2 / 20` | `[12, 0, 2]` |
| **COPD** (`20` pts) | `80.00%` | `88.24%` | `88.89%` | `0.8421` | `16 / 2 / 4 / 15` | `[3, 16, 1]` |
| **Pneumonia** (`3` pts) | `33.33%` | `91.18%` | `25.00%` | `0.2857` | `1 / 3 / 2 / 31` | `[0, 2, 1]` |
| **Overall** (`37` pts) | **`78.38%` Acc** (`29/37`) | — | — | **`0.6518` Macro-F1** | **AUROC: `0.8884`** | — |

---

### Run 2 — Fixed `4 kHz` `SincNet + DualScaleCNN + Transformer v3` (`2026_12_12_07_14`)
- **Output Folder:** [transformer_v3_raw_waveform_sincnet_4khz_fold1_scratch_results_2026_12_12_07_14](file:///D:/0_fyp/project_fyp/audio_pipeline/final_organized_ipynb_pipelines/outputs_of_those_ipynb_files/outputs_comparison_pipline/transformer_v3_raw_waveform_sincnet_4khz_fold1_scratch_results_2026_12_12_07_14/final_unseen_test_results.txt)
- **Notebook:** [transformer_v3_raw_waveform_sincnet_cnn_4khz_fold1_scratch.ipynb](file:///D:/0_fyp/project_fyp/audio_pipeline/final_organized_ipynb_pipelines/ipynb_file_comparison_pipline/transformer_v3_raw_waveform_sincnet_cnn_4khz_fold1_scratch.ipynb)
- **Run Setup:** Fold 1 (`37` unseen patients) · `30` epochs · Best Epoch **`14/30`** (`ValScore = 0.7669`) · `SINCNET_LR = 2e-3` · `1.64M` params (`6.26 MB`).
- **Speed:** **`29.1 ms`** (`29.12 ms`) on Colab CPU.
- **SincNet Cutoff Movement:** `Mean |d_low| = 26.96 Hz` (max **`125.44 Hz`**) | `Mean |d_high| = 26.45 Hz` (max **`135.51 Hz`**).

**Exact Fold 1 Unseen Test Results (`37` Patients):**
- **Argmax:** **`72.97%` Acc (`27/37`)** | **Macro-F1: `0.6601`** | **AUROC: `0.9061`**
  - Healthy: **`100.00%`** (`14/14`), Spec `78.26%`, Prec `73.68%`, F1 `0.8485`, CM `[14, 0, 0]`
  - COPD: **`55.00%`** (`11/20` — *crashed!*), Spec `94.12%`, Prec `91.67%`, F1 `0.6875`, CM `[5, 11, 4]`
  - Pneumonia: **`66.67%`** (`2/3`), Spec `88.24%`, Prec `33.33%`, F1 `0.4444`, CM `[0, 1, 2]`
- **Val-Calibrated (`tau* = 0.43`):** `70.27%` Acc (`26/37`) | Macro-F1: `0.6377` | Healthy `100.0%` (`14/14`), COPD `50.0%` (`10/20`), Pneumonia `66.67%` (`2/3`).

---

### Run 3 — First Fixed `4 kHz` `SincNet + Mamba` Attempt (`2026_12_10_16_59` — NaN Crash)
- **Output Folder:** [ablation_fixed_sincnet_4khz_fold1_scratch_results_2026_12_10_16_59](file:///D:/0_fyp/project_fyp/audio_pipeline/code_and_outputs/audio_output_of_ipynb_runs/output_of_runnings/ablation_fixed_sincnet_4khz_fold1_scratch_results_2026_12_10_16_59/final_unseen_test_results.txt)
- **What Happened:** Training exploded to **`NaN` at Epoch 4** (high SincNet LR) and selected Best Epoch **`1/35`** (`ValScore = 0.5551`).
- **Exact Fold 1 Results:**
  - **Cutoff Shift:** `Mean |d_low| = 32.59 Hz` (max `117.90 Hz`) | `Mean |d_high| = 32.94 Hz` (max `122.63 Hz`)
  - **CPU Speed (Colab):** `51.3 ms` (`51.28 ms`)
  - **Argmax (`37` pts):** `43.24%` Acc (`16/37`) | Macro-F1 `0.4037` | AUROC `0.8102` (Healthy `64.29%`, COPD `30.00%`, Pneumonia `33.33%`)
  - **Val-Calibrated (`tau* = 0.39`):** `67.57%` Acc (`25/37`) | Macro-F1 `0.5940` (Healthy `100.0%`, COPD `50.0%`, Pneumonia `33.33%`)

---

## 3. Historical `16 kHz` `SincNet` Runs (Context Only — Excluded From Main Tables)

> **Why excluded:** Early `16 kHz` runs artificially upsampled `4 kHz` KAUH audio `4×` (creating empty `2–8 kHz` dead spectrum as a hospital leak cue) and used `BatchNorm1d`.

### Run 4 — Old `16 kHz` `SincNet + CNN + Mamba` (`Old Run 14`)
- **Recorded Reference:** Section C of [17_44/final_unseen_test_results.txt](file:///D:/0_fyp/project_fyp/audio_pipeline/final_organized_ipynb_pipelines/outputs_of_those_ipynb_files/outputs_comparison_pipline/ablation_fixed_sincnet_4khz_fold1_scratch_results_2026_12_10_17_44/final_unseen_test_results.txt)
- **5-Fold Avg Results:** **`74.61%` Acc** | **Macro-F1: `0.5698`** | **AUROC: `0.8344`** | **Pneumonia: `23.5%`** | **CPU Speed: `1,151.1 ms`** | Cutoff movement frozen (`< 0.01 Hz`), passband loudness crushed to `0.215`.

### Run 5 — Old `16 kHz` `SincNet + CNN + Transformer v1` (`transformer_v1`)
- **Output Folder:** [transformer_v1_fyp_audio_complete_results](file:///D:/0_fyp/project_fyp/audio_pipeline/final_organized_ipynb_pipelines/outputs_of_those_ipynb_files/outputs_comparison_pipline/transformer_v1_fyp_audio_complete_results/final_unseen_test_results.txt)
- **Model:** `1,928,405` params (`7.36 MB` FP32): `sinc` `320` params (`80.2–2,199 Hz`), `cnn_proj` `271,104`, `3`-layer Transformer (`nhead=4`, `dim_ff=560`) `1,655,696`, `heads` `1,285`.
- **3-Fold Pooled Argmax (`113` pts):** **`80.53%` Acc (`91/113`)** | **Macro-F1: `0.6710`** | **AUROC: `0.8586`**
  - `fold_1` (`37` pts): `86.49%` Acc | `0.7854` F1 | `0.9267` AUROC
  - `fold_2` (`40` pts): `77.50%` Acc | `0.5512` F1 | `0.8548` AUROC
  - `fold_3` (`36` pts): `77.78%` Acc | `0.6470` F1 | `0.8102` AUROC
  - Per-Class (Pooled Argmax): Healthy `82.05%` (`32/39`), COPD `87.50%` (`56/64`), Pneumonia `30.00%` (`3/10`).
- **3-Fold Pooled Val-Calibrated:** `77.88%` Acc (`88/113`) | Macro-F1: `0.6206` (Healthy `79.49%`, COPD `85.94%`, Pneumonia `20.00%`).
