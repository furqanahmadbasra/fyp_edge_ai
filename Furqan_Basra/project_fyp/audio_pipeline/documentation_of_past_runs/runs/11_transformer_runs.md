# Run 11 Report (Transformer v1): 3-Fold Patient-Disjoint `1+2+4` Benchmark & Matched-Parameter Mamba-3 Comparison

**Document Type:** Run Analysis & Retrospective  
**Archive File:** `D:\0_fyp\project_fyp\audio_pipeline\document\runs\11_transformer_runs.md`  
**Execution Timestamp:** `2026-12-02` (`notebook_updated_at: 2026-12-02 12:16:44 PKT`, `completed_at: 2026-12-02 12:10:05`)  
**Hardware Environment:** Google Colab `Tesla T4` (`cuda`, PyTorch FP32, Pre-LN Bidirectional Transformer Encoder with Native Flash/SDP Attention)  
**Artifact Storage Location:** [`transformer_v1_fyp_audio_complete_results\`](file:///D:/0_fyp/project_fyp/audio_pipeline/code/audio/output_of_runnings/transformer_v1_fyp_audio_complete_results/)

---

## 1. Executive Summary

This experiment tested a **parameter-matched Bidirectional Transformer Encoder (`1,928,405` params)** against our best Mamba-3 configuration (**Run 15**, `1,913,349` params, [`10_runs.md`](file:///D:/0_fyp/project_fyp/audio_pipeline/document/runs/10_runs.md)) on the exact same **113 unseen patients (`Folds 1–3`)**, identical front-end, and identical training hyperparameters:

1. **All-Time Highest Argmax Accuracy & Macro-F1:** Achieved **`80.53%` Pooled Argmax Accuracy (`91 / 113`)** and **`0.6710` Argmax Macro-F1** (`Mean Fold: 0.6612 ± 0.0961`), beating Run 15 (`78.76%` Acc, `0.6526` Argmax F1) by **`+1.77%`** accuracy and **`+0.0184`** F1.
2. **Stronger KAUH Generalization & Fold 3 Stability:** Fixed Run 15's Fold 3 dip (`77.78%` vs. `69.44%`) and raised KAUH hospital accuracy from `58.82%` (`20/34`) to **`64.71%` (`22/34`)** — lifting KAUH COPD from `1/10` to `4/10` and KAUH Pneumonia from `1/4` to `3/4`.
3. **Clear Trade-offs vs. Mamba-3 (Run 15):**
   * **Lower AUROC:** Pooled AUROC dropped **`-0.0310`** (`0.8586` vs. Mamba-3's `0.8896`; Mean Fold `0.8639` vs. `0.8957`).
   * **Collapsed Calibrated Pneumonia Recall:** Val-Calibrated ($\tau^*$) Pneumonia sensitivity fell to **`20.00%` (`2/10`, `Calib F1 = 0.6206`)** vs. Mamba-3's **`60.00%` (`6/10`, `Calib F1 = 0.6648`)**, and Transformer missed **all `0/6`** Pneumonia patients in `BRACETS + ICBHI`.
   * **42% Slower on T4 GPU:** Took **`99.4 min`** (`~33.1 min/fold`) vs. Mamba-3's **`70.0 min`** (`~23.3 min/fold`).

---

## 2. System Architecture, Dataset Splits & Training Configuration

### 2.1 Complete Model Architecture (`1,928,405` Params | `7.36 MB` FP32)
*Sources: [model_parameters_size.txt](file:///D:/0_fyp/project_fyp/audio_pipeline/code/audio/output_of_runnings/transformer_v1_fyp_audio_complete_results/model_parameters_size.txt), [run_config_and_summary.json](file:///D:/0_fyp/project_fyp/audio_pipeline/code/audio/output_of_runnings/transformer_v1_fyp_audio_complete_results/run_config_and_summary.json)*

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
  3 × Pre-LN Bidirectional Transformer Encoder (nhead=4, ff=560)         [1,655,696 params]
                         │
                         ▼
  MaskedMeanTopKPooling → Dropout(0.2) → Main (3) + Aux Concept (2)     [1,285 params]
```

* **Total Trainable Parameters:** **`1,928,405`** (`7.36 MB` FP32) — matched to Run 15 Mamba-3 (`1,913,349`) within `+0.79%`.
* **Sequence Backend:** `Pre-LN Bidirectional Transformer Encoder (PyTorch Native Flash/SDP Attention)` (`num_transformer_blocks=3`, `nhead=4`, `dim_feedforward=560`).
* **SincNet Band Range (Initial & Post-Training):** `80.2 Hz - 2199.0 Hz`.
* **Overall Saved Best Checkpoint:** [best_audio_transformer_model.pth](file:///D:/0_fyp/project_fyp/audio_pipeline/code/audio/output_of_runnings/transformer_v1_fyp_audio_complete_results/best_audio_transformer_model.pth) (`fold_3`, Epoch 24, `ValScore = 0.8685`).

### 2.2 Training Configuration & Patient-Disjoint 3-Fold Splits
*Sources: [run_config_and_summary.txt](file:///D:/0_fyp/project_fyp/audio_pipeline/code/audio/output_of_runnings/transformer_v1_fyp_audio_complete_results/run_config_and_summary.txt), [dataset_and_hospital_breakdown.txt](file:///D:/0_fyp/project_fyp/audio_pipeline/code/audio/output_of_runnings/transformer_v1_fyp_audio_complete_results/dataset_and_hospital_breakdown.txt)*

* **Hyperparameters:** `eval_mode = cv`, `folds_run = [1, 2, 3]`, `epochs = 25`, `batch_size = 16`, `learning_rate = 1e-4`, `weight_decay = 0.1`, `label_smoothing = 0.05`, `aux_concept_weight = 0.2`, `warmup_epochs = 8`, `seed = 42`.
* **Zero Patient Leakage Verified (Exact Same Splits as Run 15):**

| Fold | Runtime | Best Ep | Train (`pts` / `chunks`) | Validation (`pts` / `chunks`) | Unseen Test (`pts` / `chunks`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **Fold 1** | `33.5 min` | `Ep 14` | `116` (`40H / 66C / 10P`) / `4,484` | `40` (`15H / 21C / 4P`) / `1,579` | `37` (`14H / 20C / 3P`) / `1,385` |
| **Fold 2** | `32.8 min` | `Ep 14` | `117` (`44H / 63C / 10P`) / `4,435` | `36` (`10H / 23C / 3P`) / `1,434` | `40` (`15H / 21C / 4P`) / `1,579` |
| **Fold 3** | `33.1 min` | `Ep 24` | `116` (`44H / 61C / 11P`) / `4,413` | `41` (`15H / 23C / 3P`) / `1,601` | `36` (`10H / 23C / 3P`) / `1,434` |
| **Total Test** | **`99.4 min`** | — | — | — | **`113` unseen pts (`4,398` chunks)** |

*Training Stability Note:* Unlike Mamba-3's Epoch 1 loss spike (`6.34–11.62`), the Transformer started smoothly (`fold_1` Ep 1 `TrLoss = 1.1742`) and reached `fold_1` best checkpoint at Ep 14 (`Val F1 = 0.7302`, `Val AUROC = 0.8591`, `ValScore = 0.8204`) and `fold_3` best at Ep 24 (`ValScore = 0.8685`).

---

## 3. Final Unseen Test Evaluation (`113` Patients Across 3 Folds)
*Sources: [final_unseen_test_results.txt](file:///D:/0_fyp/project_fyp/audio_pipeline/code/audio/output_of_runnings/transformer_v1_fyp_audio_complete_results/final_unseen_test_results.txt), [patient_predictions_report.txt](file:///D:/0_fyp/project_fyp/audio_pipeline/code/audio/output_of_runnings/transformer_v1_fyp_audio_complete_results/patient_predictions_report.txt)*

### 3.1 Per-Fold Unseen Test Breakdown

| Fold | Best Ep | Pts | Argmax Acc | Argmax Macro-F1 | AUROC | Calib `tau*` | Calib Acc | Calib Macro-F1 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fold 1** | `Ep 14` | `37` | **`86.49%`** | **`0.7854`** | **`0.9267`** | `0.40` | `81.08%` | `0.6635` |
| **Fold 2** | `Ep 14` | `40` | `77.50%` | `0.5512` | `0.8548` | `0.58` | `77.50%` | `0.5512` |
| **Fold 3** | `Ep 24` | `36` | **`77.78%`** | **`0.6470`** | `0.8102` | `0.33` | `75.00%` | `0.6259` |
| **Mean ± SD** | — | — | `80.59%` | **`0.6612 ± 0.0961`** | `0.8639 ± 0.0480` | — | — | `0.6135 ± 0.0467` |

### 3.2 Pooled Out-of-Fold Metrics (`113` Unseen Patients)

* **Section A — Pooled Standard Argmax (Recommended Rule):**
  * **Overall Accuracy:** **`80.53%`** (`91 / 113` patients) | **Macro-F1:** **`0.6710`** | **AUROC:** **`0.8586`**
  * Per-Class Breakdown:
    | Class | n | Sens | Spec | Prec | F1 | `TP/FP/FN/TN` | CM Row `[H, C, P]` |
    |---|---:|---:|---:|---:|---:|---|---|
    | **Healthy** | 39 | `82.05%` | `93.24%` | `86.49%` | `0.8421` | `32/5/7/69` | `[32, 5, 2]` |
    | **COPD** | 64 | `87.50%` | `77.55%` | `83.58%` | `0.8550` | `56/11/8/38` | `[4, 56, 4]` |
    | **Pneumonia** | 10 | `30.00%` | `94.17%` | `33.33%` | `0.3158` | `3/6/7/97` | `[1, 6, 3]` |

* **Section B — Pooled Val-Calibrated ($\tau^*$):**
  * **Overall Accuracy:** `77.88%` (`88 / 113` patients) | **Macro-F1:** `0.6206` | **AUROC:** `0.8586`
  * Per-Class Breakdown:
    | Class | n | Sens | Spec | Prec | F1 | `TP/FP/FN/TN` | CM Row `[H, C, P]` |
    |---|---:|---:|---:|---:|---:|---|---|
    | **Healthy** | 39 | `79.49%` | `91.89%` | `83.78%` | `0.8158` | `31/6/8/68` | `[31, 5, 3]` |
    | **COPD** | 64 | `85.94%` | `77.55%` | `83.33%` | `0.8462` | `55/11/9/38` | `[4, 55, 5]` |
    | **Pneumonia** | 10 | `20.00%` | `92.23%` | `20.00%` | `0.2000` | `2/8/8/95` | `[2, 6, 2]` |

### 3.3 Cross-Hospital Accuracy (`113` Patients, Argmax)
* **BRACETS:** **`23/26 (88.46%)`** — Healthy `6/6 (100.00%)`, COPD `17/17 (100.00%)`, **Pneumonia `0/3 (0.00%)`**
* **ICBHI:** **`46/53 (86.79%)`** — Healthy `11/13 (84.62%)`, COPD `35/37 (94.59%)`, **Pneumonia `0/3 (0.00%)`**
* **KAUH:** **`22/34 (64.71%)`** — Healthy `15/20 (75.00%)`, COPD `4/10 (40.00%)`, Pneumonia `3/4 (75.00%)`

---

## 4. Direct Comparison vs. Best Mamba-3 (`Run 15`) & Scientific Verdict

| Metric | **Transformer v1** | **Run 15 (Best Mamba-3)** | Winner |
|---|---:|---:|---|
| **Parameters** | `1,928,405` (`7.36 MB`) | `1,913,349` (`7.30 MB`) | Matched (`+0.79%`) |
| **3-Fold Runtime (T4 GPU)** | `99.4 min` | **`70.0 min`** | **Mamba-3 (`30%` faster)** |
| **Argmax Accuracy** | **`80.53%`** (`91/113`) | `78.76%` (`89/113`) | **Transformer (`+1.77%`)** |
| **Argmax Macro-F1** | **`0.6710`** | `0.6526` | **Transformer (`+0.0184`)** |
| **Pooled AUROC** | `0.8586` | **`0.8896`** | **Mamba-3 (`+0.0310`)** |
| **Calibrated Macro-F1** | `0.6206` | **`0.6648`** | **Mamba-3 (`+0.0442`)** |
| **Pneumonia Recall (Argmax / Calib)** | `30%` / `20%` (`2/10`) | `30%` / **`60%`** (`6/10`) | **Mamba-3 (Calibrated)** |
| **KAUH Accuracy** | **`64.71%`** (`22/34`) | `58.82%` (`20/34`) | **Transformer (`+5.89%`)** |

* **Key Conclusion for Our FYP:** With our **SincNet + DualScale CNN** front-end extracting strong local acoustic features, the ~1.9M **Transformer** wins on hard-decision **Argmax Accuracy (`80.53%`)** and **Macro-F1 (`0.6710`)**, while **Mamba-3** delivers **superior class ranking (`0.8896` vs. `0.8586` AUROC), 3× better calibrated rare-class Pneumonia recall (`60%` vs. `20%`), and 30% faster GPU training (`70.0 min` vs. `99.4 min`)**.
