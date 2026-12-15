# Run 9 Report (Notebook Execution Run 11): Multi-Center `1+2+4` Scaling (ICBHI + KAUH + BRACETS), Patient-Disjoint 2-Fold CV & First Unseen Pneumonia Detection

**Document Type:** Run Analysis & Retrospective  
**Archive File:** `D:\0_fyp\project_fyp\audio_pipeline\document\runs\9_runs.md` *(Documents the notebook run logged internally as **RUN 11**)*  
**Execution Timestamp:** `2026-11-26` (Notebook updated `18:57:47 PKT`; results archived `23:19:52 PKT`)  
**Hardware Environment:** Google Colab GPU (PyTorch FP32, vectorized Mamba-3 scan)  
**Artifact Storage Location:** [`fyp_audio_mamba3_complete_results_11_26_11_19\`](file:///D:/0_fyp/project_fyp/audio_pipeline/code/audio/output_of_runnings/fyp_audio_mamba3_complete_results_11_26_11_19/)

---

## 1. Executive Summary

This experiment is our **highest-performing and most methodologically rigorous run to date**:
1. **Removed the `Respiratory@TR` Chest-Vest Shortcut:** Replaced `TR` with **BRACETS (`3M Littmann 3200`)**, making the active training/evaluation corpus 100% handheld electronic chest-wall stethoscope recordings (**ICBHI + KAUH + BRACETS = `1+2+4`**).
2. **Expanded Patient-Disjoint Testing (`3.2×` larger):** Evaluated on **`77` completely unseen out-of-fold patients (`2,964` chunks)** across **Fold 1 (`37` pts)** and **Fold 2 (`40` pts)** using `StratifiedGroupKFold` (zero patient leakage), up from `24` patients in earlier single-split runs.
3. **New All-Time High Multi-Class Metrics (Pooled Argmax):**
   * **Test Accuracy:** **`77.92%`** (`60 / 77` unseen patients correct; up from `70.83%` in Run 8 and `66.67%` in Run 9/v3)
   * **Macro-F1:** **`0.6394`** (Mean fold `0.6402 ± 0.0251`; up `+0.1468` over Run 8's `0.4926`)
   * **Multiclass AUROC:** **`0.8107`** (Mean fold `0.8324 ± 0.0513`; up from `0.7661` in Run 9/v3)
   * **Healthy Sensitivity / Specificity:** **`72.41%` / `95.83%`** (`F1 = 0.8077`) — all-time highest Healthy performance with **zero COPD patients misclassified as Healthy (`0 / 41`)**
   * **Pneumonia Sensitivity:** **`28.57%`** (`2 / 7` patients detected: `KAUH_036` and `BRACETS_071`) — **first run ever to achieve non-zero Pneumonia recall on unseen test patients** (Runs 8 & 9/v3 both scored `0.00%`).

---

## 2. System Architecture, Dataset Composition & Training Configuration

### 2.1 Complete Model Architecture (`1,913,349` Params | `7.30 MB` FP32)
*Source: `model_parameters_size.txt`, `audio_encoder.py`, `cnn_blocks.py`, `audio_classifier.py`*

```text
[Raw 1D Audio Waveform: 16 kHz, 5.0 s (80,000 samples)]
                          │
                          ▼
   [SincNet: 80 Learnable Bandpass Filters (Kernel 251, Stride 10)]
   • Constrained Band: 80.2 Hz – 2199.0 Hz (min_low=80 Hz, max_high=2200 Hz, min_band=20 Hz)
                          │
                          ▼
   [log1p(|x|) + MaskedGlobalChunkNorm]
   • Preserves 100x+ crackle burst loudness contrast & spectral tilt
                          │
                          ▼
   [DualScaleFrontend (BatchNorm1d + LeakyReLU 0.1)]
   ├─ Fast Stream (k=3, stride=2): 80 -> 48 -> 64 -> 96 (transient crackles <20 ms)
   └─ Slow Stream (k=9, stride=2): 80 -> 48 -> 64 -> 96 (continuous wheezes >100 ms)
                          │
                          ▼
   [1x1 Multi-Scale Fusion Conv (192 ch, BatchNorm1d) + Linear Proj (192 -> 256 dim)]
                          │
                          ▼
   [4x Cascaded Mamba-3 Residual Blocks]
   • d_model=256, d_state=16, expand=2, headdim=64, mimo_rank=1, rope_fraction=0.5, dropout=0.1
                          │
                          ▼
   [MaskedMeanTopKPooling] (top_k=32, mean_weight=0.7, topk_weight=0.3)
                          │
                          ▼
   [Dropout (p=0.2)]
   ├─ Main Head: Linear(256 -> 3) [Healthy, COPD, Pneumonia]
   └─ Aux Concept Head: Linear(256 -> 2) [has_crackle, has_wheeze]
```

* **Actual Logged Model Specs (`model_parameters_size.txt`):**
  * **Total Trainable Parameters:** **`1,913,349`** (`7.30 MB` FP32)
  * **Learned SincNet Band Range:** **`80.2 Hz – 2199.0 Hz`**

### 2.2 Multi-Center `1+2+4` Dataset Breakdown (`metadata.csv`)
All audio conforms to the unified input contract: **`16,000 Hz` mono, `5.0 s` (`80,000` samples)**, `100–2,000 Hz` 5th-order Butterworth bandpass filter, cosine-crossfaded wrapping, and `clip_val=10.0`.

| Source Dataset | Device | Healthy (`0`) | COPD (`1`) | Pneumonia (`2`) | Others (`3`, Filtered) | Total Chunks | Total Unique Pts |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ICBHI 2017** | `Meditron`, `AKGC417L`, `Litt3200`, `LittC2SE` | `139` ch (`26` pts) | `3,450` ch (`64` pts) | `148` ch (`6` pts) | `220` ch (`30` pts) | **`3,957`** | `126` |
| **KAUH** | `3M Littmann 3200` (`4 kHz`) | `133` ch (`35` pts) | `45` ch (`11` pts) | `21` ch (`5` pts) | `216` ch (`61` pts) | **`415`** | `112` |
| **BRACETS** | `3M Littmann 3200` (`4 kHz`) | `986` ch (`8` pts) | `1,769` ch (`32` pts) | `757` ch (`6` pts) | `1,860` ch (`32` pts) | **`5,372`** | `78` |
| **Active 3-Class Total** | **All Electronic Stethoscopes** | **`1,258` ch (`69` pts)** | **`5,264` ch (`107` pts)** | **`926` ch (`17` pts)** | *(Excluded)* | **`7,448` active (`9,744` all)** | **`193` active** |

### 2.3 Training, Balancing & Evaluation Protocol
*Source: `build_colab_notebook.py`*
* **CV Strategy:** 5-Fold `StratifiedGroupKFold` (`seed=42`, stratified by `source_dataset + label`, grouped strictly by `patient_id` so train/val/test patients never overlap). **Folds 1 & 2** were executed (`FOLDS_TO_RUN = [1, 2]`), yielding **`77` out-of-fold unseen test patients** (`37` in Fold 1 = `1,385` chunks; `40` in Fold 2 = `1,579` chunks).
* **Capped Within-Class Patient Sampler (`WeightedRandomSampler`):** Within each class, patient weights follow `1 / sqrt(n_chunks)` clipped to `max_patient_ratio = 8.0` and normalized to exact `33.3% / 33.3% / 33.3%` class balance (`BATCH_SIZE = 16`).
* **Real-Time Augmentations (Train Only):** Pneumonia linear time-stretch (`p=0.4`, rate `0.9–1.1`), Gaussian noise (`std=0.005`, `p=0.5`), gain scaling (`0.8–1.2×`, `p=0.5`), non-wrapping temporal shift (`±4,000` samples, `p=0.3`), clamped to `[-10.0, 10.0]`.
* **Loss Function:** `CrossEntropyLoss(label_smoothing=0.05)` + `0.2 × Masked BCEWithLogitsLoss` on ICBHI cycle concepts (`[has_crackle, has_wheeze]`).
* **Optimizer & Schedule:** `AdamW(lr=1e-4, weight_decay=0.1 on >=2D weights / 0.0 on biases, norms, SincNet, SSM params)` with `CosineAnnealingLR(T_max=25, eta_min=1e-6)` for **25 epochs per fold**.
* **Checkpoint Selection Rule:** Best validation score `0.5 × Val_AUROC + 0.5 × Val_Macro_F1` starting after `WARMUP_EPOCHS = 5` (`epoch >= 5`).
* **Threshold Calibration:** Pneumonia decision threshold `tau*` tuned strictly on validation patient probabilities, then applied to unseen test probabilities (`Fold 1: tau*=0.56`, `Fold 2: tau*=0.30`).

---

## 3. Complete Training Progression (Fold 1 & Fold 2)
*Source: `training_results.txt` & `training_curves.png`*

### 3.1 Fold 1 Progression (`Best Checkpoint: Epoch 10`, Val Score = `0.7681`)

| Epoch | Train Loss | Val Loss | Val Macro-F1 | Val AUROC | Val Score | Val Recalls `[H, C, P]` | Milestone |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 01 | `10.7612` | `1.2493` | `0.1905` | `0.6172` | `0.4038` | `[0.93, 0.00, 0.00]` | Initial ckpt |
| 02 | `1.1876` | `0.9156` | `0.5167` | `0.8174` | `0.6670` | `[0.47, 0.57, 0.75]` | Warmup (`<5`) |
| 03 | `1.0861` | `1.0796` | `0.5339` | `0.7739` | `0.6539` | `[0.67, 0.43, 0.75]` | Warmup (`<5`) |
| 04 | `1.1798` | `0.9103` | `0.2750` | `0.7382` | `0.5066` | `[0.07, 1.00, 0.00]` | Warmup (`<5`) |
| 05 | `0.9273` | `0.9895` | `0.4605` | `0.7558` | `0.6081` | `[0.33, 0.76, 0.25]` | Saved Ep 05 |
| 06 | `0.8466` | `0.9674` | `0.4595` | `0.8382` | `0.6489` | `[1.00, 0.52, 0.00]` | Saved Ep 06 |
| 07 | `0.7628` | `1.0334` | `0.5617` | `0.7927` | `0.6772` | `[0.60, 0.81, 0.25]` | Saved Ep 07 |
| 08 | `0.7466` | `0.8931` | `0.5680` | `0.8458` | `0.7069` | `[0.87, 0.86, 0.00]` | Saved Ep 08 |
| 09 | `0.6612` | `0.9958` | `0.5377` | `0.7866` | `0.6621` | `[0.93, 0.71, 0.00]` | — |
| **10** | **`0.6074`** | **`1.1113`** | **`0.6394`** | **`0.8968`** | **`0.7681`** | **`[0.80, 0.71, 0.50]`** | **Best Fold 1 Ckpt** |
| 11 | `0.6523` | `1.1275` | `0.5484` | `0.8097` | `0.6790` | `[0.33, 0.81, 0.75]` | — |
| 12 | `0.5277` | `1.1907` | `0.5511` | `0.7798` | `0.6655` | `[0.60, 0.76, 0.25]` | — |
| 13 | `0.4845` | `1.1731` | `0.5431` | `0.7643` | `0.6537` | `[0.53, 0.81, 0.25]` | — |
| 14 | `0.4386` | `1.0736` | `0.4282` | `0.8093` | `0.6188` | `[0.40, 0.81, 0.00]` | — |
| 15 | `0.4171` | `1.1052` | `0.5896` | `0.7944` | `0.6920` | `[0.73, 0.76, 0.25]` | — |
| 16–25 | `0.3983 → 0.2862` | `1.0686 – 1.1748` | `0.4275 – 0.6097` | `0.7839 – 0.8445` | `0.6114 – 0.7271` | Late plateau | Peak Ep 18 `0.7271` |

### 3.2 Fold 2 Progression (`Best Checkpoint: Epoch 16`, Val Score = `0.8282`)

| Epoch | Train Loss | Val Loss | Val Macro-F1 | Val AUROC | Val Score | Val Recalls `[H, C, P]` | Milestone |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 01 | `9.0704` | `0.9156` | `0.2599` | `0.4883` | `0.3741` | `[0.00, 1.00, 0.00]` | Initial ckpt |
| 02–04 | `1.2208 → 1.0156` | `1.1883 → 1.0634` | `0.3621 – 0.4345` | `0.6814 – 0.7863` | `0.5217 – 0.6104` | `[0.30–0.90, 0.30–0.39, 0.33–0.67]` | Warmup (`<5`) |
| 05 | `0.9671` | `1.0070` | `0.5070` | `0.8338` | `0.6704` | `[0.90, 0.35, 0.67]` | Saved Ep 05 |
| 06 | `0.8982` | `0.5877` | `0.6000` | `0.7922` | `0.6961` | `[0.70, 0.78, 0.33]` | Saved Ep 06 |
| 07 | `0.8793` | `0.7162` | `0.6054` | `0.8282` | `0.7168` | `[0.90, 0.70, 0.33]` | Saved Ep 07 |
| 08–09 | `0.7709 → 0.7406` | `1.7521 → 0.9421` | `0.3537 → 0.4930` | `0.8170 → 0.8788` | `0.5854 → 0.6859` | `[0.80–1.00, 0.13–0.65, 0.00–0.67]` | — |
| 10 | `0.6723` | `0.6884` | `0.6310` | `0.8187` | `0.7248` | `[0.70, 0.74, 0.67]` | Saved Ep 10 |
| 11 | `0.6281` | `0.5334` | `0.5000` | `0.8821` | `0.6910` | `[0.70, 0.87, 0.00]` | Lowest VaLoss |
| 12 | `0.5807` | `0.7778` | `0.6085` | `0.8582` | `0.7334` | `[0.90, 0.70, 0.33]` | Saved Ep 12 |
| 13 | `0.5549` | `0.6399` | `0.6181` | `0.8567` | `0.7374` | `[0.50, 0.78, 0.67]` | Saved Ep 13 |
| 14 | `0.4936` | `0.6715` | `0.6878` | `0.8607` | `0.7742` | `[0.80, 0.78, 0.67]` | Saved Ep 14 |
| 15 | `0.4598` | `0.5905` | `0.5524` | `0.9183` | `0.7354` | `[0.80, 0.91, 0.00]` | — |
| **16** | **`0.4174`** | **`0.5341`** | **`0.7250`** | **`0.9313`** | **`0.8282`** | **`[0.80, 0.91, 0.33]`** | **Best Fold 2 Ckpt** |
| 17 | `0.4012` | `0.6747` | `0.7101` | `0.8939` | `0.8020` | `[0.60, 0.83, 1.00]` | 100% Pneu Val |
| 19 | `0.3491` | `0.6188` | `0.7525` | `0.8958` | `0.8241` | `[0.80, 0.83, 0.67]` | Peak Val F1 |
| 18, 20–25 | `0.3756 → 0.3020` | `0.5732 – 0.6297` | `0.4976 – 0.6772` | `0.9013 – 0.9317` | `0.7037 – 0.8044` | Stable convergence | End AUROC `0.9317` |

*(Curve insight: In [training_curves.png](file:///D:/0_fyp/project_fyp/audio_pipeline/code/audio/output_of_runnings/fyp_audio_mamba3_complete_results_11_26_11_19/training_curves.png), `Train Loss` decays smoothly from `9.07 -> 0.30` and `Val Loss` stays flat around `0.53–0.63` in Fold 2 — dramatically healthier than Run 8's validation loss explosion from `0.69 -> 2.36`.)*

---

## 4. Final Unseen Test Evaluation (`77` Patients Across 2 Folds)
*Source: `final_unseen_test_results.txt`, `fold_1_oof.json`, `fold_2_oof.json`*

### 4.1 Per-Fold Unseen Test Breakdown

| Fold | Best Ep | Test Patients (`[H, C, P]`) | Test Chunks | Argmax Acc | Argmax Macro-F1 | AUROC | Calib `tau*` | Calib Acc | Calib Macro-F1 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fold 1** | Ep 10 | `37` (`[14, 20, 3]`) | `1,385` | **`81.08%`** | `0.6654` | **`0.8838`** | `0.56` | **`86.49%`** | **`0.7164`** |
| **Fold 2** | Ep 16 | `40` (`[15, 21, 4]`) | `1,579` | **`75.00%`** | `0.6151` | **`0.7811`** | `0.30` | `67.50%` | `0.5582` |
| **Mean ± SD** | — | — | — | `78.04%` | `0.6402 ± 0.0251` | `0.8324 ± 0.0513` | — | — | `0.6373 ± 0.0791` |

### 4.2 Pooled Out-of-Fold Metrics (`77` Unseen Patients)

* **Pooled Standard Argmax (Recommended Decision Rule):**
  * **Accuracy:** **`77.92%`** (`60 / 77` patients) | **Macro-F1:** **`0.6394`** | **AUROC:** **`0.8107`**
  * Confusion Matrix (`True \ Pred` = `[Healthy, COPD, Pneumonia]`):
    * `True Healthy (29)` → `[21, 5, 3]` (**Sens `72.41%`**, **Spec `95.83%`**, **Prec `91.30%`**, **F1 `0.8077`**)
    * `True COPD (41)` → `[0, 37, 4]` (**Sens `90.24%`**, **Spec `77.78%`**, **Prec `82.22%`**, **F1 `0.8605`**)
    * `True Pneumonia (7)` → `[2, 3, 2]` (**Sens `28.57%`**, **Spec `90.00%`**, **Prec `22.22%`**, **F1 `0.2500`**)

* **Pooled Risk-Calibrated (`tau*` applied per fold, printed in `final_unseen_test_results.txt`):**
  * **Accuracy:** **`76.62%`** (`59 / 77` patients) | **Macro-F1:** **`0.6300`** | **AUROC:** **`0.8107`**
  * Confusion Matrix (`[[21, 5, 3], [0, 36, 5], [2, 3, 2]]`):
    * Healthy: `Sens = 72.4% | Spec = 95.8% | F1 = 0.8077`
    * COPD: `Sens = 87.8% | Spec = 77.8% | F1 = 0.8471`
    * Pneumonia: `Sens = 28.6% | Spec = 88.6% | F1 = 0.2353`
  * *Takeaway:* Fold 1 improved with `tau*=0.56` (`86.49%`), but Fold 2 `tau*=0.30` pushed borderline COPD patients into false Pneumonia alerts (`67.50%`), making **Standard Argmax** the cleaner overall rule.

### 4.3 Cross-Center Accuracy & Pneumonia Patient Ledger (`77` OOF Patients)

| Cohort | Unseen Test Patients | Argmax Correct | Overall Accuracy | Per-Class Correct (`H` / `C` / `P`) |
| :--- | :---: | :---: | :---: | :--- |
| **BRACETS (`Litt3200`)** | `18` | **`17`** | **`94.44%`** | Healthy `5/5 (100%)`, COPD `11/11 (100%)`, Pneumonia `1/2 (50.0%)` |
| **ICBHI (`Multi-device`)** | `34` | **`28`** | **`82.35%`** | Healthy `4/7 (57.1%)`, COPD `24/24 (100%)`, Pneumonia `0/3 (0.0%)` |
| **KAUH (`Litt3200`)** | `25` | **`15`** | **`60.00%`** | Healthy `12/17 (70.6%)`, COPD `2/6 (33.3%)`, Pneumonia `1/2 (50.0%)` |

**Every Unseen Pneumonia Test Patient Across Folds 1 & 2 (`7` Patients Total):**

| Fold | Patient ID | Source Dataset | Chunks | `P(Healthy)` | `P(COPD)` | `P(Pneumonia)` | Argmax Pred | Outcome |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| **1** | **`KAUH_036`** | KAUH | `6` | `0.099` | `0.144` | **`0.757`** | **Pneumonia** | **CORRECT** |
| **1** | `BRACETS_061` | BRACETS | `116` | `0.255` | `0.413` | `0.332` | COPD | Missed (close!) |
| **1** | `KAUH_069` | KAUH | `5` | `0.691` | `0.099` | `0.211` | Healthy | Missed |
| **2** | **`BRACETS_071`** | BRACETS | `140` | `0.082` | `0.398` | **`0.521`** | **Pneumonia** | **CORRECT** |
| **2** | `135` | ICBHI | `52` | `0.014` | `0.944` | `0.042` | COPD | Missed |
| **2** | `140` | ICBHI | `16` | `0.505` | `0.481` | `0.014` | Healthy | Missed |
| **2** | `191` | ICBHI | `12` | `0.093` | `0.831` | `0.077` | COPD | Missed |

---

## 5. Multi-Run Progression Comparison

| Run | Folder / Ref | Cohort & Setup | Test Pts | Test Acc | Macro-F1 | AUROC | Healthy Sens | COPD Sens | Pneumonia Sens |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Run 7** | `output_of_runnings_ipynb_files` | ICBHI only (3-class) | Static | `89.03%`* | `0.3685` | `0.5230` | `20.0%` | `94.7%`* | `0.0%` |
| **Run 8** | `..._v2` / [8_run.md](file:///D:/0_fyp/project_fyp/audio_pipeline/document/runs/8_run.md) | ICBHI+KAUH+TR (mean pool) | `24` | `70.83%` | `0.4926` | `0.7611` | `60.0%` | `91.7%` | `0.0%` (`0/2`) |
| **Run 9 (v3)** | `..._v3` | ICBHI+KAUH+TR (Dual-Scale+Attn) | `24` | `66.67%` | `0.4528` | `0.7661` | `50.0%` | `91.7%` | `0.0%` (`0/2`) |
| **Nov 24/25** | `..._24_nov` / `..._11_25` | Intermediate runs *(no final test txt)* | — | — | Val `0.51 / 0.28` | — | — | — | — |
| **Run 9 Doc (Run 11)** | `..._11_26_11_19` | **`1+2+4` (`ICBHI+KAUH+BRACETS`, no TR)** | **`77`** | **`77.92%`** | **`0.6394`** | **`0.8107`** | **`72.4%`** | **`90.2%`** | **`28.6%` (`2/7`)** |

*\*Run 7's `89.03%` accuracy reflected majority-class COPD chunk skew alongside `0.3685` Macro-F1 and `0.5230` AUROC.*

---

## 6. Key Findings & Strategic Next Steps

1. **`MaskedGlobalChunkNorm + DualScale CNN (BatchNorm1d) + Mean+TopK Pooling` Solved Overfitting & Collapse:** Validation loss stabilized (`0.53–1.11` instead of climbing to `2.36` in Run 8), COPD false alarms dropped dramatically (`Spec 41.7% -> 77.8%`), and Healthy detection climbed to `72.4%` Sens / `95.8%` Spec without relying on `TR`.
2. **BRACETS Integration Worked Cleanly:** `BRACETS` achieved **`94.44%`** patient accuracy (`17/18`), proving that uniform `3M Littmann 3200` scaling helps cross-center generalization.
3. **Remaining Bottleneck Is Purely Pneumonia Patient Count (`17` Total):** Only `~10` Pneumonia patients exist in training per fold and `3–4` in test. Getting external clinical Pneumonia datasets via our outreach directory ([datarequest.md](file:///c:/0_fyp/project_fyp/audio_papers/asking_for_request_for_dataset/datarequest.md) — **PKU** `Littmann 3200`, **EPFL DeepBreath** `Littmann 3200`, **SPRSound**, **Jimma Univ.**) is the primary lever to lift Pneumonia recall above `28.6%`, alongside completing **Folds 3–5** for full 193-patient out-of-fold validation.
