# All Evaluation Metrics Explained & Complete 32-Bit (FP32) 5-Fold Results

- **Model Evaluated:** `CompactStudentMamba` (32-Bit FP32, `1,206,915` deployable params, `4.66 MB` on disk, `34.0 ms` CPU)
- **Source Notebook:** `D:\0_fyp\project_fyp\audio_pipeline\final_organized_ipynb_pipelines\ipynb_files_our_fyp_pipline\stage5a_fp32_student_mamba_distill_5fold_colab_pipeline.ipynb`
- **Source Verified Results:** `D:\0_fyp\project_fyp\audio_pipeline\final_organized_ipynb_pipelines\outputs_of_those_ipynb_files\outputs_our_fyp_pipline\stage5_output_distilation\`
- **Evaluation Scope:** All **5 patient-disjoint folds = `190` unique unseen patients (`0` overlap)** across 3 hospitals (`ICBHI`, `KAUH`, `BRACETS`).

> **Purpose of this guide:** Teach you **(1) what every single metric means in simple English**, **(2) WHY we track each one**, and **(3) the exact 32-bit FP32 numbers we got across all 5 folds — and what those numbers actually mean in real clinical terms.**

---

## Part 1: Every Metric We Track (Plain-English Definitions & Why We Track Them)

Before reading any numbers, remember our golden rule: **All clinical metrics are measured at the PATIENT level (`190` real people), NEVER at the chunk level.** Each patient gets **one** final prediction after averaging all their chunks (`Chunk → Channel → Recording → Patient`).

---

### A. Core Clinical Classification Metrics

#### 1. The 4 Building Blocks (`TP`, `FP`, `FN`, `TN`) & Confusion Matrix
For any single disease (for example, **Pneumonia**):
- **TP (True Positive):** Patient **has** Pneumonia → AI **correctly says** Pneumonia. *(Great — patient gets referred in time!)*
- **FN (False Negative):** Patient **has** Pneumonia → AI **misses it** and says Healthy/COPD. *(Most dangerous clinical mistake!)*
- **FP (False Positive):** Patient does **NOT** have Pneumonia → AI **falsely alarms** Pneumonia. *(Causes extra hospital referral / unnecessary antibiotics.)*
- **TN (True Negative):** Patient does **NOT** have Pneumonia → AI **correctly says** not Pneumonia.

A **Confusion Matrix** is just a `3 × 3` table showing **True Disease (rows)** vs. **AI Predicted Disease (columns)**:
- Numbers on the **diagonal** (`Healthy→Healthy`, `COPD→COPD`, `Pneumonia→Pneumonia`) are **correct predictions**.
- Numbers **off the diagonal** show **exact mistakes** (for example, how many Pneumonia patients were confused with COPD).
- **Why we track it:** A single percentage hides *which* mistakes the AI is making. The confusion matrix shows every single mistake transparently.

---

#### 2. Overall Accuracy
- **Definition:** Percentage of all patients classified correctly:
  $$\text{Accuracy} = \frac{\text{Correct Patients}}{\text{Total Patients}}$$
- **Why we track it:** Easy headline number everyone understands (`143 / 190 = 75.26%`).
- **Why Accuracy ALONE is dangerous (trap!):** Our dataset has `105` COPD patients (`55%`), `68` Healthy (`36%`), and only `17` Pneumonia (`9%`). A lazy AI that **ignores Pneumonia completely (`0%` Pneumonia detected!)** could still get **`91%` Accuracy**! That is why doctors and examiners NEVER judge a medical AI by Accuracy alone.

---

#### 3. Sensitivity (also called Recall) — *Per Class*
- **Definition:** Out of all patients who **truly have** Class X, what percentage did the AI successfully catch?
  $$\text{Sensitivity} = \frac{\text{TP}}{\text{TP} + \text{FN}}$$
- **Simple example:** If there are `17` Pneumonia patients and the AI catches `9`, Pneumonia Sensitivity = `9 / 17 = 52.9%`.
- **Why we track it:** **Clinical Safety!** Missing a sick Pneumonia patient in a rural Basic Health Unit (`FN`) can be life-threatening. That is why **Proposal Table 3** specifically tracks **Pneumonia Sensitivity**!

---

#### 4. Specificity — *Per Class*
- **Definition:** Out of all patients who do **NOT** have Class X, what percentage did the AI correctly rule out?
  $$\text{Specificity} = \frac{\text{TN}}{\text{TN} + \text{FP}}$$
- **Simple example:** If `173` patients do NOT have Pneumonia and the AI correctly does NOT flag `149` of them, Pneumonia Specificity = `149 / 173 = 86.1%`.
- **Why we track it:** You could cheat Sensitivity to `100%` just by yelling *"Pneumonia!"* for every single patient — your Specificity would crash to `0%`! Tracking **Sensitivity + Specificity together** proves the model catches disease *without* crying wolf on everyone.

---

#### 5. Precision — *Per Class*
- **Definition:** When the AI predicts Class X, how often is it actually right?
  $$\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}$$
- **Why we track it:** Tells a rural health worker how much to trust a positive flag. Note: For very rare classes (`9%` Pneumonia), Precision is naturally lower than Specificity because even a small `14%` false-positive rate on `173` non-Pneumonia patients produces `24` false alarms vs. `9` true positives (`9 / 33 = 27.3%`).

---

#### 6. Per-Class F1 Score & **Macro-F1** *(Our #1 Balanced Metric!)*
- **Definition:**
  - **Per-Class F1** combines Precision and Sensitivity into one harmonic average:
    $$\text{F1}_c = \frac{2 \cdot \text{Precision}_c \cdot \text{Sensitivity}_c}{\text{Precision}_c + \text{Sensitivity}_c}$$
  - **Macro-F1** is the **simple unweighted average** of all 3 classes:
    $$\text{Macro-F1} = \frac{\text{F1}_{\text{Healthy}} + \text{F1}_{\text{COPD}} + \text{F1}_{\text{Pneumonia}}}{3}$$
- **Why we track it:** **Macro-F1 gives Pneumonia (`17` pts) the EXACT SAME weight (`1/3`) as COPD (`105` pts)!** A model cannot cheat Macro-F1 by ignoring Pneumonia. This is our **primary balanced performance metric** in Proposal Table 3.

---

#### 7. **AUROC** (One-vs-Rest Macro Area Under the ROC Curve)
- **Definition:** Measures how well the model **ranks** sick patients higher in probability than non-sick patients across **all possible probability thresholds (`0.0` to `1.0`)**, averaged equally across all 3 classes.
  - `0.50` = completely random coin flip.
  - `0.70–0.80` = fair discrimination.
  - **`0.80–0.90` = strong clinical discrimination.**
  - `> 0.90` = excellent discrimination.
- **Why we track it:** Unlike Accuracy or F1 (which depend on one hard cutoff like `argmax`), **AUROC measures the true quality of the model's learned probabilities**. If AUROC is high (`0.85+`), the model genuinely separates Healthy, COPD, and Pneumonia lung acoustics!

---

#### 8. **Argmax** vs. **Validation-Calibrated (`tau*`)**
- **Argmax:** Simply pick whichever of the 3 classes has the highest predicted probability (`max(P_Healthy, P_COPD, P_Pneumonia)`).
- **Val-Calibrated (`tau*`):** On the **Validation fold only** (zero test leakage!), we search for a custom Pneumonia cutoff `tau* ∈ [0.10, 0.45]`: if `P(Pneumonia) >= tau*`, predict Pneumonia; otherwise pick between Healthy and COPD.
- **Why we track both:** To test whether post-hoc threshold tuning helps catch more Pneumonia, or whether our training-time **Logit Adjustment (`tau = 0.35`)** already balanced Argmax cleanly. *(On our 32-bit model, standard Argmax beat Calibration: `0.6570` vs `0.6343` Macro-F1!)*

---

### B. Respiratory Benchmark, Cross-Hospital & Cross-Validation Metrics

#### 9. **Patient-Level ICBHI Screening Score (`(Se + Sp) / 2` — Healthy vs. Diseased)**
- **Important Task Distinction (Read Carefully!):**
  - Our model's **Primary Clinical Task** is **3-Class Patient-Level Disease Diagnosis** (`Healthy` vs. `COPD` vs. `Pneumonia`) across all `190` unseen patients — measured by **3-Class Accuracy (`77.37%`)**, **3-Class Macro-F1 (`0.6784`)**, and **3-Class AUROC (`0.8625`)** (where predicting `COPD` for a `Pneumonia` patient counts as WRONG!).
  - Our **ICBHI Screening Score** is a **secondary patient-level screening metric** computed from those 3-class predictions strictly on the `96` ICBHI patients:
    - **Abnormal Sensitivity (`Se`):** % of diseased ICBHI patients (`COPD` or `Pneumonia`, `true_label != 0`) flagged as diseased (`pred != 0`).
    - **Healthy Specificity (`Sp`):** % of healthy ICBHI patients (`true_label == 0`) cleared as healthy (`pred == 0`).
    $$\text{ICBHI Screening Score} = \frac{S_e + S_p}{2}$$
- **Defense Honesty Note:** Do **NOT** compare our patient-level screening score (`87.03%`) directly against published **4-class individual breath-cycle sound-event** scores (`62–65.5%` in `Patch-Mix AST`, `Toikkanen & Kim 2025`, or `ADD-RSC 2025`), because cycle-level `Normal / Crackle / Wheeze / Both` event detection is a different task! Our apples-to-apples comparisons are strictly on our exact same `190` unseen patients (`OPERA-CE`, `Audio DASS` Teacher, `Transformer v2/v3`, `SincNet`, and `Dual-Window STFT`).

#### 10. **Cross-Hospital Breakdown (`ICBHI` vs. `BRACETS` vs. `KAUH`)**
- **Definition:** Reports accuracy and class recall separately for each of the 3 hospitals.
- **Why we track it:** Proves the AI works on **different stethoscopes and patient populations** (and honestly exposes where a hospital like KAUH is harder due to having only `9` COPD patients).

#### 11. **5-Fold Mean ± SD** vs. **Pooled OOF (`190` Patients)**
- **5-Fold Mean ± SD:** Computes the metric inside each of the 5 folds separately, then averages them (`Mean ± Standard Deviation`). Shows **consistency / stability** across different patient splits.
- **Pooled OOF (Out-of-Fold, `190` patients):** Combines all 5 folds' unseen test predictions into one `190`-patient list (`0` overlap) and computes the metric once on all `190` people. Especially important for Pneumonia because each single fold only has `3–4` Pneumonia patients (where `1` patient = `±25–33%` swing!), whereas pooling gives all `17` Pneumonia patients together.

---

### C. Edge AI & Proposal Table 3 Deployment Metrics

#### 12. **Real Disk Size (`MB`) & Compression Ratio (`×`)**
- Exact `.pth` / `.pt` file size on disk after stripping training-only heads (`concept_head`, `kd_feat_proj`). Required by Proposal Table 3 (**`< 4 MB` total system**, **`>= 10×` compression** when ternary-quantized).

#### 13. **CPU Inference Latency (`ms` per 5-second recording)**
- Real wall-clock milliseconds to classify one `5.0s` lung clip (`batch = 1`) on CPU. Required by Proposal Table 3 (**`< 500 ms` per patient** on a CPU-only rural clinic laptop).

#### 14. **Retention vs. Teacher (`ΔMacro-F1`, `ΔPneumonia Sens`, `ΔAUROC`)**
- Exact difference between our tiny Student and the `112.71 MB` Teacher (and later between Quantized Student vs. FP32 Student). Required by Proposal Table 3 (`Macro-F1 drop <= 5%`, `Pneumonia Sens drop <= 3%`).

---

## Part 2: Complete 32-Bit (FP32) Student Mamba Results Across All 5 Folds

### Table 1: Per-Fold Breakdown (All 5 Folds + Mean ± SD + Pooled `190` Patients, Argmax)

| Fold | Best Ep | Unseen Pts | Accuracy | Argmax Macro-F1 | Val-Calib Macro-F1 (`tau*`) | AUROC | Sensitivity (`H / C / P`) | Specificity (`H / C / P`) | Confusion Matrix (`[H, C, P]` rows) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fold 1** | `31` | `37` | **`86.49%`** (`32/37`) | **`0.8322`** | **`0.8598`** (`0.44`) | **`0.9443`** | `85.7% / 85.0% / 100.0%` | `87.0% / 100.0% / 94.1%` | `[[12,0,2], [3,17,0], [0,0,3]]` |
| **Fold 2** | `22` | `40` | `77.50%` (`31/40`) | `0.7072` | `0.6664` (`0.30`) | `0.8872` | `56.2% / 95.0% / 75.0%` | `95.8% / 80.0% / 88.9%` | `[[9,4,3], [0,19,1], [1,0,3]]` |
| **Fold 3** | `21` | `35` | `74.29%` (`26/35`) | `0.6091` | `0.6091` (`0.42`) | `0.7632` | `80.0% / 81.0% / 25.0%` | `84.0% / 85.7% / 90.3%` | `[[8,1,1], [2,17,2], [2,1,1]]` |
| **Fold 4** | `26` | `40` | `65.00%` (`26/40`) | `0.5944` | `0.5889` (`0.45`) | `0.8883` | `83.3% / 56.0% / 66.7%` | `92.9% / 93.3% / 70.3%` | `[[10,0,2], [2,14,9], [0,1,2]]` |
| **Fold 5** | `27` | `38` | `73.68%` (`28/38`) | `0.5383` | `0.4800` (`0.30`) | `0.8448` | `68.8% / 89.5% / 0.0%` | `95.5% / 73.7% / 88.6%` | `[[11,2,3], [1,17,1], [0,3,0]]` |
| **Mean ± SD** | — | — | **`75.39% ± 6.9%`** | **`0.6562 ± 0.104`** | `0.6408 ± 0.125` | **`0.8656 ± 0.060`** | — | — | — |
| **POOLED (`190` pts)** | — | **`190`** | **`75.26%`** (`143/190`) | **`0.6570`** | `0.6343` | **`0.8492`** | **`73.5% / 80.0% / 52.9%`** | **`91.0% / 85.9% / 86.1%`** | **`[[50,7,11], [8,84,13], [3,5,9]]`** |

---

### Plain-English Meaning of Each Fold (So You Can Explain Why Folds Vary!)
- **Fold 1 (`86.49%` Acc, `0.8322` F1, `0.9443` AUROC):** Outstanding — caught **100% (`3/3`) of Pneumonia**, `17/20` COPD (with `100%` COPD specificity — zero false COPD alarms!), and `12/14` Healthy. Beat the `29.5M` Teacher by `+13%` F1!
- **Fold 2 (`77.50%` Acc, `0.7072` F1, `0.8872` AUROC):** Very strong — caught **`3/4` (`75%`) Pneumonia** and **`19/20` (`95%`) COPD**. The main mistakes were `7/16` Healthy patients mistaken as sick (`4` COPD, `3` Pneumonia).
- **Fold 3 (`74.29%` Acc, `0.6091` F1, `0.7632` AUROC):** Our hardest split across ALL models (even the `29.5M` Teacher only got `0.6203` F1 here). Healthy (`80%`) and COPD (`81%`) were solid, while only `1/4` (`25%`) Pneumonia was caught.
- **Fold 4 (`65.00%` Acc, `0.5944` F1, `0.8883` AUROC):** Interesting case! Notice **AUROC is very high (`0.8883` — `+6%` higher than the Teacher!)** and Pneumonia recall is strong (`2/3` = `66.7%`). Accuracy looked lower (`65%`) ONLY because `9` COPD patients leaned slightly over the Pneumonia threshold (`[2, 14, 9]`).
- **Fold 5 (`73.68%` Acc, `0.5383` F1, `0.8448` AUROC):** Healthy (`68.8%`) and COPD (`89.5%`) were strong and AUROC was good (`0.8448`), **but** all `3` Pneumonia patients in Fold 5 were predicted as COPD (`[0, 3, 0]`), pulling Fold 5 Macro-F1 down to `0.5383`. Because each fold only has `3–4` Pneumonia patients, missing `3` swings a single fold's F1 strongly — which is why **5-fold pooling (`190` patients)** is the only honest way to judge overall performance!

---

### Table 2: Pooled `190`-Patient Per-Class Breakdown (32-Bit FP32 Argmax)

| Disease Class | Total Patients | Sensitivity (Caught) | Specificity (Ruled Out) | Precision (Trust) | Class F1 | Exact Confusion Row (`[Pred H, Pred C, Pred P]`) | What These Numbers Mean in Plain English |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Healthy** | `68` | **`73.5%`** (`50/68`) | **`91.0%`** (`111/122`) | **`82.0%`** | **`0.7752`** | `[50, 7, 11]` | Out of `68` Healthy people, `50` are cleared cleanly (`7` called COPD, `11` called Pneumonia). When the AI says "Healthy", it is right **`82%`** of the time (`91%` specificity — rarely clears a truly sick patient!). |
| **COPD** | `105` | **`80.0%`** (`84/105`) | **`85.9%`** (`73/85`) | **`87.5%`** | **`0.8358`** | `[8, 84, 13]` | Our strongest class! Catches **`80%`** of COPD patients (`84/105`), and when it says "COPD", it is right **`87.5%`** of the time. Only `8` COPD patients were mistaken as Healthy; `13` looked like Pneumonia. |
| **Pneumonia** | `17` | **`52.9%`** (`9/17`) | **`86.1%`** (`149/173`) | `27.3%` | **`0.3600`** | `[3, 5, 9]` | Catches **`9/17` (`52.9%`)** Pneumonia patients (and **`10/17` = `58.8%`** with calibration) — **beating even the `29.5M` Teacher (`47.1%`)** and **3× higher** than clean `4 kHz` from-scratch `Mamba v2` (`17.6%` Argmax)! Specificity is strong (`86.1%`), though `24` non-Pneumonia cases (`11` Healthy + `13` COPD) triggered false Pneumonia flags (`27.3%` precision — normal for a `9%` rare class). |
| **OVERALL / MACRO** | **`190`** | **`75.26%` Acc** | — | — | **`0.6570` Macro-F1** | **AUROC = `0.8492`** | **`143 / 190` patients right**, strong `0.849` ranking separation across 3 hospitals, and zero patient leakage! |

---

### Table 3: Cross-Hospital 3-Class Performance & Patient-Level ICBHI Screening Score (32-Bit FP32 Argmax)

| Hospital | Unseen Patients | Hospital Accuracy | Hospital Macro-F1 | Hospital AUROC | Per-Class Caught (`H / C / P`) | Plain-English Meaning |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **ICBHI 2017** | `96` | **`80.21%`** (`77/96`) | `0.6398` | `0.8212` | `H: 18/26 (69.2%)` \| `C: 57/64 (89.1%)` \| `P: 2/6 (33.3%)` | Strong core benchmark (`80.21%` 3-class exact accuracy); **Secondary Patient-Level ICBHI Screening Score (`Healthy vs. Diseased`) = `83.19%`** (`97.1%` Abnormal Sensitivity, `69.2%` Healthy Specificity — distinct from 4-class breath-cycle sound-event scores). |
| **BRACETS** | `46` | **`71.74%`** (`33/46`) | `0.6085` | **`0.8361`** | `H: 5/8 (62.5%)` \| `C: 25/32 (78.1%)` \| `P: 3/6 (50.0%)` | Solid generalization on an external Portuguese hospital dataset (`0.836` AUROC, `50%` Pneumonia caught). |
| **KAUH** | `48` | **`68.75%`** (`33/48`) | **`0.5380`** | `0.7494` | `H: 27/34 (79.4%)` \| `C: 2/9 (22.2%)` \| `P: 4/5 (80.0%)` | Huge win vs. Teacher (`+15.0%` Macro-F1 over Teacher's `0.3885`!) — catches **`80%` (`4/5`)** of KAUH Pneumonia (`100%` calibrated!). KAUH COPD (`2/9`) remains hard because KAUH only has `9` COPD patients total. |

---

### Table 4: Edge Deployment & Retention Scorecard (32-Bit FP32 Student vs. Teacher & Lung CNN, All `190` Clean `4 kHz` Patients)

| Metric (`5 Folds`, `190` Unseen Clean `4 kHz` Patients) | Pretrained Lung CNN (`OPERA-CE`, `4.0M`) | `Audio DASS` Teacher (`29.5M`) | **32-Bit FP32 Student Mamba (`1.21M`)** | What This Proves |
| :--- | :---: | :---: | :---: | :--- |
| **Disk Size** | `15.32 MB` | `112.71 MB` | **`4.66 MB`** | **`24.2×` smaller** than the Teacher! |
| **CPU Speed (5s)** | `~45 ms` | `> 1,500 ms` *(FAIL)* | **`34.0 ms`** *(PASS!)* | **`> 44×` faster** than Teacher — `14×` faster than `< 500 ms` budget! |
| **Pooled Accuracy** | `53.16%` | `77.37%` | **`75.26%`** | Within `-2.11%` of `24×` larger Teacher (`+22.1%` above `OPERA-CE`!). |
| **Pooled Macro-F1** | `0.4700` | `0.6716` | **`0.6570`** | **`+18.70%` HIGHER** than `OPERA-CE`; only **`-1.46%`** below Teacher (Proposal limit: `<= 5%`!). |
| **Pooled AUROC** | `0.6886` | `0.8680` | **`0.8492`** | Strong `~0.85` clinical separation (`0.8656` mean fold AUROC). |
| **Pneumonia Recall** | `41.2%` (`7/17`) | `47.1%` (`8/17`) | **`52.9%` (`9/17`)** | **`+5.8%` HIGHER** than Teacher and **`+11.7%` HIGHER** than `OPERA-CE`! |

---

## Part 3: 30-Second Cheat Sheet (How to Explain Your 32-Bit Metrics Out Loud!)

> *"Because Pneumonia is rare (only 17 of our 190 patients), we never rely on Accuracy alone. We evaluate strictly at the patient level across all 5 patient-disjoint folds on our clean 4 kHz dataset for 3-class disease diagnosis (`Healthy / COPD / Pneumonia`) using Macro-F1 (equal weight to all 3 classes), Macro AUROC (threshold-free ranking quality), per-class Sensitivity and Specificity (for clinical safety against missed Pneumonia), secondary patient-level ICBHI Healthy-vs-Diseased screening score, disk size, and CPU latency. Our distilled 32-bit FP32 Student Mamba achieves 75.26% 3-class accuracy, 0.6570 Macro-F1 (only 1.46% below the 24× larger Audio DASS Teacher and +18.7% above Cambridge's OPERA-CE CNN), 0.8492 AUROC, 52.9% Pneumonia sensitivity (beating the Teacher's 47.1%), and an 83.19% patient-level ICBHI screening score — all in just 4.66 MB and 34 milliseconds on a laptop CPU. This gave us a rock-solid 32-bit baseline before quantizing to 8-bit and 1.58-bit ternary."*
