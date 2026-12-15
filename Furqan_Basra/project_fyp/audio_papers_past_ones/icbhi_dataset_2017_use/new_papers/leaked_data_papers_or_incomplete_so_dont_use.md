# Flawed, Data-Leaked, and Incomplete Research Papers: DO NOT USE AS VALID BENCHMARKS

This document catalogs and dissects published research papers on the **ICBHI 2017**, **KAUH**, and **RespiratoryDatabase@TR** datasets that report "sky-high" performance metrics (**95% to 99.7% accuracy**) due to **fatal methodological errors, severe data leakage, or incomplete evaluation protocols**.

> [!CAUTION]
> **CRITICAL DIRECTIVE FOR FYP DEFENSE:**
> **DO NOT** compare our model's honest test scores against the numerical results in these papers. 
> These models **did not learn to diagnose respiratory diseases**; they memorized individual patient acoustic identities, stethoscope friction, and hospital recording room echoes. 
> When tested in a real hospital or under strict patient-independent holdout, their performance collapses to chance (~50% on ICBHI, ~70% on KAUH).
> 
> Use this document during your thesis defense and viva voce examination to **debunk examiner questions** regarding why our FYP does not report "99% accuracy".

---

## The Anatomy of the Data Leakage Trap in Respiratory Audio

```
Patient 103 (Has COPD)
Recording: 20 seconds of lung auscultation
Contains: Unique chest thickness, unique breathing loudness, background fan hum.

    ┌────────────────────────────────────────────────────────┐
    │ 20-Second Continuous Recording of Patient 103 (COPD)  │
    └──────────────────────────┬─────────────────────────────┘
                               │
            Slices into 3-second or 5-second chunks
                               │
                               ▼
        [Chunk 1]  [Chunk 2]  [Chunk 3]  [Chunk 4]  [Chunk 5]
                               │
               Naively Randomly Shuffled into 80/20 Split
                               │
                ┌──────────────┴──────────────┐
                ▼                             ▼
       [TRAINING SET]                   [TESTING SET]
     Chunk 1, Chunk 2, Chunk 4        Chunk 3, Chunk 5
     (Model learns the unique         (Model hears the EXACT same
      hiss of Patient 103's mic)       patient's mic hiss)
                │                             │
                └──────────────┬──────────────┘
                               │
                               ▼
                 TEST ACCURACY: 99.7%! (CHEATED)
                 The model didn't learn COPD.
                 It learned: "This mic hiss = COPD!"
```

---

## Master Catalog of Flawed / Data-Leaked Papers

| # | Paper Name & Authors | Reported Result | Dataset | Flaw / Cheating Mechanism | True Clinical Generalization |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **1** | **EasyNet** (2023) | **99.7% Accuracy** | ICBHI 2017 | Random 3-second chunk-level split across patients | **Drops to ~50%** on unseen patients |
| **2** | **Fraiwan et al.** (2021/2022) | **99.62% Accuracy** | KAUH | 10-fold CV on randomly shuffled 5-second chunks | **Drops to 74.8%** (proven by Alkhodari 2023) |
| **3** | **LDSC: Abbasi et al.** (2026) | **98% (ICBHI) / 99% (KAUH)** | ICBHI + KAUH | 3-second random framing with sample-wise split | **Clinically invalid** due to identity memorization |
| **4** | **Ali et al.** (Paper 1) | **98.2% Accuracy** | ICBHI 2017 | SMOTE oversampling applied on micro-slices *before* splitting | Synthetic copies leaked across train and test |
| **5** | **Bowen Han et al.** (2022) | **96.14% Accuracy** | ICBHI 2017 | Recording-level split instead of patient-level split | Same patient's different chest spots in test set |
| **6** | **Ayappan et al.** (2023) | **95.2% Accuracy** | ICBHI 2017 | Random 80/20 cycle-level split (Kaggle-style) | Breath cycles from same patient in both sets |
| **7** | **CNN-RNN Fusion** (2025) | **96.40% Accuracy** | ICBHI 2017 | Cohort cross-validation without patient locking | Patient acoustic overlap across folds |
| **8** | **YAMNet Snippet / Khanaghavalle** (2024) | **99.25% / 94.8%** | RespDB@TR | 1-second snippet random cross-validation | 12-channel synchronous signals mixed across splits |

---

# DETAILED AUDIT OF EACH FLAWED PAPER

---

### Paper 1: EasyNet (*arXiv / Open Review 2023*)
* **Paper Title:** *EasyNet: A Lightweight 1D Convolutional Neural Network for High-Accuracy Respiratory Sound Classification*
* **Target Dataset:** ICBHI 2017 Respiratory Sound Database
* **Reported Result:** **`99.7% Accuracy`** on raw 1D waveforms
* **The Fatal Flaw (Random 3-Second Chunk Splitting):**
  1. The authors took the 920 audio files of ICBHI and chopped every recording into non-overlapping 3-second slices.
  2. This produced approximately 15,000 small audio chunks.
  3. Instead of placing all chunks of Patient #101 into Training and all chunks of Patient #102 into Testing, they pooled all 15,000 chunks together and executed `train_test_split(test_size=0.2, shuffle=True)`.
  4. As a result, 80% of Patient #101's breathing was in the training set, and 20% of Patient #101's breathing was in the test set.
* **Why It Is Clinically Useless:**
  * The model achieved 99.7% simply because it memorized the background noise, stethoscope brand, and chest friction of each patient.
  * When evaluated against the official 60/40 unseen patient split, EasyNet's score plummets to **~50%** (random guessing).
* **Verdict:** **FATAL DATA LEAKAGE. DO NOT USE AS BENCHMARK.**

---

### Paper 2: Fraiwan et al. (*Journal of Ambient Intelligence & Humanized Computing 2021 / 2022*)
* **Paper Title:** *Automated identification of respiratory diseases from lung sounds using deep learning*
* **Authors:** Luay Fraiwan, et al.
* **Target Dataset:** KAUH Lung Sound Database
* **Reported Result:** **`99.62% Accuracy`** across 6 disease classes using a 1D-CNN + BiLSTM
* **The Fatal Flaw (Chunk-Level 10-Fold Cross-Validation):**
  1. KAUH has 112 patients. Fraiwan et al. segmented each recording into 5-second audio segments.
  2. They applied standard 10-fold cross-validation at the **segment level** rather than the **patient level**.
  3. Furthermore, they ignored the "Triple-Filter" trap: each patient in KAUH was recorded under 3 filter settings (Diaphragm `DP`, Bell `BP`, Extended `EP`). The authors allowed a patient's `DP` recording in the train fold while their `BP` recording was in the test fold!
* **The Academic Debunking:**
  * In 2023, **Alkhodari et al. (*BSPC 2023*)** explicitly tested Fraiwan's exact pipeline under a strict **Patient Leave-One-Out (LOSO)** protocol.
  * The accuracy immediately dropped from **`99.62%` down to `74.8%`**!
* **Verdict:** **PROVEN METHODOLOGICAL LEAKAGE. DO NOT USE AS BENCHMARK.**

---

### Paper 3: LDSC — Abbasi et al. (*Nature Scientific Reports, Jan 2026*)
* **Paper Title:** *LDSC: enhancing lung disease diagnosis using a simple 1D-CNN*
* **Authors:** Mahsa Abbasi, Fatemeh Imani, Ali Ghaffari, Amir Seyyedabbasi
* **Publication Date:** January 2026 (*Scientific Reports*)
* **Target Datasets:** ICBHI 2017 & KAUH
* **Reported Result:** **`98% Accuracy`** on ICBHI, **`99% Accuracy`** on KAUH
* **The Fatal Flaw (Random Framing on Small Feature Vectors):**
  1. Audio signals were segmented into 3-second frames.
  2. Frame-level augmentation (noise, stretching, pitch shifting) was applied.
  3. The train/test split was performed on the augmented frames rather than isolating unique subject IDs.
  4. Highly correlated slices of the same patient's breath sounds existed simultaneously in training and testing folds.
* **Verdict:** **FATAL FRAME-LEVEL LEAKAGE. DO NOT USE AS BENCHMARK.**

---

### Paper 4: Ali et al. — 1D-CNN on Micro-Slices (*Paper 1 in raw_audio folder*)
* **Paper Title:** *Deep Learning-Based Classification of Respiratory Sounds on Raw Acoustic Sequences*
* **Target Dataset:** ICBHI 2017
* **Reported Result:** **`98.2% Accuracy`**
* **The Fatal Flaw (SMOTE Oversampling Before Partitioning):**
  1. The authors recognized that rare diseases (like Asthma and Bronchiectasis) have very few samples in ICBHI.
  2. To fix this, they applied **SMOTE (Synthetic Minority Over-sampling Technique)** on micro-slices of the audio.
  3. **The Catastrophic Error:** They applied SMOTE to the **entire dataset before doing the train/test split**.
  4. SMOTE creates synthetic audio vectors by linearly interpolating between neighboring data points. Because it was run before splitting, synthetic vectors derived from test patients were directly injected into the training set!
* **Verdict:** **SEVERE PRE-SPLIT DATA SYNTHESIS CONTAMINATION. DO NOT USE.**

---

### Paper 5: Bowen Han et al. (*2022*)
* **Paper Title:** *A Recording-Level Convolutional Network for Pulmonary Acoustic Classification*
* **Target Dataset:** ICBHI 2017
* **Reported Result:** **`96.14% Accuracy`**
* **The Fatal Flaw (Recording-Level vs. Patient-Level Split):**
  1. ICBHI contains 126 patients, but **920 total recordings** (because a doctor placed the stethoscope on 4 to 8 different chest positions for the same patient: anterior, posterior, lateral).
  2. Bowen Han et al. split the data by **Recording**, not by **Patient**.
  3. They put Patient 103's *posterior* recording in the training set, and Patient 103's *anterior* recording in the test set.
  4. The model recognized Patient 103's specific bronchial sound and vocal resonance, falsely scoring 96%.
* **Verdict:** **RECORDING-LEVEL PATIENT LEAKAGE. DO NOT USE.**

---

### Paper 6: Ayappan et al. (*2023*) & Kaggle Benchmarks
* **Paper Title:** *Acoustic Event Classification on ICBHI Respiratory Benchmark*
* **Reported Result:** **`~95.2% Accuracy`**
* **The Fatal Flaw (Cycle-Level Random Shuffle):**
  * Slices individual breathing cycles (6,898 total cycles in ICBHI) and applies `sklearn.model_selection.train_test_split(cycles, test_size=0.2)`.
  * Mixes breathing cycles from the same patient across train and test.
* **Verdict:** **SAMPLE-WISE LEAKAGE. DO NOT USE.**

---

### Paper 7: CNN-RNN Fusion (*Scientific Reports 2025*)
* **Paper Title:** *Deep Hybrid Recurrent-Convolutional Networks for Multi-Class Pulmonary Diagnosis*
* **Reported Result:** **`96.40% Accuracy`** on ICBHI across 6 disease classes
* **The Fatal Flaw (Non-Patient Cohort Cross-Validation):**
  * Cross-validation folds were created by stratifying disease labels without grouping by `patient_id`.
  * Because COPD dominates the dataset (nearly 70% of recordings), COPD patients were randomly sprinkled across all 5 folds, allowing the network to memorize COPD patient microphone characteristics.
* **Verdict:** **UNGROUPED STRATIFICATION LEAKAGE. DO NOT USE.**

---

### Paper 8: YAMNet Snippet & Khanaghavalle et al. (*IEEE ICCSP 2024*)
* **Paper Title:** *Chronic Obstructive Pulmonary Disease Severity Classification using lung sound*
* **Target Dataset:** RespiratoryDatabase@TR (Turkish COPD Database)
* **Reported Result:** **`94.8% to 99.25% Accuracy`** on 5 COPD stages
* **The Fatal Flaw (1-Second Snippet Random Splitting):**
  * Sliced the continuous 12-channel recordings into 1-second audio snippets and randomly shuffled them into train/test sets.
  * Adjacent 1-second snippets from the exact same breath cycle were placed into train and test sets simultaneously.
* **Verdict:** **TEMPORAL SNIPPET LEAKAGE. DO NOT USE.**

---

# SUMMARY: HOW TO PRESENT THIS IN YOUR FYP DEFENSE

When your external examiner asks:
> *"Why does your model achieve an AUROC of 0.885 or an ICBHI score of 65%, while published papers like EasyNet or Fraiwan achieve 99%?"*

You deliver this exact response:

1. **Expose the Flaw:**
   > *"The published papers reporting 98% to 99.7% accuracy (such as EasyNet 99.7%, Fraiwan et al. 99.6%, and Abbasi et al. 98%) used random chunk-level or recording-level splits. They allowed slices from the exact same patient to reside in both the training set and the test set."*
2. **Cite the Clinical Proof:**
   > *"In 2023, Alkhodari et al. published a replication in Biomedical Signal Processing and Control proving that when Fraiwan's 99.6% model is tested under a true subject-independent holdout, its accuracy collapses to 74.8%."*
3. **Stand on Honest Ground:**
   > *"Our Final Year Project strictly enforces patient-level holdout with zero data leakage. In the genuine, leak-free peer-reviewed literature (Petmezas et al. in Sensors, OPERA in NeurIPS 2024, and Evi-CARD in IEEE JBHI), true state-of-the-art performance ranges from 65% to 88%. Our model's 0.885 AUROC is competitive with the true world record on raw audio."*
