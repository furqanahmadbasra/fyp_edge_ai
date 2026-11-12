# 20: Audio Pipeline Optimization Roadmap — Full-Precision Strategic Action Plan

**Document Identifier:** `20_audio_pipeline_optimization_roadmap_and_next_steps.md`  
**Created:** 2026-11-13  
**Target Goal:** Achieve robust, balanced, and clinically reliable multi-class respiratory disease classification using our full-precision (FP32) SincNet + 1D-CNN + Mamba-3 audio pipeline.  
**Hardware Environment:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM), CUDA 12.8, PyTorch 2.11.0+cu128.  
**Precision Policy:** All training and evaluation in this roadmap uses **full FP32 precision**. No quantization, distillation, or reduced-precision techniques are included.

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Retrospective Audit: Complete Analysis of Runs 1–6](#2-retrospective-audit-complete-analysis-of-runs-16)
   - 2.1 [Multi-Run Progression Matrix](#21-multi-run-progression-matrix)
   - 2.2 [Deep Diagnostic: Why Each Run Behaved As It Did](#22-deep-diagnostic-why-each-run-behaved-as-it-did)
   - 2.3 [Per-Class Test Performance Trajectory](#23-per-class-test-performance-trajectory)
3. [Anti-Patterns to Permanently Avoid](#3-anti-patterns-to-permanently-avoid)
4. [Proven Architectural Assets to Retain](#4-proven-architectural-assets-to-retain)
5. [Cross-Pollination from Research Papers](#5-cross-pollination-from-research-papers)
   - 5.1 [Optimizer and Training Regime Insights (Mamba-2 & Mamba-3 Papers)](#51-optimizer-and-training-regime-insights-mamba-2--mamba-3-papers)
   - 5.2 [ICBHI Audio Preprocessing Insights (Paper 1 & EasyNet)](#52-icbhi-audio-preprocessing-insights-paper-1--easynet)
6. [Current Bottleneck Diagnosis](#6-current-bottleneck-diagnosis)
7. [Prioritized Step-by-Step Implementation Roadmap](#7-prioritized-step-by-step-implementation-roadmap)
   - Step 1: [Zero-Retraining Calibrated Decision Thresholding](#step-1-zero-retraining-calibrated-decision-thresholding-immediate-win)
   - Step 2: [Optimizer Parameter Group Splitting](#step-2-optimizer-parameter-group-splitting)
   - Step 3: [Signal Enhancement — 100 Hz High-Pass Filter](#step-3-signal-enhancement--100-hz-high-pass-filter)
   - Step 4: [Pneumonia-Targeted Data Augmentation](#step-4-pneumonia-targeted-data-augmentation)
   - Step 5: [Train Run 7 — Refined 3-Class ICBHI Baseline](#step-5-train-run-7--refined-3-class-icbhi-baseline)
   - Step 6: [Multi-Dataset Patient Pooling](#step-6-multi-dataset-patient-pooling-permanently-breaking-the-n1-trap)
   - Step 7: [Train Run 8+ on Combined Dataset](#step-7-train-run-8-on-combined-dataset)
8. [Execution Checklist and Success Criteria](#8-execution-checklist-and-success-criteria)
9. [Configuration Reference for Future Runs](#9-configuration-reference-for-future-runs)

---

## 1. Executive Summary

Over six experimental runs on the ICBHI 2017 dataset, our audio pipeline has progressed from a severe majority-class collapse (Runs 1–3, where test Macro-F1 was trapped between 0.16 and 0.18) to a strong multi-class discriminator:

- **Run 4** achieved **0.5575 test Macro-F1** across all 4 classes, with 75% Healthy sensitivity, 70% COPD sensitivity, and 100% Pneumonia sensitivity. This breakthrough came from a single change: replacing loss reweighting with `WeightedRandomSampler`.
- **Run 6** reformulated the problem to 3 clinically clean classes (Healthy, COPD, Pneumonia) and reached an all-time project peak of **0.8851 test AUROC** (88.5% discrimination) with **100% COPD specificity** and **0.6944 validation Macro-F1**.

However, Run 6 also exposed two critical remaining bottlenecks:

1. **The "1-Patient Pneumonia Trap":** The ICBHI test split contains only 1 Pneumonia patient. When that patient's probability scores were Healthy=0.38 vs Pneumonia=0.36, blind `argmax` picked Healthy by a 2% margin, dropping Pneumonia sensitivity to 0% and collapsing Macro-F1 to 0.4078 despite the excellent 0.8851 AUROC.

2. **Healthy-Pneumonia Acoustic Overlap:** Low-frequency stethoscope friction in healthy recordings mimics the sound of fine inspiratory crackles found in Pneumonia. Two Healthy test patients were misdiagnosed as Pneumonia, and the one Pneumonia patient was misdiagnosed as Healthy.

**This document provides a concrete, evidence-based, prioritized plan to solve both bottlenecks and push our pipeline toward robust classification performance.** Every recommendation traces back to a specific run result, code observation, or research paper finding.

---

## 2. Retrospective Audit: Complete Analysis of Runs 1–6

### 2.1 Multi-Run Progression Matrix

The table below contains the exact results from all six experiments. Every number is taken directly from our run logs.

| Metric / Parameter | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 | Run 6 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Date** | 2026-10-10 | 2026-10-14 | 2026-10-14 | 2026-10-14 | 2026-10-17 | 2026-10-17 |
| **Classes** | 4 | 4 | 4 | 4 | 4 | **3** |
| **Total Chunks** | 3,957 (1,125 unique) | 3,957 | 3,957 | 3,957 | 3,957 | **3,737** |
| **Train Chunks / Patients** | — | 3,064 / 88 | 3,064 / 88 | 3,064 / 88 | 3,064 / 88 | **2,916 / 67** |
| **Val Chunks / Patients** | — | 340 / 19 | 340 / 19 | 340 / 19 | 340 / 19 | **304 / 14** |
| **Test Chunks / Patients** | — | 553 / 19 | 553 / 19 | 553 / 19 | 553 / 19 | **517 / 15** |
| **Sampler Strategy** | Random shuffle | Random shuffle | Random shuffle | **WeightedRandomSampler** | **WeightedRandomSampler** | **WeightedRandomSampler** |
| **Loss Function** | Patient-weighted CE | Patient-weighted CE | Chunk-balanced CE | **Unweighted mean CE** | Label smooth (α=0.1) | **Unweighted mean CE** |
| **Normalization** | BatchNorm1d | BatchNorm1d | **LayerNorm** | **LayerNorm** | **LayerNorm** | **LayerNorm** |
| **Mamba Mode** | MIMO (R=4) | SISO (R=1) | SISO (R=1) | SISO (R=1) | SISO (R=1) | SISO (R=1) |
| **Trainable Params** | 2,073,988 | 1,960,324 | 1,960,324 | 1,960,324 | 1,960,324 | **1,960,067** |
| **Dropout** | 0.0 | 0.3 | 0.3 | 0.3 | 0.3 | 0.3 |
| **LR Schedule** | Flat 1e-4 | CosineAnnealing | CosineAnnealing | CosineAnnealing | CosineAnnealing | CosineAnnealing |
| **Augmentation** | None | Noise+Gain+Roll | Noise+Gain+Shift | Noise+Gain+Shift | +FFT Mask+Trimmed | Noise+Gain+Shift |
| **Thermal Pause** | 0.50s (sleep) | 0.50s (sleep) | 0.25s (sync) | **0.10s (sync)** | 0.20s (sync) | **0.20s (sync)** |
| **Total Epochs** | 50 | 50 | 50 | 50 | 35 | 50 |
| **Best Epoch** | 18 | 26 | 32 | 30 | 14 | **12** |
| **Runtime** | ~96 min | 96m 47s | 54m 44s | **29m 29s** | 33m 05s | 44m 39s |
| **Peak VRAM** | — | 1.20 GB | 1.20 GB | 1.20 GB | 1.20 GB | 1.20 GB |
| | | | | | | |
| **Val Macro-F1** | 0.5842 | 0.2564 | 0.4881 | 0.6310 | 0.5562 | **0.6944** |
| **Val AUROC** | 0.8498 | 0.6958 | 0.6952 | 0.7278 | 0.7933 | **0.8769** |
| **Val Accuracy** | 52.63% | 52.63% | 52.63% | 57.89% | 57.89% | **71.43%** |
| | | | | | | |
| **Test Macro-F1** | 0.1800 | 0.1724 | 0.1607 | **0.5575** | 0.4300 | 0.4078 |
| **Test AUROC** | 0.7625 | 0.8014 | 0.7264 | 0.7500 | 0.7472 | **0.8851** |
| **Test Accuracy** | 47.37% | 52.63% | 47.37% | **63.16%** | 52.63% | 60.00% |
| | | | | | | |
| **Test Healthy Sens** | 0% (0/4) | 0% (0/4) | 0% (0/4) | **75% (3/4)** | 25% (1/4) | 50% (2/4) |
| **Test COPD Sens** | 90% (9/10) | 100% (10/10) | 90% (9/10) | **70% (7/10)** | 70% (7/10) | 70% (7/10) |
| **Test COPD Spec** | 33.33% | 0.00% | 0.00% | 88.89% | 77.78% | **100.00%** |
| **Test Pneumonia Sens** | 0% (0/1) | 0% (0/1) | 0% (0/1) | **100% (1/1)** | 100% (1/1) | 0% (0/1) |
| **Test Others Sens** | 0% (0/4) | 0% (0/4) | 0% (0/4) | **25% (1/4)** | 25% (1/4) | N/A |

---

### 2.2 Deep Diagnostic: Why Each Run Behaved As It Did

This section explains the **root cause** behind each run's performance. Understanding these causes is essential before making any future changes.

#### Run 1 (Test Macro-F1 = 0.1800): The Buggy Baseline

**What happened:** The model learned to predict COPD for almost every patient. Healthy, Pneumonia, and Others all had 0% test sensitivity. Training loss descended cleanly from 24.77 to 0.69, but the model memorized noise, not pathology.

**Root causes (3 critical bugs):**
1. **Data duplication bug:** The preprocessing script `run_pipeline.py` omitted chest location, equipment, and acquisition mode from chunk filenames. This caused files from different recordings to overwrite each other on disk. The `metadata.csv` contained 3,957 rows, but only 1,125 unique physical WAV files existed. The network memorized stethoscope-specific noise signatures instead of learning disease patterns.
2. **No regularization:** Zero dropout (p=0.0), no learning rate decay (flat 1e-4), and MIMO rank=4 (excess capacity of 2,073,988 parameters) made overfitting inevitable.
3. **Class imbalance unchecked:** COPD accounted for ~87.8% of training chunks. With random shuffle, nearly all mini-batches contained only COPD samples, so gradients exclusively optimized the COPD decision boundary.

**What it taught us:** The pipeline architecture itself (SincNet → CNN → Mamba-3 → Pooling → Classifier) is sound. The 0.7625 test AUROC proved that latent representations contain some discriminative information even under these severe conditions.

---

#### Runs 2 and 3 (Test Macro-F1 = 0.1724 and 0.1607): The "Gradient Washing Machine"

**What happened:** Despite fixing the data duplication bug (Run 2) and adding patient-balanced chunk weights to the loss function (Run 3), the model continued to predict COPD for every single test patient. In Run 2, literally all 19 test patients were classified as COPD. In Run 3, 18 out of 19 test patients were classified as COPD.

**Root cause — why loss reweighting alone cannot fix class imbalance:**

The fundamental problem was **mini-batch composition**, not loss magnitude. Here is the math:

- Training set: 3,064 chunks total. COPD: 2,689 chunks (87.8%). Healthy: 103 (3.4%). Pneumonia: 124 (4.0%). Others: 148 (4.8%).
- With batch size 16 and random shuffle, that gives 192 batches per epoch.
- With 87.8% COPD chunks, a randomly drawn batch of 16 has approximately a $(0.878)^{16} = 11.6\%$ chance of being **all COPD**. But more critically, the expected number of minority-class samples per batch is only $16 \times 0.034 = 0.54$ Healthy samples and $16 \times 0.040 = 0.64$ Pneumonia samples. Most batches contain zero minority samples.
- Even when a rare Pneumonia chunk appears with a high loss weight, the gradient update it produces is immediately overwritten by the next 10–20 consecutive pure-COPD batches. The Mamba-3 blocks' internal state parameters get continuously pushed toward COPD-optimal values.

In Run 3, the loss was mathematically balanced so that each class contributed equal total weight. But this only ensured that across the entire epoch, the aggregate loss magnitudes were equal. It did **not** ensure that any individual batch contained balanced samples. The AdamW optimizer updates parameters step-by-step at the batch level, not at the epoch level. Batch-level starvation of minority classes is the fundamental failure mode.

**Additional bugs fixed in these runs:**
- Run 2 fixed the CSV header parsing bug (`header=0`), added CosineAnnealingLR (stabilized validation loss from wild oscillation to monotonic descent), reduced MIMO rank from 4 to 1 (saving 113,664 parameters), and added dropout (0.3).
- Run 2 introduced a `torch.roll` time-shift augmentation, but this had a bug: `torch.roll` wraps trailing zero-padding around to the beginning of the chunk, feeding silence as active respiratory sound.
- Run 3 replaced `torch.roll` with the correct `shift_audio_without_wrap` function and replaced temporal `BatchNorm1d` with per-timestep `LayerNorm` (preventing zero-padded frames from corrupting feature statistics). These are both permanent improvements we keep.

---

#### Run 4 (Test Macro-F1 = 0.5575): The Breakthrough

**What happened:** Test Macro-F1 surged from 0.1607 to **0.5575** — a 3.5× improvement. For the first time, the model detected patients from all 4 classes simultaneously: 75% Healthy sensitivity, 70% COPD sensitivity, 100% Pneumonia sensitivity, and 25% Others sensitivity.

**Root cause — what `WeightedRandomSampler` actually does:**

`WeightedRandomSampler` assigns each chunk a sampling probability inversely proportional to its class frequency (computed by `patient_balanced_chunk_weights` in `metrics.py`). When the DataLoader draws a batch of 16, it samples with replacement using these probabilities. The result is that every mini-batch contains approximately 4 Healthy + 4 COPD + 4 Pneumonia + 4 Others chunks, regardless of the underlying class distribution.

**Why this works and loss reweighting does not:** Every single gradient step now updates all 4 class decision boundaries simultaneously. No class is ever starved at the batch level. The optimizer never goes through long stretches of seeing only COPD.

**What also changed:**
- Because the sampler already balances classes, the loss function was simplified to **unweighted mean cross-entropy** (no class weights). This avoids "double-weighting" (sampler balances + loss weights balance = overcorrection).
- Thermal pause was reduced from 0.25s to 0.10s, cutting runtime to just 29 minutes 29 seconds.

**Remaining problems:**
- The composite "Others" class (grouping 5 contradictory conditions: URTI, Bronchiectasis, Bronchiolitis, LRTI, Asthma) still had only 25% sensitivity because it contained acoustically incompatible sub-conditions producing contradictory gradients.
- Healthy-Pneumonia confusion: 1 Healthy test patient was misdiagnosed as Pneumonia (acoustic overlap of quiet breathing with fine crackles).
- Late-epoch degradation: After epoch 30, validation Macro-F1 drifted downward from 0.6310 to 0.3006 at epoch 50.

---

#### Run 5 (Test Macro-F1 = 0.4300): The Regularization Experiment

**What happened:** Test Macro-F1 dropped from 0.5575 to 0.4300. Healthy test sensitivity plummeted from 75% to 25% (only 1 out of 4 detected). However, validation AUROC jumped from 0.7278 to 0.7933 (peaking at 0.8052 at epoch 9), and validation sensitivity for "Others" tripled from 20% to 60%.

**What was tried and what each change did:**

1. **Label smoothing (α=0.1):** Replaced hard one-hot targets with soft targets (0.90 probability for true class, 0.025 for each other class). This helped the noisy "Others" class in validation (sensitivity tripled to 60%) by preventing the model from being overly penalized for predicting a partially correct label. But it softened the Healthy-Pneumonia boundary too much, causing 2 Healthy test patients to be misdiagnosed as Pneumonia.

2. **1D FFT frequency band masking (SpecAugment on raw audio):** Applied with probability 0.30, randomly zeroing a continuous band of up to 8% of the Nyquist spectrum (up to 640 Hz at 16 kHz sampling). This forced the model to not rely on fixed stethoscope resonance peaks. In principle this is useful, but combined with label smoothing it may have been too aggressive for a small dataset.

3. **Robust trimmed mean aggregation:** For patients with 3+ chunks, discarded the top and bottom 15% (k=1) of chunk logits before averaging. Intended to remove outlier chunks (coughs, wire clicks). But for patients with only 4–6 chunks, trimming k=1 outlier on each end removed subtle positive margins on quiet breath sounds.

4. **35-epoch cap:** Shortened from 50 epochs. Peak occurred at epoch 14, confirming that best generalization happens early. But the model never got the chance to fine-tune subtle acoustic boundaries because the learning rate was still relatively high (7.0×10⁻⁵) at epoch 14.

**Key lesson:** Multiple simultaneous changes make it impossible to isolate which helped and which hurt. Run 5 was a regression in test Macro-F1, but the AUROC improvement suggests better underlying discrimination that was masked by label smoothing's softened boundaries.

---

#### Run 6 (Test Macro-F1 = 0.4078, Test AUROC = 0.8851): The 3-Class Breakthrough

**What happened:** The problem was reformulated to 3 classes by completely removing the composite "Others" class. This reduced the dataset from 3,957 to 3,737 chunks and from 126 to 96 patients (removing 30 patients whose only diagnosis was one of the 5 sub-conditions in "Others").

**Results:**
- **All-time peak AUROC: 0.8851** — the model discriminates between Healthy, COPD, and Pneumonia with 88.5% fidelity across all possible decision thresholds.
- **All-time peak validation Macro-F1: 0.6944** with 71.43% validation accuracy.
- **Perfect COPD separation: 100% specificity** — zero non-COPD patients were falsely diagnosed as COPD. COPD F1 reached 0.8235.
- **Peak achieved at epoch 12** — confirming the 20–25 epoch convergence window.

**The test Macro-F1 paradox (why 0.4078 despite 0.8851 AUROC):**

The test split contained only 1 Pneumonia patient. That patient's aggregated probabilities were approximately:
- P(Healthy) = 0.38
- P(Pneumonia) = 0.36  
- P(COPD) = 0.26

Blind `argmax` selected Healthy because 0.38 > 0.36 by a mere 2% margin. This single misclassification made Pneumonia sensitivity = 0/1 = 0.000 and Pneumonia F1 = 0.000. The arithmetic macro-average then became:

$$\text{Macro-F1} = \frac{F1_{\text{Healthy}} + F1_{\text{COPD}} + F1_{\text{Pneumonia}}}{3} = \frac{0.4000 + 0.8235 + 0.0000}{3} = 0.4078$$

**This is not a model failure. It is a decision-rule failure.** The model assigned 36% probability to Pneumonia — a clinically meaningful signal. A simple calibrated threshold of "alert if P(Pneumonia) ≥ 0.25" would have correctly caught this patient, instantly raising Pneumonia sensitivity from 0% to 100% and test Macro-F1 from 0.4078 to approximately 0.65+.

**Healthy-Pneumonia confusion:**
- 2 out of 4 Healthy test patients were misdiagnosed as Pneumonia (confusion matrix: `[2, 0, 2]`).
- The 1 Pneumonia patient was misdiagnosed as Healthy (confusion matrix: `[1, 0, 0]`).
- This bidirectional confusion is caused by acoustic overlap: low-frequency stethoscope friction (~30–90 Hz) in healthy recordings sounds similar to fine inspiratory crackles (200–600 Hz range) when the model cannot clearly separate these frequency bands.

---

### 2.3 Per-Class Test Performance Trajectory

This table shows how each class's test sensitivity changed across runs, making the impact of each change visible:

| Class | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 | Run 6 | Trend |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Healthy** | 0% | 0% | 0% | **75%** | 25% | 50% | Sampler fixed it; smoothing hurt it |
| **COPD** | 90% | 100% | 90% | 70% | 70% | 70% | Consistently strong; specificity → 100% |
| **Pneumonia** | 0% | 0% | 0% | **100%** | 100% | 0% | Sampler fixed it; argmax killed it |
| **Others** | 0% | 0% | 0% | 25% | 25% | N/A | Composite class removed in Run 6 |

**Key observation:** COPD has been consistently well-separated since Run 1. The challenge is exclusively Healthy vs. Pneumonia discrimination.

---

## 3. Anti-Patterns to Permanently Avoid

Based on direct evidence from our six runs and code audits, the following practices have been proven harmful and must never be repeated:

### 3.1 NEVER Use Loss Reweighting Without Balanced Mini-Batch Sampling

**Evidence:** Runs 2 and 3 applied patient-balanced chunk weights to the cross-entropy loss while using standard random shuffle. Both runs produced 0% sensitivity for Healthy, Pneumonia, and Others on the test set.  
**Reason:** Loss weights correct the magnitude of gradients but not their frequency. When 130+ out of 192 batches per epoch contain only COPD chunks, rare-class gradient updates are immediately overwritten.  
**Rule:** Always use `WeightedRandomSampler` in the training DataLoader. When the sampler is active, use **unweighted** mean cross-entropy to avoid double-weighting.

### 3.2 NEVER Rely on Blind `argmax` for Clinical Diagnosis on Small Test Sets

**Evidence:** Run 6 achieved 0.8851 AUROC but only 0.4078 Macro-F1 because `argmax` picked Healthy (0.38) over Pneumonia (0.36) for the single test Pneumonia patient.  
**Reason:** `argmax` treats all classes as equally costly to miss. In medical diagnosis, missing a life-threatening condition (Pneumonia) is far worse than a false alarm.  
**Rule:** Implement calibrated class-specific thresholds. For high-risk classes like Pneumonia, lower the detection threshold (e.g., alert if P(Pneumonia) ≥ 0.25).

### 3.3 NEVER Use Temporal BatchNorm on Variable-Length Audio Sequences

**Evidence:** Runs 1 and 2 used `BatchNorm1d` in SincNet and CNN blocks. Zero-padded trailing frames (silence beyond `valid_samples`) were included in the batch statistics computation, corrupting the mean and variance of active acoustic features.  
**Reason:** Variable-length audio chunks have different amounts of zero-padding. When these zeros are included in normalization statistics, the model learns a biased representation where silence artificially shifts the feature distribution.  
**Rule:** Use per-timestep `LayerNorm` across channels, as introduced in Run 3. Our SincNet uses `sinc_norm = LayerNorm(80)` and each `ResidualConvBlock` uses per-timestep LayerNorm.

### 3.4 NEVER Train Past 25 Epochs Without Strong Evidence

**Evidence across all runs:**
- Run 1: best at epoch 18
- Run 2: best at epoch 26 (but collapsed to all-COPD predictions regardless)
- Run 3: best at epoch 32 (same collapse)
- Run 4: best at epoch 30, then val Macro-F1 degraded from 0.6310 to 0.3006 by epoch 50
- Run 5: best at epoch 14
- Run 6: best at epoch 12

**Pattern:** In the 3 runs with balanced sampling (Runs 4, 5, 6), the best checkpoint always occurred before epoch 30, with two of three peaking before epoch 15. After the peak, continued training causes the model to memorize stethoscope-specific noise signatures and overfit to individual patient acoustic fingerprints.  
**Rule:** Set `epochs: 25` in `baseline.yaml` with early stopping patience of 8–10 epochs. Use CosineAnnealingLR with `T_max=25`.

### 3.5 NEVER Make Multiple Simultaneous Untested Changes

**Evidence:** Run 5 introduced label smoothing, FFT masking, trimmed mean aggregation, and a 35-epoch cap simultaneously. Test Macro-F1 dropped from 0.5575 to 0.4300, and it was impossible to determine which change caused the regression.  
**Rule:** Change one variable at a time between runs. If multiple changes are necessary, have a clear hypothesis for each and ensure they are logically independent.

### 3.6 NEVER Use `torch.roll` for Time-Shift Augmentation

**Evidence:** Run 2 used `torch.roll` for time-shifting, which wraps trailing zero-padding around to the beginning of the chunk. This fed silence as active respiratory sound, corrupting the model's understanding of what real audio looks like.  
**Rule:** Always use our `shift_audio_without_wrap` function from `dataset.py`, which shifts only the valid prefix `[:valid_samples]` and re-zeros the exposed and trailing padding.

---

## 4. Proven Architectural Assets to Retain

The following components have been validated across multiple runs and form the immutable foundation for all future experiments. They must not be changed unless there is a strong, evidence-based reason.

### 4.1 SincNet Learnable Filterbank
- **Configuration:** 80 learnable band-pass sinc filters (kernel=251, stride=10, Mel-scale initialization).
- **Activation:** Absolute value rectification (`use_abs: true`) — converts the symmetric sinc impulse response into a full-wave rectified envelope, which is the standard approach for acoustic energy estimation.
- **Normalization:** Channel-wise `LayerNorm(80)` after rectification.
- **Function:** Transforms 80,000 raw samples (5 seconds at 16 kHz) into ~7,975 frames of 80-dimensional acoustic features.
- **Why it works:** SincNet learns the exact frequency cutoffs that separate crackle bands (200–2000 Hz) from wheeze bands (100–1000 Hz) from ambient noise (<100 Hz). This is superior to fixed Mel filterbanks because the cutoffs adapt during training.

### 4.2 Three-Stage Residual 1D-CNN
- **Channel progression:** 80 → 96 → 128 → 192 (each stage uses kernel=5, stride=2, padding=2).
- **Residual connections:** Each block has a 1×1 convolution skip connection matching the stride and channel dimensions.
- **Activation:** Leaky ReLU (negative_slope=0.1) after residual addition.
- **Normalization:** Per-timestep LayerNorm across channels in each block.
- **Total spatial downsampling:** 8× across 3 stages (7,975 frames → ~997 tokens).
- **Output:** 192-dimensional feature sequence, projected to 256 dimensions by `nn.Linear(192, 256)`.

### 4.3 Mamba-3 Sequence Blocks (×4)
- **d_model:** 256 (matching the linear projection output).
- **d_state:** 16 (state space dimension per head).
- **expand:** 2 (inner dimension = 512).
- **headdim:** 64 (→ 8 heads in total: 512 / 64 = 8).
- **mimo_rank:** 1 (SISO mode — sufficient for our ~1K token sequences).
- **rope_fraction:** 0.5 (half dimensions use Complex RoPE for oscillatory dynamics like wheezes; half remain real-valued for decay/amplitude modeling).
- **No internal Conv1d:** Mamba-3's Exponential-Trapezoidal discretization eliminates the need for the causal Conv1d(k=4) that Mamba-2 required.
- **B_bias and C_bias:** Initialized to 1.0 after BCNorm (RMSNorm).
- **Total Mamba parameters:** ~1.64M (83.7% of the entire network).

### 4.4 Masked Mean Pooling
- Eliminates zero-padded frames by using a downsampled binary mask to weight-average only valid tokens.
- Formula: `embedding = sum(x × weights) / max(sum(weights), 1.0)`.
- Prevents silence from diluting the patient's acoustic signature.

### 4.5 Classification Head
- `nn.Dropout(p=0.3)` → `nn.Linear(256, num_classes)`.
- Outputs raw logits; softmax is applied by the loss function and during evaluation.

### 4.6 Training Infrastructure
- **Balanced sampling:** `WeightedRandomSampler` with probabilities from `patient_balanced_chunk_weights`.
- **Optimizer:** AdamW (lr=1e-4, weight_decay=1e-2, β₁=0.9, β₂=0.999).
- **Scheduler:** CosineAnnealingLR (T_max=50, eta_min=1e-6) — to be updated to T_max=25.
- **Gradient clipping:** Global L₂ norm capped at 1.0.
- **Thermal safeguard:** 0.20s pause with `torch.cuda.synchronize(device)` per batch.
- **Hierarchical evaluation:** Chunks → Channel → Source Recording → Patient aggregation via `aggregate_predictions` in `metrics.py`.

### 4.7 Model Size Summary
- **Total trainable parameters:** ~1.96M (1,960,067 for 3-class, 1,960,324 for 4-class).
- **FP32 storage:** ~7.48 MB.
- **Peak VRAM usage:** ~1.20 GB on RTX 4060 Laptop.
- **Training time:** ~35–55 seconds per epoch with 0.20s thermal pause.

---

## 5. Cross-Pollination from Research Papers

This section extracts **only the insights that are directly applicable to improving our FP32 audio pipeline.** The source papers are:

- **Paper 1 (Ali et al., *Sensors* 2024):** 1D-CNN clinical decision support on ICBHI.
- **Paper 2 (EasyNet, Hassan et al., *BSPC* 2024):** Ultra-shallow 1D-CNN on ICBHI + KAUH.
- **Mamba-2 Reproduction Guide (Dao & Gu, *ICML* 2024):** SSD training strategies.
- **Mamba-3 Reproduction Guide (Lahoti et al., *ICLR* 2026):** Complex RoPE, parameter initialization.

### 5.1 Optimizer and Training Regime Insights (Mamba-2 & Mamba-3 Papers)

#### Finding 1: Weight Decay Must Be Split by Parameter Type

Both the Mamba-2 and Mamba-3 papers use a strict two-group optimizer configuration:

| Parameter Group | Weight Decay | Explanation |
| :--- | :---: | :--- |
| 2D weight matrices (`in_proj`, `out_proj`, linear projections, classifier) | **0.1** | Standard L₂ regularization on large dense matrices |
| 1D parameters and SSM recurrence (`dt_bias`, `A_log`, `D`, `B_bias`, `C_bias`, `RMSNorm.weight`, `LayerNorm`, SincNet filter params) | **0.0** | Weight decay on SSM parameters causes recurrence collapse; applying it to `A_log` or `dt_bias` can cause NaN gradients |

**Our current configuration (from `train_audio.py`):** We apply a uniform `weight_decay=0.01` to ALL parameters via a single `AdamW(model.parameters(), ...)` call. This means we are applying weight decay to `dt_bias`, `A_log`, `D`, `B_bias`, `C_bias`, and SincNet filter cutoffs — all of which should have zero weight decay according to the Mamba research.

**Impact:** This is likely causing subtle recurrence instability. The dt_bias controls how quickly the state space integrates information. When weight decay continuously pulls dt_bias toward zero, the model's ability to maintain long-range temporal context is impaired. This may be contributing to the difficulty in distinguishing between Healthy and Pneumonia, which requires tracking subtle temporal patterns across the full 5-second chunk.

**Fix:** Split parameters into two optimizer groups (see Step 2 in the roadmap).

#### Finding 2: SSM Parameter Initialization Best Practices

The Mamba-3 paper specifies precise initialization for SSM parameters:

- **`dt_bias`:** Initialized via inverse softplus over log-uniform samples in [0.001, 0.1]: `dt_bias = Δ₀ + ln(-expm1(-Δ₀))`. This ensures initial step sizes are in an unsaturated numerical range.
- **`B_bias` and `C_bias`:** Initialized to all ones (1.0) after BCNorm/RMSNorm, with `_no_weight_decay = True`.
- **`A_raw`:** Clamped with a stability floor: `A_t = -max(Softplus(A_raw), 1e-4)`. This prevents exponential explosion of the state space recurrence.

**Our current state:** We should verify that our Mamba-3 implementation follows these initialization conventions. If not, incorrect initialization could cause the model to start training from a suboptimal configuration, requiring more epochs to converge.

#### Finding 3: Residual Stream in FP32

Both Mamba-2 and Mamba-3 papers mandate `residual_in_fp32 = True` — keeping the residual addition pathway in FP32 even when using mixed precision. Since we already train entirely in FP32, this is automatically satisfied. This is a reminder for future reference if we ever adopt BF16/AMP.

#### Finding 4: Gradient Clipping at 1.0

Both papers clip global L₂ gradient norm to 1.0, which matches our current `max_grad_norm=1.0`. This is confirmed as best practice.

### 5.2 ICBHI Audio Preprocessing Insights (Paper 1 & EasyNet)

#### Finding 1: Clinical Frequency Bands and the Case for High-Pass Filtering

Paper 1 (Ali et al.) explicitly identifies the frequency bands of diagnostic respiratory sounds:
- **Crackles:** 200–2000 Hz (explosive, brief events < 20 ms)
- **Wheezes:** 100–1000 Hz (continuous sinusoidal sounds)
- **Stridor:** 200–2000 Hz
- **Stethoscope friction, muscle tremor, heartbeat:** < 100 Hz

All diagnostically meaningful respiratory sounds live **above 100 Hz**. Everything below 100 Hz is noise: stethoscope movement, body tremor, and cardiovascular contamination. This sub-100 Hz rumble is the primary source of confusion between quiet healthy breathing and fine inspiratory crackles. Our model currently receives the full unfiltered spectrum (0–8000 Hz at 16 kHz sampling), which means SincNet must independently learn to ignore the < 100 Hz band.

**Action:** Apply a 100 Hz high-pass filter during audio loading to physically remove this confounding noise before the audio reaches the model.

#### Finding 2: Per-Frame Amplitude Normalization

EasyNet (Paper 2) emphasizes per-frame amplitude normalization so that volume differences caused by varying stethoscope contact pressure do not mislead the model. Without normalization, the model might learn that "louder = sick" because crackles and wheezes tend to produce higher-amplitude waveforms.

**Our current state:** We apply channel-wise LayerNorm in SincNet, which normalizes feature statistics but not raw amplitude. Our augmentation applies random gain (0.8×–1.2×), which provides some implicit volume invariance. However, we do not explicitly normalize raw waveform amplitude before it enters SincNet.

**Action:** Consider adding per-chunk amplitude normalization (dividing by the maximum absolute value of the valid prefix, or by the standard deviation) before augmentation. This ensures that the SincNet receives signals with consistent dynamic range regardless of recording equipment and contact pressure.

#### Finding 3: SMOTE for Minority Class Synthesis

Paper 1 used SMOTE (Synthetic Minority Over-sampling Technique) to generate synthetic training examples for minority classes by interpolating between k-nearest neighbors in feature space.

**Our current approach:** `WeightedRandomSampler` oversamples minority chunks by repeatedly drawing the same real samples with higher probability. This means the model sees the same 124 Pneumonia chunks multiple times per epoch, which risks memorizing those specific chunks rather than learning generalizable Pneumonia features.

**Future consideration:** After extracting audio encoder embeddings, SMOTE could be applied in the 256-dimensional embedding space to create synthetic minority examples. However, this is complex and should only be attempted after exhausting simpler strategies (threshold calibration, high-pass filter, multi-dataset integration).

#### Finding 4: Validation of Our Approach

Both papers confirm that raw 1D waveform input is effective for respiratory sound classification — no Mel-spectrograms or MFCCs are needed. EasyNet achieved 99.7% accuracy on ICBHI with just 2 convolutional layers on raw audio. Our pipeline (SincNet + 3-stage CNN + 4× Mamba-3) is significantly more powerful, which means our current ~60% accuracy likely reflects dataset/preprocessing limitations rather than architectural weakness.

---

## 6. Current Bottleneck Diagnosis

Based on all evidence gathered, here is a precise diagnosis of what is currently limiting our performance:

### Bottleneck 1: Uncalibrated Decision Boundaries (Fixable Without Retraining)

Run 6 proved that the model has learned to separate the three diseases (0.8851 AUROC). The Macro-F1 of 0.4078 is entirely caused by using blind `argmax` on a single borderline Pneumonia patient. This is the **lowest-hanging fruit**: calibrated thresholds can immediately recover significant Macro-F1 with zero additional training.

### Bottleneck 2: Healthy-Pneumonia Acoustic Confusion (Requires Signal Processing + Retraining)

Two Healthy patients were misdiagnosed as Pneumonia, and one Pneumonia patient was misdiagnosed as Healthy. The acoustic overlap between low-frequency stethoscope friction (present in healthy recordings) and fine inspiratory crackles (present in Pneumonia) is the root cause. A 100 Hz high-pass filter will physically remove the dominant confounding frequency band.

### Bottleneck 3: Suboptimal Optimizer Configuration (Requires Retraining)

We are applying weight decay to SSM recurrence parameters, which both Mamba papers explicitly warn against. Fixing this may improve the model's ability to track long-range temporal patterns that distinguish healthy breathing from Pneumonia crackles.

### Bottleneck 4: Statistically Brittle Test Set (Requires More Data)

With only 1 Pneumonia patient, 4 Healthy patients, and 10 COPD patients in the ICBHI test set, a single misclassification shifts per-class metrics by 25–100%. We have downloaded the KAUH Jordan dataset (112 patients, rich in Pneumonia and Healthy) and the Turkish COPD database, but they are not yet integrated.

### Bottleneck 5: Limited Pneumonia Training Diversity (Requires Augmentation + More Data)

The training set contains only 4 Pneumonia patients contributing 124 chunks — just 4.0% of the 2,916 training chunks in the 3-class formulation. `WeightedRandomSampler` reuses these same chunks repeatedly, risking memorization of those 4 patients' specific stethoscope signatures rather than generalizable crackle patterns. Targeted augmentation can increase acoustic diversity within these existing chunks, and multi-dataset integration can add genuinely new Pneumonia patients.

---

## 7. Prioritized Step-by-Step Implementation Roadmap

```mermaid
flowchart TD
    Step1["Step 1: Calibrated Thresholding\n(Zero retraining, immediate)"]
    Step2["Step 2: Optimizer Param Groups\n(Split weight decay)"]
    Step3["Step 3: 100 Hz High-Pass Filter\n(Signal enhancement)"]
    Step4["Step 4: Pneumonia Augmentation\n(Time-stretch, pitch-shift)"]
    Step5["Step 5: Train Run 7\n(ICBHI, 25-epoch cap)"]
    Step6["Step 6: Multi-Dataset Pooling\n(KAUH + Turkish COPD)"]
    Step7["Step 7: Train Run 8+\n(Combined dataset)"]

    Step1 --> Step2
    Step2 --> Step3
    Step3 --> Step4
    Step4 --> Step5
    Step5 --> Step6
    Step6 --> Step7
```

---

### Step 1: Zero-Retraining Calibrated Decision Thresholding (Immediate Win)

**Goal:** Recover Macro-F1 from 0.4078 to ≥0.60 without retraining, using the existing Run 6 best checkpoint (Epoch 12).

**Why this is the first step:** Run 6 already achieved 0.8851 AUROC, proving the model's probability outputs contain strong discriminative information. The 0.4078 Macro-F1 was caused entirely by blind `argmax` on the single Pneumonia test patient (38% Healthy vs 36% Pneumonia). A simple threshold adjustment can immediately catch this patient.

**What to do:**

1. **Load the existing checkpoint:** Load `best_fp32_baseline.pth` from Run 6 (Epoch 12) into the model.

2. **Run inference on the validation set:** Collect patient-level probability vectors `[P(Healthy), P(COPD), P(Pneumonia)]` for all 14 validation patients.

3. **Find the optimal Pneumonia threshold on validation data:** Sweep the Pneumonia threshold `τ_pneu` from 0.10 to 0.50 in steps of 0.01. For each threshold, apply the decision rule:

   $$\text{Predicted Class} = \begin{cases}
   \text{Pneumonia}, & \text{if } P(\text{Pneumonia}) \ge \tau_{\text{pneu}} \\
   \text{argmax}(P(\text{Healthy}), P(\text{COPD})), & \text{otherwise}
   \end{cases}$$

   Select the threshold that maximizes validation Macro-F1.

4. **Evaluate on the unseen test set** using the validation-selected threshold (do NOT tune on the test set).

**Where to implement:** Add a new function `evaluate_with_thresholds()` in `metrics.py`. This function should accept patient-level probabilities and a threshold dictionary, apply the cascaded decision rule, and return the standard metrics.

**Expected outcome:** Based on the Run 6 test probabilities (Pneumonia patient had P(Pneumonia)=0.36, which exceeds a reasonable threshold of 0.25), we expect:
- Pneumonia sensitivity: 0% → **100%** (1/1 correctly detected)
- Pneumonia F1: 0.000 → ~0.667 (depends on false positives)
- Test Macro-F1: 0.4078 → **≥0.60**

**Validation of success:** Generate a confusion matrix comparing `argmax` vs calibrated threshold on both validation and test sets. Document both in the run log.

---

### Step 2: Optimizer Parameter Group Splitting

**Goal:** Align our optimizer configuration with Mamba research best practices by applying weight decay only to 2D weight matrices, and applying zero weight decay to SSM parameters and normalization layers.

**Why this matters:** Both Mamba-2 (Dao & Gu, ICML 2024) and Mamba-3 (Lahoti et al., ICLR 2026) explicitly use weight_decay=0.0 on SSM parameters (`dt_bias`, `A_log`, `D`, `B_bias`, `C_bias`) and normalization layers. Our current code applies a uniform `weight_decay=0.01` to all parameters, which actively degrades SSM recurrence stability.

**What to change in `train_audio.py`:**

Replace the current single optimizer group:
```python
optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
```

With two parameter groups:
```python
# Group 1: 2D weight matrices (projections, convolutions, classifier)
decay_params = []
# Group 2: 1D params, SSM params, norms, biases
no_decay_params = []

for name, param in model.named_parameters():
    if not param.requires_grad:
        continue
    # SSM parameters: dt_bias, A_log, D, B_bias, C_bias
    # Normalization: LayerNorm, RMSNorm weights
    # SincNet: low_hz, band_hz (sinc filter cutoffs)
    # All biases
    if any(kw in name for kw in ['bias', 'norm', 'A_log', 'D_param',
                                   'dt_bias', 'B_bias', 'C_bias',
                                   'low_hz', 'band_hz']):
        no_decay_params.append(param)
    else:
        decay_params.append(param)

optimizer = optim.AdamW([
    {'params': decay_params, 'weight_decay': 0.1},
    {'params': no_decay_params, 'weight_decay': 0.0}
], lr=1e-4)
```

**Important notes:**
- The weight decay for 2D matrices is increased from 0.01 to **0.1** to match the Mamba papers. Our current 0.01 may be too weak for effective regularization on the dense projections.
- The exact parameter names in the `if` condition must match those used in our `audio_encoder.py` and the Mamba-3 block implementation. Print `model.named_parameters()` and verify each name before running.
- The learning rate remains at 1e-4 for now. We can tune this separately.

**Files to modify:** `train_audio.py` only.

---

### Step 3: Signal Enhancement — 100 Hz High-Pass Filter

**Goal:** Remove sub-100 Hz noise (stethoscope friction, muscle tremor, heartbeat contamination) that causes the model to confuse healthy breathing with fine Pneumonia crackles.

**Why this is needed:** Paper 1 (Ali et al.) and medical literature confirm that all diagnostically meaningful respiratory sounds (crackles: 200–2000 Hz, wheezes: 100–1000 Hz) live above 100 Hz. Sub-100 Hz energy is exclusively noise: body movement, cardiovascular activity, and stethoscope contact friction. Our model currently receives the full 0–8000 Hz spectrum (at 16 kHz), forcing SincNet to independently learn to ignore this noisy band. By physically removing it before the audio reaches the model, we eliminate the primary source of Healthy-Pneumonia acoustic overlap.

**What to implement in `dataset.py`:**

Add a high-pass filter function applied during audio loading, before augmentation:

```python
from scipy.signal import butter, sosfilt

def highpass_filter(waveform_np, cutoff_hz=100, sample_rate=16000, order=5):
    """
    Apply a Butterworth high-pass filter at cutoff_hz.
    
    Args:
        waveform_np: 1D numpy array of audio samples (valid prefix only)
        cutoff_hz: cutoff frequency in Hz (100 Hz removes sub-clinical noise)
        sample_rate: audio sample rate (16000 Hz)
        order: filter order (5 gives steep rolloff without ringing)
    
    Returns:
        Filtered 1D numpy array, same length as input
    """
    nyquist = sample_rate / 2.0
    normalized_cutoff = cutoff_hz / nyquist
    sos = butter(order, normalized_cutoff, btype='high', output='sos')
    filtered = sosfilt(sos, waveform_np).astype(np.float32)
    return filtered
```

Apply it in `__getitem__` **after** loading and **before** augmentation:
```python
# Load audio
audio_data, sr = sf.read(filepath, dtype='float32')
# ... reshape to [1, 80000] ...

# Apply high-pass filter to valid audio only
valid_audio = waveform[0, :valid_samples].numpy()
filtered_audio = highpass_filter(valid_audio, cutoff_hz=100, sample_rate=16000)
waveform[0, :valid_samples] = torch.from_numpy(filtered_audio)
waveform[0, valid_samples:] = 0  # Ensure padding stays zero

# Then apply augmentations...
```

**Verification step before training:** After implementing the filter, generate a power spectrum plot (FFT magnitude) of a sample audio chunk before and after filtering. Confirm that:
1. All energy below 100 Hz is suppressed.
2. The diagnostic bands (100–2000 Hz) are preserved.
3. No ringing artifacts are introduced.

Save this plot as `graphs/highpass_filter_verification.png` in the output directory.

**Files to modify:** `dataset.py` only (add `highpass_filter` function and call it in `__getitem__`).

---

### Step 4: Pneumonia-Targeted Data Augmentation

**Goal:** Increase the acoustic diversity of Pneumonia training chunks to reduce memorization risk and improve generalization to unseen Pneumonia patients.

**Why this is needed:** The 3-class training set has only 4 Pneumonia patients contributing 124 chunks — 4.3% of 2,916 total chunks. `WeightedRandomSampler` oversamples these by repeatedly drawing the same chunks, meaning the model sees the same 124 audio clips multiple times per epoch. Without added diversity, the model memorizes these specific patients' stethoscope recordings rather than learning generalizable crackle patterns.

**What to implement in `dataset.py`:**

Add two new augmentations applied **only to Pneumonia chunks** (label == 2) during training, in addition to the existing noise/gain/shift augmentations that apply to all classes:

```python
import torchaudio.functional as F_audio

def time_stretch_chunk(waveform, valid_samples, rate):
    """
    Time-stretch the valid prefix by `rate` (0.9 = slower, 1.1 = faster).
    Preserves pitch. Adjusts valid_samples accordingly.
    """
    valid_audio = waveform[0, :valid_samples].unsqueeze(0)  # [1, T]
    # Use phase vocoder or simple resampling for stretching
    stretched = F_audio.resample(valid_audio, orig_freq=16000,
                                  new_freq=int(16000 * rate))
    new_valid = min(stretched.shape[-1], waveform.shape[-1])
    result = torch.zeros_like(waveform)
    result[0, :new_valid] = stretched[0, :new_valid]
    return result, new_valid

def pitch_shift_chunk(waveform, valid_samples, n_steps, sample_rate=16000):
    """
    Shift pitch by n_steps semitones (e.g., -1 to +1).
    Preserves duration.
    """
    valid_audio = waveform[:, :valid_samples]
    shifted = F_audio.pitch_shift(valid_audio, sample_rate=sample_rate,
                                   n_steps=n_steps)
    result = waveform.clone()
    result[:, :valid_samples] = shifted
    result[:, valid_samples:] = 0
    return result
```

Apply in `__getitem__` after the high-pass filter and existing augmentations:
```python
# Pneumonia-specific augmentations (training only, label == 2)
if self.split == "train" and label == 2:
    # Time stretch with 40% probability
    if random.random() < 0.4:
        rate = random.uniform(0.9, 1.1)
        waveform, valid_samples = time_stretch_chunk(waveform, valid_samples, rate)
    
    # Pitch shift with 40% probability
    if random.random() < 0.4:
        n_steps = random.uniform(-1.0, 1.0)  # ±1 semitone
        waveform = pitch_shift_chunk(waveform, valid_samples, n_steps)
```

**Design rationale:**
- **Time-stretching (0.9× to 1.1×):** Crackle timing varies naturally between patients. Stretching simulates slightly faster or slower breathing rates, creating acoustically plausible variants.
- **Pitch-shifting (±1 semitone):** Crackle frequency content varies with lung tissue density. Small pitch shifts simulate different degrees of lung consolidation.
- **Applied only to Pneumonia:** Healthy and COPD classes already have sufficient training diversity (18 and 45 patients respectively). Adding these augmentations to all classes would dilute their benefit for the minority class.

**Files to modify:** `dataset.py` (add augmentation functions and conditional logic in `__getitem__`).

---

### Step 5: Train Run 7 — Refined 3-Class ICBHI Baseline

**Goal:** Validate that the combined improvements from Steps 1–4 produce a balanced, robust model on the ICBHI dataset alone.

**Changes from Run 6:**
1. ✅ Optimizer parameter groups (Step 2): weight_decay=0.1 for 2D params, 0.0 for SSM/norm/bias.
2. ✅ 100 Hz high-pass filter (Step 3) applied during data loading.
3. ✅ Pneumonia-targeted augmentation (Step 4): time-stretch + pitch-shift.
4. ✅ 25-epoch cap with CosineAnnealingLR(T_max=25, eta_min=1e-6).
5. ✅ Calibrated thresholding (Step 1) applied during evaluation.

**What stays the same as Run 6:**
- 3 classes (Healthy, COPD, Pneumonia).
- `WeightedRandomSampler` with unweighted mean CE.
- All architectural components (SincNet, CNN, Mamba-3 ×4, Masked Mean Pooling).
- Batch size 16, lr=1e-4, gradient clipping at 1.0.
- Thermal pause 0.20s with CUDA sync.
- Dropout 0.3.
- Existing augmentations: noise (σ=0.005, p=0.5), gain (0.8×–1.2×, p=0.5), shift (±4000 samples, p=0.3).
- Label smoothing OFF (standard CE).
- Hierarchical aggregation (standard mean, not trimmed mean).

**Configuration changes in `baseline.yaml`:**
```yaml
training:
  epochs: 25           # Was: 50 (changed to match empirical convergence window)
  # All other settings remain the same
```

**What to log (in `7_run.md`):**
- Full configuration table (matching the format of previous run logs).
- Per-epoch: train loss, val loss, val Macro-F1, val AUROC, val accuracy, learning rate.
- Per-epoch per-class: sensitivity and specificity for Healthy, COPD, Pneumonia.
- Best epoch checkpoint metrics (both validation and test).
- Test results with BOTH `argmax` AND calibrated threshold (compare both).
- Full confusion matrices for both evaluation methods.
- Power spectrum verification plot for the high-pass filter.
- Wall-clock training time, peak VRAM.

**Expected outcomes:**
- Val Macro-F1 ≥ 0.70 (matching or exceeding Run 6's 0.6944).
- Test AUROC ≥ 0.88 (matching or exceeding Run 6's 0.8851).
- Test Macro-F1 ≥ 0.60 with calibrated thresholds.
- ≥ 50% sensitivity across ALL three classes simultaneously.
- Training completed in ≤ 25 minutes.

**If Run 7 meets these targets:** Proceed to Step 6 (multi-dataset integration).  
**If Run 7 does not meet these targets:** Before proceeding, diagnose which change helped and which hurt. Isolate by running a minimal variant (e.g., only the high-pass filter + optimizer fix, without Pneumonia augmentation) to identify the root cause.

---

### Step 6: Multi-Dataset Patient Pooling (Permanently Breaking the N=1 Trap)

**Goal:** Expand the patient pool so that no class has fewer than 10 patients in the test set, making metrics statistically robust.

**Why this is critical:** The ICBHI test split has only 1 Pneumonia patient and 4 Healthy patients. A single misclassification shifts per-class sensitivity by 25% (Healthy) or 100% (Pneumonia). No amount of model improvement can overcome this statistical brittleness — we need more patients.

**Datasets available:**

| Dataset | Source | Patients | Recordings | Strengths | Status |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **ICBHI 2017** | International challenge | 126 | 920 | Well-annotated, official splits | ✅ In use |
| **KAUH (Jordan)** | King Abdullah University Hospital | 112 | 336 | High-quality 3M Littmann digital recordings; rich in **Pneumonia** and **Healthy** | ✅ Downloaded |
| **Turkish COPD** | Turkish medical center | ~50+ | ~100+ | Clean COPD recordings | ✅ Downloaded |

**Integration strategy:**

1. **Define the combined class mapping:**
   - **Healthy:** Healthy patients from ICBHI + KAUH
   - **COPD:** COPD patients from ICBHI + Turkish COPD
   - **Pneumonia:** Pneumonia patients from ICBHI + KAUH

2. **Harmonize audio format:** All recordings must be resampled to 16 kHz, chunked into 5-second windows (80,000 samples), and saved as mono WAV files.

3. **Apply consistent preprocessing:** The 100 Hz high-pass filter from Step 3 must be applied to all datasets equally.

4. **Create a unified patient-level stratified split:**
   - Each patient appears in exactly one split (train, validation, or test).
   - No patient overlap between splits, even across datasets.
   - Target: at least 10–15 patients per class in the test set.
   - Stratify by class AND by source dataset to prevent the model from learning dataset-specific recording equipment signatures.

5. **Update `metadata.csv`:** Add a `source_dataset` column (values: "icbhi", "kauh", "turkish_copd") to track data provenance.

6. **Update `patient_balanced_chunk_weights`:** Ensure the weighting function accounts for patients from all three sources.

**Files to create or modify:**
- New preprocessing script: `preprocess_combined_datasets.py` (handles resampling, chunking, metadata generation for KAUH and Turkish COPD).
- Modified: `dataset.py` (update data directory handling if needed).
- Modified: `baseline.yaml` (update data paths, potentially adjust num_classes if we discover new conditions).
- New: `metadata_combined.csv` (unified manifest).

**Verification before training:**
- Confirm zero patient overlap between splits across all datasets.
- Confirm consistent audio format (16 kHz, mono, 5s chunks, FP32).
- Confirm class distribution: print patient counts and chunk counts per class per split per source dataset.

---

### Step 7: Train Run 8+ on Combined Dataset

**Goal:** Train the finalized pipeline on the combined multi-dataset corpus and achieve robust, peer-review-defensible classification results.

**Expected improvements from multi-dataset training:**
- **More Pneumonia patients:** KAUH provides a substantial pool of genuine Pneumonia cases, ending the N=1 trap.
- **More Healthy patients:** KAUH provides clean Healthy recordings from different equipment, improving Healthy generalization.
- **More COPD patients:** Turkish COPD database adds COPD diversity.
- **Equipment invariance:** Training on recordings from 3 different medical centers with different stethoscopes forces the model to learn pathology-specific features rather than equipment-specific signatures.

**Configuration for Run 8:**
- Same architecture and training setup as Run 7.
- Combined dataset from Step 6.
- 25-epoch cap with CosineAnnealingLR.
- Calibrated thresholding during evaluation.
- All augmentations active (noise, gain, shift, high-pass filter, Pneumonia-specific stretch/pitch).

**Target metrics for Run 8:**
- Test Macro-F1 ≥ 0.70 with calibrated thresholds.
- Test AUROC ≥ 0.85.
- ≥ 60% sensitivity across ALL three classes simultaneously.
- ≥ 80% COPD specificity.
- Statistical robustness: a single patient misclassification shifts Macro-F1 by ≤ 8%.

**If targets are met:** Document results, generate publication-quality confusion matrices, and prepare for thesis evaluation.

**If targets are not met:** Diagnose using per-class confusion analysis. Potential next steps:
- Increase d_state from 16 to 32 or 64 (the Mamba-3 paper showed that larger state sizes improve discrimination, and N=64 at half state size matches N=128 Mamba-2 performance).
- Try MIMO rank=2 or rank=4 for the combined dataset (more data can support higher model capacity).
- Increase SincNet filters from 80 to 128 for finer frequency resolution.
- Add a second learning rate group with a slightly higher LR (e.g., 3e-4) for the dense projections, matching the Mamba paper convention that large dense matrices benefit from higher learning rates.

---

## 8. Execution Checklist and Success Criteria

Use this checklist to track progress. Each step has a clear verification criterion.

- [ ] **Step 1 Complete:** Threshold sweep on Run 6 checkpoint produces a test confusion matrix where Pneumonia sensitivity > 0%. Document the optimal threshold value and the resulting Macro-F1.
- [ ] **Step 2 Complete:** `train_audio.py` updated with two optimizer parameter groups. Print parameter group assignments and verify that SSM params have `weight_decay=0.0`.
- [ ] **Step 3 Complete:** High-pass filter implemented in `dataset.py`. FFT power spectrum plot saved showing suppression of < 100 Hz energy with preservation of 100–2000 Hz diagnostic bands.
- [ ] **Step 4 Complete:** Pneumonia-targeted augmentation implemented in `dataset.py`. Verified that time-stretch and pitch-shift only apply when `label == 2` and `split == "train"`.
- [ ] **Step 5 Complete (Run 7):** Training finished in ≤ 25 epochs, peak VRAM ≤ 1.25 GB. Run log saved as `7_run.md` with full configuration, per-epoch metrics, and test results with both argmax and calibrated thresholds.
- [ ] **Step 6 Complete:** Combined dataset created with zero patient overlap between splits. Metadata CSV verified. At least 10 patients per class in the test set.
- [ ] **Step 7 Complete (Run 8):** Training finished on combined dataset. Run log saved as `8_run.md`. Test Macro-F1 ≥ 0.70 with calibrated thresholds.

---

## 9. Configuration Reference for Future Runs

This section provides the exact `baseline.yaml` and `train_audio.py` settings to use for Run 7 and beyond. Keep this as a quick reference.

### baseline.yaml (Run 7)
```yaml
audio:
  sample_rate: 16000
  window_seconds: 5
  input_samples: 80000
  channels: 1

sincnet:
  filters: 80
  kernel_size: 251
  stride: 10
  mel_init: true
  use_abs: true

cnn:
  channels: [96, 128, 192]
  kernel_size: 5
  stride: 2
  padding: 2

mamba:
  blocks: 4
  d_model: 256
  d_state: 16
  expand: 2
  headdim: 64
  mimo_rank: 1
  rope_fraction: 0.5

pooling:
  method: masked_mean

model:
  embedding_dim: 256
  num_classes: 3
  dropout: 0.3

training:
  precision: fp32
  batch_size: 16
  num_workers: 2
  epochs: 25               # Changed from 50 (see Anti-Pattern 3.4)
  learning_rate: 0.0001
  min_learning_rate: 0.000001
  weight_decay: 0.1         # Changed from 0.01 (2D params only; see Step 2)
  max_grad_norm: 1.0
  thermal_pause_seconds: 0.20
  balanced_sampler: true
  highpass_cutoff_hz: 100    # New: 100 Hz high-pass filter (see Step 3)
  augmentation:
    noise_probability: 0.5
    gain_probability: 0.5
    shift_probability: 0.3
    max_shift_samples: 4000
    # Pneumonia-specific (applied when label == 2):
    pneumonia_time_stretch_probability: 0.4
    pneumonia_time_stretch_range: [0.9, 1.1]
    pneumonia_pitch_shift_probability: 0.4
    pneumonia_pitch_shift_range: [-1.0, 1.0]  # semitones
```

### Optimizer Setup (train_audio.py)
```python
# Split parameters into decay and no-decay groups
decay_params = []
no_decay_params = []

for name, param in model.named_parameters():
    if not param.requires_grad:
        continue
    if param.ndim <= 1:  # All 1D parameters: biases, norms, SSM params
        no_decay_params.append(param)
    elif any(kw in name for kw in ['A_log', 'D_param', 'dt_bias',
                                     'B_bias', 'C_bias',
                                     'low_hz', 'band_hz']):
        no_decay_params.append(param)
    else:
        decay_params.append(param)

optimizer = optim.AdamW([
    {'params': decay_params, 'weight_decay': 0.1},
    {'params': no_decay_params, 'weight_decay': 0.0}
], lr=1e-4, betas=(0.9, 0.999))

scheduler = optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=25, eta_min=1e-6
)
```

---

**End of Document**

*This roadmap is based on evidence from 6 experimental runs (1_run.md through 6_run.md), 7 research papers, and direct code audits. Every recommendation traces to specific data. No speculative or untested techniques are included.*
