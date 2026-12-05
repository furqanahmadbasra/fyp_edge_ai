# FYP Audio Pipeline History (Part 2): FP32 Model Build, Early Failures, Codebase Audit & Bug Fixes

> **Consolidated chronologically from 4 original documents:**
> `16_audio_pipeline_implementation_roadmap.md`, `17_suggestions_to_improve_model_performance.md`, `18_codebase_review_2026-10-14.md`, and `19_audio_errors_and_fixes.md`.
>
> **Purpose:** Document the complete engineering journey after preprocessing — how we built the FP32 SincNet + 1D-CNN + Mamba-3 model in 4 gated tasks, what went wrong in the earliest runs (bouncing loss and Run 1 single-class collapse), every single bug uncovered in our October 2026 codebase audit, the exact code fixes applied, and the verified test state achieved before Runs 2–9.

---

## Master Chronological Timeline (Part 2)

| Phase | Source Docs | What We Did | Key Problems Discovered | Exact Result / Verified State |
| :--- | :---: | :--- | :--- | :--- |
| **Phase 5: 4-Task FP32 Model Build** | Doc 16 | Built and verified the FP32 starter architecture step-by-step: Input Loader → SincNet+CNN → Mamba-3+Pooling → Training & Benchmark. | Kept scope strictly FP32 (deferring 1.58-bit QAT/INT8 until baseline proved solid). | Verified tensor path `[B, 1, 80000] → [B, 4]`; **1,960,324 params** (~7.48 MB FP32). |
| **Phase 6: Early Overfitting & First Fixes** | Doc 17 | Audited earliest unstable training runs where val loss spiked wildly (`4.6 → 44.2`) and test F1 dropped (`0.58 → 0.18`). | Missing `header=0`, zero augmentation, `0%` dropout, flat LR `1e-4`, `mimo_rank=4` bloat, and an early buggy duplicate CSV snapshot. | Added `header=0`, noise/gain/shift augmentation, `Dropout(0.3)`, `CosineAnnealingLR`, and `mimo_rank=1`. |
| **Phase 7: Run 1 Collapse & Full Codebase Audit (2026-10-14)** | Docs 18, 19 | Audited Run 1 after it collapsed to predicting **COPD for all 19/19 unseen test patients** (Macro-F1 **0.1724**, Acc **52.63%**). | Found **14 concrete code/data-flow defects** (chunk-vs-patient weighting mismatch, 173 collapsed recording groups, `torch.roll` breaking masks, temporal BatchNorm leaking zeros, YAML drift, Mamba `chunk_size` crash, stale tests). | Fixed all structural bugs in code; **7/7 focused CPU unit tests passing**; clean `baseline.yaml` model construction verified. |

---

## Phase 5: Incremental 4-Task FP32 Model Build *(Doc 16)*

### 5.1 Engineering Rule & Scope Boundary
Rather than coding the whole network at once and debugging blindly, we enforced a strict rule: **Implement → Test → Verify Gate → Move Forward**.
* **Explicitly Included (v1 Baseline):** Pure **FP32** training, patient-disjoint evaluation, masked pooling, patient-level aggregation, and CPU latency benchmarking.
* **Explicitly Deferred (Not in v1):** INT8, W1.58A8 ternary weights, QAT, PTQ, and Straight-Through Estimators (STE) — saved until the FP32 pipeline was scientifically validated.

### 5.2 Complete FP32 Starter Architecture & Verified Tensor Flow
```text
Processed 5-sec lung audio ──► [B, 1, 80000]
        ↓
SincNet (80 Mel-init filters, kernel=251, stride=10, |x|, Norm, Act)
        ↓                      [B, 80, 7975]
Residual 1D-CNN (3 blocks: 80 → 96 → 128 → 192, stride=2 each)
        ↓                      [B, 192, 997]
Transpose + Linear Projection (192 → 256)
        ↓                      [B, 997, 256]
4 × Mamba-3 Residual Blocks (d_model=256, d_state=16, expand=2, headdim=64, 8 heads, rank=1)
        ↓                      [B, 997, 256]
Padding-Aware Masked Mean Pooling (using downsampled valid_samples mask)
        ↓                      [B, 256]  (Chunk Embedding)
Dropout(0.3) + Linear Classifier (256 → 4)
        ↓                      [B, 4]    (Unimodal Logits: Healthy / COPD / Pneumonia / Others)
Hierarchical Aggregation (Chunks → Channel → Source Recording → Patient Vote)
```

### 5.3 The 4 Build Tasks & Mandatory Verification Gates

1. **TASK 1 — Model Input Pipeline (`dataset.py`, `baseline.yaml`):**
   * Implemented `AudioChunkDataset` loading FP32 `.wav` files, checking mono channel / `16 kHz` / `80,000` samples / no NaN or Inf.
   * Built sample-level validity mask from `valid_samples`, re-verified zero patient overlap across Train/Val/Test, and inspected real batch tensors.
   * *Gate 1 Passed:* Verified `[B, 1, 80000]` shape, valid labels `0–3`, and exact split isolation.

2. **TASK 2 — SincNet + Residual 1D-CNN (`sincnet.py`, `cnn_blocks.py`):**
   * Implemented `SincConv1d` with constrained positive cutoff frequencies (`low_hz`, `band_hz`) initialized on the Mel scale, Hamming windowing, and exact odd-kernel band-pass filter synthesis.
   * Built 3 reusable Residual 1D-CNN blocks (`80 → 96 → 128 → 192`, `k=5, s=2, p=2`) + `192 → 256` projection.
   * Verified non-zero gradients flow all the way back into SincNet's frequency cutoff parameters and ran a tiny-batch overfit sanity test.
   * *Gate 2 Passed:* Verified `[B, 80, 7975] → [B, 192, 997]` shapes and learnable filter updates.

3. **TASK 3 — Mamba-3 + Masked Pooling + Complete Encoder (`mamba3.py`, `pooling.py`, `audio_encoder.py`, `audio_classifier.py`):**
   * Wrapped official `Mamba3` inside `Mamba3ResidualBlock` with RMSNorm and residual skip connection; stacked 4 blocks resetting SSM state independently per chunk.
   * Implemented exact mask downsampling through SincNet (`k=251, s=10`) and all 3 stride-2 CNN blocks (`k=5, s=2, p=2`) so the mask matches length `997`.
   * Implemented `MaskedMeanPooling` and tested both full-length (`80,000`) and partial zero-padded chunks.
   * *Gate 3 & 4 Passed:* Full forward + backward pass verified without NaNs; tiny-batch overfit succeeded.

4. **TASK 4 — Training, Patient Aggregation, Evaluation & CPU Benchmark (`train_audio.py`, `metrics.py`, `benchmark_cpu.py`):**
   * Fixed random seeds (Python, NumPy, PyTorch), calculated training-only class weights, configured AdamW + gradient clipping (`max_grad_norm=1.0`).
   * Built recording-level and patient-level aggregation keeping patient metadata attached, evaluating **Patient Macro-F1**, **AUROC**, **Per-Class Sensitivity/Specificity**, and **Confusion Matrix**.
   * Added batch-size-1 CPU warmup + latency + memory benchmark script (`benchmark_cpu.py`).
   * *Gate 5 Outcome:* Cleanly assembled **1,960,324-parameter FP32 baseline** (~7.48 MB weights), ready for real training runs.

### 5.4 Troubleshooting Reference Built Into the Roadmap
During Task 1–4 testing, we established diagnostic rules for common failures:
* *Wrong input shape:* Ensure mono channel dimension `[B, 1, 80000]`, never `[B, 80000]`.
* *Sinc filters not learning:* Check `low_raw.grad` / `band_raw.grad` — if zero, cutoffs hit clamp boundaries or detached from autograd.
* *Mamba NaNs:* Keep residual stream in FP32, enforce `clip_grad_norm_(1.0)`, and avoid weight decay on `A_log`, `dt_bias`, `D`.
* *Padding corrupting embeddings:* Verify trailing zeros are masked out and never mixed across timesteps by BatchNorm.

---

## Phase 6: Earliest Training Failures & First Diagnostic Fixes *(Doc 17)*

When we ran our earliest training experiments on the 88 training patients, the model showed severe overfitting and exploding validation loss:
* **Observed Symptoms:**
  * Validation loss bounced violently — spiking from **4.6 up to 44.2** in a single epoch.
  * Validation Macro-F1 reached **0.58**, then plunged to **0.18** on the unseen Test Set.

### The 6 Early Issues Diagnosed & Actions Taken

1. **Early Metadata Duplication Snapshot (Historical Note):**
   * An early buggy `metadata.csv` snapshot contained repeated sequential rows (flagged during an audit as 2,832 duplicate rows out of 3,957, leaving 1,125 unique rows after `drop_duplicates()`).
   * *Important Later Clarification (from Phase 7 Audit):* Once the preprocessing pipeline was cleanly rebuilt, the final `data_processed/metadata.csv` contained **3,957 genuinely unique filenames** with zero duplicate rows — so `drop_duplicates()` must *not* be blindly re-run on the rebuilt dataset.
2. **CSV Header Parsing Mismatch (`dataset.py` vs. `metrics.py`):**
   * `dataset.py` read `metadata.csv` without `header=0`, silently treating the header row (`"patient_id"`) as a phantom patient and misaligning class weights.
   * **Fix:** Added explicit `header=0` to synchronize `dataset.py` and `metrics.py`.
3. **Zero Training Data Augmentation:**
   * Hearing the exact same 88 patients identically for 50 epochs caused memorization of stethoscope static and breathing cadence.
   * **Fix:** Added dynamic training-only augmentations in `dataset.py`:
     * 50% chance of faint Gaussian white noise
     * 50% chance of ±20% random volume/gain scaling
     * 30% chance of small temporal shift
4. **Zero Neural Regularization (`0%` Dropout):**
   * With ~2M parameters and only 88 training patients, zero dropout allowed effortless memorization.
   * **Fix:** Added `nn.Dropout(0.3)` before the linear classification head.
5. **Flat Learning Rate Causing Loss Spikes (`4.6 → 44.2`):**
   * Locking AdamW at `1e-4` for all 50 epochs caused updates to overshoot the minimum.
   * **Fix:** Added `CosineAnnealingLR` decaying smoothly from `1e-4` down to `1e-6`.
6. **Mamba-3 `mimo_rank=4` Parameter Bloat:**
   * `train_audio.py` hardcoded `mimo_rank=4` even though the roadmap specified `mimo_rank=1` (SISO), inflating parameter count to ~2.07M.
   * **Fix:** Reduced `mimo_rank` to `1` (bringing parameters down to **1,960,324**).

---

## Phase 7: Run 1 Single-Class Collapse & Full Codebase Audit (2026-10-14) *(Docs 18 & 19)*

### 7.1 The Exact Run 1 Failure That Triggered the Deep Audit
Despite Phase 6's improvements, **Run 1** still suffered a complete **single-class prediction collapse** on the unseen test set:

| Evaluation Split | Best Epoch | Patient Macro-F1 | Overall Accuracy | AUROC | Per-Class Sensitivity & Diagnosis Behavior |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Validation (19 pts)** | Epoch 26 | **0.2564** | — | — | Healthy: `0.0%` \| Pneumonia: `0.0%` \| Others: `20.0%` |
| **Unseen Test (19 pts)** | Epoch 26 | **0.1724** | **52.63%** *(10/19)* | **0.8014** | **Predicted COPD for ALL 19/19 patients!** Healthy: `0.0%`, Pneumonia: `0.0%`, Others: `0.0%`. |

* **Crucial Scientific Lesson Learned:** Test Accuracy (`52.63%`) was literally the dumb majority-class baseline (`10 COPD / 19 patients`). Furthermore, **AUROC (`0.8014`) looked deceptively high** because AUROC only measures relative probability *ranking*, NOT whether the final argmax decision is correct — proving you must always inspect confusion matrices and per-class recall, never AUROC alone!

### 7.2 Complete Audit Results: All 14 Defects Found & Exact Code Fixes Applied

A forensic line-by-line review confirmed **zero Python syntax errors, zero tensor shape mismatches, and zero patient data leakage** (88/19/19 splits were clean). Instead, it uncovered **14 concrete algorithmic, data-flow, and engineering bugs** that explained the collapse:

#### High-Severity Findings (Directly Caused Single-Class Collapse)

1. **Chunk-Level Training vs. Patient-Level Weighting Mismatch**
   * *Root Cause:* In the 3,064 training chunks, **COPD accounted for 2,689 chunks (87.8%)** even though COPD was only **45/88 patients (51.1%)** (vs. 103 Healthy, 124 Pneumonia, 148 Others chunks). Because `compute_class_weights` only balanced by *patient counts* (`[1.2222, 0.4889, 5.5, 1.0476]`), COPD still dominated **~58% of the total gradient mass** every epoch!
   * *Fix Applied:* Implemented `patient_balanced_chunk_weights()` in `metrics.py` so training weights balance both class totals **and** divide each patient's total vote evenly across their chunks. Added a unit test proving a patient with 50 chunks gets the exact same total weight as a patient with 2 chunks.

2. **Recording Aggregation Key Collapsed 173 Distinct Source Recordings**
   * *Root Cause:* `aggregate_predictions` grouped chunks only by `(patient_id, recording_id)` without chest location, acquisition mode, or stethoscope equipment — collapsing **173 distinct WAV groups** unevenly before computing patient averages.
   * *Fix Applied:* Added `source_recording_id` to preprocessing metadata (with filename fallback for older CSVs). Evaluation now averages hierarchically in 3 clean stages: **chunks → channel → source recording → patient**.

3. **Circular Shift (`torch.roll`) & Unmasked Noise Corrupted `valid_samples`**
   * *Root Cause:* Shifting audio with `torch.roll` wrapped real sound from the start into the zero-padded tail (and shifted zeros into the valid prefix) without updating `valid_samples`. White noise was also added across the padded zeros.
   * *Fix Applied:* Replaced `torch.roll` with `shift_audio_without_wrap()` restricted strictly to `[:valid_samples]`, applied noise only to valid samples, and explicitly re-zeroed `[valid_samples:]` after augmentation.

4. **Temporal `BatchNorm` Leaked Padded Zeros Into Valid Timesteps**
   * *Root Cause:* BatchNorm computed running mean/variance across the entire time axis, allowing trailing zero-padding to distort features of real breathing *before* masked mean pooling ever happened.
   * *Fix Applied:* Replaced temporal `BatchNorm1d` across SincNet and Residual CNN blocks with **per-timestep `LayerNorm`**, eliminating cross-time padding statistic leakage.

#### Medium-Severity Findings (Reproducibility, Stability & API Integrity)

5. **YAML Configuration Drift:** `baseline.yaml` was logged to checkpoints, while `train_audio.py` used hardcoded literals (`mimo_rank=1` in training vs. `4` in defaults/tests). **Fix:** Wired `baseline.yaml` to control all model, loader, optimizer, scheduler, and augmentation settings; incompatible settings now raise explicit errors.
6. **Installed Mamba-3 API `TypeError` (`chunk_size`):** The wrapper passed `chunk_size` to `mamba3_ssm.layer.Mamba3`, which the installed package did not accept. **Fix:** Removed unsupported `chunk_size` argument so model instantiation succeeds cleanly.
7. **Stale & Undiscoverable Task Tests:** Old `test_task1..3.py` imported renamed classes (`SincNetFrontEnd`, `ResidualCNNEncoder`), used missing pytest fixtures, and counted CUDA skips as passes. **Fix:** Rewrote a clean `unittest` suite covering weighting, metadata loading, non-wrapping shifts, frontend shapes/gradients, and hierarchical aggregation; made CUDA smoke test explicitly opt-in (`RUN_CUDA_SMOKE=1`).
8. **Silent Unstratified Split Fallback:** `metadata_processor.py` caught broad `ValueError` and silently retried unstratified splitting (risking zero Pneumonia patients in val/test). **Fix:** Removed silent fallback; stratification failures now raise an explicit error.
9. **Silent Preprocessing Skips:** Missing `.txt` files or unknown diagnoses were silently skipped while printing "100% complete." **Fix:** Missing/empty annotations and unmapped diagnoses now fail loudly; interval bounds are validated, overlaps merged, and NaN/Inf + actual processed counts verified.
10. **Clarified "Overlap" Semantics:** Clarified that `OVERLAP_THRESHOLD = 0.30` means ≥30% *respiratory annotation coverage* inside non-overlapping 5-second windows (not 30% overlapping sliding windows).
11. **Missing Real Thermal Pause:** Old logs claimed a 0.5s batch pause that didn't exist in code. **Fix:** Added configurable `training.thermal_pause_seconds` (initially `0.25s`, later `0.75s`) with `torch.cuda.synchronize(device)` before sleeping so GPU work finishes before pausing.
12. **CPU Benchmark Swallowed Exceptions:** `benchmark_cpu.py` caught all exceptions and exited normally. **Fix:** Removed broad exception swallowing so benchmark failures propagate loudly.
13. **Holdout Size & Evaluation Discipline:** Flagged that 19 test patients (only 1 Pneumonia patient in ICBHI-only split) caused high variance — establishing strict discipline not to tune on the test set and motivating the later addition of KAUH + TR datasets.
14. **Conflicting Historical Claims & Artifact Naming:** Reconciled the outdated claims in Doc 17 (`1,125` chunks / `2,073,988` params / "permanently cured") against actual verified numbers (`3,957` unique chunks / `1,960,324` params / Run 1 collapse) and noted the need for consistent per-run artifact naming.

---

## Verified Final Result of Part 2: Good & Bad Outcomes

### What Went Right After the Audit & Fixes (Good Results)
* **Structural & Mathematical Integrity Verified:** All **7 / 7 focused CPU unit tests passed** (proving patient-balanced weighting equality, clean CSV metadata parsing, non-wrapping audio shifts, zeroed padding preservation, SincNet/CNN gradient flow, and 3-stage hierarchical patient aggregation).
* **Runtime Compatibility Fixed:** Removing the unsupported `chunk_size` argument allowed `baseline.yaml` to cleanly construct the **1,960,324-parameter FP32 model** with the installed `mamba3_ssm` library.
* **Zero Syntax or Data-Leakage Defects:** Confirmed zero Python syntax errors, zero tensor shape mismatches (`[B, 1, 80000] → [B, 4]`), and zero patient overlap across Train/Val/Test.
* **Eliminated Hidden Evaluation Bugs:** Fixed the 173 collapsed recording groups via `source_recording_id`, replaced padding-leaking temporal `BatchNorm` with per-timestep `LayerNorm`, and wired `baseline.yaml` as the single source of truth.

### What Went Wrong / Remained Unsolved at That Stage (Bad Results & Limits)
* **Run 1 Historical Failure:** Before these fixes, Run 1 failed completely on the unseen 19-patient test set — predicting **COPD for all 19/19 patients** (`Macro-F1 = 0.1724`, `Accuracy = 52.63%`, `0%` sensitivity on Healthy, Pneumonia, and Others, despite a deceptive `0.8014` AUROC).
* **No New Training Run Executed During the Audit:** Because the audit deliberately avoided re-running long training jobs, the fixed code had **not yet proved higher test accuracy** on a fresh run (and the old Run 1 checkpoint could not be reused since `BatchNorm` changed to `LayerNorm`).
* **CUDA Kernel & Speed Bottleneck Not Yet Tested:** The CUDA smoke test was skipped unless explicitly enabled (`RUN_CUDA_SMOKE=1`), so the slow sequential Mamba-3 scan bottleneck (~27 min/epoch before our later `fast_ssm_scan_mimo` vectorization fix) had not yet been discovered.
* **Small-Cohort Overfitting Risk Remained:** Training a 1.96M-parameter network on only **88 ICBHI patients** (with only 1 Pneumonia patient in Validation and 1 in Test) remained a major generalization bottleneck — directly motivating our later decision to merge **ICBHI + KAUH + TR** datasets.
* **Next Historical Milestone:** With all structural code defects cured here, the project moved into **Runs 2–9** — adding the 100 Hz high-pass filter, patient-balanced samplers, combining **ICBHI + KAUH + TR**, fixing the 27-min/epoch Mamba-3 scan bottleneck (`fast_ssm_scan_mimo`), and upgrading to Run 9's **Dual-Scale CNN + Temporal Attention** architecture (tracked in `20_audio_pipeline_optimization_roadmap_and_next_steps.md` and `runs/`).

---

## Phase 8: Notebook Runs 11–15 Progression & Post-Run-15 Ablations (Nov–Dec 2026)

After `runs/1_run.md` through `runs/8_run.md`, we dropped the noisy `Respiratory@TR` chest-vest dataset, integrated **BRACETS (`3M Littmann 3200`)** alongside **ICBHI + KAUH** (`1+2+4` cohort = `193` active 3-class patients, `7,448` chunks), and executed five major patient-disjoint Mamba-3 runs (**Notebook Runs 11–15**), followed by two controlled architecture/scaling ablations (**Compact v2** and **Transformer v1**).

### 8.1 Side-by-Side Comparison of Notebook Runs 11–15 (Plus Compact v2 & Transformer v1)

| Notebook Run | Doc / Folder | Key Change Tested | Folds (`Unseen Pts`) | Params | T4 Runtime | Argmax Acc | Argmax F1 | Pooled AUROC | Calib F1 (`Pneu Sens`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Run 11** *(9_runs.md)* | [`11_26_11_19`](file:///D:/0_fyp/project_fyp/audio_pipeline/code/audio/output_of_runnings/fyp_audio_mamba3_complete_results_11_26_11_19/) | `1+2+4` (no TR), DualScale + ChunkNorm + TopK | `1–2` (`77`) | `1,913,349` | — | `77.92%` (`60/77`) | `0.6394` | `0.8107` *(mean `0.8324`)* | `0.6300` (`28.6%`, `2/7`) |
| **Run 12** | [`11_28_11_40`](file:///D:/0_fyp/project_fyp/audio_pipeline/code/audio/output_of_runnings/fyp_audio_mamba3_complete_results_11_28_11_40/) | Doubled batch size (`batch_size=32`, `warmup=5`) | `1–2` (`77`) | `1,913,349` | `47.7 min` | `75.32%` (`58/77`) | `0.5890` | `0.8580` *(mean `0.8561`)* | `0.5698` (`14.3%`, `1/7`) |
| **Run 13** | [`11_29_11_10`](file:///D:/0_fyp/project_fyp/audio_pipeline/code/audio/output_of_runnings/fyp_audio_mamba3_complete_results_11_29_11_10/) | Restored `batch_size=16`, raised `warmup_epochs=8` | `1–2` (`77`) | `1,913,349` | `46.0 min` | `74.03%` (`57/77`) | `0.6124` | `0.8489` *(mean `0.8782`)* | `0.6215` (`42.9%`, `3/7`) |
| **Run 14** | [`11_29_10_15_pm`](file:///D:/0_fyp/project_fyp/audio_pipeline/code/audio/output_of_runnings/fyp_audio_mamba3_complete_results_11_29_10_15_pm/) | First full 5-fold CV; `dampen=1.0`, `max_ratio=16`, `spectral_tilt` | **`1–5` (`193`)** | `1,913,349` | `118.8 min` | `74.61%` (`144/193`) | `0.5698` | `0.8344` *(mean `0.8486`)* | `0.6082` (`35.3%`, `6/17`) |
| **Run 15 *(Best Mamba-3)*** | [`10_runs.md`](file:///D:/0_fyp/project_fyp/audio_pipeline/document/runs/10_runs.md) / [`11_30_10_27_am`](file:///D:/0_fyp/project_fyp/audio_pipeline/code/audio/output_of_runnings/fyp_audio_mamba3_complete_results_11_30_10_27_am/) | Kept `bs=16`, `warmup=8`; reverted Run 14's `16x` ratio & tilt | `1–3` (`113`) | `1,913,349` | `70.0 min` | **`78.76%`** (`89/113`) | **`0.6526`** | **`0.8896`** *(mean **`0.8957`**)* | **`0.6648`** (**`60.0%`**, `6/10`) |
| *Compact v2 (`d=128`, Ablation)* | [`compact_v2`](file:///D:/0_fyp/project_fyp/audio_pipeline/code/audio/output_of_runnings/compact_v2_fyp_audio_mamba3_complete_results/) | Scaling test (`d=128`, `2` Mamba-3 blocks, `2026-12-02`) | `1–3` (`117`) | `457,877` | `36.1 min` | `73.50%` (`86/117`) | `0.5649` | `0.8060` *(mean `0.8098`)* | `0.6068` (`36.4%`, `4/11`) |
| *Transformer v1 (Ablation)* | [`transformer_v1`](file:///D:/0_fyp/project_fyp/audio_pipeline/code/audio/output_of_runnings/transformer_v1_fyp_audio_complete_results/) | Swapped Mamba-3 for `3x` Pre-LN Transformer (`h=4, ff=560`, `2026-12-02`) | `1–3` (`113`) | `1,928,405` | `99.4 min` | **`80.53%`** (`91/113`) | **`0.6710`** | `0.8586` *(mean `0.8639`)* | `0.6206` (`20.0%`, `2/10`) |
| *Compact v2 (`d=192`, Ablation)* | [`compact_v2_12_3`](file:///D:/0_fyp/project_fyp/audio_pipeline/code/audio/output_of_runnings/compact_v2_fyp_audio_mamba3_complete_results_12_3_10_5_pm/) | Mid-scale test (`d=192`, `3` blocks, `warmup=8`, `2026-12-03`) | `1–3` (`117`) | `958,281` | `48.2 min` | `74.36%` (`87/117`) | `0.6140` | `0.8160` *(mean `0.8275`)* | `0.5988` (`27.3%`, `3/11`) |
| *BiMamba-3 SISO (`12_4_7_20_pm`)* | [`12_4_7_20_pm`](file:///D:/0_fyp/project_fyp/audio_pipeline/code/audio/output_of_runnings/fyp_audio_mamba3_complete_results_12_4_7_20_pm/) | True SISO (`is_mimo=False`), BiDir, Hosp×Class sampler, Crossfade kept, `SpecAug+MixStyle` (`2026-12-04`, A100) | `1–3` (`113`) | `1,909,509` | `109.2 min` *(A100)* | `77.88%` (`88/113`) | `0.5928` | `0.8532` *(mean `0.8487`)* | `0.6035` (`20.0%`, `2/10`) |

### 8.2 Detailed Breakdown of Missing Runs 11–15

1. **Run 11 (`fyp_audio_mamba3_complete_results_11_26_11_19`) — Baseline `1+2+4` Multi-Center Launch *(Full archive in [`9_runs.md`](file:///D:/0_fyp/project_fyp/audio_pipeline/document/runs/9_runs.md))*:**
   * Replaced `TR` with `BRACETS` (`3M Littmann 3200`) on `1.91M` Mamba-3 (`bs=16`, `warmup=5`, Folds 1–2 = `77` pts).
   * Scored **`77.92%` Argmax Acc**, **`0.6394` Macro-F1**, **`0.8107` AUROC**, and `2/7` (`28.57%`) unseen Pneumonia recall — the first run to detect unseen Pneumonia and eliminate COPD-into-Healthy confusion (`0/41`).
   * *Cross-hospital (`77` pts):* `BRACETS = 17/18 (94.44%)`, `ICBHI = 28/34 (82.35%)`, `KAUH = 15/25 (60.00%)`.

2. **Run 12 (`fyp_audio_mamba3_complete_results_11_28_11_40`) — `batch_size = 32` Experiment:**
   * Tested doubling batch size (`16 → 32`) across Folds 1–2 (`77` pts; `24.0 + 23.7 = 47.7 min`).
   * *Result:* AUROC improved to **`0.8580`** (`fold_1 = 0.8392`, `fold_2 = 0.8731`), and KAUH COPD rose to `3/6 (50%)`, **but fewer gradient steps per epoch hurt rare-class recall**: Argmax Accuracy fell to **`75.32%` (`58/77`)**, Macro-F1 dropped to **`0.5890`**, and Pneumonia sensitivity dropped back to **`14.29%` (`1/7`)**. Calibration failed to help (`Acc = 72.73%`, `F1 = 0.5698`).

3. **Run 13 (`fyp_audio_mamba3_complete_results_11_29_11_10`) — `batch_size = 16` + `warmup_epochs = 8`:**
   * Reverted `batch_size` back to `16` and increased `warmup_epochs` from `5` to `8` (`fold_1: 23.1 min, Ep 10`, `fold_2: 22.9 min, Ep 09`).
   * *Result:* Mean Fold AUROC jumped to **`0.8782 ± 0.0201`** (Pooled `0.8489`), and **Val-Calibrated ($\tau^*$) Pneumonia sensitivity reached `42.86%` (`3/7`, `Calib F1 = 0.6215`)**, confirming `bs=16 + warmup=8` produces better-calibrated probability rankings (`Argmax Acc = 74.03%`, `BRACETS = 72.22%`, `ICBHI = 88.24%`, `KAUH = 56.00%`).

4. **Run 14 (`fyp_audio_mamba3_complete_results_11_29_10_15_pm`) — First Full 5-Fold CV (`193` Patients) & Aggressive Sampling:**
   * Executed **all 5 folds (`193` unseen patients, `118.8 min`)** while testing `sampler_dampen_power = 1.0`, `sampler_max_patient_ratio = 16.0`, and `spectral_tilt` (`p=0.5, ±2.5 dB`).
   * *Per-fold Argmax:* `fold_1 = 70.27% (F1 0.5734)`, `fold_2 = 75.00% (F1 0.5259)`, `fold_3 = 75.00% (F1 0.5059)`, `fold_4 = 75.61% (F1 0.6309)`, `fold_5 = 76.92% (F1 0.5486)`.
   * *Pooled 193-patient Result:* **`74.61%` Argmax Acc (`144/193`)**, `0.5698` Argmax F1, `0.8344` AUROC (`Mean 0.8486 ± 0.0197`), `0.6082` Calibrated F1 (`6/17 = 35.29%` Pneumonia recall). *Cross-hospital:* `BRACETS = 34/46 (73.91%, P=0/6)`, `ICBHI = 77/96 (80.21%)`, `KAUH = 33/51 (64.71%)`.
   * *Key Lesson:* On the matched `Folds 1+2` subset (`77` pts), Run 14 (`72.73%` Acc / `0.5674` F1) performed noticeably worse than Run 11 (`77.92%`), proving that aggressive `1/n_chunks` (`dampen=1.0`, `16x` cap) + spectral tilt over-amplified tiny noisy recordings and blurred spectral differences.

5. **Run 15 (`fyp_audio_mamba3_complete_results_11_30_10_27_am`) — Best Mamba-3 Benchmark *(Full archive in [`10_runs.md`](file:///D:/0_fyp/project_fyp/audio_pipeline/document/runs/10_runs.md))*:**
   * Kept `batch_size = 16` and `warmup_epochs = 8`, removed Run 14's aggressive `16x` sampling + spectral tilt, and ran 3 folds (`113` unseen patients, `70.0 min`).
   * *Result:* Delivered our **best Mamba-3 benchmark**: **`78.76%` Argmax Acc (`89/113`)**, **`0.6526` Argmax F1**, **`0.8896` Pooled AUROC (`0.8957` Mean Fold)**, and **`0.6648` Calibrated Macro-F1 (`60.00%` / `6/10` Pneumonia recall)**. On `Folds 1+2` (`77` pts), it reached **`83.12%` Acc / `0.7155` F1 / `0.9075` AUROC**.

### 8.3 Key Outcome of Post-Run-15 Ablations (`Compact v2 d=128`, `Transformer v1` & `Compact v2 d=192`)
* **Downscaling to `458k` Failed (`Compact v2 d=128`, `457,877` params, completed `2026-12-02 05:42:47`, `36.1 min`):** Cutting Mamba-3 to `d=128, 2 blocks` cut runtime (`12.4 + 11.7 + 12.0 min`) but lost capacity, dropping Argmax accuracy to `73.50%`, AUROC to `0.8060`, Argmax Pneumonia recall to `9.09% (1/11)`, and KAUH COPD to `0/7 (0.00%)`.
* **Mamba-3 vs. Transformer (`Transformer v1`, `1,928,405` params, completed `2026-12-02 12:10:05`, `99.4 min`):** At matched ~1.9M parameters on the exact same `113` patients (`Folds 1–3`, `33.5 + 32.8 + 33.1 min`), **Transformer v1** achieved higher Argmax Accuracy (**`80.53%`** vs. `78.76%`), Argmax Macro-F1 (**`0.6710`** vs. `0.6526`), and KAUH accuracy (`64.71%` vs. `58.82%`), whereas **Mamba-3 (Run 15)** kept clear advantages in probability separation (**AUROC `0.8896` vs. `0.8586`**), **3× higher calibrated Pneumonia recall (`60.0%` vs. `20.0%`)**, and **30% faster GPU training (`70.0 min` vs. `99.4 min`)**.
* **Mid-Scale Compact (`Compact v2 d=192`, `958,281` params / `3.66 MB` FP32, completed `2026-12-03 13:24:03`, `48.2 min`):** Scaled Mamba-3 up to `3 blocks @ d=192` (`698,244` Mamba params) with `warmup_epochs=8`, `cls_dropout=0.2`, `mamba_dropout=0.1` (`16.4 + 15.6 + 16.2 min` on Tesla T4).
  * *Per-fold:* `fold_1` peaked at **Ep 09** (`69.23%` Acc, `0.5722` F1, `0.7592` AUROC), `fold_2` peaked at **Ep 19** (`71.79%` Acc, `0.5248` F1, `0.7965` AUROC), and `fold_3` peaked at **Ep 23** (`82.05%` Acc, `0.7415` F1, `0.9267` AUROC — best fold of the run).
  * *Pooled (`117` unseen pts):* **`74.36%` Argmax Acc (`87/117`)**, **`0.6140` Argmax Macro-F1**, **`0.8160` Pooled AUROC** (`0.8275 ± 0.0718` Mean Fold), `27.27%` (`3/11`) Pneumonia recall (`Calib F1 = 0.5988`, `Acc = 72.65%`). *Cross-hospital:* `BRACETS = 23/28 (82.14%)`, `ICBHI = 47/58 (81.03%)`, `KAUH = 17/31 (54.84%)`.
  * *Takeaway:* Improved clearly over `458k` (`+0.0491` Argmax F1, `3/11` vs. `1/11` Pneumonia), **but still fell short of Run 15 (`78.76%` Acc / `0.8896` AUROC)** — proving the `~1.91M` capacity is genuinely required for multi-hospital audio.
* **Step-1 Bug-Fixed BiMamba-3 SISO (`12_4_7_20_pm`, `1,909,509` params / `7.28 MB` FP32, completed `2026-12-04 14:00:03`, `109.2 min` on `NVIDIA A100-SXM4-40GB`):** Switched to True SISO (`is_mimo=False`, `fast_ssm_scan_siso`), alternating Bidirectional layers + `final_norm`, `Hospital × Class` balanced sampler (`33.3%` per class inside every hospital), kept smooth cosine-crossfade wrap (dropped `13` `<1.0s` fragments), and added `SpecAugment1d (p=0.5)` + `MixStyle1d (p=0.3, alpha=0.1)` (`36.8 + 36.0 + 36.4 min`).
  * *Per-fold:* `fold_1` (`Ep 16`, `37 pts`: `78.38%` Acc, `0.6881` F1, `0.9250` AUROC; Calib `0.7413` F1), `fold_2` (`Ep 25`, `40 pts`: `77.50%` Acc, `0.5523` F1, `0.8388` AUROC), `fold_3` (`Ep 15`, `36 pts`: `77.78%` Acc, `0.5481` F1, `0.7823` AUROC).
  * *Pooled (`113` unseen pts):* **`77.88%` Argmax Acc (`88/113`)**, `0.5928` Argmax Macro-F1, `0.8532` Pooled AUROC (`0.8487 ± 0.0587` Mean Fold); Val-Calibrated (`tau*`): `75.22%` Acc (`85/113`), `0.6035` Macro-F1, `20.00%` (`2/10`) Pneumonia. *Cross-hospital:* `BRACETS = 21/26 (80.77%, P=0/3)`, **`ICBHI = 47/53 (88.68%, COPD=36/37=97.3%)`**, `KAUH = 20/34 (58.82%, COPD=4/10=40.0%, P=1/4)`.
  * *What Improved vs. What Dropped:* Completely cured Epoch-1 training explosion (`TrLoss = 1.13–1.16` vs. `6.3–11.6`), boosted **KAUH COPD 4× (`10% → 40%`)**, raised Fold 3 (`69.4% → 77.8%`), and hit our **all-time highest ICBHI (`88.68%`)** & COPD recall (`87.50%`). However, cutting `BRACETS` Pneumonia down to `8.0%` of batches (to match KAUH) + `SpecAugment`/`MixStyle` pushed `7/10` Pneumonia cases into COPD (`Pneumonia = 10% Argmax / 20% Calib`), lowering overall Macro-F1 (`0.6035`) and AUROC (`0.8532`).

### 8.4 Overall Standing Across All Clean `1+2+4` Runs (Ranked)

1. **🥇 1st (Tie — Argmax Acc & F1): `Transformer v1`** (`1.93M`, `99.4 min`) — **`80.53%` Acc**, **`0.6710` F1**, `0.8586` AUROC
2. **🥇 1st (Tie — AUROC & Calibrated Pneumonia Recall): `Run 15`** (`1.91M`, `70.0 min`) — `78.76%` Acc, `0.6526` Argmax F1 / **`0.6648` Calib F1**, **`0.8896` AUROC**, **`60.0%` Pneu**
3. **🥉 3rd: `Run 11`** (`1.91M`, 2 folds / `77` pts) — `77.92%` Acc, `0.6394` F1, `0.8107` AUROC
4. **4th: `Run 13`** (`1.91M`, `46.0 min`, 2 folds / `77` pts) — `74.03%` Acc, `0.6124` Argmax F1 (`0.6215` Calib F1), `0.8489` AUROC
5. **5th: `BiMamba-3 SISO (12_4_7_20_pm)`** (`1.91M`, `109.2 min` A100, 3 folds / `113` pts) — `77.88%` Acc, `0.5928` Argmax F1 (`0.6035` Calib F1), `0.8532` AUROC *(best ICBHI `88.68%` & KAUH COPD `40%`, but Pneumonia `20%`)*
6. **6th: `Compact v2 (d=192)`** (`958k`, `48.2 min`, 3 folds / `117` pts) — `74.36%` Acc, `0.6140` Argmax F1, `0.8160` AUROC
7. **7th: `Run 12`** (`1.91M`, `bs=32`, `47.7 min`) — `75.32%` Acc, `0.5890` F1, `0.8580` AUROC
8. **8th: `Run 14`** (`1.91M`, 5 folds / `193` pts, `118.8 min`) — `74.61%` Acc, `0.5698` Argmax F1 (`0.6082` Calib F1), `0.8344` AUROC
9. **9th: `Compact v2 (d=128)`** (`458k`, `36.1 min`, 3 folds / `117` pts) — `73.50%` Acc, `0.5649` F1, `0.8060` AUROC
