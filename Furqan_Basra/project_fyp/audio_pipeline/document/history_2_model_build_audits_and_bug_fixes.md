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
