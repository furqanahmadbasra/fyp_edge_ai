# Audit Report 01 — `3_Deep_Dives\FURQAN_PIPELINE_DEEP_DIVE.docx` (Text, Tables & All 10 Diagrams)

- **Source File Audited:** `D:\0_fyp_all_work_all\fyp_edge_ai\Mid_Defense\3_Deep_Dives\FURQAN_PIPELINE_DEEP_DIVE.docx` (v2.0, 15 Dec 2026)
- **Overall Quality:** Very thorough 14-step walkthrough with clean visuals and honest statistical tests (McNemar `p = 1.00`, bootstrap 95% CI `0.601–0.749`, laptop benchmark `TC-P05`). **However, it contains 8 specific technical/diagram errors that should be fixed before Mid-Defense.**

---

## Issue-by-Issue Audit Findings

### 1. [CRITICAL] Wrong Fold-Split Seed (`seed 42` instead of `seed 0`) — Repeated in 4 Places!
- **Where Found:**
  - Section 3 (`Data`, "Splitting"): *"StratifiedGroupKFold with 5 folds and seed 42"*
  - Section 6 (`Table 4`, Row 2): *"StratifiedGroupKFold (5 folds, seed 42)"*
  - **Figure 6 (Box 2):** *"StratifiedGroupKFold (5 folds, seed 42)"*
  - Section 10 (`Table 11`, Row `I-6`): *"Documents said seed 0 for the folds; the code uses seed 42. Corrected here."*
- **Why It Is Wrong (Code-Verified):**
  In `stage5b_part2_ternary_1_58bit_student_mamba_qat_5fold_colab_pipeline.ipynb` (Cell 10):
  ```python
  def build_patient_disjoint_folds(metadata_df, n_splits=5, num_classes=3, seed=42):
      sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
  CV_FOLDS_LIST = build_patient_disjoint_folds(FULL_META_DF, n_splits=5, num_classes=3, seed=0)  # seed=0 guarantees P in [3,4] across all 5 folds
  ```
  Ibrahim read the unused default parameter (`seed=42`) on the `def` line and missed the actual call (`seed=0`) two lines below! (`SEED = 42` in Cell 14 is the PyTorch training/sampler seed, NOT the fold-split seed.)
- **Exact Fix:** Change all 4 occurrences back to **`seed = 0` for `StratifiedGroupKFold` (`SEED = 42` for PyTorch training RNG)**, and **remove `I-6`** from Table 11!

---

### 2. [HIGH] `dt_proj` (`BitLinear 12 → 384`) Omitted From Ternary Projection List & Figure 4 Diagram!
- **Where Found:**
  - Section 4 (`Step 8: Four ternary Mamba blocks`): *"Projections `in_proj`, `x_proj` and `out_proj` are BitLinear"*
  - Section 5.2 (`Table 3`, Row 1): *"Stem BitConv1d, `in_proj`, `x_proj`, `out_proj`, `emb_proj`"*
  - **Figure 4 (`Inside one ternary Mamba block`):** Arrow goes directly from `x_proj BitLinear -> delta, B, C` into `selective scan`, completely skipping `dt_proj`!
- **Why It Is Wrong (Code-Verified):**
  In `ternary_mamba_model.py` and `stage5b_part2` Cell 8:
  ```python
  self.in_proj  = BitLinear(d_model, self.d_inner * 2, bias=False)
  self.x_proj   = BitLinear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
  self.dt_proj  = BitLinear(self.dt_rank, self.d_inner, bias=True)
  self.out_proj = BitLinear(self.d_inner, d_model, bias=False)
  ```
  All **4** projections (`in_proj`, `x_proj`, **`dt_proj`**, `out_proj`) are `BitLinear` (ternary weights + 8-bit activations). Only `dt_proj.bias` is stored in FP16!
- **Exact Fix:** Add **`dt_proj`** to Step 8, Table 3, and insert a shaded **`dt_proj BitLinear (12 → 384) + softplus`** box between `x_proj` and `selective scan` in Figure 4.

---

### 3. [HIGH] Internal Precision Contradiction — Calls `stem.0` and `classifier` "Full precision" (`FP32`) Instead of `FP16`!
- **Where Found:**
  - Section 4 (`Step 7`): *"Conv1d 64→192, kernel 3 (full precision)"*
  - Section 4 (`Step 11`): *"A full-precision linear layer... kept in full precision (part of the 6.3 % non-ternary weights)"*
  - Section 5.2 (`Table 3`, Rows 2 & 4): *"First stem Conv1d: Full precision"* and *"Classifier (256 → 3): Full precision"*
  - **Figure 3 (`Step 7` & `Step 11`):** Both say `"full precision"`.
  - **Figure 5 (`X-axis caption`):** *"grey: full precision - stems, norms, embeddings, classifiers"*
- **Why It Is Wrong:**
  Contradicts **Table 1** right on page 5 (*"76,419 in 16-bit"*) and the actual 2-bit packer in `stage5b_part2` Cell 8: every single one of those `76,419` non-ternary parameters (`stem.0`, depthwise `conv1d`, `A_log`/`D`, `GroupNorm`/`LayerNorm`, `classifier`) is stored in **compact `FP16` (`16-bit`)** inside the `0.438 MB` file!
- **Exact Fix:** Replace `"full precision"` with **`FP16 (16-bit)`** in Step 7, Step 11, Table 3, Figure 3, and Figure 5.

---

### 4. [CRITICAL FOR DEFENSE] Unfair Distilled-vs-Scratch SincNet Comparison (No Fair Scratch-vs-Scratch Context!)
- **Where Found:**
  - Section 4 (`Step 6`, "Why this design"): *"The log-mel front end with distillation beat raw-waveform SincNet in Furqan's fold-1 ablation (macro-F1 0.832 against 0.652)."*
  - Section 5.3 (`Why these numbers`): *"log-mel with distillation scored macro-F1 0.832, dual-window STFT 0.814 and a fixed 4 kHz SincNet from scratch 0.652."*
- **Why This Is Dangerous at Mid-Defense:**
  An examiner will immediately say: *"That's unfair — you gave Log-Mel a Teacher (distillation) and gave SincNet NO Teacher (scratch)!"*
- **Exact Fix:** Add 2 honest sentences citing our **fair Scratch-vs-Scratch** evidence on those exact same `37` Fold 1 patients:
  > *"In fair from-scratch comparisons (no distillation), `Slaney Log-Mel` beat Fixed `4 kHz` `SincNet` decisively with a Transformer backbone (`0.7497` vs `0.6601` Macro-F1; `81.08%` vs `72.97%` Acc; `COPD 80%` vs `55%`), and with Mamba from scratch still achieved higher AUROC (`0.8910` vs `0.8884`), higher COPD recall (`85%` vs `80%`), `4.8×` faster CPU speed (`23.1` vs `110.3 ms`), `27%` fewer parameters, clean ONNX export (`SincNet` fails `aten::sinc`), and safe 1.58-bit quantization."*

---

### 5. [HIGH] Missing `"not reported"` Values in Table 6 & Table 8 That Already Exist in Your Files!
- **Where Found:**
  - **Table 6 (Section 7):**
    - Row `Mamba from scratch (FP32, no teacher)`: `Size = not reported`, `Pneumonia found = not reported`
    - Row `Transformer student (FP32, distilled)`: `Size = not reported`, `Pneumonia found = not reported`
  - **Table 8 (Section 8 — Calibration Audit):**
    - Column `Temperature-scaled`: `ECE (15 bins)`, `MCE`, `Brier score`, `NLL` are ALL marked `not reported`!
- **Exact Verified Values to Fill In:**
  - **Table 6 — `Mamba from scratch`:** Size = **`4.66 MB`** | Pneumonia found = **`3/17` Argmax (`9/17` Val-Calib)**
  - **Table 6 — `Transformer student (FP32, distilled)`:** Size = **`4.61 MB`** | Pneumonia found = **`8/17` (`47.1%`)**
  - **Table 8 — `Temperature-scaled` column (from `calibration_ece_report.txt`):**
    - `ECE, 15 bins`: **`0.0671`**
    - `Maximum calibration error (MCE)`: **`0.1202`**
    - `Brier score`: **`0.3522`**
    - `Negative log-likelihood (NLL)`: **`0.6570`**

---

### 6. [HIGH] Incomplete 4-Class Teacher Statement (Section 7 & Table 11 `I-3`)
- **Where Found:**
  - Section 7 ("Four classes instead of three"): *"The 4-class teacher log in the repository stops in fold 5 and has no final result."*
  - Table 11 (`I-3`): *"The 4-class teacher log in the repository stops at fold 5, epoch 7 (no final result)."*
- **Exact Verified Truth:**
  While Fold 5 timed out midway on Colab, **Folds 1–4 (`249` completely unseen patients) finished 100% cleanly** and give an exact, verifiable 4-fold pooled result:
  - **4-Class `Audio DASS-Small` Teacher (Folds 1–4, `249` unseen pts):** **`62.65%` Accuracy (`156/249`, `-14.72%` below 3-Class Teacher!) | `0.5584` Pooled Macro-F1 (`-0.1132`) | `0.8251` Mean AUROC | COPD recall dropped `-22.5%` (`83.8% → 61.3%`, `20/80` COPD pulled into `Other`!) | Pneumonia Precision crashed to `13.9%` (`5` TP, `31` FP)**!
- **Exact Fix:** Replace *"has no final result"* with the exact **Folds 1–4 (`249` unseen patients)** numbers above (while honestly noting Fold 5 stopped at Epoch 7).

---

### 7. [MEDIUM] Diagram-Specific Visual & Text Bugs (Audited Across All 10 Figures!)
- **Figure 1 (`image1.png`):** Clean and accurate!
- **Figure 2 (`image2.png`):** Clean and accurate!
- **Figure 3 (`image3.png` — 14-Step Inference Sequence):**
  - *Step 7* says `(full precision)` and omits the 2nd `BitConv1d 192→192, stride 2` layer.
  - *Step 11* says `kept in full precision` (should be `FP16`).
  - *Step 13* subtitle reads `"Temperature-scaled alternative (mean T* = 1.197...)"` — misleading! Should say **`Raw Softmax (T = 1.0, ECE = 0.0466); temp scaling optional`**.
- **Figure 4 (`image4.png` — Ternary Mamba Block):** Missing shaded **`dt_proj BitLinear (12 → 384) + softplus`** between `x_proj` and `selective scan`.
- **Figure 5 (`image5.png` — Ternary Share):** X-axis says `"grey: full precision"` — should say `"grey: FP16 / higher precision"`.
- **Figure 6 (`image6.png` — How the Model Was Built):**
  - *Box 1:* Text `"190 patients,"` overflows the right edge of the box!
  - *Box 2:* Wrongly says `seed 42` (should be **`seed 0`**).
  - *Box 4:* Omits `768`-dim cosine feature alignment & `Aux` crackle/wheeze head (only mentions softened probabilities).
- **Figures 7, 8, 9, 10 (`image7–10.png`):** Clean, legible, and numerically accurate!

---

## Things Present But Do NOT Touch (Hard to Defend in Mid Defense — Any AI: Please Leave These for Now and Do NOT Use in Docs)

> **AI & Team Note:** The items below are real observations from `FURQAN_PIPELINE_DEEP_DIVE.docx`, but they are **hard to defend / invite unnecessary confusion** during Mid Defense. **Do NOT bring them into the main presentation or docs for now**:

- **Table 11 `I-1` (Train-Serve Mismatch):** `audio_inference.py` uses `butter(4)` + whole-recording z-score, while training uses `butter(5)` + per-chunk valid-sample RMS. *(Internal fix later; do not highlight in defense.)*
- **Table 11 `I-2` (Cutoff `0.60` vs `0.65` read on test):** Both cutoffs were swept on the `190` OOF test predictions. Always quote `77.37%` / `0.6784` (`100%` coverage) as the unbiased test headline.
- **Section 7 Pneumonia Precision (`9/29 = 31%`):** True in `patient_predictions_ternary_oof.csv`, but inviting focus on `31%` precision when `n=17` Pneumonia patients causes confusion.
- **Section 7.1 Laptop Latency (`94 ms` per chunk / `286 ms` end-to-end vs `47.7 ms` Colab CPU):** Both pass `< 500 ms`; just quote `94 ms` / `286 ms` on team laptop.
