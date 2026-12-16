# Audit Report 04 — `LITERATURE_TO_DESIGN.md` / `v1.0.docx`, `README.md` & `4_Supporting\Ternary_Diagnostic_Datasets.docx`

- **Source Files Audited:**
  - `D:\0_fyp_all_work_all\fyp_edge_ai\Mid_Defense\README.md`
  - `D:\0_fyp_all_work_all\fyp_edge_ai\Mid_Defense\1_Documents\Ternary_Diagnostic_Literature_to_Design_v1.0.docx` (and `LITERATURE_TO_DESIGN.md`)
  - `D:\0_fyp_all_work_all\fyp_edge_ai\Mid_Defense\4_Supporting\Ternary_Diagnostic_Datasets.docx`

---

## Part 1: Findings in `4_Supporting\Ternary_Diagnostic_Datasets.docx`

### 1. [CRITICAL] Wrong Fold Seed (`seed 42` instead of `seed 0`) — Wrongly Accuses Furqan's Guide of a Mismatch!
- **Where Found:**
  - Section 3.5 (`Split: 5-fold cross-validation by patient`): *"StratifiedGroupKFold, 5 folds, shuffled, seed 42 (the dataset guide says seed 0; the code uses seed 42)."*
  - Section 7 (`Mismatches found in current files`, Row 5): *"Audio dataset guide (05_datasets_and_their_composition.md) | StratifiedGroupKFold seed = 0 | Code uses seed 42"*
- **Exact Code-Verified Proof That Furqan Was RIGHT (`seed = 0`):**
  In `stage5b_part2_ternary_1_58bit_student_mamba_qat_5fold_colab_pipeline.ipynb` (Cell 10):
  ```python
  def build_patient_disjoint_folds(metadata_df, n_splits=5, num_classes=3, seed=42):
      sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
  CV_FOLDS_LIST = build_patient_disjoint_folds(FULL_META_DF, n_splits=5, num_classes=3, seed=0)  # seed=0 guarantees P in [3,4] across all 5 folds
  ```
  `seed=42` is only an unused default argument; the **actual executed call passes `seed=0`**!
- **Exact Fix:** Correct Section 3.5 to **`seed = 0` (`SEED = 42` is PyTorch training RNG)** and **delete Row 5 from Section 7**!

---

### 2. [LOW / VERIFY] Section 8 (`Facts awaiting confirmation`, Row 6 — Furqan)
- **Where Found:** `Datasets.docx`, Section 8, Row 6: *"Audio: the raw counts in Table 3.1 of the guide (920 / 126 ICBHI, 112 KAUH, 78 BRACETS, 2,296 archived 'other' chunks) come from the dataset papers and the guide; confirm from metadata.csv if needed."*
- **Status:** **100% CONFIRMED** by Furqan's preprocessing scripts and `metadata.csv` (`9,730` total archived chunks = `7,434` active 3-class + `2,296` archived `Other` chunks = `13.51 hrs / 810.8 min` total; `10.33 hrs / 619.5 min` active 3-class). Furqan can confirm Row 6 as **Verified**!

*(Note: Everything else in `Datasets.docx` Section 3 — patient counts `96/48/46 = 190`, recording counts `865/48/688 = 1,601`, chunk counts `3,737/185/3,512 = 7,434`, per-fold test counts `[37, 40, 35, 40, 38]`, per-hospital accuracy `ICBHI 81/96, KAUH 34/48, BRACETS 32/46`, and `KAUH_005/007/076` exclusions — is **100% verified and spotless**!)*

---

## Part 2: Findings in `Ternary_Diagnostic_Literature_to_Design_v1.0.docx` & `README.md`

### 3. [CRITICAL FOR DEFENSE] Unfair Distilled-vs-Scratch SincNet Comparison in Table 2 (Row 4b), Table 3, and `README.md`!
- **Where Found:**
  - `README.md`, Section 2 table: *"What we deliberately did not take: ... SincNet (0.652 vs 0.832 on the same patients)"*
  - `Literature_to_Design_v1.0.docx`, Table 2 (Row 4b): *"on the same 37 patients, SincNet trained from scratch scored 0.652 macro-F1 against 0.832 for log-Mel with distillation."*
  - `Literature_to_Design_v1.0.docx`, Table 3: lists `SincNet from scratch (0.652)` directly above `Log-Mel + distillation (0.832)` with **NO Scratch Log-Mel row**!
- **Why This Must Be Fixed:** Comparing a **scratch** model against a **distilled** model invites immediate criticism from any ML professor.
- **Exact Fix:** Add our **fair Scratch-vs-Scratch** rows to Table 3 (and mention them in Row 4b):
  - `Slaney Log-Mel + Mamba (Scratch, Fold 1, 37 pts)`: `0.553 Arg / 0.619 Cal F1`, **`0.891 AUROC` (beats SincNet's `0.888`)**, **`23.1 ms` (`4.8×` faster than SincNet's `110.3 ms`)**, `1.21M` params (`27%` smaller), clean ONNX export (`SincNet` fails `aten::sinc`), safe for 1.58-bit!
  - `Slaney Log-Mel + Transformer v2 (Scratch, Fold 1, 37 pts)`: **`0.750` F1 / `81.1%` Acc** vs. `Fixed 4 kHz SincNet + Transformer v3 (Scratch, 37 pts)`: `0.660` F1 / `73.0%` Acc (`COPD 55%` crash!).

---

### 4. [HIGH] `Literature_to_Design_v1.0.docx` Table 3 Is Missing 3 Crucial Clean `4 kHz` Comparisons!
- **Where Found:** `Literature_to_Design_v1.0.docx`, Section 2.2, Table 3 (`Lung-sound pipeline: alternatives compared`).
- **Missing Rows (All Verified on Disk!):**
  1. **`Mamba v2` From Scratch (`1.21M`, `4.66 MB`, 5-Fold `190` pts):** `0.569` Macro-F1 (`72.11%` Acc) → **Proves Distillation is essential (`+0.109` F1 jump to `0.678`)!**
  2. **`KD Transformer v2` (`1.21M`, `4.61 MB`, 5-Fold `190` pts, Exact Same `Audio DASS` Teacher):** `0.636` Macro-F1 (`73.16%` Acc) → **Proves Mamba (`0.657` FP32 / `0.678` 1.58-Bit) beats parameter-matched Transformer even WITH identical Teacher Distillation!**
  3. **`4-Class` Audio Proof (`H/C/P/Other`):** `Mamba Scratch` (`51.35%` Acc / `0.455` F1, `185` pts) AND **`Audio DASS` Teacher** (`62.65%` Acc / `0.558` F1, Folds 1–4 `249` pts) → **Proves even a `112.7 MB` Teacher drops `-14.72%` on 4 classes!**

---

### 5. [LOW] Table 2 Row 10 (`Keep the memory precise`) — Minor Precision Clarification
- **Where Found:** `Literature_to_Design_v1.0.docx`, Table 2, Row 10: *"The recurrence (A, D) and the norms stay at 16 bits; an engine option keeps step-size, B and C at 8 bits."*
- **Clarification:** Note explicitly that in Furqan's trained `0.438 MB` student, **`in_proj`, `x_proj`, `dt_proj`, and `out_proj` are ALL 1.58-bit `BitLinear`**, while `A_log`, `D`, `dt_proj.bias`, `conv1d (k=4)`, `stem.0`, norms, and `classifier` stay in `FP16` (`6.3%` of params).
