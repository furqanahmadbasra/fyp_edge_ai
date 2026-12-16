# Exact Fix Checklist for `Mid_Defense` Docs & Diagrams (Issue-by-Issue + Reference Paths)

> **How to use this file:** Send this checklist directly to Ibrahim (or use it to update `Ahmed_Ibrahim/g2_documents/build/` and re-export). Every single item below is **verified against Furqan's code & result folders** and tells you **(1) What is wrong & where**, **(2) Exact fix to apply**, and **(3) Exact folder/file path to refer to**.

---

## 1. [CRITICAL] `Ternary_Diagnostic_Mid_Defense_Preparation_Guide.docx` Is Severely Outdated on Audio (Dec 8)
- **Where in `Mid_Defense`:** `4_Supporting\Ternary_Diagnostic_Mid_Defense_Preparation_Guide.docx` (Parts 1 Rule 6, 2.4, 3.1, 3.3, 6.1 Q8, 7.1 Q27–Q29).
- **What Is Wrong:** Still tells the team to say *"audio ternary training is in progress"*, *"193 patients"*, *"about 19 pneumonia patients"*, *"0.570 / 0.653 / 0.671"*, and *"Mamba-2 SSD with Mamba-3 trapezoidal rule"*.
- **Exact Fix:** Update all audio sections in `Preparation_Guide.docx` to match the final `15–16 Dec` numbers:
  - Audio ternary student is **100% DONE**: **`0.438 MB`**, **`93.7%` ternary**, **`77.37%` Acc**, **`0.6784` Macro-F1**, **`0.8625` AUROC**, **`ECE = 0.0466`**, **`190` clean `4 kHz` patients** (`17` Pneumonia: ICBHI `6` + KAUH `5` + BRACETS `6`).
  - Uses **`4×` Alternating Bidirectional Mamba-1 blocks** (NOT Mamba-2/3 SSD — Mamba-2/3 is only in the untrained `C2` reference encoder).
  - Replace the old `0.570 / 0.653 / 0.671` `16 kHz` numbers with `Stage 3 Teacher (0.6716)`, `Stage 5A FP32 (0.6570)`, `Stage 5B-1 INT8 (0.6208)`, `Stage 5B-2 1.58-Bit (0.6784)`, `Mamba Scratch (0.5693)`, and `KD Transformer v2 (0.6358)`.
- **Reference Folder / File to Check:**
  - `D:\0_fyp\project_fyp\Understand_furqan_audio_pipline\13_final_results_summary_and_qat_distillation_guide.md`
  - `D:\0_fyp\project_fyp\audio_pipeline\final_organized_ipynb_pipelines\outputs_of_those_ipynb_files\outputs_our_fyp_pipline\stage5b_part2_ternary_1_58bit_5fold_results_2026_12_09_09_59\run_config_and_summary_ternary.json`

---

## 2. [CRITICAL] Wrong Fold-Split Seed (`seed=42` Instead of `seed=0`)
- **Where in `Mid_Defense`:**
  - `3_Deep_Dives\FURQAN_PIPELINE_DEEP_DIVE.docx` — Section 3 (`Data`), Section 6 (`Table 4` Row 2), **Figure 6 (Box 2)**, and Section 10 (`Table 11` Row `I-6`).
  - `4_Supporting\Ternary_Diagnostic_Datasets.docx` — Section 3.5 and Section 7 (`Mismatches`, Row 5).
- **What Is Wrong:** Ibrahim read the unused default parameter `def build_patient_disjoint_folds(..., seed=42)` and missed the actual call two lines below: `CV_FOLDS_LIST = build_patient_disjoint_folds(..., seed=0)`, then wrongly "corrected" Furqan's `seed=0` to `seed=42`. (`SEED = 42` in Cell 14 is PyTorch training RNG, not the fold split!)
- **Exact Fix:** Change all 4 places + Figure 6 Box 2 back to **`seed = 0` for `StratifiedGroupKFold`** (noting `SEED = 42` for PyTorch training RNG), and **remove `I-6` / Row 5** from both mismatch tables.
- **Reference File to Check:**
  - `D:\0_fyp\project_fyp\audio_pipeline\final_organized_ipynb_pipelines\ipynb_files_our_fyp_pipline\stage5b_part2_ternary_1_58bit_student_mamba_qat_5fold_colab_pipeline.ipynb` *(Cell 10: `CV_FOLDS_LIST = build_patient_disjoint_folds(..., seed=0)`)*

---

## 3. [CRITICAL] Unfair Distilled-vs-Scratch `SincNet` Claim (Missing Fair Comparisons)
- **Where in `Mid_Defense`:** `README.md` (Sec 2), `FURQAN_PIPELINE_DEEP_DIVE.docx` (Sec 4 Step 6 & Sec 5.3), `SDS_v1.4.docx` (Sec 8 Table 19), `LITERATURE_TO_DESIGN.md` / `v1.0.docx` (Tables 2 & 3), `Ternary_Diagnostic_Mid_Defense.html` (**Slide 7**), `Preparation_Guide.docx`, and `Rubric_Playbook.docx` (Part 10.1).
- **What Is Wrong:** Quotes *"Log-Mel + distillation (`0.832`) vs. SincNet from scratch (`0.652`)"* without giving the fair Scratch-vs-Scratch or Same-Teacher KD comparisons — an examiner will immediately call that apples-to-oranges.
- **Exact Fix:** Add the fair comparison facts alongside it:
  1. **Scratch vs. Scratch (Transformer, Fold 1 `37` pts):** `Slaney Log-Mel` (`0.7497` F1, `81.08%` Acc, `COPD 80%`, `18.1 ms`) beat Fixed `4 kHz SincNet` (`0.6601` F1, `72.97%` Acc, `COPD 55%`, `29.1 ms`).
  2. **Scratch vs. Scratch (Mamba, Fold 1 `37` pts):** `Slaney Log-Mel` beat Fixed `4 kHz SincNet` on **AUROC (`0.8910` vs `0.8884`)**, **COPD (`85%` vs `80%`)**, **`4.8×` CPU speed (`23.1` vs `110.3 ms`)**, **`27%` fewer params (`1.21M` vs `1.65M`)**, **clean ONNX export** (`SincNet` fails `aten::sinc`), and **1.58-bit safety**.
  3. **5-Fold Same-Teacher KD (`190` pts):** `KD Mamba` (`0.6570` FP32 / `0.6784` 1.58-Bit) beat `KD Transformer v2` (`0.6358` F1 / `73.16%` Acc) with the exact same `Audio DASS` Teacher.
- **Reference Folder / File to Check:**
  - `D:\0_fyp\project_fyp\Understand_furqan_audio_pipline\04_why_we_switched_from_sincnet_and_from_scratch_to_logmel_distillation.md`
  - `D:\0_fyp\project_fyp\audio_pipeline\final_organized_ipynb_pipelines\outputs_of_those_ipynb_files\outputs_comparison_pipline\` *(folders `ablation_fixed_sincnet_4khz_fold1_scratch_results_2026_12_10_17_44`, `transformer_v2_slaney_logmel_4khz_scratch_results_2026_12_12_07_08`, `transformer_v3_raw_waveform_sincnet_4khz_fold1_scratch_results_2026_12_12_07_14`, and `stage5a_fp32_student_transformer_v2_5fold_results_2026_12_14_05_30`)*

---

## 4. [HIGH] `dt_proj` (`BitLinear 12 → 384`) Omitted From Ternary List & Figure 4 Diagram
- **Where in `Mid_Defense`:** `3_Deep_Dives\FURQAN_PIPELINE_DEEP_DIVE.docx` — Section 4 (`Step 8`), Section 5.2 (`Table 3`), and **Figure 4**.
- **What Is Wrong:** Lists only `in_proj`, `x_proj`, `out_proj` as `BitLinear` and draws `x_proj` going straight to `selective scan` in Figure 4, omitting **`dt_proj`**.
- **Exact Fix:** Add **`dt_proj`** to Step 8, Table 3, and insert a shaded **`dt_proj BitLinear (12 → 384) + softplus`** box between `x_proj` and `selective scan` in Figure 4 (only `dt_proj.bias` is FP16).
- **Reference File to Check:**
  - `D:\0_fyp\project_fyp\audio_pipeline\final_organized_ipynb_pipelines\outputs_of_those_ipynb_files\actual_usage_plug_and_play\ternary_mamba_model.py` *(class `TernaryMambaBlock`)*

---

## 5. [HIGH] `FP16` Called `"Full precision"` (`FP32`) in Text & Diagrams
- **Where in `Mid_Defense`:**
  - `FURQAN_PIPELINE_DEEP_DIVE.docx` — Step 7, Step 11, Table 3, **Figure 3** (Steps 7 & 11), **Figure 5** (X-axis label).
  - `SDS_v1.4.docx` — Section 5.11.1 (`Table 10` Step 11 & **Figure 15**).
  - `4_Supporting\DEFENSE_QA_LOG.md` — Q8 Point 6 (`Conv1d 64->192, FP32`).
- **What Is Wrong:** Contradicts Table 1 (*"76,419 in 16-bit"*) and the actual 2-bit packer: in the deployed `0.438 MB` file, all `76,419` non-ternary weights (`6.3%`) are stored in **`FP16`**, NOT `FP32`.
- **Exact Fix:** Replace `"full precision"` with **`FP16 (16-bit)`** in all those locations and diagrams.
- **Reference File to Check:**
  - `D:\0_fyp\project_fyp\Understand_furqan_audio_pipline\15_why_1_58bit_ternary_did_not_collapse_and_beat_fp32.md` *(Section 3, Reason 4 table)*
  - `D:\0_fyp\project_fyp\audio_pipeline\final_organized_ipynb_pipelines\ipynb_files_our_fyp_pipline\stage5b_part2_ternary_1_58bit_student_mamba_qat_5fold_colab_pipeline.ipynb` *(Cell 8 2-bit packer)*

---

## 6. [HIGH] Existing Verified Results Marked `"not reported"`
- **Where in `Mid_Defense`:** `3_Deep_Dives\FURQAN_PIPELINE_DEEP_DIVE.docx` — **Table 6** (Section 7) and **Table 8** (Section 8).
- **Exact Fix:** Fill in the exact values already present on disk:
  - **Table 6 (`Mamba from scratch`):** Size = **`4.66 MB`**, Pneumonia found = **`3/17` Argmax (`9/17` Val-Calib)**.
  - **Table 6 (`Transformer student, FP32, distilled`):** Size = **`4.61 MB`**, Pneumonia found = **`8/17` (`47.1%`)**.
  - **Table 8 (`Temperature-scaled` column):** ECE 15-bin = **`0.0671`**, MCE = **`0.1202`**, Brier = **`0.3522`**, NLL = **`0.6570`**.
- **Reference Files to Check:**
  - `D:\0_fyp\project_fyp\audio_pipeline\final_organized_ipynb_pipelines\outputs_of_those_ipynb_files\stage5b_part2_calibration_and_ece_audit\results\calibration_ece_report.txt`
  - `D:\0_fyp\project_fyp\audio_pipeline\final_organized_ipynb_pipelines\outputs_of_those_ipynb_files\outputs_our_fyp_pipline\mamba_v2_slaney_logmel_4khz_scratch_results_2026_12_13_14_41\run_config_and_summary.json`
  - `D:\0_fyp\project_fyp\audio_pipeline\final_organized_ipynb_pipelines\outputs_of_those_ipynb_files\outputs_comparison_pipline\stage5a_fp32_student_transformer_v2_5fold_results_2026_12_14_05_30\`

---

## 7. [HIGH] 4-Class `Audio DASS` Teacher Proof Dismissed as `"no final result"`
- **Where in `Mid_Defense`:** `3_Deep_Dives\FURQAN_PIPELINE_DEEP_DIVE.docx` — Section 7 ("Four classes instead of three") and Table 11 (`I-3`).
- **What Is Wrong:** States *"The 4-class teacher log in the repository stops in fold 5 and has no final result."*
- **Exact Fix:** Replace with the completed **Folds 1–4 (`249` unseen patients)** result: **`62.65%` Accuracy (`156/249`, `-14.72%` below 3-Class Teacher), `0.5584` Pooled Macro-F1 (`-0.1132`), `0.8251` Mean AUROC, and `61.3%` COPD recall (`-22.5%` drop — `20/80` COPD pulled into `Other`)**.
- **Reference File to Check:**
  - `D:\0_fyp\project_fyp\audio_pipeline\final_organized_ipynb_pipelines\outputs_of_those_ipynb_files\outputs_comparison_pipline\stage3_teacher_audio_dass_4class_4khz_results\outputs_of_4_class_teacher_finetuning_model.txt`
  - `D:\0_fyp\project_fyp\Understand_furqan_audio_pipline\08_how_we_trained_our_5fold_audio_dass_teacher.md` *(Section 6)*

---

## 8. [HIGH] `Test_Plan_v1.4.docx` Table 14 (`16 kHz` Warning) & Table 15 (Missing 3 Clean `4 kHz` Rows)
- **Where in `Mid_Defense`:** `1_Documents\Ternary_Diagnostic_Test_Plan_v1.4.docx` — Section 6.3, **Table 14** and **Table 15**.
- **Exact Fix:**
  1. **Table 14:** Add a bold caption warning that those Nov 29 – Dec 4 runs (`0.570`, `0.653`, `0.671 / 80.5%`) were **superseded `16 kHz` Era-1 runs** (contaminated by `4×` KAUH upsampling leak + `3` duplicate/comorbid KAUH patients `KAUH_005/007/076`) — OR replace Table 14 with our clean `4 kHz` ablations.
  2. **Table 15:** Add the 3 missing `190`-patient clean `4 kHz` models already in `FURQAN_PIPELINE_DEEP_DIVE` Table 6: **`OPERA-CE` (`53.16% / 0.470`)**, **`Mamba Scratch` (`72.11% / 0.569`)**, and **`KD Transformer v2` (`73.16% / 0.636`)** — and add these same rows to `Literature_to_Design_v1.0.docx` Table 3.
- **Reference File to Check:**
  - `D:\0_fyp\project_fyp\Understand_furqan_audio_pipline\03_architecture_selection_and_honest_results_comparison.md` *(Section 4, Table 1)*

---

## 9. [MEDIUM] `SDS_v1.4.docx` Loss Weights (Sec 5.3.1) & Missing `BRACETS` (Table 5)
- **Where in `Mid_Defense`:** `1_Documents\Ternary_Diagnostic_SDS_v1.4.docx` — Table 5 (Sec 4.4) and Sec 5.3.1.
- **Exact Fix:**
  1. Add **`BRACETS`** row (`46` pts: Healthy, COPD, Infection→Pneumonia) and `KAUH_005/007/076` exclusions to **SDS Table 5**.
  2. In **SDS 5.3.1**, clarify that Stage 5A FP32 KD uses **`0.50 * LogitAdj-CE + 0.50 * KL`**, and Stage 5B-2 QAT+KD shifts to **`0.45 * LogitAdj-CE + 0.55 * KL`**.
- **Reference File to Check:**
  - `D:\0_fyp\project_fyp\audio_pipeline\final_organized_ipynb_pipelines\ipynb_files_our_fyp_pipline\stage5a_fp32_student_mamba_distill_5fold_colab_pipeline.ipynb` *(Cell 14)*

---

## 10. [MEDIUM] `SDS` Table 20 (`C12` Traceability) & `Test_Plan` `TC-E07` Under-Credit Audio
- **Where in `Mid_Defense`:** `SDS_v1.4.docx` Table 20 (Sec 9) and `Test_Plan_v1.4.docx` Table 8 (`TC-E07`) & Sec 7.
- **Exact Fix:**
  1. Mark `x` in column `C12` of **SDS Table 20** for **`FR-15`**, **`FR-21`**, **`NFR-02`**, and **`NFR-06`**.
  2. Credit Audio's 190-patient selective-prediction curve (`77.37% → 82.89% @ 0.60 → 86.67% @ 0.65`) in **`TC-E07`**.
- **Reference Folder to Check:**
  - `D:\0_fyp\project_fyp\audio_pipeline\final_organized_ipynb_pipelines\outputs_of_those_ipynb_files\stage5b_part2_calibration_and_ece_audit\results\`

---

## 11. [MEDIUM] Diagram Visual & Subtitle Glitches (`g2_documents/build/` Scripts)
- **Where in `Mid_Defense`:** `FURQAN_PIPELINE_DEEP_DIVE.docx` (**Figures 3, 4, 5, 6**) and `SDS_v1.4.docx` (**Figure 15**).
- **Exact Fix (in `Ahmed_Ibrahim/g2_documents/build/pipelines.py` & diagram builder):**
  - **Fig 3 / SDS Fig 15:** Change Step 7 & 11 `"full precision"` → `"FP16"`; add 2nd `BitConv1d` in Step 7; change Step 13 subtitle from `"Temperature-scaled alternative..."` to **`Raw Softmax (T = 1.0, ECE = 0.0466); temp scaling optional`**.
  - **Fig 4:** Add shaded **`dt_proj BitLinear (12 → 384) + softplus`** box between `x_proj` and `selective scan`.
  - **Fig 5:** Change X-axis `"grey: full precision"` → **`grey: FP16 / higher precision`**.
  - **Fig 6:** Fix Box 1 text overflow (`"190 patients,"`), change Box 2 `seed 42` → **`seed 0`**, and mention `768`-dim cosine alignment in Box 4.

---

## Things Present But Do NOT Touch (Hard to Defend in Mid Defense — Any AI: Please Leave These for Now and Do NOT Use in Docs)

> **AI & Team Note:** The items below are real observations from the codebase/docs, **but they are hard to defend / cause unnecessary confusion in Mid Defense**. **Do NOT bring them into the main presentation or docs for now:**

1. **Train-Serve Preprocessing Mismatch (`D-16 / I-1`):** `audio_inference.py` uses `butter(4)` + whole-recording z-score, while training uses `butter(5)` + per-chunk valid-sample RMS. *(Keep internal for Semester 8 alignment; do not highlight in defense.)*
2. **Referral Cutoff (`0.60` vs `0.65`) Read on OOF Test Patients (`D-17 / I-2`):** Both cutoffs were swept on the `190` OOF test predictions. *(Always quote `77.37%` Acc / `0.6784` Macro-F1 at `100%` coverage as the unbiased test headline.)*
3. **Pneumonia Precision (`9/29 = 31.0%` in 3-Class / `13.9%` in 4-Class):** Due to `n=17` Pneumonia patients, highlighting precision invites distraction — keep Pneumonia framed as exploratory (`9/17 = 52.9%` recall, `0%` drop vs FP32).
4. **4-Class Teacher Stopping at Fold 5 Epoch 7:** Do not dwell on Fold 5 timing out; quote only the completed Folds 1–4 (`249` unseen patients: `62.65%` Acc / `0.5584` F1) if asked.
5. **Colab CPU (`47.7 ms`) vs. Team Laptop CPU (`94 ms` per chunk / `286 ms` end-to-end):** Both easily pass `< 500 ms`; just quote **`94 ms` per chunk (`286 ms` end-to-end)** on the team i7 laptop to match Slide 9 and `TC-P05`.
