# Audit Report 03 — `1_Documents\Ternary_Diagnostic_Test_Plan_v1.4.docx` & `Ternary_Diagnostic_Baseline_MVS_Report_v1.4.docx`

- **Source Files Audited:**
  - `D:\0_fyp_all_work_all\fyp_edge_ai\Mid_Defense\1_Documents\Ternary_Diagnostic_Test_Plan_v1.4.docx` (v1.4, 15 Dec 2026)
  - `D:\0_fyp_all_work_all\fyp_edge_ai\Mid_Defense\1_Documents\Ternary_Diagnostic_Baseline_MVS_Report_v1.4.docx` (v1.4, 15–16 Dec 2026)

---

## Part 1: Findings in `Ternary_Diagnostic_Test_Plan_v1.4.docx`

### 1. [HIGH] Section 6.3 (`Table 14: Audio FP32 development runs`) — Shows Old Flawed `16 kHz` `193`-Patient Runs Without Warning!
- **Where Found:** `Test_Plan_v1.4.docx`, Section 6.3, Table 14 (`29 Nov: 0.570 / 74.6%`, `30 Nov: 0.653 / 78.8%`, `3 Dec Compact: 0.614 / 74.4%`, `4 Dec Transformer: 0.671 / 80.5%`).
- **Why This Is Dangerous at Mid-Defense:**
  - Table 14 prints **`Transformer variant, 3 of 5 folds, 113 patients, 4 Dec: 0.671 F1, 80.5% Acc`** right above Table 15 (`Final 1.58-bit Mamba: 77.4% Acc, 0.678 F1`)!
  - If an examiner looks at Table 14, they will ask: *"Wait — why did your Dec 4 Transformer get `80.5%` Accuracy when your final Mamba only got `77.4%`?!"*
  - The caption ONLY says *"up to 193 patients, against 190 in the final runs below"* — it **completely fails to state** that those Nov 29 – Dec 4 runs were **superseded `16 kHz` Era-1 runs** (contaminated by `4×` KAUH artificial upsampling hospital leak + `3` bad KAUH patients `KAUH_005/007/076` + `> 1,150 ms` CPU latency)!
- **Exact Fix:** Either **(a) Replace Table 14** with our **clean `4 kHz` ablations** (Fold 1 frontend ablation + 3-fold `Transformer v2` `72.32%` vs `Stage 5B-2` `80.36%` on exact same `112` patients), OR **(b) Add a bold caption warning** that Table 14 was **Era-1 `16 kHz` (4× KAUH upsampling hospital leak + 3 duplicate/comorbid KAUH patients — NOT comparable to the clean `4 kHz` `190`-patient runs in Table 15)**!

---

### 2. [HIGH] Section 6.3 (`Table 15: Audio branch: teacher, FP32, INT8 and 1.58-bit`) — Missing 3 Key Clean `4 kHz` Models on the Exact Same `190` Patients!
- **Where Found:** `Test_Plan_v1.4.docx`, Section 6.3, Table 15 (currently has only 4 rows: Teacher, FP32 Student, INT8 Student, 1.58-Bit Student).
- **What Is Missing (All Already Verified on Exact Same `190` Patients & Included in `FURQAN_PIPELINE_DEEP_DIVE` Table 6!):**
  1. **`OPERA-CE` External Baseline (`4.0M`, `15.32 MB`, FP32):** `53.16%` Acc | `0.4700` Macro-F1 | `0.6886` AUROC | `41.2%` (`7/17`) Pneu
  2. **`Mamba v2` From Scratch (`1.21M`, `4.66 MB`, FP32, `NO` KD):** `72.11%` Acc | `0.5693` Macro-F1 *(Cal `0.6242`)* | `0.8448` AUROC | `17.6%` (`3/17` Arg / `52.9%` Cal) Pneu | `23.1 ms`
  3. **`KD Transformer v2` (`1.21M`, `4.61 MB`, FP32 + Exact Same `Audio DASS` KD):** `73.16%` Acc | `0.6358` Macro-F1 | `0.8369` AUROC | `47.1%` (`8/17`) Pneu | `5.4 ms` (Colab CPU)
- **Why Adding These 3 Rows Matters:** `Baseline_MVS_Report` Section 2.3 explicitly says *"The complete result tables are kept in one place only, Test Plan Sections 6.2 and 6.3"* — yet Test Plan Table 15 is missing `OPERA-CE`, `Mamba Scratch`, and `KD Transformer v2`! Adding them makes Table 15 the single complete source of truth.

---

### 3. [MEDIUM] Section 5.3 (`TC-E07`) & Section 7 (`Coverage Matrix`) — Audio Selective Prediction Not Credited!
- **Where Found:** `Test_Plan_v1.4.docx`, Table 8 (`TC-E07`: *"Run for text (clean cohort): 50.9% at full coverage..."*) and Section 7 paragraph (*"TC-E07 has run for text"*).
- **What Should Be Added:** Furqan ALSO ran the complete **190-patient Selective Prediction & Calibration Audit** (`stage5b_part2_calibration_and_ece_audit`): `77.37%` Acc (`0.6784` F1) at 100% coverage → `82.89%` Acc (`0.6905` F1) at 80% coverage (`0.60` cutoff) → `86.67%` Acc (`0.7452` F1) at 71% coverage (`0.65` cutoff) — with the honest caveat (`D-17`) that cutoffs were read on OOF test patients and will be validation-locked in Semester 8!

---

### 4. [LOW / VERIFY] Section 6.3 (`Table 16: Intervals and Calibration`) — `FP32 teacher ECE = 0.055` & `FP32 student ECE = 0.055`
- **Where Found:** `Test_Plan_v1.4.docx`, Table 16.
- **Note:** Confirm whether Ibrahim computed `0.055` directly from `fold_*_oof.json` (which is valid — `Stage 5A` FP32 Student ECE is indeed **`0.0549`** = `0.055`!). Just make sure `1.58-bit ternary student ECE = 0.047` notes **`(raw softmax T=1.0)`**.

---

## Part 2: Findings in `Ternary_Diagnostic_Baseline_MVS_Report_v1.4.docx`

### 5. [LOW / POLISH] Very Clean Overall — Only 3 Small Clarifications Needed for Audio!
- **Overall:** `Baseline_MVS_Report_v1.4.docx` is actually one of the cleanest documents in the repo! Every headline Audio number (`190` pts, `0.678` vs `0.672`, `McNemar p = 1.00`, `0.438 MB`, `93.7%` ternary, `9/17` Pneumonia, `389 ms` total on laptop, `54` commits) is accurate.
- **3 Small Improvements:**
  1. **Table 1 (`Baselines`, Row 3 — `Audio`):** Currently says *"Log-Mel ResNet-18 not run; pretrained OPERA-CE CNN in the audio pipeline: 0.470 macro-F1 (190 patients)"*. Add our **5-fold Same-Teacher `KD Transformer v2` (`0.6358` F1 / `73.16%` Acc on exact same `190` patients)** and **`Mamba Scratch` (`0.5693` F1 / `72.11%` Acc)** so examiners see the full baseline coverage!
  2. **Table 5 (`Remaining Risks`, Row 1):** Lists *"INT8 step-size/B/C projections; original Mamba scan"* as fallback for ternary audio — note that **Furqan's trained `0.438 MB` ternary audio model ALREADY uses the original Mamba scan and ALREADY passed NFR-03 (`0.678` vs `0.672`, zero drop!)**, so this risk is already retired for the audio encoder itself (the fallback applies only to the untested `C2` engine reference encoder).
  3. **Table 8 (`Main Re-Planning Decisions`, `2026-12-01` row):** Says *"Audio: one 100-2000 Hz band"* — update to **`4 kHz sample rate and 100-1,950 Hz band`** (matching `SRS Appendix C` and Furqan's actual code).
