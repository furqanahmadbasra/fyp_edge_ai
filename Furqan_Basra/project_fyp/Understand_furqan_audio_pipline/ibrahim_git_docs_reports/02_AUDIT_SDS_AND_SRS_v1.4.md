# Audit Report 02 — `1_Documents\Ternary_Diagnostic_SDS_v1.4.docx` & `Ternary_Diagnostic_SRS_and_Literature_Review_v1.4.docx`

- **Source Files Audited:**
  - `D:\0_fyp_all_work_all\fyp_edge_ai\Mid_Defense\1_Documents\Ternary_Diagnostic_SDS_v1.4.docx` (v1.4, 15 Dec 2026)
  - `D:\0_fyp_all_work_all\fyp_edge_ai\Mid_Defense\1_Documents\Ternary_Diagnostic_SRS_and_Literature_Review_v1.4.docx` (v1.4, 15 Dec 2026)

---

## Part 1: Findings in `Ternary_Diagnostic_SDS_v1.4.docx`

### 1. [HIGH] Section 4.4 (`Table 5: Mapping of source labels`) — Missing `BRACETS` Row & Missing KAUH Exclusions!
- **Where Found:** `SDS_v1.4.docx`, Section 4.4, Table 5 (`Mapping of source labels to the system's four classes`).
- **What It Says:** Lists only `ICBHI`, `KAUH`, `ChestX-ray14`, `Kermany`, and `NHAMCS`. **Completely omits `BRACETS`** (which supplies `46` of our `190` audio patients and `6` of our `17` Pneumonia patients!) — even though `SDS Section 5.3.1` and `SRS Table 10` both include `BRACETS`! Also omits the `KAUH_005 / KAUH_007` (Heart Failure + COPD) and `KAUH_076` (CRC32 duplicate of Asthma `KAUH_077`) exclusions.
- **Exact Fix:** Add a `BRACETS` row to SDS Table 5:
  `BRACETS | Healthy | Infection (counted as pneumonia) | COPD | Asthma, ILD (archived) | Bell/Diaphragm modes (EXTD only)`
  and note `KAUH_005, KAUH_007, KAUH_076` in the `KAUH` excluded column.

---

### 2. [MEDIUM] Section 5.3.1 (`Audio branch — As built and trained (C12)`) — Mixes Stage 5B-2 Loss Weights Into Stage 5A!
- **Where Found:** `SDS_v1.4.docx`, Section 5.3.1, paragraph 1.
- **What It Says:** *"The FP32 student (1.21 M parameters, 4.66 MB) is distilled per fold from an Audio DASS-Small teacher... with `0.45 x logit-adjusted cross-entropy + 0.55 x KL divergence (T = 3) + 0.30 x cosine feature alignment` and a `0.20`-weighted crackle/wheeze auxiliary head."*
- **Why It Is Slightly Inaccurate (Code-Verified):**
  - **Stage 5A (FP32 Student)** uses **`0.50 * LogitAdj-CE + 0.50 * KL(T=3.0)`** (`KD_ALPHA = 0.50`) + `0.30 * CosFeat + 0.20 * Aux`.
  - **Stage 5B-2 (1.58-Bit QAT + KD)** raises KL to **`0.45 * LogitAdj-CE + 0.55 * KL(T=3.0)`** (`KD_ALPHA = 0.55`) to stabilize ternary STE!
- **Exact Fix:** State `0.50 / 0.50` for Stage 5A FP32 distillation, and `0.45 / 0.55` during Stage 5B-2 1.58-bit QAT+KD.

---

### 3. [HIGH] Section 5.11.1 (`Table 10` & `Figure 15`) — Same Precision & Diagram Bugs as `FURQAN_PIPELINE_DEEP_DIVE`
- **Where Found:** `SDS_v1.4.docx`, Section 5.11.1 (`Table 10`, Step 11 + `Figure 15`).
- **What It Says:**
  - Step 11 says *"A full-precision linear layer gives three scores (logits)"* — should say **`FP16` (`16-bit`) linear layer** (matching `0.438 MB` packed storage).
  - Figure 15 is the same generated PNG as Deep Dive Figure 3 (carries the same Step 7 `"full precision"`, Step 11 `"full precision"`, and misleading Step 13 `"Temperature-scaled alternative"` subtitle).
- **Exact Fix:** Fix once in `g2_documents/build/pipelines.py` and rebuild both SDS and Deep Dive!

---

### 4. [HIGH] Section 8 (`Table 19: Design decisions and alternatives`) — Unfair SincNet Comparison & Incomplete 4-Class Proof
- **Where Found:** `SDS_v1.4.docx`, Section 8, Table 19 (Rows 1 & 2).
- **What It Says:**
  - **Row 1:** *"Same 37 fold-1 patients: log-Mel + distillation 0.832 macro-F1, dual-window STFT + distillation 0.814, SincNet from scratch 0.652"* — omits the fair Scratch-vs-Scratch Transformer (`0.7497` vs `0.6601`), Scratch Mamba AUROC/speed (`23.1` vs `110.3 ms`), ONNX `aten::sinc` crash, AND omits our **5-fold Same-Teacher `KD Transformer v2` (`0.6358` F1 / `73.16%` Acc) vs. `KD Mamba` (`0.6570` F1 / `75.26%` Acc)** proof!
  - **Row 2:** *"A four-class audio model learned 'other' above chance but lowered normal and COPD recall"* — does not mention the exact drop (`51.35%` Scratch, AND **`62.65%` = `-14.72%` drop even for the `29.5M` `Audio DASS` Teacher across `249` patients**!).
- **Exact Fix:** Add the **5-fold Same-Teacher `KD Mamba` vs `KD Transformer v2`** numbers (`0.6570` vs `0.6358` F1) and the **4-Class Teacher (`62.65%`) + Scratch (`51.35%`)** numbers to Table 19.

---

### 5. [MEDIUM] Section 9 (`Table 20: Requirements Traceability Matrix`) — `C12` (Furqan's Trained Audio Pipeline) Missing From 4 Requirements It Actually Satisfies!
- **Where Found:** `SDS_v1.4.docx`, Section 9, Table 20.
- **What It Says:** Column `C12` (`Furqan's trained audio pipeline`) has `x` ONLY on `FR-02, FR-08, FR-23, NFR-01, NFR-03, NFR-04` — leaving **`FR-15` (2-bit export & reload check), `FR-21` (selective prediction / referral gate), `NFR-02` (CPU latency `< 500 ms`), and `NFR-06` (`ECE = 0.0466 <= 0.10`)** blank for `C12`!
- **Exact Fix:** Mark `x` in column `C12` for **`FR-15`**, **`FR-21`**, **`NFR-02`**, and **`NFR-06`** so Furqan's verified deliverables are properly credited in the traceability matrix!

---

## Part 2: Findings in `Ternary_Diagnostic_SRS_and_Literature_Review_v1.4.docx`

### 6. [MEDIUM] Section 4.2.3 (`FR-02` & `FR-03`) — Still States Old `16 kHz` & `50% Overlap` & `2-Window Cap` as Primary Spec
- **Where Found:** `SRS_v1.4.docx`, Section 4.2.3 (`FR-02`, `FR-03`) and Section 5.1 (`Table 6`, `NFR-02`).
- **What It Says:**
  - `FR-02`: *"convert a WAV recording... to mono 16 kHz (integration package; the trained audio branch uses 4 kHz, TBD-7)... 50% overlap; a shorter recording shall be repeated to fill one window."*
  - `FR-03`: *"at most N evenly spaced windows (N = 2)"* — even though `TC-P05` already proved Furqan's `4 kHz` Log-Mel model analyzes **all 4 chunks of a 20s recording in `286 ms`** (total patient `389 ms < 500 ms`) with **no window cap needed** and **zero-padding (never looping/repeating)**!
- **Exact Fix:** Add a clear note in `FR-02` and `FR-03` that **looping/repeating short clips and the 2-window cap apply ONLY to the legacy `16 kHz` SincNet reference encoder (`C2`)**, whereas the trained `4 kHz` branch (`C12`) uses **zero-padding with validity masks and processes all non-overlapping 5s chunks in `286 ms`**.

---

### 7. [MEDIUM] Section 7.7 (`Table 14: Existing Work and Research Gap`) & Appendix C (`Change Log`) — Minor Audio Polish
- **Where Found:**
  - `SRS_v1.4.docx`, Section 7.7, Table 14: Lists `OPERA` as *"Large; respiratory data only"* — worth adding our verified empirical finding: **OPERA-CE (`4.0M`, `15.32 MB`) dropped to `0.470` Macro-F1 on our `190` multi-hospital patients due to `BatchNorm` drift**.
  - `SRS_v1.4.docx`, Appendix C (`2026-12-13` row): Mentions only 4-class Scratch (`45.6%` `Other` recall) — add that **even the `29.5M` 4-Class `Audio DASS` Teacher dropped `-14.72%` (`77.37% → 62.65%`, `249` pts)**!
  - `SRS_v1.4.docx`, Section 5.1 (`Table 6`, `NFR-06`): Says *"Expected calibration error of each branch after temperature scaling... audio 1.58-bit student 0.047"* — add the parenthetical **`(raw softmax T=1.0; temp scaling was 0.0565 so raw softmax was kept)`** so no examiner thinks `0.047` was after temperature scaling!
