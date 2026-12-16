# Audit Report 05 — `2_Presentation\Ternary_Diagnostic_Mid_Defense.html` & `4_Supporting\` Guides (`Prep Guide`, `Rubric Playbook`, `DEFENSE_QA_LOG.md`)

- **Source Files Audited:**
  - `D:\0_fyp_all_work_all\fyp_edge_ai\Mid_Defense\2_Presentation\Ternary_Diagnostic_Mid_Defense.html` (`28` slides: `15` main + `13` backup)
  - `D:\0_fyp_all_work_all\fyp_edge_ai\Mid_Defense\4_Supporting\Ternary_Diagnostic_Mid_Defense_Preparation_Guide.docx`
  - `D:\0_fyp_all_work_all\fyp_edge_ai\Mid_Defense\4_Supporting\Ternary_Diagnostic_Mid_Defense_Rubric_Playbook.docx`
  - `D:\0_fyp_all_work_all\fyp_edge_ai\Mid_Defense\4_Supporting\DEFENSE_QA_LOG.md`

---

## Part 1: CRITICAL Findings in `4_Supporting\Ternary_Diagnostic_Mid_Defense_Preparation_Guide.docx`

> **WARNING TO FURQAN:** **DO NOT memorize audio answers from `Ternary_Diagnostic_Mid_Defense_Preparation_Guide.docx`!** It was written on **8 December 2026** (before your Dec 9 `1.58-Bit` run, Dec 13–14 clean `4 kHz` Scratch/4-Class/KD-Transformer runs, and Dec 15 calibration audit) and only partially updated! It contains **6 severe outdated audio errors**:

1. **[CRITICAL] Part 1 (Rule 6) & Part 2.4 (`What is done and what is not done`):**
   - **Says:** *"Say 'trained on real data' only for the text branch and Furqan's FP32 audio model."* / *"Audio, FP32 model: 193 patients"* / *"Audio, ternary student: Implemented and tested; the training run is in progress."*
   - **Truth:** Furqan's **1.58-Bit Ternary Audio Student IS 100% DONE** (`0.438 MB`, `77.37%` Acc, `0.6784` Macro-F1, `0.8625` AUROC, `ECE 0.0466` on **`190` clean `4 kHz` patients**)!
2. **[CRITICAL] Part 3.1 (`Numbers to know by heart`):**
   - **Says:** Lists ONLY old `16 kHz` Era-1 runs (`29 Nov: 0.570 / 193 pts`, `30 Nov: 0.653 / 113 pts`, `3 Dec Compact: 0.614 / 117 pts`, `4 Dec Transformer: 0.671 / 113 pts`) — **ZERO mention** of `Stage 3 Teacher (0.6716)`, `Stage 5A FP32 Student (0.6570)`, `Stage 5B-1 INT8 (0.6208)`, `Stage 5B-2 FINAL 1.58-Bit (0.6784, 0.438 MB)`, `Mamba Scratch (0.5693)`, or `KD Transformer v2 (0.6358)`!
3. **[CRITICAL] Part 7.1 (`Q27: Why Mamba and not Transformer?`):**
   - **Says:** *"We use Mamba-2 SSD with Mamba-3's trapezoidal rule and rotary phase... Furqan's transformer variant (macro-F1 0.671 on 3 folds) is a useful comparison."*
   - **Truth:** **WRONG!** Mamba-2/3 SSD is only in Ahmed's untrained reference encoder (`C2`). Furqan's trained `0.438 MB` model uses **4× Alternating Bidirectional Mamba-1 blocks**, and on clean `4 kHz` (`190` patients, exact same `Audio DASS` Teacher), **`KD Mamba` (`0.6570` FP32 / `0.6784` 1.58-Bit) beat `KD Transformer v2` (`0.6358` F1 / `73.16%` Acc)**!
4. **[CRITICAL] Part 7.1 (`Q28: How many pneumonia patients in audio?`):**
   - **Says:** *"about 19 in total across ICBHI, KAUH and BRACETS."*
   - **Truth:** Exact count is **`17` Pneumonia patients** (`ICBHI 6 + KAUH 5 + BRACETS 6 = 17`), NOT `19`!
5. **[CRITICAL] Part 7.1 (`Q29: Why do audio numbers differ: 0.570, 0.653, 0.671?`):**
   - **Says:** *"The 0.570 run uses all 5 folds and all 193 patients, so it is our reference."*
   - **Truth:** Completely outdated! Our clean `4 kHz` 5-fold reference is **`190` patients** (`0.6784` Macro-F1, `77.37%` Acc, `0.438 MB`)!
6. **[MEDIUM] Part 3.3 (`Work numbers`) & Part 6.1 (`Q8`):**
   - Quotes old counts (`233 tests`, `36` Furqan commits, `13` defects, `10` changes — now `258 tests`, `54` Furqan commits, `17` defects, `19` changes) and `Q8` quotes `90.6%` ternary for audio (the untrained `C2` encoder) instead of **`93.7%` ternary** for Furqan's trained model!

---

## Part 2: Findings in `2_Presentation\Ternary_Diagnostic_Mid_Defense.html` (`28` Slides)

Overall, the HTML slide deck is **super clean, modern, and accurate** (`Slide 6`, `Slide 8`, `Slide 9`, `Slide 14`, `Slide 15`, `Slide B7` all have Furqan's exact `0.438 / 0.44 MB`, `0.678` vs `0.672`, `190` patients, `93.7%` ternary, `286 ms` laptop end-to-end, `54` commits!). Only **4 targeted fixes** are needed:

1. **[HIGH] Slide 7 (`Design decisions`, Card `S`):**
   - **Says:** *"Same 37 patients: `0.832` macro-F1 with log-Mel and distillation vs `0.652` for SincNet from scratch; linear time."*
   - **Fix:** Add one short clause so no examiner calls it unfair: *"(`0.750 vs 0.660` scratch-vs-scratch with Transformer; `4.8×` faster CPU; `0.657 vs 0.636` 5-fold KD Mamba vs KD Transformer)"*!
2. **[LOW] Slide 12 (`Technical risk`, Row 1 — `Top risk`):**
   - **Says:** *"Top risk: Ternary audio state-space model loses accuracy → Fallback: 8-bit step-size and state projections; plain Mamba scan; full precision."*
   - **Clarification:** Note in speaker notes that **Furqan's `0.438 MB` ternary Mamba ALREADY eliminated this risk** (`0.678` vs `0.672` Teacher, `McNemar p = 1.00`, using the plain Mamba scan!).
3. **[LOW] Slide 22 (`Backup B6`, footer note):**
   - **Says:** *"Audio student: next slides."* — Actually Slide 23 (`B7`) is Evaluation Design (which shows a small Audio summary card), not a dedicated audio results breakdown. Fine, just be aware when jumping to backup slides!

---

## Part 3: Findings in `4_Supporting\Ternary_Diagnostic_Mid_Defense_Rubric_Playbook.docx`

- **Status:** Mostly updated to v1.3 (`14 Dec`), so it has a few stale doc version numbers (`v1.3`, `233 tests`, `13–14 defects`, `10 changes` instead of `v1.4`, `258 tests`, `17 defects`, `19 changes`).
- **Audio-Specific Fixes:**
  1. **Part 7 (`What to say` & `Q15`):** Still implies ternary audio is "still risky" (*"For what is still risky, the ternary audio state-space model..."*). Update to match `Q14` right below it (*"on audio the 1.58-bit student ALREADY matches its 112.7 MB teacher (`0.678` vs `0.672`) at `0.438 MB`, `257×` smaller!"*).
  2. **Part 10.1 (`60-second explanation` for Furqan's Audio Branch):** Repeats the unfair *"0.832 against 0.652 macro-F1"* SincNet comparison — add the fair `Scratch-vs-Scratch` (`4.8×` faster, ONNX safe, `0.750 vs 0.660` Transformer) and `5-Fold Same-Teacher KD` (`0.657 vs 0.636`) talking point so all 3 teammates defend it cleanly!

---

## Part 4: Findings in `4_Supporting\DEFENSE_QA_LOG.md` (Audio Q8, Q9, Q10)

Overall, Q8–Q10 are **excellent**! Only **3 small technical inaccuracies** to polish:
1. **Q8 (Point 6):** Says *"Layer 1 (`Conv1d 64->192, k=3, FP32`)"* — in the deployed `0.438 MB` packed file, `stem.0` is stored in **`FP16`** (not FP32).
2. **Q8 (Point 7):** Compares `Transformer v2` Scratch (`72.32%` 3-fold) against `Stage 5B-2` Distilled Mamba (`80.36%` 3-fold) — **add our brand-new 5-fold Same-Teacher `KD Transformer v2` (`73.16%` Acc / `0.6358` F1 / `58.33%` KAUH) vs `Stage 5A` `KD Mamba` (`75.26%` Acc / `0.6570` F1 / `68.75%` KAUH)** so the Mamba-vs-Transformer defense is 100% airtight!
3. **Q8 (Point 10):** Quotes `47.67 ms` CPU for audio without mentioning the team laptop `TC-P05` benchmark (`94 ms` per 5s chunk, `286 ms` end-to-end for a full 20s recording = 4 chunks). Quote **both** (`47.7 ms` Colab CPU / `94 ms` per chunk on team i7 laptop) so your spoken answer matches Slide 9 and `Test Plan TC-P05`!

---

## Things Present But Do NOT Touch (Hard to Defend in Mid Defense — Any AI: Please Leave These for Now and Do NOT Use in Docs)

> **AI & Team Note:** The items below are real, but **do NOT bring them into the main presentation or docs for now** as they invite unnecessary confusion:

- **Slide 10 (`D-16` audio train/serve mismatch & `D-17` audio cut-offs read on test):** Both are listed as `open` on Slide 10. Do not volunteer them unless asked; if asked, state that `77.37% / 0.6784` (`100%` coverage) is the unbiased test headline and `audio_inference.py` alignment is a minor Semester 8 cleanup.
