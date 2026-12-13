# Read this before quoting this run

This folder is the **Option 4 dual-window STFT (16 ms + 128 ms) + Mamba, distilled from the Teacher, fold 1 only**
ablation (11 Dec). The report text was printed by the Stage 5A template, so some labels are wrong:

| The report says | What it really is |
|---|---|
| "STAGE 5A ... FP32 COMPACT STUDENT MAMBA" (and the folder name `stage5a_..._5fold_...` in `code/audio/output_of_runnings/`) | The **Option 4** front end, not the Log-Mel Stage 5A student |
| "SECTION A: POOLED ARGMAX RESULTS (ALL 190 UNSEEN PATIENTS)" | **Fold 1 only: 37 patients** (31/37 correct) |
| "Teacher 77.37 % -> Student 83.78 % (+6.41 %)", "Macro-F1 +14.26 %", "Pneu Sens +52.9 %" | Compares **one fold (37 patients)** with the Teacher's **5-fold pooled (190 patients)** result. Not a valid comparison. On the same fold the Teacher scored macro-F1 0.7018 (see the per-fold line) |
| "Pneu Sens 100 %" | **3 of 3** pneumonia patients |

Valid comparison: fold 1, the same 37 patients as every other fold-1 run (checked against the patient ledger):
Option 4 + KD macro-F1 **0.8142** (31/37) vs. Log-Mel Stage 5A + KD **0.8322** (32/37), a difference of **one patient**.
Conclusion supported by the data: the two front ends are comparable on this fold; Log-Mel was kept because it is
simpler and faster on CPU.
