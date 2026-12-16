# Ternary-Diagnostic · Pipeline Explorer

An offline, interactive view of the whole system for the Mid Defense. Open `index.html` in Edge or Chrome
(double-click). Nothing is downloaded and nothing leaves the computer.

| Page | What it shows |
|---|---|
| ▶ Watch it end to end | A guided film (about 3½ minutes) of one patient through all components. Each step zooms into one component, animates what happens inside it, and hands its output to the next. Play/pause (space), step (← →), jump from the list on the left, full screen (F), pause after each step, optional read-aloud captions. Six patient cases, including conflicting evidence and missing inputs. Every frame is labelled real or simulated. |
| I · Pipeline | All 21 components of the three branches, fusion and report. Click a box for what it does, what is inside and the evidence (code, tests, status). Switch inputs off, change between plain and engineer view, animate the data flow. |
| II · Run a patient | One patient from inputs to report. The **triage record runs through the real trained ternary text student** in the browser. Lung-sound and X-ray preprocessing follows Furqan's and Hassaan's pipelines (4 kHz, non-overlapping 5-second chunks, 64-band log-mel; quality flags, CLAHE, square 224 px, ViT patches), plus the integration engine's quality measures; their branch outputs are **simulated and labelled**, because only the text student is exported to run in the browser (Furqan's trained audio model runs in the Python engine, TC-S06; Hassaan's X-ray checkpoint is not yet handed over). Fusion, conflict check and report follow `models/fusion/set_fusion.py`. |
| III · Inside 1.58-bit | Real weights of the trained student: latent to ternary, the share of −1/0/+1 in all 36 layers, 8-bit activations, 2-bit packing, the size of each branch and the count of additions in a forward pass. |
| IV · Results | Text: teacher against student, confusion matrix, training curves, sweep. Audio: confusion matrix, ROC curves, folds and source datasets recomputed from the out-of-fold predictions of Furqan's final 1.58-bit student (9 Dec, 190 patients). Latency and size against the limits. |
| V · Engineering evidence | Tests by module (258), defects and how they were closed, changes since the Proposal Defense. |

Deep links for the defense: `index.html?case=0&play=1#tour` (starts the film), `index.html?case=3#tour` (film of the conflict case), `index.html#run`, `index.html?case=3&autorun=1#run` (conflicting evidence),
`index.html?node=t_enc` (opens one component).

## Rebuilding the data

```
python tools/build_data.py     # reads the result files, exports the trained text student
node tools/verify_model.js     # browser model against PyTorch: tokens, teacher text, quality, probabilities
```

`build_data.py` reads `Ahmed_Ibrahim/runs_clean_2026_12_13/` (clean cohort), the audio pipeline's `output_of_runnings/`, the JUnit report and
`g2_documents/build/spec.py`. The clean-cohort text figures (0.458 / 0.447) were reproduced on 13 December 2026; the report
files are in `Ahmed_Ibrahim/runs_clean_2026_12_13/` (the checkpoints are git-ignored).

The sounds and radiographs on the Run page are generated in the browser for illustration; you can also load your own
WAV or image file. Fonts: Instrument Serif and Manrope (SIL Open Font License).
