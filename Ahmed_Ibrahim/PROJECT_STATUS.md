# Ternary-Diagnostic: current status (single source of truth)

Updated: 2026-12-13. If another document disagrees with this one, this one is newer. Every number here has its source named;
"unmeasured" means nothing has been run for it yet.

## 1. What exists and what has been measured

| Part | Code | Trained / measured | Where |
|---|---|---|---|
| Text branch (NHAMCS triage, ternary student distilled from Bio_ClinicalBERT) | done, tested | **Yes.** Old (leaky) cohort: student macro-F1 0.498, teacher 0.489 (`runs_sweep/`). **Clean cohort (headline, reproduced 13 Dec, files in `runs_clean_2026_12_13/`): teacher 0.458, ternary student 0.447 (accuracy 50.9 %, AUROC 0.761, ECE 0.051, pneumonia 58/128 = 45.3 %); INT8 teacher 0.439; trees 0.448; answering the 52 % most confident visits: accuracy 63.9 %, macro-F1 0.535.** Pneumonia drop vs teacher 7.0 points (target 3, not met) | `implementation/`, `runs_sweep/`, `runs_from_colab/` |
| Radiograph branch, engine version (`implementation/`) | done, tested on synthetic data | **No.** Weight loading verified against real DeiT-Tiny (cosine 1.00000 for 8 blocks) | `implementation/IMAGE_BRANCH.md`, `colab/image_branch.ipynb` |
| Audio branch, ternary pipeline | done, tested on synthetic data | **No.** Needs Colab and Furqan's chunks | `implementation/AUDIO_BRANCH.md`, `colab/audio_branch.ipynb` |
| Audio branch, Furqan's FP32 model | his own code | **Yes**, FP32, 3 classes, patient-level cross-validation: 5 folds, 193 patients, macro-F1 0.570, accuracy 74.6 %, AUROC 0.834 (29 Nov); 5 folds, 113 patients, macro-F1 0.653 (30 Nov). Later variants: compact v2 (3 Dec, 3 folds, 117 patients, 0.614) and transformer v1 (3 folds, 113 patients, 0.671). Different network from the ternary one | `Furqan_Basra/project_fyp/audio_pipeline/code/audio/output_of_runnings/` |
| Radiograph branch, Hassaan's pipeline (`Malik_Hassaan/image_pipeline`) | his own code | **First model (12 Dec), from scratch, 3 classes. 16 Dec (branch `image-pipeline`, commit 3c9da40): ChestX-ray14 pre-training, FP32 4-class teacher 0.464, distilled ternary student 0.482 macro-F1 (26,650 test images, one seed), packed 1.25 MB.** Pneumonia still works mainly on Kermany children (97.7 %) and only 6/285 on adults: dataset shortcut D-11 open. Trained student pushed 17 Dec and copied with his 16 Dec code to `Malik_Hassaan/image_pipeline` (`trained/student_s0_best.pt`); it runs in the engine unchanged through `export/members.py` (`--members`, TC-S06 re-run 17 Dec with the three trained models) | `Malik_Hassaan/image_pipeline/results/` |
| Audio branch, Furqan's 1.58-bit model | his own code, 3 classes | **Yes (9 Dec).** 5 folds, 190 patients: ternary macro-F1 0.678 (95 % CI 0.601-0.749), level with FP32 student 0.657 and teacher 0.672 (McNemar p 0.39 / 1.00); 0.438 MB, 47.7 ms CPU. Trained 0.438 MB checkpoint committed by Furqan (16 Dec) and run in the engine unchanged through `export/members.py` (`--members`, TC-S06). Open: D-16, D-17, D-18 (answers some non-lung sounds, e.g. pink noise as COPD 0.98) | `Furqan_Basra/project_fyp/` |
| Fusion, reliability heads, calibration, app, export, latency | done, tested on synthetic data | **No** real-data result | `implementation/` |
| Tests | 272 pass locally (73.4 s on 17 Dec, `g2_documents/build/junit_2026-12-17.xml`; earlier runs 4, 13, 15 and 16 Dec kept) | n/a | `implementation/tests/` |

## 2. Datasets (sizes)

| Dataset | Size | Use | Note |
|---|---|---|---|
| NHAMCS ED 2016-2022 (US CDC) | 18,274 visits (14,127 after the cohort policy) | text | adult, US; survey weights ignored |
| Kermany paediatric chest X-ray | 5,856 images (1,583 normal, 4,273 pneumonia), about 2.4 GB | image | children |
| NIH ChestX-ray14 | 112,120 images, 30,805 patients, about 42 GB, 12 archives | image (pre-training and 4-class) | adults; labels mined from reports |
| ICBHI 2017 | 920 recordings, 126 patients: COPD 64, healthy 26, URTI 14, bronchiectasis 7, pneumonia 6, bronchiolitis 6, LRTI 2, asthma 1 (counts verified in a 2026 paper) | audio | 122 of 126 patients used one device |
| KAUH | about 112 subjects; 5 pneumonia, 9 COPD in one reported table | audio | adults |
| BRACETS (Furqan's data) | about 6 infection patients (his logs, unverified here) | audio | |
| Pakistani data | none | none | no dataset found; a domain-shift risk for every modality |

## 3. Decisions that change what can be claimed

1. **Audio pneumonia cannot be proven.** About 19 patients exist in total (ICBHI 8, KAUH 5, BRACETS about 6). Report patient counts and exact
   intervals; treat the Table 3 "pneumonia sensitivity drop of at most 3 points" as exploratory for audio.
2. **Dataset identity is a confound**, documented in the literature and visible in run 9 (ICBHI healthy 0 of 4 correct). The audio
   protocol is patient-level cross-validation plus leave-one-dataset-out plus a dataset probe; one 24-patient split is not used for claims.
3. **Fusion results come from class-consistent pseudo-sets** (not real patients). A parameter-free product-of-experts baseline is reported
   beside the learned fusion; the learned fusion must beat it.
4. **Wording to fix in the proposal:** (a) the audio block is "Mamba-2 SSD with the trapezoidal rule and a learned rotary phase", not Mamba-3;
   (b) the radiograph teacher is initialised from ImageNet DeiT-Tiny and pre-trained on ChestX-ray14; (c) the radiograph branch has biases
   (about 30 KB) so the system is about 3.4 MB, not 3.37 MB; (d) text data is NHAMCS, 50 tokens (v2), not MIMIC-IV-ED with 32 tokens.
5. The radiograph encoder keeps biases although BitNet b1.58 2B4T removes all of them, because DeiT's pretrained biases are needed.

## 4. How to run (all training is on Colab)

| Branch | Notebook | Upload |
|---|---|---|
| Radiograph | `implementation/colab/image_branch.ipynb` | `Ahmed_Ibrahim/colab_image_code.zip`, `kaggle.json`, NIH `train_val_list.txt` and `test_list.txt` |
| Audio | `implementation/colab/audio_branch.ipynb` | the same code zip, plus `data_processed_combined` (zipped) from the audio pipeline |

Rebuild the code zip after any change: `python implementation/tools/make_colab_zip.py`.

## 5. Open items, by importance

1. Done: the code is committed on the `Ahmed-ibrahim` branch.
2. Run the audio cross-validation baseline, then leave-one-dataset-out; run the radiograph branch.
3. Save the clean-cohort text results from Colab into this folder and make them the text headline.
4. Done: the Mid Defense documents and deck (`g2_documents/`) are rebuilt from `g2_documents/build/spec.py`. Rebuild them after any new result.
5. Data requests for pneumonia audio (PERCH, Bangladesh, Malawi) are drafted; sending them is the only way to change section 3, point 1.
6. D-18: add a lung-sound check before the audio classifier (TC-S06 noise probe, `g2_documents/evidence/tc_s06/ood_probe.json`).
7. Open verification items are listed in `research/AUDIO_AND_PIPELINE_RESEARCH.md` (Quamba, Mamba-3 paper, OPERA tables, original ICBHI paper).

## 6. Which document to trust

| Document | Status |
|---|---|
| `PROJECT_STATUS.md` (this file), `../Mid_Defense/` (Mid Defense documents, deck, film, Literature-to-Design study; built by `g2_documents/build/`), `research/AUDIO_AND_PIPELINE_RESEARCH.md`, `implementation/IMAGE_BRANCH.md`, `implementation/AUDIO_BRANCH.md`, `implementation/README.md` | current |
| `fyp1/05_proposal_drafts/..._Final_v2.pdf` and `..._Ahmed_Furqan_Hassaan.docx` | the proposal; correct except for the wording items in section 3 |
| `AUDIT_2026-10-14.md` | still valid; its text-branch results have not been superseded |
| `FYP_MASTER_CONTEXT.md` | **outdated and contains unsupported claims**; see its banner |
| `text_research/` dossier (MIMIC, "87.8 % F1", GPU budget tables) | **contains projected numbers presented as published or measured**; see banners |
| older decks, scripts, v1 to v3 proposals | superseded |
