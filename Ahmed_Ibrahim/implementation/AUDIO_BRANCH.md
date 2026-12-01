# Audio branch (Furqan's part) on the ternary pipeline

Research and decisions: `../research/AUDIO_AND_PIPELINE_RESEARCH.md`. Current status: `../PROJECT_STATUS.md`.

## Two code bases, kept apart on purpose
* Furqan's pipeline (`Furqan_Basra/project_fyp/audio_pipeline/code`): FP32, three classes, official `mamba3_ssm` library with MIMO.
  It produces the preprocessed 5 s chunks (`data_processed_combined`: `metadata.csv` and `train/`, `validation/`, `test/`).
* This pipeline: ternary SincNet + 1D CNN + bidirectional state-space blocks in plain PyTorch (no MIMO), four classes, and the
  patient-level evaluation. It reads Furqan's chunks through `data/audio_chunks.py`, which also **converts his class order**
  (0 healthy, 1 COPD, 2 pneumonia, 3 other) **to the project's** (0 normal, 1 pneumonia, 2 COPD, 3 other).
The two networks are different, so an FP32 head-to-head on the same folds is needed before comparing his numbers with ours.

## What was added
| Item | Where | Why |
|---|---|---|
| Chunk adapter, label conversion, dataset-prefixed patient ids | `data/audio_chunks.py`, `paths.audio_chunks_csv/dir` | use the curated multi-dataset chunks; never swap pneumonia and COPD |
| Common band (`audio.bandpass_low_hz/high_hz`) | `preprocessing/audio.py` | datasets differ in bandwidth; a raw-waveform model can use that to recognise the dataset |
| Patient-balanced sampler | `data/samplers.py` | one patient with 112 windows must not outweigh several with 5 |
| Dataset-adversarial head (`audio.adversarial_source_weight`) | `losses/adversarial.py`, `models/unimodal.py` | optional mitigation of the device confound; stripped at export |
| INT8 step-size, B and C projections (`audio.dt_bc_precision`) | `models/audio/ssm.py` | recurrence-steering projections are the fragile part of low-bit SSMs; costs about 37 KB |
| Window cap (`audio.max_windows`) | `export/runtime.py` | latency must not grow with recording length |
| Patient-level cross-validation and leave-one-dataset-out | `data/cv_splits.py`, `pipelines/audio_cv.py`, `tools/audio_cv.py` | one 24-patient test set carries almost no information |
| Exact intervals, pooled patient report, dataset probe | `evaluation/intervals.py`, `cv.py`, `probe.py` | report 4 of 5 patients as 0.80 (95 % CI 0.28 to 0.99), not as a bare 0.80 |
| Product-of-experts fusion baseline | `baselines/fusion.py`, system evaluation | the learned fusion must beat a parameter-free rule that assumes the same independence as the pseudo-sets |
| Tests | `tests/test_audio_branch.py` | 14 tests incl. a full 2-fold cross-validation on synthetic chunks |

## Run (Colab)
`colab/audio_branch.ipynb`: upload the code zip and `data_processed_combined.zip`, run the sanity tests, then `tools/audio_cv.py` in
k-fold mode (first with `--only-folds 1`), leave-one-dataset-out mode, and the ablations. For final numbers use `--repeats 3`, as the
leakage-free benchmark paper does (15 test folds).

## How to read the output
* Macro-F1 with a bootstrap interval, and per-class recall with its patient count and exact interval. A difference between two
  settings that lies inside the intervals is not a difference.
* Dataset probe: balanced accuracy far above chance means the embedding carries the dataset.
* Leave-one-dataset-out: a collapse here, together with a good k-fold result, means the model used the dataset.
* Pneumonia: about 19 patients exist in the three datasets together; expect a very wide interval whatever the model does.

## Limits
* Nothing has been trained with this pipeline yet; all tests use synthetic audio.
* The chunk path cannot produce the official ICBHI 60/40 cycle score (it needs the raw ICBHI files and cycle annotations). For a
  number comparable with the literature, run the raw-ICBHI path (`paths.icbhi_root`) separately and report both.
* The chunk metadata's own train/validation/test split is used only when no fold file exists; cross-validation overrides it.
