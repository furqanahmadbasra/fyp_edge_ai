# Ternary-Diagnostic: implementation

Implementation of the FYP design "Ternary-Diagnostic: 1.58-bit Multimodal Edge Intelligence for Rural
Healthcare" (NUST SEECS). Three encoders with ternary weights {-1, 0, +1} and 8-bit activations:

- lung sounds: SincNet, a ternary 1D CNN and bidirectional state-space blocks (Mamba-2 SSD with Mamba-3's trapezoidal rule and a learned rotary phase; no MIMO)
- chest radiographs: a ternary ViT
- triage records: a clinical tokenizer (32 tokens `v1`, 50 tokens `v2`) and a ternary transformer distilled from Bio_ClinicalBERT

The encoders feed a shared space and availability-aware fusion that works with any subset of the three inputs.

## Status

- All modules of the design are implemented and tested on synthetic data.
- **Trained so far with this code: the text branch only** (NHAMCS, on Colab). Furqan's separate FP32 audio network has
  patient-level cross-validation results (see `../PROJECT_STATUS.md`). The ternary radiograph and audio branches and the fusion
  are implemented and tested on synthetic data; their training runs on Colab (`colab/image_branch.ipynb`, `colab/audio_branch.ipynb`).
- Current status, datasets and open issues: `../PROJECT_STATUS.md`. Branch guides: `IMAGE_BRANCH.md`, `AUDIO_BRANCH.md`.
  Research behind the decisions: `../research/AUDIO_AND_PIPELINE_RESEARCH.md`.
- The test suite runs every phase end to end on tiny synthetic datasets. A small stand-in replaces
  Bio_ClinicalBERT in the tests, so the tests work offline.

| Measured with the default configuration (random weights)   | Value |
|---|---|
| Parameters                                                 | 9.93 M |
| Deployed size (estimated / package on disk)                | 3.37 MB / 3.53 MB |
| Same model in FP32                                         | 39.74 MB (11.8x larger) |
| Ternary share of encoder weights                           | 96 % |
| CPU latency, one patient with all three inputs (6 threads) | 359 ms median, 535 ms p95 |

Latency is from the integer (frozen) path in plain PyTorch with no bitnet.cpp kernels, measured over
30 runs with `python -m ternary_diagnostic benchmark`.

## Setup

```bash
pip install -r requirements.txt          # torch, numpy, scipy, pandas, pillow, pyyaml + optional extras
python -m pytest                         # 227 tests, about 1 to 2 minutes on a CPU
python -m ternary_diagnostic size        # parameter and storage table (no data needed)
```

Run every command from this folder (`implementation/`). No installation of the package itself is needed.
Optional libraries are imported only where they are used:

| Library | Needed for |
|---|---|
| `transformers` | text teacher (phases 1–2) |
| `torchvision` | CNN and spectrogram baselines |
| `xgboost` or `scikit-learn` | tabular baseline |
| `gradio` | demonstration app |
| `soundfile`, `opencv` | better WAV reading and CLAHE; fallbacks exist |

## Data

Set the paths in a copy of `configs/default.yaml` (or pass `--set paths.icbhi_root=...`).

| Dataset | Expected layout |
|---|---|
| ICBHI 2017 | `*.wav` + `*.txt` cycle annotations, `ICBHI_Challenge_diagnosis.txt`, `ICBHI_challenge_train_test.txt` |
| KAUH | `*.wav` named like `BP1_Asthma,I E W,P L L,70,M.wav` (diagnosis read from the name) |
| ChestX-ray14 | `images*/`, `Data_Entry_2017.csv`, `train_val_list.txt`, `test_list.txt` |
| Paediatric CXR | `<train/test/val>/<NORMAL/PNEUMONIA>/*.jpeg` |
| MIMIC-IV-ED | `ed/edstays`, `triage`, `diagnosis` (`.csv` or `.csv.gz`); optional `hosp/patients` for age |
| **NHAMCS ED** (open alternative to MIMIC) | Folder with `edYYYY.zip` from the CDC; set `paths.nhamcs_root`. Column positions per year are in `ternary_diagnostic/data/nhamcs_layout.json`, read from the official codebooks by `tools/extract_nhamcs_layout.py`. Reason-for-visit codes map to complaint tokens; disease-type reasons are never used as input. Splits group visits by emergency department and year, because NHAMCS cannot link patients. |

| Audio chunks (preprocessed 5 s chunks of ICBHI, KAUH, BRACETS) | `metadata.csv` and `train/`, `validation/`, `test/` folders; set `paths.audio_chunks_csv` and `paths.audio_chunks_dir`. Class order is converted to the project's (see `AUDIO_BRANCH.md`). |

Any subset of modalities can be configured; the pipeline uses the ones whose paths are set.
Patient-level splits are written once to `runs/<name>/splits/*.json` and reused by every phase and
baseline:

- ICBHI and ChestX-ray14 keep their official test sets.
- KAUH, the paediatric set and MIMIC-IV-ED are split 70/15/15 by patient, stratified by label.

## Training workflow (Figure 2)

```bash
python -m ternary_diagnostic train --config configs/my_paths.yaml                 # all phases
python -m ternary_diagnostic train --config configs/my_paths.yaml --phase teachers --modality audio
python -m ternary_diagnostic train --config configs/smoke.yaml                    # tiny model, quick check
```

| Phase | Module | What it does | Output |
|---|---|---|---|
| pretrain | `pipelines/pretrain.py` | Radiograph teacher only: FP32 encoder pre-trained on ChestX-ray14's 14 findings (`image.pretrain_epochs > 0`) | `checkpoints/teachers/image_pretrain.pt` |
| teachers | `pipelines/teachers.py` | FP32 audio/image networks; fine-tuned Bio_ClinicalBERT | `checkpoints/teachers/*.pt` |
| students | `pipelines/students.py` | Init from teacher, FP warm-up, then ternary QAT with KD (+ layer matching for text) | `checkpoints/students/*.pt` |
| alignment | `pipelines/alignment.py` | Alternating single-modality batches; projectors, shared adapter, prototypes, VICReg | `system/aligned.pt` |
| calibration | `pipelines/calibration.py` | Per-modality temperature (LBFGS) and reliability heads on validation data | `system/calibrated.pt` |
| fusion | `pipelines/fusion.py` | Shared classifier on class-consistent pseudo-sets with modality dropout; β chosen on validation | `system/fused.pt` |
| finetune | `pipelines/fusion.py` | Short end-to-end QAT fine-tune, then recalibration | `system/final.pt` |
| evaluate | `pipelines/evaluation.py` | Branch metrics per dataset, ICBHI score, 7 input combinations, ECE, bootstrap CIs, size, latency, energy | `reports/evaluation_final.json` |
| export | `pipelines/export.py` | 2-bit packed package, reload check | `export/ternary_diagnostic.pt` |
| baselines | `pipelines/baselines.py` | INT8 PTQ, log-Mel ResNet-18, ResNet-18/DenseNet-121, XGBoost, zero-imputation concat | `reports/baselines.json` |

Ablations from Section 5.10 are configuration switches:

- `audio.ssm_variant=mamba` (original Mamba)
- `loss.feature_weight=0` (text student without layer matching)
- `fusion.modality_dropout=0`
- `quant.enabled=false` (FP32)

The log-Mel comparison is the `logmel` baseline.


## Improving the text branch (all steps use validation scores only)

- **More training data.** NHAMCS 2016-2017 add 5,085 visits. They are *training-only* (`text.extra_train_years`):
  validation and test are split from 2018-2022 exactly as before, so scores stay comparable. The meaning of
  every reason-for-visit code in those years was checked from the data (`scratch/verify_rfv_2016_17.py`); the
  "confusion" code (23 visits) could not be confirmed and is ignored in 2016-2017.
- **Scale-free layer matching.** `loss.layer_loss: relative` divides the layer error by the teacher state's
  size, so its weight is comparable with the label loss. In the first run the original `sum` form was about 40
  against 1.1 for the label loss. `sum` stays available for comparison.
- **Settings are chosen by validation macro-F1.** `python tools/text_sweep.py --cohort ... --out ...` trains
  teacher and student variants, `python -m ternary_diagnostic compare <run dirs>` ranks finished runs. The test
  set is never used to choose.
- **Tried and rejected** (measured on the same split): class-threshold tuning (-0.3 points), chronic-condition
  flags (they mirror the visit diagnosis, a form of label leakage), larger models, finer vital-sign bands.
  Triage level, pain score and ambulance arrival add about 1.5-2 points but are not part of the 32-token design
  and are not recorded at a rural clinic, so they are not used.

## Radiograph and audio branches (run on Colab)

```bash
python tools/make_colab_zip.py                      # code zip for Colab
python tools/image_report.py --config configs/image_colab.yaml ...   # after pretrain, teachers, students
python tools/audio_cv.py --config configs/audio_colab.yaml ... --mode kfold   # patient-level cross-validation
python tools/audio_cv.py --config configs/audio_colab.yaml ... --mode loso    # leave one dataset out
```

Both branches use patient-level evaluation with intervals; see `IMAGE_BRANCH.md` and `AUDIO_BRANCH.md`.

## Using a trained model

```bash
python -m ternary_diagnostic diagnose --package runs/default/export/ternary_diagnostic.pt \
    --audio patient.wav --image cxr.png --age 67 --sex male --resp-rate 26 --spo2 91 --temperature 38.4 \
    --complaint "cough, fever, SOB"
python -m ternary_diagnostic app --package runs/default/export/ternary_diagnostic.pt   # local browser UI
```

Any input may be left out. The result contains:

- class probabilities and confidence
- each branch's own prediction
- the fusion weights
- a conflict warning

## Code layout

```
ternary_diagnostic/
  config.py, constants.py       typed configuration (YAML/JSON + --set overrides), class names
  quantization/                 absmean ternary + absmax INT8 (STE), BitLinear/BitConv1d, 2-bit packing,
                                precision-aware size accounting
  models/
    audio/                      SincConv1d, ternary residual CNN, SSD scan (Mamba-2/3), Mamba-1 scan, encoder
    image/                      ternary ViT
    text/                       clinical tokenizer, ternary text encoder, Bio_ClinicalBERT teacher
    fusion/                     projectors, shared adapter, prototypes, reliability heads,
                                temperature scaling, availability-aware set fusion, conflict detection
    unimodal.py, system.py      one branch; the complete TernaryDiagnostic model
  preprocessing/                waveform and radiograph processing, augmentation, quality features
  data/                         label ontology, patient-level splits, datasets, pseudo-sets, collation
  losses/                       classification, distillation, alignment, fusion
  training/                     generic Trainer, quantization warm-up, early stopping, optimiser
  pipelines/                    one module per phase (see table above)
  evaluation/                   metrics (NumPy), bootstrap, input subsets, latency and energy
  baselines/                    Table 2 baselines
  export/                       package format and offline DiagnosisEngine
  app/                          Gradio interface
  cli.py                        python -m ternary_diagnostic <command>
configs/default.yaml            full configuration; configs/smoke.yaml tiny model
tests/                          unit tests and an end-to-end pipeline test on synthetic data
```

## Implementation notes and differences from the proposal text

- **Mamba-3-style block.** This is not the full Mamba-3 (no MIMO, short convolution kept, rotation is a learned phase scaled by the
  step size). Implemented in plain PyTorch as a chunked SSD scan with two of Mamba-3's changes:
  - the exponential-trapezoidal discretisation;
  - rotary (complex-valued) states.

  The MIMO variant is not implemented. Tests check the chunked scan against a step-by-step recurrence.
  The original Mamba scan is available as `ssm_variant=mamba`.
- **Model size.** The proposal's Table 9 (3.51 MB, audio 0.88 MB) was computed for a Mamba-1-style
  block. The SSD-based Mamba-3 block has fewer parameters: audio encoder 0.70 MB, total 3.37 MB
  (3.53 MB on disk). Both are under the 4 MB target and more than ten times smaller than FP32.
- **Integer path.** Frozen ternary layers compute exact integer sums (stored in FP32) and rescale once.
  This is numerically the same as the bitnet.cpp formulation, but uses standard PyTorch kernels.
- **Reliability heads.** Trained on validation data, as the design specifies. Phase 5 trains the shared
  classifier on training pseudo-sets and keeps the reliability heads fixed, because branch predictions on
  the training split are over-confident.
- **Label ontology.** Implemented as in Table 7:
  - KAUH recordings that mention heart failure are excluded;
  - multi-label ChestX-ray14 images take the highest-priority class (pneumonia > COPD > other);
  - images with findings outside the ontology are excluded.
- **Audio cycle head.** Mixed (mixup) batches skip the crackle/wheeze term, because cycle labels are not
  mixed.
- **Text branch: no diagnosis leakage.** MIMIC chief complaints sometimes name the diagnosis ("PNA",
  "COPD exacerbation"). Diagnosis words are removed (`sanitize_complaint`) before tokenisation *and*
  before the teacher reads the text, so neither model can read the label, and the input matches a rural
  checklist, which records symptoms.
- **Text branch: missing-field augmentation.** During training each vital sign, age and sex is hidden
  with probability `text.field_dropout` (0.15), as when a device is unavailable. Teacher and student
  always see the same reduced record.
- **Text cohort report.** Building the cohort writes `reports/text_cohort.json`: visits, patients, class
  counts, missing rate per field, share of complaints that named a diagnosis, and tokens per record.
  `python -m ternary_diagnostic cohort ...` prints the same summary.
- **Pseudo-sets.** Weak supervision, not patient-paired data. Fused results must be reported with this
  caveat.
