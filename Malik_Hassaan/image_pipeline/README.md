# Image pipeline (chest X-ray branch)

Part of the Ternary Diagnostic project. This branch takes one chest X-ray and produces:
- `z_img`: a 256-number embedding, in the same space as the audio branch
- `probs`: probabilities for Healthy, COPD and Pneumonia
- `decision`: Healthy, COPD, Pneumonia or Others (Others = referred for review)
- `quality`: flags for images that are too small or blank

Class order is shared with the audio branch: `0 Healthy, 1 COPD, 2 Pneumonia, 3 Others`.
Note: the text branch and the shared engine (`Ahmed_Ibrahim/implementation`) use `0 normal, 1 pneumonia, 2 COPD,
3 other_respiratory`, so COPD and Pneumonia are swapped between the two orders. Reorder when outputs are combined.

## Structure

Each folder is one step of the pipeline, in order:

| Folder | File | Step |
|---|---|---|
| `step1_input/` | `input.py` | Read the image file as 8-bit greyscale |
| `step2_quality/` | `quality.py` | Flag too-small or blank images |
| `step3_preprocess/` | `preprocess.py` | CLAHE contrast, resize to 224x224, scale to [-1, 1] |
| `step4_encoder/` | `model.py` | Ternary ViT encoder (PyTorch) |
| `step5_decision/` | `decision.py` | Dump-rule decision |
| `step6_output/` | `output.py` | Result object for the fusion step |

Supporting code:
- `pipeline.py`: runs steps 1 to 6 on one image
- `data_prep/`: dataset label mappings and manifest builder (not used at inference)
- `train/`: dataset class, metrics and training loop
- `common.py`: class names and the embedding size, shared by all steps
- `configs/image_config.yaml`: all settings and thresholds
- `tests/`: one test file per module

## Setup

From the `image_pipeline` folder:

```bash
pip install numpy pandas scikit-learn opencv-python pyyaml
pip install torch        # only needed for steps 4, training and the pipeline
```

## Tests

Run one file at a time, or all together:

```bash
python -m unittest tests.test_step1_input -v
python -m unittest discover -s tests -t . -p "test_*.py" -v
```

Test files that need PyTorch (`test_step4_encoder`, `test_train`, `test_pipeline`) are skipped automatically when PyTorch is not installed.

## Data

Downloaded data is not stored in this repo. `.gitignore` excludes it.

| Dataset | Feeds | Notes |
|---|---|---|
| ChestX-ray14 (NIH) | COPD (Emphysema label), Pneumonia, Healthy (No Finding), Others | About 40 GB. Needs `Data_Entry_2017_v2020.csv` and all image archives, extracted into one folder. Official page: https://nihcc.app.box.com/v/ChestXray-NIHCC |
| Kermany (Mendeley) | Healthy (NORMAL), Pneumonia (PNEUMONIA) | Chest X-ray folders only. The OCT (retina) folders are skipped automatically. |
| TBX11K | Healthy (`healthy`), Others (`sick`, `tb`) | Folder names must match `TBX11K_FOLDER_MAP` in `data_prep/labels.py`. |

Build the manifest (one row per image, with patient-level train, val and test splits):

```bash
python data_prep/build_manifest.py \
  --chestxray14_csv /path/to/Data_Entry_2017_v2020.csv \
  --chestxray14_images /path/to/chestxray14/images \
  --kermany_root /path/to/kermany \
  --tbx11k_root /path/to/tbx11k \
  --out data/manifest.csv
```

Any dataset can be left out. The script prints the image count per dataset, split and class. Check these counts before training.

## Train

```bash
python train/train.py --manifest data/manifest.csv --epochs 10
```

Saves the best checkpoint (by validation macro-F1) to `checkpoints/image_best.pt`.

## Run on one image

```bash
python pipeline.py --checkpoint checkpoints/image_best.pt path/to/xray.png
```

Prints a JSON result with `z_img`, `probs`, `ood_score`, `decision`, `decision_name`, `reason` and `quality`. An image that fails the quality check is always sent to Others with reason `poor_quality`, never to Healthy.

## Decision rule

Set in `configs/image_config.yaml`:
- An image goes to **Others** if its out-of-distribution score is above the `ood` threshold (when set), or if its top probability is below that class's threshold.
- The config holds placeholders (Healthy 0.90, COPD 0.70, Pneumonia 0.70). `results/tuned_thresholds.json`, tuned
  on the validation split, overrides them in `train/evaluate.py` and `pipeline.py` (Healthy 0.35, COPD 0.65,
  Pneumonia 0.85). Open question: the design says Healthy needs the highest threshold, but tuning made it the lowest.

## Status

| Part | State |
|---|---|
| Steps 1, 2, 3, 5, 6 | Implemented and tested |
| Step 4 (encoder) | Implemented, tested with PyTorch |
| Manifest and patient-level split | Implemented and tested on synthetic data |
| Metrics | Implemented and tested |
| Training loop | Class-weighted loss, mixed precision, resumable; trained on real data (12 Dec) |
| End-to-end pipeline | Smoke-tested on synthetic images |
| Real-data training | First model trained from scratch on ChestX-ray14 + Kermany + TBX11K (12 Dec). Training log and checkpoint not in the repository yet |
| Real-data evaluation | Thresholds tuned on validation (`results/tuned_thresholds.json`). `summary_val.json` and `summary_test.json` were made with the placeholder thresholds and must be re-run: see `results/README.md` |
| OOD score | Placeholder (0.0). The check is off until it's implemented. |
| Temperature scaling | Not implemented yet |
| DICOM input | Not supported. Only PNG and JPEG. |

## Known limits

- Images are resized to a square, so aspect ratio is not kept.
- The pipeline runs dump mode only (3 trained classes). Trained mode, where Others is a learned class, needs team agreement.
- COPD is labelled from the Emphysema finding in ChestX-ray14. This is a radiographic proxy, not a spirometry-confirmed diagnosis, and it should be stated in the report.

## Open decisions

1. `others_mode`: dump (current) or trained.
2. Images with both Emphysema and Pneumonia: drop (current), or assign to one class.
3. TB cases: keep in Others, or make a separate class or referral flag.
4. TBX11K is not in the proposal yet and needs supervisor approval.
