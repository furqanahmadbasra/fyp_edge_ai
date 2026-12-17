# Image pipeline (chest X-ray branch)

Part of the Ternary-Diagnostic project. One chest X-ray in, four-class prediction out:

- `z_img`: a 256-number embedding, in the same space as the audio branch
- `probs`: probabilities for Healthy, COPD, Pneumonia, Others
- `decision`: the class with the highest probability (Others is a learned class)
- `quality`: flags for images that are too small or blank

Class order is shared with the audio branch: `0 Healthy, 1 COPD, 2 Pneumonia, 3 Others`.

## Structure

| Folder | File | Step |
|---|---|---|
| `step1_input/` | `input.py` | Read the image file as 8-bit greyscale |
| `step2_quality/` | `quality.py` | Flag too-small or blank images |
| `step3_preprocess/` | `preprocess.py` | CLAHE contrast, resize to 224x224, scale to [-1, 1] |
| `step4_encoder/` | `model.py` | ViT encoder with ternary `BitLinear` layers (or plain FP32 for the teacher) |
| `step5_decision/` | `decision.py` | argmax over the four probabilities |
| `step6_output/` | `output.py` | Result object for the fusion step |

Supporting code:
- `pipeline.py`: steps 1 to 6 on one image
- `data_prep/`: dataset label mappings and manifest builder
- `train/`: datasets, metrics, training, pre-training, distillation, evaluation
- `deploy/`: ternary packing, packed-model check, CPU benchmark
- `configs/image_config.yaml`, `tests/`

## Teacher / student workflow (the proposal's plan)

1. **Pre-train** the FP32 encoder on ChestX-ray14's 14 findings: `python -m train.pretrain_nih`
2. **FP32 teacher**: fine-tune it on the four classes: `python -m train.train --fp32 --init_encoder nih_pretrain/encoder.pt`
3. **Ternary student**: start from the teacher, switch to ternary gradually, learn from labels AND the
   frozen teacher's soft probabilities:
   `python -m train.train --init_from teacher/best.pt --teacher teacher/best.pt --ternary_warmup 3 --kd_alpha 0.5 --kd_temp 2.0`
4. **Pack and check**: `python -m deploy.pack`, `python -m deploy.verify`, `python -m deploy.bench`
5. **Evaluate** teacher and student on the same test split (final notebook cell).

Only fully ternary epochs can become `best.pt` of the student; epochs during the gradual switch never do.

## Data

Downloaded data is not stored in this repo.

| Dataset | Feeds | Notes |
|---|---|---|
| ChestX-ray14 (NIH) | COPD (Emphysema label), Pneumonia, Healthy (No Finding), Others | Labels are text-mined from reports. |
| Kermany (Mendeley) | Healthy (NORMAL), Pneumonia (PNEUMONIA) | Paediatric, one hospital. Patient ids are parsed from `personN_*` and `IM-NNNN-*` names. |
| TBX11K | Healthy (`health`), Others (`sick`, `tb`) | No patient ids: each image is its own group. Not in the approved proposal yet. |

```bash
python data_prep/build_manifest.py --chestxray14_csv ... --chestxray14_images ... \
  --kermany_root ... --tbx11k_root ... --out data/manifest.csv
```

## Metrics

`train.evaluate` reports, overall and per dataset: per-class sensitivity and specificity, one-vs-rest AUROC,
and two macro-F1 numbers that must not be mixed up:
- `macro_f1_4class`: all four classes (headline number)
- `macro_f1_disease`: Healthy, COPD, Pneumonia only (Others excluded)

`predicted_others_rate` is the share of images predicted as Others. It is not a referral rate.

## Tests

```bash
python -m unittest discover -s tests -t . -p "test_*.py" -v
```
Tests that need PyTorch are skipped when it is not installed.

## Known limits

- COPD is labelled from the Emphysema finding in ChestX-ray14: a radiographic proxy, not spirometry.
- Others is "any other finding" (including TB and non-respiratory findings such as Cardiomegaly), not
  only "asthma or bronchitis" as the proposal describes.
- Kermany supplies most Pneumonia images and is paediatric; COPD exists only in ChestX-ray14. Always read the
  per-dataset results, not only the overall number.
- Ternary weights are verified in a packed 2-bit file run with integer arithmetic (`deploy/`). There is no
  optimised ternary kernel, so speed is plain PyTorch speed.
- Images are resized to a square; DICOM is not supported; OOD score is a placeholder.
