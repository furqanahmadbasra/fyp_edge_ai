# Results: read this before quoting any number

| File | What it is | Valid? |
|---|---|---|
| `tuned_thresholds.json` | Class thresholds tuned on the **validation** split (target: referral at most 30 %, Healthy sensitivity at least 80 %). Validation with these thresholds: referral 21.1 %, Healthy sensitivity 80.4 %, macro-F1 0.516. | Yes (validation only) |
| `summary_val.json`, `summary_test.json` | Evaluation of the first trained model. | **No. Re-run them.** |

## Why the two summaries are not valid

`train/evaluate.py` used to read the **placeholder** thresholds from `configs/image_config.yaml`
(Healthy 0.90, COPD 0.70, Pneumonia 0.70), not the tuned ones above. Both summaries were made that way, which is
why they show about 90 % of images referred and Healthy sensitivity of about 5 % (validation with the tuned
thresholds: 21 % and 80 %). Since 13 Dec `evaluate.py` uses `tuned_thresholds.json` by default and writes the
thresholds it used into each summary (`thresholds_used`, `thresholds_source`).

Re-run, with the same checkpoint and manifest:

```bash
python train/evaluate.py --manifest data/manifest.csv --checkpoint checkpoints/best.pt --split val  --out results
python train/evaluate.py --manifest data/manifest.csv --checkpoint checkpoints/best.pt --split test --out results
```

## What the threshold mistake does NOT explain (read per dataset, not only overall)

These come from the model itself; any threshold can only move them so much:

| Test set | Pneumonia found | Note |
|---|---|---|
| Kermany (children) | 95 % | |
| ChestX-ray14 (adults) | 0.4 % (1 of 261) | the model recognises Kermany-style images, not pneumonia in general |
| COPD (ChestX-ray14 emphysema) | 4 % (18 of 449) | not learned yet |

Also note: tuning set Healthy to **0.35**, the lowest threshold, while the design says Healthy needs the highest one
(a wrong "normal" is the most costly error). Decide which rule wins before the defense.

Still missing from the repository: the training log, the checkpoint (or where it is stored), and the script that
produced `tuned_thresholds.json`.
