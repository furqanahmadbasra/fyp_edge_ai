# Text branch, clean cohort: results (Colab T4, 13 Dec 2026)

Reproduces the 14 Oct clean-cohort run exactly. Cohort: NHAMCS ED 2016-2022, 18,274 -> 14,127 visits after the
cohort policy (respiratory complaint required, COVID not normal). Split by emergency department and year:
train 11,188 / val 1,523 / test 1,416 (every run checked). Selection by validation macro-F1 only.

| Model (test, 1,416 visits) | Macro-F1 | Accuracy | AUROC | ECE | Pneumonia recall | COPD recall |
|---|---|---|---|---|---|---|
| Bio_ClinicalBERT teacher, FP32 (`t_lr2e-5_4ep`) | 0.458 | 51.1 % | 0.771 | 0.076 | 67/128 = 52.3 % (43.7-60.8) | 66/113 = 58.4 % |
| **Ternary student (`s_v2_nolayer`, 50 tokens)** | **0.447** | **50.9 %** | **0.761** | **0.052** | 58/128 = 45.3 % (37.0-53.9) | 57/113 = 50.4 % |
| Teacher INT8 post-training quantization | 0.439 | 49.4 % | 0.757 | 0.064 | | |
| Gradient-boosted trees, same split | 0.449 | 52.5 % | 0.751 | 0.071 | 41.4 % | 41.6 % |

Proposal targets vs the FP32 teacher: macro-F1 drop 1.1 points (target at most 5: **met**); pneumonia recall drop
7.0 points (target at most 3: **not met**). Intervals are Wilson 95 %.

Selective prediction (threshold chosen on validation, the rest referred):

| Answered | Accuracy | Macro-F1 | Pneumonia recall |
|---|---|---|---|
| 100 % (1,416) | 50.9 % | 0.447 | 45.3 % |
| 82 % (1,160) | 55.3 % | 0.476 | 51.5 % |
| 62 % (876) | 60.4 % | 0.503 | 50.0 % |
| 52 % (732) | 63.9 % | 0.535 | 55.8 % |
| 40 % (568) | 67.8 % | 0.546 | 62.2 % |

Files: `results/summary.txt`, `results/*/reports/*.json`, `results/run_info.json`; checkpoints (`*.pt`) are git-ignored
and kept with the downloaded zip `text_clean_everything_20261213_1552.zip`.
