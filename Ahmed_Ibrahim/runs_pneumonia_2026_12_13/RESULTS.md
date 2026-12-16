# Text branch: pneumonia recall experiments (Colab T4, 13 Dec 2026)

Same clean cohort and split as `runs_clean_2026_12_13` (14,127 visits; test 1,416 with 128 pneumonia). Same FP32
teacher (`t_lr2e-5_4ep`). Proposal limit: student pneumonia recall at most 3 points below the teacher.

## 1. Is the 7-point gap real?

| Evidence | Result |
|---|---|
| Validation (139 pneumonia visits) | student **53.2 %**, teacher 52.5 %: the student is **not** behind on validation |
| Test, paired (same 128 visits) | student 58, teacher 67; only teacher caught 15, only student caught 6; exact McNemar **p = 0.078** |
| Test recall difference | -7.0 points, 95 % bootstrap CI **-14.1 to 0.0** |
| Same setting, three seeds (42 / 1 / 2) | test pneumonia **58 / 68 / 65** of 128 (seed 1 is above the teacher's 67) |

So the gap is within run-to-run noise and not statistically significant; it is also not proven to be zero.

## 2. Pneumonia-weighted students (selected teacher, `loss.pneumonia_weight`)

| Student (test) | Macro-F1 | F1 drop vs teacher 0.458 | Pneumonia caught | vs teacher 67 | Pneumonia precision |
|---|---|---|---|---|---|
| selected, weight 1 (headline) | 0.447 | 1.1 | 58/128 (45.3 %) | -7.0 points | 0.27 |
| weight 2 (`pw2`) | 0.423 | 3.5 | **76/128 (59.4 %)** | **+7.0 points** | 0.21 |
| weight 3 (`pw3`) | 0.435 | 2.3 | **71/128 (55.5 %)** | **+3.1 points** | 0.23 |

Both weighted students stay within the 5-point macro-F1 limit and exceed the teacher's pneumonia recall on test.
They buy pneumonia recall with more false pneumonia alarms (lower precision).

## 3. Selection, stated honestly

The rule fixed before the run (highest validation macro-F1 among runs whose validation pneumonia recall is within 3
points of the teacher) selects the **original student** (validation macro-F1 0.467); the validation-chosen pneumonia
bias for it is 0 because it already met the target on validation. The weighted students were not selected by that
rule. A pneumonia-first rule that mirrors the proposal's own limits (highest validation pneumonia recall among runs
whose validation macro-F1 is within 5 points of the best) would select `pw2`; that rule was written after the test
numbers were seen, so `pw2` must be presented as an alternative operating point, not as the pre-registered result.

Files: `pneumonia_runs/selection.json`, `*/reports/pneumonia_bias.json`, `*/reports/probabilities.npz` (per-visit
probabilities of student and teacher), `clean_selected_student_reports/`.
