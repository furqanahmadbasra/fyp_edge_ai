# Final Results Summary (`Clean 4 kHz` 5-Fold Models) & How QAT + Distillation Worked

> **Purpose of this guide:** Give you **one clean, 100% honest master cheat sheet** of our **verified clean `4 kHz` 5-fold results (`190` unseen patients, `0` leakage)** — with **zero old `16 kHz` prototypes mixed into the tables** — plus one simple line explaining how to read every metric and how **Quantization-Aware Training (QAT) + Knowledge Distillation (KD)** worked together.

*(Note: Earlier `16 kHz` prototypes like `Run 14` had artificial `4×` upsampling of KAUH clips, `3` duplicate KAUH patients, Rayleigh-limit errors, and `1,151 ms` CPU latency. Because those runs were flawed, we do **not** put their numbers in our comparison tables — every number below is from our clean `4 kHz` dataset!)*

---

## Part 1: Most Important Results Table (Full 5-Fold CV — All `190` Exact Same Clean `4 kHz` Patients)

| Important Metric (`190` Unseen Patients) | **Pretrained Lung CNN** (`OPERA-CE`, `4.0M`) | **Pretrained Mamba Teacher** (`Audio DASS`, `29.5M`) | **32-Bit Distilled Student** (`Stage 5A`, `1.21M`) | **8-Bit INT8 Student** (`Stage 5B-1`, PTQ) | **1.58-Bit Ternary Student** (`Stage 5B-2`, **FINAL**) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Real Model Size on Disk** | `15.32 MB` | `112.71 MB` | `4.66 MB` *(24× smaller than Teacher)* | `1.75 MB` *(2.66× vs FP32)* | **`0.438 MB`** *(**10.63×** vs FP32, **257×** vs Teacher!)* |
| **CPU Speed (5s Lung Clip)** | `~45 ms` | `> 1,500 ms` *(FAIL)* | **`34.0 ms`** *(PASS)* | **`32.9 ms`** *(PASS)* | **`47.7 ms`** *(PASS — `10×` faster than `< 500 ms`!)* |
| **Overall 3-Class Accuracy (`H/C/P`)** | `53.16%` (`101/190`) | `77.37%` (`147/190`) | `75.26%` (`143/190`) | `70.00%` (`133/190`) | **`77.37%`** (`147/190`) *(Matches Teacher!)* |
| **Pooled 3-Class Macro-F1** *(Main Metric)* | `0.4700` | `0.6716` | `0.6570` | `0.6208` | **`0.6784`** *(level with Teacher)* |
| **Pooled 3-Class AUROC** | `0.6886` | **`0.8680`** | `0.8492` *(Mean `0.8656`)* | `0.8411` | `0.8625` *(Mean **`0.8822`**!)* |
| **Pneumonia Recall (`17` pts)** | `41.2%` (`7/17`) | `47.1%` (`8/17`) | `52.9%` (`9/17`) | **`64.7%`** (`11/17`) | `52.9%` (`9/17` Arg / `58.8%` Cal; `0%` drop!) |
| **ICBHI Screening Score** *(Patient-Level Healthy vs. Diseased, `96` ICBHI pts)* | — | **`88.24%`** | `83.19%` | `85.11%` | **`87.03%`** *(Se `97.1%`, Sp `76.9%`)* |

---

## Part 2: How to Read Every Row (One Clear Line Per Metric + Honest Notes!)

1. **Real Model Size on Disk (`112.71 MB → 4.66 MB → 0.438 MB`):**
   - **How to read it:** Smaller means easier to run offline on a rural clinic laptop. **`0.438 MB`** is a **real 2-bit packed file** (`4` ternary weights per byte) — **`10.63×` smaller than 32-bit FP32** and **`257×` smaller than the Teacher**, easily passing Proposal Table 3 (`< 1 MB`, `>= 10×`).
2. **CPU Speed (`> 1,500 ms → 34.0 ms → 47.7 ms`):**
   - **How to read it:** Time to diagnose one 5-second lung clip on a regular laptop CPU (no GPU). The Teacher fails our `< 500 ms` limit (`> 1.5 s`), while our final `0.438 MB` 1.58-bit model runs in **`47.7 ms` — `10×` faster than the budget!** *(Honest note: `13.7 ms` slower than FP32's `34.0 ms` purely because Python unpacks the 2-bit weights into RAM.)*
3. **Overall Accuracy (`75.26% → 77.37%`):**
   - **How to read it:** Out of `190` unseen patients across 3 hospitals, our final `0.438 MB` 1.58-bit model gets **`147` right (`77.37%`)** — matching the `257×` bigger Teacher and beating `OPERA-CE` (`53.16%`) by **`+24.21%`**!
4. **Pooled Macro-F1 (`0.6570 → 0.6784`):**
   - **How to read it:** Our fairest clinical score because Healthy, COPD, and rare Pneumonia each count equally (`1/3`). **`0.6784`** is level with the `112.7 MB` Teacher (`0.6716`) and the FP32 Student (`0.6570`) — not statistically different: McNemar p = 1.00 vs Teacher, p = 0.39 vs FP32 — and clearly above INT8 PTQ (`0.6208`) and `OPERA-CE` (`0.4700`).
5. **Pooled AUROC (`0.8492 → 0.8625`):**
   - **How to read it:** Measures how cleanly the model separates sick vs. healthy patients across all thresholds (`0.50` = guessing, `1.00` = perfect). **`0.8625` pooled (`0.8822` fold average)** is nearly identical to the `112.7 MB` Teacher (`0.8680`).
6. **Pneumonia Recall (`52.9%` Arg / `58.8%` Cal):**
   - **How to read it:** Out of `17` rare Pneumonia patients across 3 hospitals, both FP32 Student and 1.58-Bit Ternary catch **`9/17` (`52.9%` Argmax, `10/17` = `58.8%` Calib)** — **`0%` drop** after ternary quantization (passes our `<= 3%` drop rule!). *(Honest note: INT8 PTQ caught `11/17` = `64.7%`, but did so by triggering false alarms that dropped Healthy recall from `73.5% → 61.8%` and overall Accuracy to `70.00%`.)*
7. **Patient-Level ICBHI Screening Score (`83.19% → 87.03%`, Secondary Metric):**
   - **How to read it:** Derived from our 3-class predictions strictly on the `96` ICBHI patients as `(Abnormal Sensitivity 97.1% + Healthy Specificity 76.9%) / 2` — measuring **Healthy vs. Any Disease (`COPD` or `Pneumonia`)** screening right next to the Teacher (`88.24%`). *(Note: Our main task is still **3-class** `Healthy / COPD / Pneumonia` diagnosis (`77.37%` Acc, `0.6784` Macro-F1); do not mix this patient-level screening number with 4-class breath-cycle sound-event papers reporting `62–65.5%`!)*

---

## Part 3: Did We Use QAT, Knowledge Distillation, or Both? (Simple English!)

**Short Answer: In our final 1.58-Bit Ternary model, we used BOTH — Quantization-Aware Training (QAT) AND Knowledge Distillation (KD) TOGETHER!**

| Model Stage (Clean `4 kHz`) | Used **Knowledge Distillation (KD)**? | Used **Quantization**? | Exact Method Name |
| :--- | :---: | :---: | :--- |
| **Teacher (`Audio DASS-Small`)** | No | No (FP32) | Fine-Tuning Pretrained Mamba |
| **32-Bit Student (`Stage 5A`)** | **YES** *(from `Audio DASS`)* | No (FP32) | **Knowledge Distillation (KD) only** |
| **8-Bit INT8 (`Stage 5B-1`)** | No *(zero retraining)* | **YES** *(8-bit)* | **Post-Training Quantization (PTQ) only** |
| **1.58-Bit Ternary (`Stage 5B-2`)** | **YES** *(from `Audio DASS`)* | **YES** *(`{-1, 0, +1}` + INT8 acts)* | **BOTH: Gradual QAT + Knowledge Distillation!** |

### Why `1.58-Bit QAT + KD` Kept FP32-Level Accuracy While `8-Bit PTQ` Dropped
1. **Why Blind `8-Bit PTQ` Dropped (`0.6570 → 0.6208` F1):** Rounding 32-bit weights to 8-bit *without retraining* leaves uncompensated rounding errors, dropping overall Accuracy (`-5.26%`) and Macro-F1 (`-3.62%`), while only shrinking `2.66×` (`1.75 MB`).
2. **Why `1.58-Bit QAT + KD` Did Not Lose Accuracy (`0.6570 → 0.6784` F1; the +0.02 is within noise, McNemar p = 0.39):**
   - **Warm-Start + Gradual 4-Epoch Ramp:** Started from our trained Stage 5A FP32 Student and slowly increased ternary strength over Epochs `1–4` (`0.25 → 0.50 → 0.75 → 1.00`), then trained pure ternary (`q = 1.0`) for Epochs `5–20` using the Straight-Through Estimator (`STE`).
   - **Teacher Guided Every QAT Step:** Soft Teacher probabilities (`55% KL`) + `768`-dim feature alignment (`30% CosFeat`) kept the decision boundary stable while weights snapped to `{-1, 0, +1}`.
   - **Built-In Ternary Regularization (`~31%` Exact Zeros!):** Across all 5 folds, `~31%` of weights naturally became exact `0` (`~34% -1 / 31% 0 / 35% +1`), possibly reducing overfitting on our `190`-patient dataset (not tested separately); Healthy recall moved (`73.5% → 80.9%`), Accuracy (`+2.11%`), Macro-F1 (`+2.14%`), and AUROC (`+1.33%`)!
   - **Verified From Real 2-Bit Packed Disk File:** Shadow FP32 weights were deleted, `4` ternary weights were packed into each byte (`0.438 MB`), reloaded from disk, and evaluated directly on all `190` unseen patients!

---

## 20-Second Defense Summary (Say This Out Loud!)

> *"For our final audio encoder, we combined **gradual 1.58-bit Quantization-Aware Training (QAT)** with **Knowledge Distillation (KD)** from our `Audio DASS` Teacher on our clean `4 kHz` 5-fold dataset (`190` unseen patients). While blind 8-bit PTQ dropped Macro-F1 by `3.62%` (`0.6208`) at `1.75 MB`, our QAT+KD packed `93.7%` of weights into `{-1, 0, +1}` inside a real **`0.438 MB`** file (`10.63×` smaller than FP32, `257×` smaller than the Teacher). Thanks to `~31%` zero-weight regularization and Teacher guidance, our `0.438 MB` model kept FP32-level accuracy (the differences are not statistically significant) — achieving **`77.37%` Accuracy, `0.6784` Macro-F1, `0.8625` AUROC, `52.9%` Pneumonia recall (`0%` drop), and `87.03%` patient-level ICBHI Healthy-vs-Diseased score (not the official 4-class cycle score)** in **`47.7 ms`** on laptop CPU."*

---

## Statistical Check (Read Before Saying "Better" or "Worse")

Computed from the per-fold patient predictions with `audio_pipeline/code/stats/audio_statistics.py` (190 patients;
bootstrap = 5,000 patient resamples; McNemar = exact test on the patients one model gets right and the other wrong).

| Model | Macro-F1 (95 % CI) | Pneumonia caught (95 % CI) | Calibration error (ECE, 10 bins) |
| :--- | :---: | :---: | :---: |
| Teacher (Audio DASS) | `0.672` (`0.591–0.744`) | `8/17` (`26–69 %`) | `0.055` |
| FP32 Student | `0.657` (`0.580–0.729`) | `9/17` (`31–74 %`) | `0.055` |
| **1.58-Bit Ternary** | **`0.678` (`0.601–0.749`)** | **`9/17` (`31–74 %`)** | **`0.047`** |

| Pair | Only first right | Only second right | McNemar p | Macro-F1 difference (95 % CI) |
| :--- | :---: | :---: | :---: | :---: |
| Teacher vs Ternary | 15 | 15 | `1.00` | `-0.077` to `+0.092` |
| FP32 vs Ternary | 4 | 8 | `0.39` | `-0.039` to `+0.078` |
| Teacher vs FP32 | 17 | 13 | `0.59` | `-0.093` to `+0.061` |

**How to say it in the defence:** the 1.58-bit model is **statistically level** with its FP32 Student and its
112.7 MB Teacher (all intervals overlap, all p-values far above 0.05) while being 10.6× / 257× smaller. That is the
claim the data supports; "beats" is not. Its confidence is well calibrated (ECE 0.047). Pneumonia rests on 17
patients, so its recall interval is wide (31–74 %), and pneumonia precision is only 31 % (9 true of 29 alarms).
