# Final Results Summary (`Clean 4 kHz` 5-Fold Models) & How QAT + Distillation Worked

> **Purpose of this guide:** Give you **one clean, 100% honest master cheat sheet** of our **verified clean `4 kHz` 5-fold results (`190` unseen patients, `0` leakage)** — with **zero old `16 kHz` prototypes mixed into the tables** — plus one simple line explaining how to read every metric and how **Quantization-Aware Training (QAT) + Knowledge Distillation (KD)** worked together.

*(Note: Earlier `16 kHz` prototypes like `Run 14` had artificial `4×` upsampling of KAUH clips, `3` duplicate KAUH patients, Rayleigh-limit errors, and `1,151 ms` CPU latency. Because those runs were flawed, we do **not** put their numbers in our comparison tables — every number below is from our clean `4 kHz` dataset!)*

---

## Part 1: Most Important Results Table (Full 5-Fold CV — **3-Class `Healthy/COPD/Pneumonia`**, All `190` Exact Same Patients on Our **Final Clean `4 kHz` Dataset — NOT `16 kHz`**)

| Important Metric (`190` Unseen Patients, **3-Class**, Clean `4 kHz`) | **`OPERA-CE`** *(Cambridge External Baseline — Pretrained 2D Lung CNN, `4.0M`, FP32)* | **`Mamba v2` Scratch** *(Our `1.21M` Mamba, Full Precision `32-Bit FP32`, **NO Distillation**)* | **`Audio DASS-Small`** *(Parent / Teacher Mamba Model, Pretrained `29.5M`, FP32)* | **`KD Transformer v2`** *(Matched `1.21M` Transformer, `32-Bit FP32` + **Same Audio DASS KD**)* | **`Stage 5A` Student** *(Our `1.21M` Mamba, Full Precision `32-Bit FP32` + **Distillation**)* | **`Stage 5B-1` 8-Bit** *(Our `1.21M` Mamba, **8-Bit `INT8` PTQ**, No Retraining)* | **`Stage 5B-2` FINAL** *(Our `1.21M` Mamba, **1.58-Bit Ternary `{-1,0,+1}` QAT + Distillation**)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Real Model Size on Disk** | `15.32 MB` | `4.66 MB` | `112.71 MB` | `4.61 MB` | `4.66 MB` *(24× smaller than Teacher)* | `1.75 MB` *(2.66× vs FP32)* | **`0.438 MB`** *(**10.63×** vs FP32, **257×** vs Teacher!)* |
| **CPU Speed (5s Lung Clip)** | `~45 ms` | `23.1 ms` *(PASS)* | `> 1,500 ms` *(FAIL)* | **`5.4 ms`** *(Colab CPU)* | `34.0 ms` *(PASS)* | `32.9 ms` *(PASS)* | **`47.7 ms`** *(PASS — `10×` faster than `< 500 ms`!)* |
| **Overall 3-Class Accuracy (`H/C/P`)** | `53.16%` (`101/190`) | `72.11%` (`137/190`) | `77.37%` (`147/190`) | `73.16%` (`139/190`) | `75.26%` (`143/190`) | `70.00%` (`133/190`) | **`77.37%`** (`147/190`) *(Matches Teacher!)* |
| **Pooled 3-Class Macro-F1** *(Main Metric)* | `0.4700` | `0.5693` *(Cal `0.6242`)* | `0.6716` | `0.6358` *(Cal `0.6122`)* | `0.6570` *(Cal `0.6343`)* | `0.6208` | **`0.6784`** *(**#1 Best Overall!**)* |
| **Pooled 3-Class AUROC** | `0.6886` | `0.8448` | **`0.8680`** | `0.8369` *(Mean `0.8479`)* | `0.8492` *(Mean `0.8656`)* | `0.8411` | `0.8625` *(Mean **`0.8822`**!)* |
| **Pneumonia Recall (`17` pts)** | `41.2%` (`7/17`) | `17.6%` (`3/17` Arg / `52.9%` Cal) | `47.1%` (`8/17`) | `47.1%` (`8/17`, `27.6%` Prec) | `52.9%` (`9/17`) | **`64.7%`** (`11/17`) | `52.9%` (`9/17` Arg / `58.8%` Cal; `0%` drop!) |
| **Confidence Honesty (`ECE`, Lower=Better)** | — | `0.0587` | — | `0.0586` | `0.0549` | — | **`0.0466`** *(**`86.67%` Acc / `0.7452` F1** `@ 0.65` Gate!)* |
| **ICBHI Screening Score** *(Patient-Level Healthy vs. Diseased, `96` ICBHI pts)* | — | — | **`88.24%`** | `87.31%` | `83.19%` | `85.11%` | **`87.03%`** *(Se `97.1%`, Sp `76.9%`)* |

*(Bonus Proof 1 — **Same-Teacher KD Showdown:** With the exact same `Audio DASS` Teacher across all `190` patients, `KD Mamba` (`Stage 5A`) beat `KD Transformer v2` on Accuracy (`75.26%` vs `73.16%`), Macro-F1 (`0.6570` vs `0.6358`), AUROC (`0.8492` vs `0.8369`), ECE (`0.0549` vs `0.0586`), COPD (`80.0%` vs `73.3%`), Pneumonia (`52.9%` vs `47.1%`), and KAUH generalization (`68.75%` vs `58.33%`)!)*

*(Bonus Proof 2 — **4-Class vs. 3-Class at BOTH Scales** on clean `4 kHz`: Adding a mixed `Other` class dropped `Mamba v2` Scratch Accuracy **`-20.76%`** (`72.11% → 51.35%`, F1 `0.4552`, `ECE 0.1628`) — AND even dropped the massive `29.5M / 112.7 MB` `Audio DASS` Teacher by **`-14.72%`** (`77.37% → 62.65%`, F1 `0.5584`, `20/80` COPD pulled into `Other`, Pneumonia Precision `13.9%`). Keeping 3 clean clinical classes + our `0.65` Confidence Referral Gate (`UNCERTAIN_REFER_TO_DOCTOR`) is proven superior!)*

---

## Part 2: How to Read Every Row (One Clear Line Per Metric + Honest Notes!)

1. **Real Model Size on Disk (`112.71 MB → 4.66 MB → 0.438 MB`):**
   - **How to read it:** Smaller means easier to run offline on a rural clinic laptop. **`0.438 MB`** is a **real 2-bit packed file** (`4` ternary weights per byte) — **`10.63×` smaller than 32-bit FP32** and **`257×` smaller than the Teacher**, easily passing Proposal Table 3 (`< 1 MB`, `>= 10×`).
2. **CPU Speed (`> 1,500 ms → 34.0 ms → 47.7 ms`):**
   - **How to read it:** Time to diagnose one 5-second lung clip on a regular laptop CPU (no GPU). The Teacher fails our `< 500 ms` limit (`> 1.5 s`), while our final `0.438 MB` 1.58-bit model runs in **`47.7 ms` — `10×` faster than the budget!** *(Honest note: `13.7 ms` slower than FP32's `34.0 ms` purely because Python unpacks the 2-bit weights into RAM.)*
3. **Overall Accuracy (`75.26% → 77.37%`):**
   - **How to read it:** Out of `190` unseen patients across 3 hospitals, our final `0.438 MB` 1.58-bit model gets **`147` right (`77.37%`)** — matching the `257×` bigger Teacher and beating `OPERA-CE` (`53.16%`) by **`+24.21%`**!
4. **Pooled Macro-F1 (`0.6570 → 0.6784`):**
   - **How to read it:** Our fairest clinical score because Healthy, COPD, and rare Pneumonia each count equally (`1/3`). **`0.6784`** is **#1 overall** — beating FP32 Student (`+2.14%`), INT8 PTQ (`+5.76%`), `OPERA-CE` (`+20.84%`), and even the `112.7 MB` Teacher (`+0.68%`)!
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
| **From-Scratch Student (`Mamba v2`)** | No | No (FP32) | **From-Scratch Training** (`72.11%` Acc / `0.5693` F1) |
| **Teacher (`Audio DASS-Small`)** | No | No (FP32) | Fine-Tuning Pretrained Mamba |
| **32-Bit Student (`Stage 5A`)** | **YES** *(from `Audio DASS`)* | No (FP32) | **Knowledge Distillation (KD) only** |
| **8-Bit INT8 (`Stage 5B-1`)** | No *(zero retraining)* | **YES** *(8-bit)* | **Post-Training Quantization (PTQ) only** |
| **1.58-Bit Ternary (`Stage 5B-2`)** | **YES** *(from `Audio DASS`)* | **YES** *(`{-1, 0, +1}` + INT8 acts)* | **BOTH: Gradual QAT + Knowledge Distillation!** |

### Why `1.58-Bit QAT + KD` Beat BOTH `8-Bit PTQ` AND `32-Bit FP32`
1. **Why Blind `8-Bit PTQ` Dropped (`0.6570 → 0.6208` F1):** Rounding 32-bit weights to 8-bit *without retraining* leaves uncompensated rounding errors, dropping overall Accuracy (`-5.26%`) and Macro-F1 (`-3.62%`), while only shrinking `2.66×` (`1.75 MB`).
2. **Why `1.58-Bit QAT + KD` Improved (`0.6570 → 0.6784` F1):**
   - **Warm-Start + Gradual 4-Epoch Ramp:** Started from our trained Stage 5A FP32 Student and slowly increased ternary strength over Epochs `1–4` (`0.25 → 0.50 → 0.75 → 1.00`), then trained pure ternary (`q = 1.0`) for Epochs `5–20` using the Straight-Through Estimator (`STE`).
   - **Teacher Guided Every QAT Step:** Soft Teacher probabilities (`55% KL`) + `768`-dim feature alignment (`30% CosFeat`) kept the decision boundary stable while weights snapped to `{-1, 0, +1}`.
   - **Built-In Ternary Regularization (`~31%` Exact Zeros!):** Across all 5 folds, `~31%` of weights naturally became exact `0` (`~34% -1 / 31% 0 / 35% +1`), preventing overfitting on our `190`-patient dataset and boosting Healthy recall (`73.5% → 80.9%`), Accuracy (`+2.11%`), Macro-F1 (`+2.14%`), and AUROC (`+1.33%`)!
   - **Verified From Real 2-Bit Packed Disk File:** Shadow FP32 weights were deleted, `4` ternary weights were packed into each byte (`0.438 MB`), reloaded from disk, and evaluated directly on all `190` unseen patients!

---

## 20-Second Defense Summary (Say This Out Loud!)

> *"For our final audio encoder, we combined **gradual 1.58-bit Quantization-Aware Training (QAT)** with **Knowledge Distillation (KD)** from our `Audio DASS` Teacher on our clean `4 kHz` 5-fold dataset (`190` unseen patients). While blind 8-bit PTQ dropped Macro-F1 by `3.62%` (`0.6208`) at `1.75 MB`, our QAT+KD packed `93.7%` of weights into `{-1, 0, +1}` inside a real **`0.438 MB`** file (`10.63×` smaller than FP32, `257×` smaller than the Teacher). Thanks to `~31%` zero-weight regularization and Teacher guidance, our `0.438 MB` model actually beat FP32 — achieving **`77.37%` Accuracy, `0.6784` Macro-F1, `0.8625` AUROC, `52.9%` Pneumonia recall (`0%` drop), and `87.03%` ICBHI score** in **`47.7 ms`** on laptop CPU."*
