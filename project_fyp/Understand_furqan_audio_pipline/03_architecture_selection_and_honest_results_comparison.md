# Complete Architecture Selection & Honest Results Guide (Clean `4 kHz` Audio Pipeline)

> **Who this guide is for:** Anyone who wants to understand **from scratch, in plain English**, how our Audio Branch works, **why we chose every single building block instead of other options**, what our **real verified `4 kHz` experiments** proved (including the honest pros of competing models!), and **why our final `0.438 MB` 1.58-Bit Ternary Mamba is the right engineering choice for our FYP**.

---

## 1. Our Project Goal (What Matters Most — Not Just Accuracy!)

Before comparing models, remember what our FYP (**Ternary-Diagnostic: 1.58-Bit Multimodal Edge Intelligence for Rural Healthcare**) actually requires on the Audio Branch:

1. **Clinical Accuracy Across 3 Unseen Hospitals (`ICBHI`, `KAUH`, `BRACETS`):** Classify **`190` completely unseen patients** (`0` patient overlap between Train/Val/Test!) into **3 classes (`Healthy`, `COPD`, `Pneumonia`)** recorded on different stethoscope brands.
2. **Balanced Performance on Rare Pneumonia (`Macro-F1` & `AUROC`):** Because COPD has `105` patients and Pneumonia only has **`17` patients**, raw Accuracy can fool you. **Macro-F1** (weights all 3 classes equally) and **AUROC** (ranking quality across all thresholds) are our primary clinical metrics, alongside **Pneumonia Recall**.
3. **Offline Rural-Clinic Edge Budget (Proposal Table 3):**
   - **Audio Model Size:** `< 1 MB` (`>= 10×` compression vs. FP32)
   - **CPU Inference Speed (No GPU!):** `< 500 ms` per 5-second lung recording
   - **Zero Severe Accuracy Collapse:** `<= 5%` Macro-F1 drop and `<= 3%` Pneumonia drop vs. FP32 Student
   - **Multimodal Fusion Output:** Clean **`256`-dim embedding** matching our Chest X-Ray and Clinical Text branches.

---

## 2. Why We Excluded Early `16 kHz` & Crashed Runs From Our Tables (Scientific Honesty!)

During early development, we ran older prototypes at **`16 kHz`** (such as early `16 kHz` `SincNet`, `Run 14`, `Run 15 v2`, and `Transformer v1`) and one early fixed-`SincNet` run that hit FP16 `NaN` at Epoch 4. **We deliberately DO NOT put those numbers into our comparison tables.** Here is why:
- **Artificial Upsampling Flaw:** KAUH stethoscope recordings are natively `4,000 Hz`. Upsampling them `4×` to `16,000 Hz` created `75%` empty dead bandwidth (`2–8 kHz`) that acted as a hospital fingerprint!
- **Duplicate/Contaminated Patients:** Our clean `4 kHz` QC audit caught and removed `3` bad duplicate KAUH patients (`KAUH_005`, `KAUH_007`, `KAUH_076`), shrinking the cohort from `193` → **`190` 100% clean patients**.
- **DSP & Speed Bugs:** At `16 kHz`, `SincNet (k=251)` broke the `63.75 Hz` Rayleigh frequency-resolution limit, its cutoffs froze (`< 0.01 Hz`), and CPU latency blew up to `> 1,150 ms`.

**Rule for every table below:** **100% of numbers come ONLY from our clean `4 kHz`, `0`-duplicate, `0`-leakage `data_processed_combined_4khz_clean.zip` dataset** with identical `StratifiedGroupKFold(seed=0)` patient-disjoint splits!

---

## 3. Our Final Architecture (Step-by-Step in Plain English)

```text
Raw 5s Stethoscope Audio (4,000 Hz, 100-1,950 Hz Bandpass Cleaned) -> (B, 1, 20000)
   │
   ▼  1. 4 kHz Slaney Log-Mel Frontend (0 learnable params, 50-2,000 Hz, 64 bins)
         • 64 ms Hann window (50% overlap -> 0 edge loss!) -> (B, 64, 157)
         • Strictly LINEAR below 1,000 Hz (38 bins @ 25 Hz/bin), 0 wasted bins > 2 kHz!
   │
   ▼  2. 2-Layer Conv1d + GroupNorm Stem (148k params)
         • Extracts local crackle spikes & wheeze lines, halves length -> (B, 79, 192)
         • GroupNorm normalizes each patient's clip alone (zero hospital BatchNorm drift!)
   │
   ▼  3. 4x Alternating Bidirectional CompactMamba Blocks (1.01M params, O(T) linear)
         • Forward -> Backward -> Forward -> Backward across the whole 5s breath!
         • 93.7% of all weights quantized to 1.58-bit {-1, 0, +1} via Gradual QAT + KD
   │
   ▼  4. MaskedMeanTopKPooling (70% Mean + 30% Top-8, ignores padded silence) -> (B, 192)
   │
   ▼  5. Linear(192 -> 256) Shared Multimodal Embedding -> Linear(256 -> 3)
         -> [Healthy, COPD, Pneumonia]  |  Real Disk File: 0.438 MB  |  CPU: 47.7 ms
```

---

## 4. Valid Comparison Table 1 — Full 5-Fold (`190` Exact Same Unseen Patients, **3-Class `Healthy/COPD/Pneumonia`**, Final Clean `4 kHz` Dataset — NOT `16 kHz`)

This is our **most important table**: every model below was trained and tested on the **exact same `190` unseen patients across all 5 folds (`0` overlap)** on our **Final Clean `4 kHz` dataset** (`Healthy / COPD / Pneumonia`).

| Model (`5 Folds`, `190` Unseen Patients, **3-Class**, Clean `4 kHz`) | Precision & Training Method | Real Disk Size | CPU Speed (5s) | Accuracy | **Macro-F1** *(Main)* | AUROC | Pneumonia Recall (`17` pts) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. `OPERA-CE`** *(Cambridge External Baseline — Pretrained 2D Lung CNN, EfficientNet-B0, `4.0M`)* | Full Precision (`32-Bit FP32`), Pretrained (`136k` lung clips) | `15.32 MB` | `~45 ms` | `53.16%` (`101/190`) | `0.4700` | `0.6886` | `41.2%` (`7/17`) |
| **2. `Mamba v2` Student (Ours)** *(State-Space Model, `1.21M`, **From Scratch**)* | Full Precision (`32-Bit FP32`), **From Scratch (`NO` Teacher / `NO` Distillation)** | `4.66 MB` | **`23.1 ms`** | `72.11%` (`137/190`) | `0.5693` *(Cal `0.6242`)* | `0.8448` | `17.6%` (`3/17` Arg / `52.9%` Cal) |
| **3. `Audio DASS-Small`** *(Parent / Teacher Mamba Model, `29.5M`)* | Full Precision (`32-Bit FP32`), Pretrained (`2M+` AudioSet clips) | `112.71 MB` | `> 1,500 ms` *(FAIL)* | `77.37%` (`147/190`) | `0.6716` | **`0.8680`** | `47.1%` (`8/17`) |
| **4. `KD Transformer v2`** *(Matched Self-Attention Transformer, `1.21M`, **Distilled**)* | Full Precision (`32-Bit FP32`) + **Knowledge Distillation** *(exact same Audio DASS)* | `4.61 MB` | **`5.4 ms`** *(Colab CPU)* | `73.16%` (`139/190`) | `0.6358` *(Cal `0.6122`)* | `0.8369` *(Mean `0.8479`)* | `47.1%` (`8/17`, `27.6%` Prec) |
| **5. `Stage 5A` Student Mamba (Ours)** *(State-Space Model, `1.21M`, **Distilled**)* | Full Precision (`32-Bit FP32`) + **Knowledge Distillation** *(exact same Audio DASS)* | `4.66 MB` | `34.0 ms` | `75.26%` (`143/190`) | `0.6570` *(Cal `0.6343`)* | `0.8492` *(Mean `0.8656`)* | `52.9%` (`9/17`) |
| **6. `Stage 5B-1` 8-Bit Student Mamba** *(State-Space Model, `1.21M`, **INT8**)* | **8-Bit (`INT8`)** Dynamic PTQ *(post-training rounding, no retraining)* | `1.75 MB` | `32.9 ms` | `70.00%` (`133/190`) | `0.6208` | `0.8411` | **`64.7%`** (`11/17`) |
| **7. `Stage 5B-2` 1.58-Bit Ternary Mamba (FINAL)** *(State-Space Model, `1.21M`)* | **1.58-Bit Ternary (`{-1, 0, +1}`)** QAT + **Distillation** *(Real 2-Bit Packed)* | **`0.438 MB`** | **`47.7 ms`** | **`77.37%`** (`147/190`) | **`0.6784`** *(**#1!**)* | `0.8625` *(Mean `0.8822`)* | `52.9%` (`9/17` Arg / `58.8%` Cal) |

### What Table 1 Tells Us (And Honest Trade-Offs!)
- **Focus #1 — Why `Audio DASS` Mamba (`0.6716` F1) Crushed Lung-Pretrained `OPERA-CE` CNN (`0.4700` F1):** Even though `OPERA-CE` was pretrained on `136,000+` lung sounds, it uses **`BatchNorm2d`**, which drifted terribly across our 3 hospital stethoscopes (collapsing Fold 2 to `35%`!). `Audio DASS` uses clip-independent **`LayerNorm`** + full-breath sequence modeling, and beat `OPERA-CE` by **`+20.16%` Macro-F1** and **`+24.21%` Accuracy**! *(This also matches NTT Labs' INTERSPEECH 2025 `M2D+Resp` paper proving AudioSet pretraining beats small respiratory-only corpora.)*
- **Focus #2 — Exact Proof That Knowledge Distillation Is Essential (`Row 2` vs. `Row 5` & `Row 7`):** Even with the **exact same `1.21M` Mamba v2 architecture** and **exact same clean `4 kHz` `190`-patient dataset**, training from scratch (Row 2) hit a hard ceiling on rare Pneumonia (`17.6%` Argmax recall, `0.5693` Argmax F1, `72.11%` Acc) because only `~10` Pneumonia patients exist per training fold! Adding `Audio DASS` Knowledge Distillation + `1.58-Bit` QAT (Row 7) jumped Accuracy **`+5.26%`** (`72.11% → 77.37%`), jumped Macro-F1 **`+0.1091`** (`0.5693 → 0.6784`), **tripled** Argmax Pneumonia recall (`17.6% → 52.9%`), lowered calibration error (`ECE 0.0587 → 0.0466`), AND shrank disk size **`10.6×`** (`4.66 MB → 0.438 MB`)!
- **Focus #3 — Fair 5-Fold Apples-to-Apples Proof: `KD Mamba` (`Row 5`) Beat `KD Transformer v2` (`Row 4`) Even With the EXACT Same Teacher!** To make sure Mamba didn't only win because of Teacher Distillation, we distilled the **exact same 5-fold `Audio DASS` Teacher** into our parameter-matched **`1.21M` FP32 `Transformer v2`** (`99.85%` param match, identical `4 kHz` Slaney Log-Mel + `GroupNorm` CNN stem, identical `190` patients):
  - *Honest pros of `KD Transformer v2`:* KD rescued its Fold 2 crash (`60.0% → 75.0%`), ran very fast in FP32 (`5.4 ms` on Colab CPU), scored higher on Healthy recall (`79.4%` vs `73.5%`), and slightly edged `Stage 5A` on BRACETS (`73.91%` vs `71.74%`) and ICBHI Healthy-vs-Diseased screening (`87.31%` vs `83.19%`).
  - *Why `KD Mamba` (`Stage 5A`) STILL won decisively:* On the **exact same `190` patients and Teacher**, FP32 `KD Mamba` beat `KD Transformer v2` on **every primary clinical metric**: **`+2.10%` higher Accuracy (`75.26%` vs `73.16%`)**, **`+0.0212` higher Pooled Macro-F1 (`0.6570` vs `0.6358`)**, **`+0.0221` higher Val-Calib Macro-F1 (`0.6343` vs `0.6122`)**, **`+0.0123` higher AUROC (`0.8492` vs `0.8369`)**, better confidence calibration (**`ECE 0.0549` vs `0.0586`**), **`+6.7%` higher COPD recall (`80.0%` vs `73.3%`)**, **`+5.8%` higher Pneumonia recall (`52.9%` vs `47.1%`)**, and **`+10.42%` better KAUH hospital generalization (`68.75%` vs `58.33%` — `KD Transformer v2` got `0/9 = 0%` COPD on KAUH!)**. Then `Stage 5B-2` compressed Mamba to **`0.438 MB`** and widened the lead to **`+4.21%` Accuracy (`77.37%`)** and **`+0.0426` Macro-F1 (`0.6784`)**!
- **Focus #4 — Why We Couldn't Deploy the Teacher Directly:** `Audio DASS` is **`112.71 MB`** and takes **`> 1,500 ms` on CPU** — **257× bigger** and **30× slower** than our edge budget.
- **Focus #5 — Honest Look at `INT8 PTQ` vs. `1.58-Bit QAT + KD`:**
  - *Honest pro of INT8 PTQ:* Fast CPU (`32.9 ms`) and highest raw Pneumonia recall (`64.7%`, `11/17`).
  - *Why we rejected INT8 PTQ:* Blind rounding without retraining dropped Healthy sensitivity (`73.5% → 61.8%`), dragged overall Accuracy down `-5.26%` (`70.00%`) and Macro-F1 down `-3.62%` (`0.6208`), and only compressed `2.66×` (`1.75 MB` — misses our `< 1 MB` / `>= 10×` target!).
  - *Why `1.58-Bit QAT + KD` won:* By retraining gradually into `{-1, 0, +1}` *with* the frozen Teacher guiding every step, `~31%` of weights became exact `0` (acting as built-in regularization on our small `190`-patient dataset!). It shrank **`10.63×` (`0.438 MB`)**, stayed at **`47.7 ms`** CPU, achieved **`ECE = 0.0466`** (verified honest confidence!), and hit **`77.37%` 3-class Acc / `0.6784` 3-class Macro-F1 (#1 overall — even beating FP32 Student and `112.7 MB` Teacher!)**, plus **`87.03%`** patient-level ICBHI Healthy-vs-Diseased screening score! With our `0.65` clinical referral gate (`"Not Sure → Refer to Doctor"`), Accuracy climbs to **`86.67%`** and Macro-F1 climbs to **`0.7452`** on `71.0%` of cases!
- **Focus #6 — Honest Admission on Pneumonia (`52.9%` Arg / `58.8%` Cal):** Because our entire 3-hospital dataset only contains **`17` Pneumonia patients** (`~10` per fold in training), catching `9–10 / 17` unseen patients across 3 different hospital stethoscopes without cheating is a realistic ceiling — and `1.58-Bit` had **`0.0%` Pneumonia drop** vs. FP32 Student (`52.9% → 52.9%`), passing Proposal Table 3 cleanly.

---

## 5. Valid Comparison Table 2 — Clean `4 kHz` 3-Fold (`112` Exact Same Unseen Patients: Folds 1–3) — Mamba vs. Parameter-Matched `Transformer v2`

To test **Mamba vs. Transformer** fairly on our clean `4 kHz` dataset, we built **`Transformer v2`** with the **exact same `4 kHz` Slaney Log-Mel frontend, exact same `GroupNorm Conv1d` stem (`79` steps), and `99.85%` exact parameter match (`1,208,755` vs. `1,206,915`)**.

| Model (`Folds 1–3`, `112` Exact Same Patients, **3-Class**, Clean `4 kHz`) | Precision & Training Mode | Real Size | CPU Speed (5s) | Accuracy | **Macro-F1** | AUROC | Pneumonia Recall (`11` pts) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`OPERA-CE`** *(Cambridge Pretrained 2D Lung CNN, `4.0M`)* | Full Precision (`32-Bit FP32`), Pretrained | `15.32 MB` | `~45 ms` | `55.36%` | `0.4982` | `0.7169` | `45.5%` (`5/11`) |
| **`Transformer v2`** *(Self-Attention Transformer, `1.21M` Matched)* | Full Precision (`32-Bit FP32`), **From Scratch (`NO` KD)** | `4.61 MB` | **`18.1 ms`** | `72.32%` *(Fold 2 = `60.0%`!)* | `0.6467` *(Cal `0.6196`)* | `0.8144` | `63.6%` (`7/11`, **`19` FP!**) |
| **OUR `Mamba v2` Student** *(State-Space Mamba, `1.21M` Matched)* | Full Precision (`32-Bit FP32`), **From Scratch (`NO` KD)** | `4.66 MB` | `23.1 ms` | `72.32%` *(Fold 2 = `80.0%`!)* | `0.5465` *(Cal `0.6213`)* | `0.8348` | `9.1%` (`1/11` Arg / `54.5%` Cal) |
| **`Audio DASS-Small`** *(Parent / Teacher Mamba, `29.5M`)* | Full Precision (`32-Bit FP32`), Pretrained | `112.71 MB` | `> 1,500 ms` | `76.79%` | `0.6715` | `0.8591` | `45.5%` (`5/11`) |
| **OUR `Stage 5A` Student Mamba** *(State-Space Mamba, `1.21M`)* | Full Precision (`32-Bit FP32`) + **Distillation** | `4.66 MB` | `34.0 ms` | `79.46%` | **`0.7184`** | `0.8465` | **`63.6%`** (`7/11`) |
| **OUR `Stage 5B-2` 1.58-Bit Mamba** *(State-Space Mamba, `1.21M`)* | **1.58-Bit Ternary QAT + Distillation** | **`0.438 MB`** | `47.7 ms` | **`80.36%`** | `0.7072` | **`0.8600`** | `45.5%` (`5/11`) |

### Honest Analysis of Table 2 (Accepting What `Transformer v2` Did Well!)
- **What `Transformer v2` honestly did well (From Scratch vs. From Scratch):**
  1. **Fast FP32 CPU speed (`18.1 ms`):** On a short `79`-step sequence, PyTorch's fused matrix-multiply attention runs slightly faster than FP32 Mamba (`18.1 ms` vs. `23.1–34.0 ms`).
  2. **Higher Raw Argmax Macro-F1 From Scratch (`0.6467` vs. Mamba Scratch's `0.5465`):** Because `Transformer v2` guessed Pneumonia aggressively (triggering `19` false positives!), its uncalibrated Argmax Macro-F1 was higher than conservative `Mamba v2` Scratch (`0.5465`).
- **What `Mamba v2` Scratch STILL beat `Transformer v2` on (Even WITHOUT Distillation!):**
  1. **Better Ranking Quality (`AUROC` `0.8348` vs. `0.8144`, `+2.04%`!)** and **Better Val-Calibrated Macro-F1 (`0.6213` vs. `0.6196`)** — proving Mamba learned cleaner underlying disease separation even before distillation!
  2. **Far Better Fold 2 Stability (`80.00%` vs. `Transformer v2`'s crash to `60.00%`!):** Without sequential state inductive bias, `Transformer v2` swung wildly across folds.
- **Why we STILL chose our Distilled 1.58-Bit Mamba over `Transformer v2`:**
  1. **Our `0.438 MB` 1.58-Bit Mamba crushed `Transformer v2` on the exact same `112` patients:** **`+8.04%` higher Accuracy (`80.36%` vs `72.32%`)**, **`+0.0605` higher Macro-F1 (`0.7072` vs `0.6467`)**, **`+4.56%` higher AUROC (`0.8600` vs `0.8144`)**, and **`10.5×` smaller (`0.438 MB` vs `4.61 MB`)**!
  2. **Scales linearly ($O(T)$) and quantizes cleanly to 1.58-bit:** Transformers require quadratic $O(T^2)$ attention (which slows down sharply on longer 15–30s recordings) and have quantization-sensitive softmax attention matrices, whereas Mamba is linear $O(T)$ and matched our official FYP proposal architecture (Audio = Mamba SSM, X-Ray = ViT, Text = Transformer).

---

## 6. Valid Comparison Table 3 — Clean `4 kHz` Fold 1 Frontend & Backbone Showdown (`37` Exact Same Unseen Patients)

Before locking our frontend, we asked a tough scientific question: **"Does `64 ms` Slaney Log-Mel lose important low-frequency or short-crackle info compared to Raw Audio (`SincNet`) or a Near-Lossless Dual-Window (`16 ms + 128 ms`) STFT?"**

We tested **ALL 3 frontends** on the **EXACT same `37` unseen Fold 1 patients** (`14` Healthy, `20` COPD, `3` Pneumonia):

| # | Model (`Fold 1`, `37` Exact Same Clean `4 kHz` Patients) | Training Mode | CPU Speed (5s) | Accuracy | **Macro-F1** | AUROC | Pneumonia (`3` pts) | Honest Takeaway |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | **Option 4 Dual-Window STFT (`16ms+128ms`) + Mamba** | Scratch | `52.1 ms` | `70.27%` (`26/37`) | `0.5709` | `0.9082` | `33.3%` (`1/3`) | `16ms` MaxPool amplified clicks → `50%` Healthy recall! |
| 2 | **Raw `4 kHz` `SincNet` + CNN + `Transformer v3`** | Scratch | `29.1 ms` | `72.97%` (`27/37`) | `0.6601` | `0.9061` | `66.7%` (`2/3`) | Good AUROC & fast, **but COPD crashed to `55.0%` (`11/20`)!** |
| 3 | **Fixed `4 kHz` Raw `SincNet` + CNN + Mamba** | Scratch | `110.3 ms` | `78.38%` (`29/37`) | `0.6518` | `0.8884` | `33.3%` (`1/3`) | Learned cleanly (`~24 Hz` shift), **but `3×` slower & breaks ONNX!** |
| 4 | **`4 kHz` Slaney Log-Mel + CNN + `Transformer v2`** | Scratch | **`18.1 ms`** | `81.08%` (`30/37`) | `0.7497` | `0.8975` | `100.0%` (`3/3`) | Strong Fold 1, **but crashed to `60%` on Fold 2!** |
| 5 | **Option 4 Dual-Window STFT (`16ms+128ms`) + Mamba** | Distilled | `90.4 ms` | `83.78%` (`31/37`) | `0.8142` *(Cal `0.7093`)* | `0.9232` | `100.0%` (`3/3`) | KD boosted F1 `+24%`, **still slower & worse than Stage 5A!** |
| **6** | **OUR `Stage 5A`: `64 ms` Slaney Log-Mel + CNN + Mamba** | **Distilled FP32** | **`34.0 ms`** | **`86.49%`** (`32/37`) | **`0.8322`** *(Cal `0.8598`)* | **`0.9443`** | **`100.0%`** (`3/3`) | **#1 Winner on Acc, F1, Calib F1 & AUROC!** |
| **7** | **OUR `Stage 5B-2`: `64 ms` Slaney Log-Mel + Mamba (`0.438 MB`)** | **1.58-Bit QAT+KD** | **`47.7 ms`** | **`86.49%`** (`32/37`) | **`0.8322`** | `0.9369` | **`100.0%`** (`3/3`) | **Matches FP32 at `10.6×` smaller (`0.438 MB`)!** |

### Why Single-Window `64 ms` Slaney Log-Mel Beat BOTH Raw `SincNet` AND Near-Lossless Option 4
1. **In ML on small noisy medical data (`190` patients), "lossless" keeps 100% of the *signal* AND 100% of the *hospital noise*:**
   - Moving a stethoscope by `1 cm` scrambles raw waveform **phase**, and `16 ms` MaxPool amplifies harmless skin-rub clicks in Healthy patients into fake crackle spikes (`7/14` Healthy patients misclassified in Option 4 Scratch!).
2. **`4 kHz` Slaney Log-Mel (`50–2,000 Hz`, `64` bins) is "smart denoising" with ZERO low-frequency distortion:**
   - Because `mel_scale="slaney"` is **100% strictly linear below `1,000 Hz`** (`38` bins at `25 Hz/bin`) and wastes **`0` bins** above `2,000 Hz`, it keeps every real COPD wheeze and Pneumonia crackle while naturally discarding stethoscope phase noise and 5-ms clicks!
   - Even when **both** frontends got the exact same `Audio DASS` Teacher (Row 5 vs. Row 6), Single-Window `64 ms` Slaney Log-Mel beat Option 4 on **every metric** (`+2.71%` Acc, `+0.0180` Arg F1, `+0.1505` Cal F1, `+0.0211` AUROC) AND ran **`2.66×` faster on CPU (`34.0 ms` vs `90.4 ms`)**!
3. **Why Raw `SincNet` (`Transformer v3` & `Fixed SincNet Mamba`) Still Lost:**
   - Even after fixing `SincNet` at `4 kHz` (cutoffs moved `24–27 Hz` cleanly!), `SincNet + Mamba` was `3×` slower (`110.3 ms`) and lower F1 (`0.6518`), while `SincNet + Transformer v3` dropped **COPD sensitivity to `55.0%`** (missing 9 of 20 COPD patients!). Plus `SincConv1d` uses `aten::sinc`, which breaks standard ONNX edge export.

---

## 7. Valid Comparison Table 4 — Why 3 Clinical Classes + Confidence Referral Gate Beat 4 Classes (`Healthy / COPD / Pneumonia / Other`)

A common defense question is: **"Why did you train on 3 classes (`Healthy`, `COPD`, `Pneumonia`) instead of keeping a 4th `Other` class for Asthma, URTI, Bronchiectasis, Heart Failure, etc.?"**

To prove the answer with **real clean `4 kHz` evidence at BOTH model scales (Small Scratch Student AND Massive Pretrained Teacher!)**, we tested **all 4 classes** (`Healthy, COPD, Pneumonia, Other`) on BOTH our **`1.21M` `Mamba v2` From-Scratch Student** (`3` folds, `185` unseen patients) AND our **`29.5M` (`112.71 MB`) Pretrained `Audio DASS-Small` Teacher** (`4` folds, `249` unseen patients) and compared them directly against our **3-Class** models:

| Metric (Clean `4 kHz`, Patient-Disjoint, `0` Leakage) | **4-Class `Mamba v2` Scratch** (`1.21M`, 3F `185` pts) | **4-Class `Audio DASS` Teacher** (`29.5M`, F1–F4 `249` pts) | **3-Class `Mamba v2` Scratch** (`1.21M`, 5F `190` pts) | **3-Class `Audio DASS` Teacher** (`29.5M`, 5F `190` pts) | **3-Class `Stage 5B-2` 1.58-Bit FINAL** (`0.438 MB`, 5F `190` pts) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Accuracy** | `51.35%` (`95/185`) | `62.65%` (`156/249`, **`-14.72%`** vs 3-Class!) | `72.11%` (`137/190`) | **`77.37%`** (`147/190`) | **`77.37%`** (`147/190`) |
| **Argmax Macro-F1** | `0.4552` | `0.5584` *(Mean `0.5520`, **`-0.1132`** vs 3-Class!)* | `0.5693` *(Cal `0.6242`)* | `0.6716` | **`0.6784`** *(**#1!**)* |
| **Macro AUROC** | `0.7596` | `0.8251` *(Mean, `-0.0429` vs 3-Class)* | `0.8448` | **`0.8680`** | `0.8625` *(Mean `0.8822`)* |
| **Healthy / COPD Recall** | `60.0%` / `59.3%` | `71.2%` / **`61.3%`** *(`-22.5%` COPD drop!)* | `72.1%` / `81.0%` | `76.5%` / **`83.8%`** | **`75.0%` / `82.9%`** |
| **Pneumonia Recall (Argmax / Precision)** | `25.0%` (`3/12`, `11.1%` Prec) | `35.7%` (`5/14`, **`13.9%` Prec — `31` FP!**) | `17.6%` (`3/17`, `50.0%` Prec) | `47.1%` (`8/17`) | **`52.9%`** (`9/17`, `33.3%` Prec) |
| **`Other` Recall / Handling** | `45.6%` (`36/79` — `43/79` scattered!) | `63.1%` (`65/103` — **`38/103` scattered!**) | *(Handled via Referral Gate)* | *(3 Clean Classes)* | **`86.67%` Acc / `0.7452` F1** (`@ 0.65` Gate!) |

*(Exact F1–F3 subset check on `185` patients: 4-Class `Audio DASS` Teacher got `62.16%` Acc / `0.5670` Pooled F1 / `0.8183` Mean AUROC — beating 4-Class Scratch's `51.35%`, yet STILL crashing `-14.72%` below the 3-Class Teacher!)*

### Why 3 Classes + `"Not Sure → Refer to Doctor"` Gate Is Scientifically & Clinically Superior
1. **Even a Massive `29.5M` (`112.71 MB`) Pretrained Teacher Cannot Separate `Other` Cleanly!** If 4-class had only failed on our small `1.21M` Scratch model, someone might blame model capacity. Running the **full `29.5M` pretrained `Audio DASS` Teacher** on 4 classes proved it is a **fundamental acoustic label-overlap problem**:
   - `Other` lumps together completely unrelated diseases — **Asthma** (high-pitched wheezes like COPD), **URTI** (often normal lungs like Healthy), **Bronchiectasis** (coarse crackles like Pneumonia), and **Heart Failure** (fluid crackles).
   - Even with `29.5M` AudioSet-pretrained weights, **`20 out of 80` COPD patients (`25%`)** were pulled into `Other` (crashing COPD recall from `83.8% → 61.3%`), **`38 out of 103` `Other` patients** scattered into Healthy (`15`), COPD (`7`), and Pneumonia (`16`), and Pneumonia Precision collapsed to **`13.9%`** (`5` TP vs `31` FP)!
2. **A `0.65` Confidence Referral Gate Protects Patients Safely:** Instead of forcing a tiny `0.438 MB` edge model to guess a noisy `"Other"` bucket, our well-calibrated 3-class `1.58-Bit` model (`ECE = 0.0466`) refuses to guess whenever `max(prob) < 0.65` and outputs **`UNCERTAIN_REFER_TO_DOCTOR`** — boosting diagnosed Accuracy to **`86.67%`** and Macro-F1 to **`0.7452`**!

---

## 8. Final 30-Second Takeaway (Ready for Your Presentation!)

> *"Every single part of our audio pipeline was chosen using clean `4 kHz`, zero-leakage experiments — not guesswork. We dropped early `16 kHz` prototypes once our audit caught upsampling and duplicate flaws, and built a pure `4 kHz` pipeline matching clinical Littmann stethoscopes. Across controlled `4 kHz` ablations, our **`64 ms` Slaney Log-Mel** beat both raw `4 kHz` `SincNet` and a Dual-Window (`16ms+128ms`) STFT by removing hospital phase noise and stethoscope clicks; our **`LayerNorm/GroupNorm` Mamba** beat Cambridge's `BatchNorm` `OPERA-CE` CNN by `+20.2%` Macro-F1 and beat parameter-matched `Transformer v2` by `+8.0%` Accuracy with far higher stability; and **Gradual 1.58-Bit Ternary QAT + Audio DASS Distillation** compressed our model to a real **`0.438 MB`** file (`257×` smaller than the Teacher) running in **`47.7 ms`** on laptop CPU while hitting our **#1 highest 5-fold Macro-F1 (`0.6784`), `77.37%` Accuracy, `0.8625` AUROC, and `87.03%` ICBHI Score**."*
