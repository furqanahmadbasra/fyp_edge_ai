# How We Trained Our 5-Fold `Audio DASS-Small` Teacher (Simple-English Step-by-Step Guide)

- **Exact Notebook Used:** [run_15_v3_colab_complete_audio_mamba3_pipeline.ipynb](file:///D:/0_fyp/project_fyp/audio_pipeline/final_organized_ipynb_pipelines/ipynb_files_our_fyp_pipline/run_15_v3_colab_complete_audio_mamba3_pipeline.ipynb)
- **Input Dataset:** `data_processed_combined_4khz_clean.zip` (`190` clean patients, `7,434` 3-class chunks, `4,000 Hz`)
- **Pretrained Backbone Source:** `saurabhati/DASS_small_AudioSet_50.1` (HuggingFace — `29.5M` params, `112.71 MB` FP32)
- **Packaged Output Used in Next Stage:** `stage5_audio_dass_teachers_5fold.zip` (`5` fold `.pth` checkpoints + `5` OOF `.json` patient ledgers)
- **Verified 5-Fold Unseen Results (`190` patients, `0` leakage):** **`77.37%` Accuracy | `0.6716` Macro-F1 | `0.8680` AUROC | `47.1%` Pneumonia Recall | `88.24%` ICBHI Score**

> **Purpose of this guide:** Teach you step by step, in plain English, **what the Teacher model is, why we picked `Audio DASS-Small`, how we fine-tuned 5 separate leak-free Teachers on our clean `4 kHz` data, and what files we saved for Stage 5A Knowledge Distillation.**

---

## 1. Big Picture: Why Do We Train a "Teacher" Model First?

Remember: our clean 3-hospital dataset only has **`190` patients** — and only **`17` Pneumonia patients** (`~10` training Pneumonia patients per fold!).
- If you train a small `1.21M`-param model straight from random numbers, it struggles to learn rich acoustic physics from just `10` Pneumonia patients.
- So we follow the exact **Teacher → Student** paradigm used across all 3 branches of our FYP (X-Ray, Text, Audio):
  1. **First (this stage):** Fine-tune a large, pretrained Mamba audio model (**`Audio DASS-Small`**, `29.5M` params) on our clean `4 kHz` dataset so it becomes an expert lung diagnostician (**the Teacher**).
  2. **Later (`Stage 5A` & `5B`):** Use this Teacher to train our tiny **`0.438 MB`, `47.7 ms`** Student Mamba — and then **completely delete the `112.7 MB` Teacher before clinic deployment!**

---

## 2. Why `Audio DASS-Small` (And Not a Lung-Pretrained CNN Like `OPERA-CE`)?

1. **It Is a State-Space Model (Mamba / VMamba), Not a `BatchNorm` CNN:**
   - `Audio DASS` uses **`LayerNorm`** (normalizes every single recording by itself), so it never suffers cross-hospital `BatchNorm` drift across `ICBHI`, `KAUH`, and `BRACETS` stethoscopes.
   - When we directly benchmarked Cambridge's lung-pretrained 2D CNN (`OPERA-CE`, `EfficientNet-B0`) on the **exact same 5 folds (`190` patients)**, `Audio DASS` beat `OPERA-CE` by **`+24.21%` Accuracy (`77.37%` vs `53.16%`)** and **`+20.16%` Macro-F1 (`0.6716` vs `0.4700`)**!
2. **Pretrained on `2,000,000+` General Audio Clips (`AudioSet` — Zero Medical Data Leakage!):**
   - Because AudioSet has zero hospital lung recordings from `ICBHI`/`KAUH`/`BRACETS`, there is **0% pretraining leakage**, yet the model already understands universal sound physics (impulses, harmonics, tonal whistles, noise separation).
   - Independently confirmed by **NTT Labs' INTERSPEECH 2025 (`M2D+Resp`)** paper (which tested 21 foundation models and proved AudioSet pretraining outperforms smaller respiratory-only corpora) AND **2026 `Lung-SRAD`**, which also uses **`Audio DASS`** as its respiratory backbone!

---

## 3. Step-by-Step: How Data Flows Through `Audio DASS-Small` During Fine-Tuning

```text
Clean 4 kHz Lung Audio Clip (5.0s, 100-1,950 Hz Bandpass Cleaned): (B, 1, 20000)
   │
   ▼  1. KaldiLogMelExtractor (GPU, exact match to AudioSet pretraining!)
         • Resamples cleanly to Audio DASS's expected 16 kHz Kaldi grid (128 Mel bins x 512 frames)
         • Note: Audio already contains ONLY clean 100-1,950 Hz lung sounds (no high-Hz noise!)
   │
   ▼  2. Audio DASS-Small Backbone (29.5M params, VMamba State-Space Blocks + LayerNorm)
         • Outputs rich 768-dimensional acoustic summary vector: (B, 768)
   │
   ├──► 3A. Main Disease Head: Linear(768 -> 3) -> [Healthy, COPD, Pneumonia]
   │
   └──► 3B. Auxiliary Concept Head: Linear(768 -> 2) -> [Crackle, Wheeze] (ICBHI only!)
```

---

## 4. Exact 5-Fold Leak-Free Fine-Tuning Recipe (Why Every Setting Matters)

We trained **5 completely independent Teachers** — **one Teacher per fold (`Fold 1` through `Fold 5`)** using `StratifiedGroupKFold(n_splits=5, seed=0)` stratified by `hospital + disease`:
- **CRITICAL ZERO-LEAKAGE RULE:** Fold `k`'s Teacher **NEVER sees Fold `k`'s Validation or Test patients!** Later in Stage 5A/5B, Fold `k`'s Student ONLY learns from Fold `k`'s Teacher — guaranteeing `0%` cross-fold leakage across all `190` unseen patients!

### Two-Phase Fine-Tuning Schedule (`12` Total Epochs per Fold)
1. **Phase 1 — Head Warmup (`Epochs 1–2`, Backbone Frozen, `lr = 1e-3`):**
   - We freeze the `29.5M` pretrained Audio DASS weights and train **only** the new 3-class disease head + 2-class crackle/wheeze head.
   - *Why?* Random head weights produce huge gradients at Epoch 1; freezing the backbone for 2 epochs protects the pretrained AudioSet knowledge from getting scrambled!
2. **Phase 2 — Full Backbone Unfreeze (`Epochs 3–12`, `lr = 1.5e-5`, Cosine Decay, `wd = 0.08`):**
   - We unfreeze the entire `Audio DASS` backbone with a tiny, gentle learning rate (`1.5e-5`) so it adapts smoothly to stethoscope acoustics without forgetting its pretrained feature space.
3. **Imbalance & Loss Recipe:**
   - **Patient-Capped `WeightedRandomSampler`** (`dampen_power=0.5`, `max_patient_ratio=8.0`) so rare Pneumonia is seen regularly without memorizing tiny KAUH recordings.
   - **`LogitAdj-CE(tau=0.35, label_smoothing=0.05) + 0.20 * Aux-BCE(Crackle/Wheeze)`** — exact same clinical loss later reused in Stage 5A!
4. **Best Checkpoint Selection (Zero Test Leakage!):**
   - Picked strictly by highest **Validation** `0.5 * Val_AUROC + 0.5 * Val_Macro_F1` — Test patients are locked away until the fold finishes!

---

## 5. Verified 5-Fold Teacher Results (`190` Unseen Patients) & Packaging for Distillation

| Evaluation Scope | Accuracy | **Macro-F1** | **AUROC** | Pneumonia Recall | Official ICBHI Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **5-Fold Pooled (`190` Unseen Pts, Argmax)** | **`77.37%`** (`147/190`) | **`0.6716`** *(Mean `0.6764 ± 0.070`)* | **`0.8680`** *(Mean `0.8772 ± 0.056`)* | `47.1%` (`8/17`) | **`88.24%`** |

### What Gets Saved Into `stage5_audio_dass_teachers_5fold.zip`
After all 5 folds finish, we package **10 exact files** into `stage5_audio_dass_teachers_5fold.zip` (`510.3 MB` on Drive):
- `teacher_audio_dass_fold_1_best.pth` … `teacher_audio_dass_fold_5_best.pth` (`112.71 MB` each)
- `fold_1_oof.json` … `fold_5_oof.json` (each storing the exact list of unseen Test patient IDs for that fold!)

When Stage 5A starts Fold `k`, it runs an automatic **`assert student_test_patients == teacher_oof_test_patients`** check — making cross-fold leakage mathematically impossible!

---

## 6. Verified 3-Class vs. 4-Class Teacher Fine-Tuning Proof (Why We Excluded `Other`!)

To prove whether a massive `29.5M` (`112.71 MB`) pretrained Teacher could handle the mixed **`Other`** class (`Asthma`, `URTI`, `Bronchiectasis`, `Heart Failure`, etc.), we ran the **exact same `Audio DASS-Small` fine-tuning pipeline** on **all 4 classes** (`Healthy / COPD / Pneumonia / Other`, Folds 1–4 = `249` unseen patients, `0` leakage):

| Teacher Fine-Tuning Mode (Clean `4 kHz`, `29.5M` `Audio DASS-Small`, FP32) | Unseen Patients | Accuracy | **Pooled Macro-F1** | **AUROC** | Healthy / COPD Recall | Pneumonia Recall (Precision) | `Other` Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **3-Class Teacher (`Healthy / COPD / Pneumonia`, 5 Folds — USED FOR KD)** | `190` pts | **`77.37%`** (`147/190`) | **`0.6716`** | **`0.8680`** | `76.5%` / **`83.8%`** | **`47.1%`** (`8/17`) | *(Excluded; handled by `0.65` Gate)* |
| **4-Class Teacher (`H / C / P / Other`, Folds 1–4 — Diagnostic Proof)** | `249` pts | `62.65%` (`156/249`, **`-14.72%`**) | `0.5584` *(Mean `0.5520`, **`-0.1132`**)* | `0.8251` *(Mean, `-0.0429`)* | `71.2%` / `61.3%` *(`-22.5%` COPD!)* | `35.7%` (`5/14`, **`13.9%` Prec — `31` FP!**) | `63.1%` (`65/103` — `38/103` scattered) |

**What the 4×4 Confusion Matrix (`249` pts) proved beyond doubt:**
- **`20 out of 80` COPD patients (`25.0%`)** were pulled into `Other` (because Asthma inside `Other` produces identical high-pitched wheezes to COPD!), dropping COPD recall from `83.8%` down to `61.3%`.
- **`38 out of 103` `Other` patients** scattered across all 3 target classes (`15` into Healthy, `7` into COPD, `16` into Pneumonia) — crashing Pneumonia Precision to **`13.9%`** (`5` true positives vs. `31` false positives!).
- **Conclusion:** Even a `112.71 MB` AudioSet-pretrained Mamba Teacher drops **`-14.72%` Accuracy** and **`-0.1132` Macro-F1** when forced to learn a catch-all `Other` bucket. Distilling from a **clean 3-Class Teacher** and protecting unknown/borderline patients with our **`0.65` Confidence Referral Gate (`UNCERTAIN_REFER_TO_DOCTOR`)** is mathematically and clinically superior!

---

## 7. Why We Do NOT Stop Here (Why Stage 5A & 5B Are Required)
Even though `Audio DASS-Small` is a strong diagnostic Teacher (`77.37%` Acc, `0.8680` AUROC, `88.24%` ICBHI):
- **Disk Size:** `112.71 MB` *(fails our `< 1 MB` rural-clinic audio budget by `> 112×`!)*
- **CPU Speed:** `> 1,500 ms` per 5-second clip *(fails our `< 500 ms` rural-clinic latency target by `> 3×`!)*

So in the next two stages (`Stage 5A` → `Stage 5B`), we distill this Teacher's knowledge into our **`1.21M` Compact Student Mamba (`4.66 MB`, `34 ms`)** and quantize it to **`0.438 MB`, `47.7 ms`** in 1.58-bit ternary — **matching and even slightly beating the `257×` larger Teacher (`0.6784` vs `0.6716` Macro-F1)!**
