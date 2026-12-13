# 07. Mamba From-Scratch Pipeline & How We Handle Class Imbalance (With Research Papers)

> **Position in Pipeline:** **Chapter 07 of 14** — Explains our clean `4 kHz` **FP32 Mamba From-Scratch** pipeline ([mamba_v2_slaney_logmel_cnn_4khz_scratch_colab_pipeline.ipynb](file:///D:/0_fyp/project_fyp/audio_pipeline/final_organized_ipynb_pipelines/ipynb_files_our_fyp_pipline/mamba_v2_slaney_logmel_cnn_4khz_scratch_colab_pipeline.ipynb) — **no Knowledge Distillation, no Quantization**), how we solve the `105 COPD / 68 Healthy / 17 Pneumonia` class imbalance, what actually happens inside 1 epoch, why it is 100% scientifically valid (NOT cheating), and the 5 peer-reviewed papers backing every step.

---

## 1. The Imbalance Challenge in Our Clean `4 kHz` Cohort

Out of `190` unique patients across 3 hospitals:
- **COPD:** `105` patients (`55.3%` — majority)
- **Healthy:** `68` patients (`35.8%` — medium)
- **Pneumonia:** `17` patients (`8.9%` — rare minority!)

On top of that, some COPD patients have `100+` five-second audio chunks while other patients only have `5`. Without proper balancing, a from-scratch neural network gets lazy, predicts `COPD` almost every time, and misses `Pneumonia`.

---

## 2. Our 5-Layer Imbalance Defense (Training-Only Balancing, Untouched Test Set)

### Step 1: Dampened `WeightedRandomSampler` (`power = 0.5`, `max_patient_ratio = 8.0`)
- Gives rare `Pneumonia` chunks a higher probability of being picked in each training batch.
- **Why `power = 0.5` (Square-Root Dampening) instead of `1.0`?** Full `1.0` oversampling repeats the same few Pneumonia chunks `6×–8×` per epoch and causes overfitting. Square-root dampening boosts Pneumonia **gently** (`~2×–3×`).
- **Why `max_patient_ratio = 8.0`?** Prevents one patient with `100` recordings from dominating the epoch.

### Step 2: Logit-Adjusted Cross-Entropy Loss (`tau = 0.35`, `label_smoothing = 0.05`)
- Computes patient-level class priors (`pt_priors ≈ [0.36, 0.55, 0.09]`) strictly from the **training fold** and shifts training logits:
  ```python
  loss_cls = CrossEntropyLoss(logits + 0.35 * log(pt_priors), y)
  ```
- Because `log(0.09)` is much more negative than `log(0.55)`, the loss deliberately lowers `Pneumonia`'s logit during training — forcing Mamba to learn stronger `Pneumonia` features to pass the bar. At test time the offset is removed so majority `COPD` no longer drowns out rare `Pneumonia`.
- `label_smoothing = 0.05` prevents overconfident (`99.9%`) predictions on small clinical data.

### Step 3: SpecAugment + Auxiliary Crackle/Wheeze Loss (`0.20 * Aux-BCE`)
- **SpecAugment (`freq_mask = 8`, `time_mask = 12`):** Randomly masks tiny frequency and time strips on the `50–2,000 Hz` Slaney Log-Mel spectrogram every time a clip is picked — so revisited rare clips **never look identical twice**.
- **`0.20 * Aux-BCE`:** Predicts ICBHI **Crackle** & **Wheeze** clinical biomarkers alongside the 3 diseases, grounding Mamba in real lung acoustics.

### Step 4: Hierarchical Patient-Level Averaging (`Chunk → Channel → Recording → Patient`)
- Averages chunk logits per recording, then per patient — guaranteeing a COPD patient with `100` chunks and a Pneumonia patient with `5` chunks each get **exactly 1 equal vote**.

### Step 5: Fair Scoring (`0.5 * Macro-F1 + 0.5 * AUROC`) + Validation-Only Calibration (`tau*`)
- Best checkpoints (eligible from Epoch ≥ 8 out of 30 epochs) are chosen by **`0.5 * Val Macro-F1 + 0.5 * Val AUROC`** (where all 3 classes count equally), never plain Accuracy.
- Optional Pneumonia threshold calibration (`tau* ∈ [0.10, 0.45]`) is tuned strictly on the **validation fold** (`0` test leakage).

---

## 3. What Actually Happens Inside 1 Epoch? (And Why It Is NOT Cheating!)

- **Clearing up the "3–4 Pneumonia patients" number:** Out of `17` Pneumonia patients, **~`10–11` patients** (`~250–350` five-second chunks) are in **Training**, `3–4` are in **Validation**, and `3–4` are in **Unseen Test**.
- **Inside one batch of `32` chunks:**
  - Without sampler: `~20 COPD | ~10 Healthy | ~2 Pneumonia` *(model ignores Pneumonia)*
  - With our `power = 0.5` sampler: `~14 COPD | ~11 Healthy | ~7 Pneumonia` *(balanced gradients!)*
- A rare Pneumonia chunk is picked roughly **`2×–3×` per epoch**, each time with **fresh random SpecAugment** so it cannot be memorized.
- **Is this cheating? NO — 100% scientifically valid!**
  - Balancing happens **strictly inside the Training fold AFTER patient-disjoint splitting**.
  - Validation and Test patients are **never repeated, never oversampled, and have `0` overlap** with Training.
  - *(Cheating would be oversampling BEFORE splitting Train/Test, which leaks the same patient into both sets — something we strictly prohibit with automated assertions!)*

---

## 4. Peer-Reviewed Research Papers Backing Every Step

| Technique | Landmark Paper & Venue | 1-Line Proof | Link |
|---|---|---|---|
| **Logit Adjustment (`tau=0.35`)** | **Menon et al. (Google Research, *ICLR 2021*)** — *Long-Tail Learning via Logit Adjustment* | Proves shifting training logits by $\tau \log(\text{prior})$ is statistically optimal for rare classes. | https://arxiv.org/abs/2007.07314 |
| **Square-Root Sampler (`power=0.5`)** | **Kang et al. (Facebook AI, *ICLR 2020*)** — *Decoupling Representation and Classifier for Long-Tailed Recognition* | Proves gentle `q=0.5` square-root sampling avoids tail-class overfitting compared to `q=1.0`. | https://arxiv.org/abs/1910.09217 |
| **SpecAugment** | **Park et al. (Google Brain, *INTERSPEECH 2019*)** — *SpecAugment* | Random time/frequency masking prevents memorization on repeated spectrogram clips. | https://arxiv.org/abs/1904.08779 |
| **Label Smoothing (`0.05`)** | **Müller, Kornblith & Hinton (*NeurIPS 2019*)** — *When Does Label Smoothing Help?* | Prevents overconfidence and improves probability calibration on small datasets. | https://arxiv.org/abs/1906.02629 |
| **Patient-Disjoint Split First** | **Rocha et al. (*Physiological Measurement, 2019*)** — *ICBHI 2017 Database* | Official clinical rule: split strictly by patient before any training balancing. | https://doi.org/10.1088/1361-6579/ab03ea |

---

## 5. Verified Final Clean `4 kHz` From-Scratch Results (**3-Class vs. 4-Class Proof** — Full Precision `32-Bit FP32`, `NO` Teacher / `NO` Distillation)

Running our exact Final Clean `4 kHz` `Mamba v2` From-Scratch pipeline (**Full Precision `32-Bit FP32`, `NO` Teacher, `NO` Knowledge Distillation, `NO` Quantization**) on Google Colab L4 gave two super-clean scientific benchmarks:

| Experiment (**Final Clean `4 kHz` Dataset — NOT `16 kHz`**, `0` Leakage) | Accuracy | Argmax Macro-F1 | Val-Calib Macro-F1 | Macro AUROC | ECE *(Confidence Error)* | Per-Class Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **3-Class `Mamba v2` Scratch** *(`Healthy / COPD / Pneumonia`, `5` Folds, `190` pts, Full Precision FP32, NO KD)* | **`72.11%`** (`137/190`) | **`0.5693`** | **`0.6242`** | **`0.8448`** | **`0.0587`** | `H: 72.1%`, `C: 81.0%`, `P: 17.6%` Arg / `52.9%` Cal |
| **4-Class `Mamba v2` Scratch** *(`Healthy / COPD / Pneumonia / Other`, `3` Folds, `185` pts, Full Precision FP32, NO KD)* | `51.35%` (`95/185`) | `0.4552` | `0.4648` | `0.7596` | `0.1628` | `H: 60.0%`, `C: 59.3%`, `P: 25.0%`, `Other: 45.6%` (`43/79` scattered!) |

**Two Key Takeaways From Scratch:**
1. **3 Classes Beat 4 Classes by `+20.76%` Accuracy (`+0.1141` F1):** Mixing Asthma, URTI, Bronchiectasis, and Heart Failure into one `Other` bucket confuses the classifier and triples calibration error (`ECE 0.1628`).
2. **Why We Still Needed Knowledge Distillation (Chapter 08–12):** Even with our 5-layer imbalance defense, training `1.21M` Mamba from scratch on only `~10` Pneumonia patients/fold caps Argmax Macro-F1 at `0.5693` (`17.6%` Argmax Pneumonia). Adding our `Audio DASS` Teacher + `1.58-Bit` QAT later lifts the **exact same `1.21M` architecture** to **`77.37%` Acc, `0.6784` Macro-F1, `52.9%` Argmax Pneumonia, and `0.438 MB`**!

---

**Next Chapter:** [08_how_we_trained_our_5fold_audio_dass_teacher.md](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/08_how_we_trained_our_5fold_audio_dass_teacher.md) — Why we trained a 5-fold pretrained `Audio DASS-Small` Teacher to overcome the small-dataset ceiling of training from scratch.
