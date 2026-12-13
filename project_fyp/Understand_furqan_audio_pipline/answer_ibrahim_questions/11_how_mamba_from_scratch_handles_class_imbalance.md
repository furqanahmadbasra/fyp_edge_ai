# How Our Mamba From-Scratch Pipeline Handles Class Imbalance (Simple Teaching Guide + Research Papers)

> **Scope:** Strictly our **clean `4 kHz` FP32 Mamba From-Scratch pipeline** ([mamba_v2_slaney_logmel_cnn_4khz_scratch_colab_pipeline.ipynb](file:///D:/0_fyp/project_fyp/audio_pipeline/final_organized_ipynb_pipelines/ipynb_files_our_fyp_pipline/mamba_v2_slaney_logmel_cnn_4khz_scratch_colab_pipeline.ipynb)) — **no Knowledge Distillation and no Quantization**.  
> **Purpose:** Teach you clearly *what* our imbalance problem is, *how* our Mamba training loop fixes it step-by-step, *what actually happens inside 1 epoch*, *why it is 100% scientifically valid (NOT cheating)*, and the **exact peer-reviewed research papers** backing every single choice.

---

## 1. First: Understand the Imbalance Problem

Across our 3 hospitals (`ICBHI + KAUH + BRACETS`), we have **`190` unique patients**:

| Disease Class | Unique Patients (`190` Total) | Share of Patients | Risk Without Balancing |
|---|---:|---:|---|
| **COPD** *(Majority)* | **`105`** | **`55.3%`** | Model gets lazy and guesses `COPD` too often |
| **Healthy** *(Medium)* | **`68`** | **`35.8%`** | Moderate representation |
| **Pneumonia** *(Rare Minority)* | **`17`** | **`8.9%`** | Model ignores Pneumonia completely (0% recall!) |

There is also a **second hidden imbalance**:
- Some `COPD` patients have **`100+` five-second audio chunks**, while other patients only have **`5` chunks**.
- If you train a neural network naively on raw chunks, `COPD` dominates every batch and the model can get `~60%+` accuracy just by ignoring rare `Pneumonia` — which is clinically dangerous!

---

## 2. How Our Mamba From-Scratch Pipeline Fixes Imbalance (5-Layer Defense)

Instead of relying on one fragile trick, we combine **five scientifically proven protections** from data loading all the way to evaluation:

### Protection 1: Dampened `WeightedRandomSampler` (`power = 0.5`, `max_patient_ratio = 8.0`)
- **What it does:** During **training only**, instead of drawing random chunks (which would flood every batch with `COPD`), we give rare `Pneumonia` chunks a higher probability of being picked.
- **Why `power = 0.5` (Square-Root Dampening) instead of `1.0` (Full Oversampling)?**
  - Full `1.0` class-balanced sampling forces `33% / 33% / 33%` batches, which repeats the same few `Pneumonia` chunks `6×–8×` every epoch and causes rapid **memorization (overfitting)**.
  - Square-root sampling (`power = 0.5`) boosts `Pneumonia` **gently** (`~2×–3×`), giving the network enough `Pneumonia` examples in every batch without ruining feature learning!
- **Why `max_patient_ratio = 8.0`?**
  - Caps how much weight any single patient's recordings can carry, so one patient with `100` clips cannot drown out `10` other patients who only have `5` clips each.

### Protection 2: Logit-Adjusted Cross-Entropy Loss (`tau = 0.35`, `label_smoothing = 0.05`)
- **What it does:** Strictly from the **training fold**, we compute the patient-level class probabilities (`pt_priors ≈ [0.36, 0.55, 0.09]`) and add a prior offset inside the training loss:
  ```python
  loss_cls = CrossEntropyLoss(logits + 0.35 * log(pt_priors), y)
  ```
- **In simple English (Why this works so well):**
  - Because `log(0.09)` (`-2.41`) is much more negative than `log(0.55)` (`-0.60`), adding `0.35 * log(prior)` **deliberately pulls `Pneumonia`'s score down during training**.
  - To get a low loss on a true `Pneumonia` clip, Mamba is **forced to push its `Pneumonia` features much stronger** to climb over that penalty!
  - At **validation/test time**, we turn off that offset — so rare `Pneumonia` is no longer crushed by majority `COPD`!
- **Why `label_smoothing = 0.05`?**
  - Stops the model from becoming `99.9%` overconfident on a small `190`-patient dataset, producing smoother, better-calibrated probabilities.

### Protection 3: SpecAugment + Auxiliary Crackle/Wheeze Loss (`0.20 * Aux-BCE`)
- **SpecAugment (`freq_mask = 8`, `time_mask = 12`):** Every time a training spectrogram (`50–2,000 Hz` Slaney Log-Mel) is loaded, we randomly mask tiny frequency and time strips. Even if a rare `Pneumonia` chunk is picked twice in an epoch, **it looks slightly different every single time**, blocking memorization!
- **Auxiliary Multi-Task Supervision (`0.20 * Aux-BCE`):** On ICBHI clips, a small auxiliary head predicts clinical **Crackle** and **Wheeze** labels alongside the 3-class diagnosis — forcing Mamba to learn real lung-sound acoustics instead of class-count shortcuts.

### Protection 4: Hierarchical Patient-Level Averaging (`Chunk → Channel → Recording → Patient`)
- During validation and testing, we average chunk logits inside each recording, then average all recordings for each patient.
- **Why?** So a `COPD` patient with `100` chunks gets **exactly 1 vote**, and a `Pneumonia` patient with `5` chunks also gets **exactly 1 equal vote**.

### Protection 5: Fair Imbalance-Aware Scoring (`0.5 * Macro-F1 + 0.5 * AUROC`) + Val-Only Calibration (`tau*`)
- We **never** choose the best model using plain Accuracy (which rewards guessing `COPD`).
- We select checkpoints using **`0.5 * Val Macro-F1 + 0.5 * Val AUROC`**, where `Healthy`, `COPD`, and rare `Pneumonia` each count **equally (`1/3`)**.
- Strictly on the **Validation fold** (never touching test data!), we also search a Pneumonia probability cutoff `tau* ∈ [0.10, 0.45]` to check whether a lower threshold catches more rare `Pneumonia` patients safely.

---

## 3. What Actually Happens Inside 1 Epoch? (Clearing Up the "3 Patients" Confusion!)

A very common question is: *"Wait — earlier you said 3–4 Pneumonia patients. Are we training on only 3 patients and repeating them over and over?"*

**NO! Look at how our `17` Pneumonia patients are split inside Fold 1:**
- **Training Fold:** **~`10–11` Pneumonia patients** (`~250–350` five-second audio chunks)
- **Validation Fold:** **~`3–4` Pneumonia patients** *(never trained on)*
- **Unseen Test Fold:** **~`3–4` Pneumonia patients** *(never trained on)*

So `3–4` is the number of **Unseen Test** Pneumonia patients per fold — during training, Mamba learns from **`~10–11` Pneumonia patients** (hundreds of 5-second clips).

### Inside 1 Training Batch of `32` Chunks:
| Sampling Setup | Typical `32`-Chunk Batch Composition | What Happens |
|---|---|---|
| **Raw Imbalanced (No Sampler)** | `~20 COPD` \| `~10 Healthy` \| **`~2 Pneumonia`** | Gradients are dominated by COPD; Pneumonia is ignored |
| **Our Dampened Sampler (`power=0.5`)** | `~14 COPD` \| `~11 Healthy` \| **`~7 Pneumonia`** | Every batch has strong signal for all 3 classes |

- Because `WeightedRandomSampler(..., replacement=True)` draws `~4,400` chunks per epoch, a rare `Pneumonia` chunk gets picked roughly **`2×–3×` inside one epoch** (each time with **fresh random SpecAugment** so the model never sees the identical spectrogram twice!), while some `COPD` chunks are skipped in one epoch and picked in the next.
- During **Validation** and **Testing**, **nothing is ever repeated or oversampled** — every unseen patient is evaluated cleanly **once**.

---

## 4. Is This Scientifically Correct, or Is It "Cheating"?

**It is 100% scientifically CORRECT — NOT cheating at all!**

| Practice | Status | Why? |
|---|---|---|
| **Patient-disjoint split FIRST → `WeightedRandomSampler` ONLY on Training fold** *(What WE did)* | **100% VALID (Gold Standard)** | Validation & Test patients remain completely unseen, un-oversampled, and have **`0` patient overlap**. Balancing the training loss/batches is standard clinical ML practice. |
| **Oversampling / duplicating chunks BEFORE splitting Train & Test** *(What we STRICTLY AVOIDED)* | **CHEATING (Data Leakage!)** | Copies of the same patient end up in both Train and Test, producing fake `98–99%` accuracy that collapses on real hospital patients. |

---

## 5. Peer-Reviewed Research Papers Backing Every Single Technique We Used

If an examiner asks *"Where did these imbalance techniques come from?"*, every single one is backed by a landmark top-tier paper:

| Technique Used in Our Mamba Pipeline | Landmark Research Paper | Verified Link |
|---|---|---|
| **Logit-Adjusted Cross-Entropy (`logits + tau * log(prior)`)** | **Menon et al. (Google Research, *ICLR 2021*)** — *Long-Tail Learning via Logit Adjustment* *(Proves shifting training logits by $\tau \log \pi_y$ is statistically optimal for balanced error on rare classes!)* | https://arxiv.org/abs/2007.07314 |
| **Square-Root Dampened Sampling (`power = 0.5` vs `1.0`)** | **Kang et al. (Facebook AI Research, *ICLR 2020*)** — *Decoupling Representation and Classifier for Long-Tailed Recognition* *(Directly compares instance-balanced, class-balanced `q=1.0`, and square-root `q=0.5` sampling — proving gentle square-root sampling preserves better feature representations without overfitting rare classes!)* | https://arxiv.org/abs/1910.09217 |
| **SpecAugment (Time & Frequency Masking on Log-Mel)** | **Park et al. (Google Brain, *INTERSPEECH 2019*)** — *SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition* *(Standard spectrogram regularization preventing memorization when rare clips are revisited.)* | https://arxiv.org/abs/1904.08779 |
| **Label Smoothing (`0.05`)** | **Müller, Kornblith & Hinton (*NeurIPS 2019*)** — *When Does Label Smoothing Help?* *(Proves mild label smoothing tightens class clusters and improves probability calibration.)* | https://arxiv.org/abs/1906.02629 |
| **Strict Patient-Disjoint Splitting (Zero Leakage)** | **Rocha et al. (*Physiological Measurement, 2019*)** — *An open access database for the evaluation of respiratory sound classification algorithms* *(Official ICBHI protocol requiring zero patient overlap between train and test.)* | https://doi.org/10.1088/1361-6579/ab03ea |

---

## 6. 20-Second Defense Summary (Say This Out Loud)
> *"Because Pneumonia makes up only 9% (`17/190`) of our multi-hospital patients, we split strictly by patient first (`0` leakage) and then apply two complementary, training-only long-tail techniques from ICLR literature: gentle square-root `WeightedRandomSampler` (`power = 0.5`, Kang et al., ICLR 2020) paired with fresh `SpecAugment` so rare clips are never memorized, plus `Logit Adjustment` (`tau = 0.35`, Menon et al., ICLR 2021) inside the loss. Validation and Test sets are never oversampled, and every patient gets exactly one equal vote evaluated via `Macro-F1` and `AUROC`."*
