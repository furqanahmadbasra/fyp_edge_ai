# Separate Log: What Did NOT Work & Why We Dropped It (Short Plain-English Summary)

> **Purpose of this separate file:** Keep all rejected ideas, early bugs, and failed experiments **completely out of our main selected-pipeline guides**, while still giving you a crisp, honest reference if an advisor or panel examiner asks *"Did you try X? Why didn't you use it?"*

*(Note: Flawed early `16 kHz` runs and NaN-crashed runs are deliberately NOT reported in our main comparison tables — they are summarized briefly here only as engineering lessons!)*

---

## 1. Data & Preprocessing Mistakes We Caught and Dropped

| What We Tried / Found | Why It Failed or Was Wrong | How Our Final Pipeline Fixed It |
| :--- | :--- | :--- |
| **Upsampling everything to `16 kHz`** *(early prototypes)* | KAUH stethoscopes natively record at `4,000 Hz`. Upsampling `4×` to `16,000 Hz` created `75%` empty silence above `2 kHz`, acting as a hospital shortcut and wasting `4×` compute. | Standardized all 3 hospitals natively to **`4,000 Hz`** (Nyquist = `2,000 Hz`, covering `99.95%+` of lung sounds). |
| **Keeping `KAUH_005`, `KAUH_007`, `KAUH_076`** | `005/007` were "Heart Failure + COPD" (wet crackles mislabeled as pure COPD); `076` ("Healthy") was **100% bitwise identical** to `KAUH_077` ("Asthma")! | Excluded all 3 via automated QC assertion (`190` clean patients, `0` duplicates). |
| **Including `RespiratoryDatabase@TR`** | Non-standard sensor data heavily skewed toward COPD; did not match clinical digital stethoscope recordings. | Dropped; kept **3 clean stethoscope hospitals** (`ICBHI`, `KAUH`, `BRACETS`). |
| **Wrap-Around Audio Padding** *(early runs)* | Repeating short breath clips to fill `5.0 s` created artificial periodic rhythm artifacts. | Replaced with **uniform zero-padding + `valid_samples` masking** in pooling. |

---

## 2. Frontend Ideas We Tested and Dropped

| What We Tried | Why It Failed / Underperformed | What Replaced It |
| :--- | :--- | :--- |
| **Early `16 kHz` `SincNet` (`k=251`, `80` filters)** | Violated the `63.75 Hz` Rayleigh limit, crushed passband loudness to `0.215`, cutoffs froze (`< 0.01 Hz`), crashed ONNX export (`aten::sinc`), and took `> 1,150 ms` on CPU (failed `< 500 ms` target!). | **`4 kHz` Slaney Log-Mel (`50–2,000 Hz`, `64` bins)** |
| **First Fixed `4 kHz` `SincNet` run (`16_59` log)** | Aggressive `10×` LR (`1e-2`) + `torch.abs()` inside FP16 autocast exploded to **`NaN` at Epoch 4**. | Fixed in strict FP32 + smooth `sqrt(x^2+1e-6)` + `lr=2e-3` (`17_44` run) for a clean test. |
| **Clean Fixed `4 kHz` `SincNet` + GroupNorm CNN** *(with both Mamba & `Transformer v3`)* | Worked cleanly (`~24–27 Hz` cutoff shift), **but** `SincNet+Mamba` was `3×` slower (`110.3 ms`) with lower Fold-1 F1 (`0.6518`), `SincNet+Transformer v3` collapsed COPD recall to **`55%`**, and `aten::sinc` still breaks ONNX export! | **`4 kHz` Slaney Log-Mel** (`34–47.7 ms`, `0.8322` Fold-1 F1, clean ONNX!) |
| **Option 4 Dual-Window STFT (`16 ms + 128 ms`)** *(both Scratch & Distilled)* | `16 ms` MaxPool amplified harmless stethoscope clicks in Healthy clips (`50%` Healthy recall from scratch!), and even WITH Teacher Distillation it was **`2.66×` slower (`90.4 ms`)** and scored **lower on every metric** than Single-Window `64 ms` Slaney Log-Mel (`83.78%` vs `86.49%` Acc; `0.7093` vs `0.8598` Cal F1)! | **Single-Window `64 ms` Slaney Log-Mel** (natural denoising + fastest!) |
| **Pure Log-Mel → Mamba (NO `Conv1d` Stem)** | Without a lightweight local `Conv1d` stem, Mamba received too-long noisy frame sequences directly, hurting AUROC (`-3.2%`), Healthy recall (`-12.8%`), and CPU speed (`2×` slower). | **`2-Layer GroupNorm Conv1d Stem`** (`157 → 79` steps) before Mamba. |

---

## 3. Backbone, Training & Compression Ideas We Tested and Dropped

| What We Tried | Why We Dropped It | What Replaced It |
| :--- | :--- | :--- |
| **Pretrained 2D Lung CNN (`OPERA-CE`, `EfficientNet-B0`)** | Even though pretrained on `136k` lung clips, its **`BatchNorm2d`** layers drifted severely across our 3 hospital stethoscopes — collapsing to **`53.16%` Acc / `0.4700` Macro-F1** (Fold 2 = `35%`)! | **`LayerNorm`/`GroupNorm` Mamba** (`Audio DASS` Teacher `0.6716` F1 → Student **`0.6784` F1**!). |
| **Parameter-Matched `Transformer v2` (Scratch, `1.21M`)** | Fast on short `79`-step FP32 CPU (`18.1 ms`), **but** unstable across folds (Fold 2 crashed to **`60.0%` Acc / `0.528` F1**; `19` Pneumonia false positives) and scales quadratically $O(T^2)$. | **Linear $O(T)$ Bidirectional Mamba + KD + 1.58-Bit QAT** (`80.36%` 3-fold Acc, `0.438 MB`). |
| **Uncapped `Hospital × Class` Oversampling + `MixStyle` (`Run 16`)** | Repeating tiny KAUH clips `10×` made the model memorize individual KAUH patients and collapse Pneumonia recall. | **Patient-Capped `WeightedRandomSampler` (`max_patient_ratio = 8.0`) + Logit Adjustment (`tau = 0.35`)**. |
| **Deploying `Audio DASS-Small` Teacher Directly** | Great accuracy (`77.37%` / `0.6716` F1), **but** `112.71 MB` and `> 1,500 ms` on CPU — unusable on an offline rural clinic laptop. | **Knowledge Distillation → `1.21M` Student Mamba** (Teacher deleted at deployment!). |
| **Blind 8-Bit Dynamic PTQ (`Stage 5B Part 1`)** | Zero retraining caused uncompensated rounding noise: Accuracy dropped `-5.26%` (`70.00%`), Macro-F1 dropped `-3.62%` (`0.6208`), and size stayed `1.75 MB` (`> 1 MB` audio limit!). | **Gradual 1.58-Bit Ternary QAT + KD (`Stage 5B Part 2`):** **`0.438 MB` (`10.63×` smaller), `47.7 ms`, `0.6784` Macro-F1 (#1 overall!)**. |

---

## 4. Also Tried, and Points an Examiner May Raise

| Item | What the files show | How to say it |
| :--- | :--- | :--- |
| **4-class model with an "Others" class (14–17 Oct)** | `code/audio/output_of_runnings/final_unseen_test_results.txt`: early single-split runs (19 test patients, only **4** "Others"). Two runs predicted COPD for everyone; the best 4-class run reached macro-F1 0.558 with Others 1/4. The team then moved to 3 classes (Healthy, COPD, Pneumonia). The 2,296 "Others" chunks (asthma, URTI, bronchiectasis, bronchiolitis, ...) are still in the processed archive with label 3. | "Others was tried on an early, much weaker model with only 4 test patients, so that result says little. It has not been re-tested with the current pipeline; re-adding it as a fourth class is planned work." Do not say "Others cannot be learned". |
| **CPU time of SincNet + Mamba** | The same fixed-SincNet architecture was timed at **51.3 ms** (16:59 run) and **110.3 ms** (17:44 run). | Quote CPU times as single measurements on a shared Colab CPU. "SincNet is 3× slower" rests on one of those two timings. |
| **Transformer vs Mamba on CPU** | Transformer v2 (Slaney Log-Mel, 1.21M) runs in **18.1 ms**, our FP32 Mamba student in **34.0 ms** (79 time steps). | Mamba's advantage is linear scaling with sequence length and stable 5-fold results, not CPU speed at 79 steps. |
| **Ternary speed** | The 1.58-bit model (47.7 ms) is slower than FP32 (34.0 ms) because plain PyTorch has no ternary kernels; FP32 and INT8 were timed in earlier sessions. | The gain today is size (0.438 MB). Speed needs a ternary kernel (e.g. bitnet.cpp) and is future work. |
