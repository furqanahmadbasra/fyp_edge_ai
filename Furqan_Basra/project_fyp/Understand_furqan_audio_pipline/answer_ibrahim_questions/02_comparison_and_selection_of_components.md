# 2. Comparison and Selection of Components (Why We Chose Each Piece & Rejected Alternatives)

> **Purpose of this guide:** Explain **every major design choice** in our audio pipeline in simple English — backed **ONLY by our clean `4 kHz`, zero-leakage experiments** (early flawed `16 kHz` prototypes are mentioned only for context and excluded from all comparison tables!).

---

## 1. Frontend Choice: `4 kHz` Slaney Log-Mel vs. Fixed `4 kHz` `SincNet` vs. Option 4 Dual-Window STFT

### Why We Excluded Early `16 kHz` Prototypes First
Early prototypes ran at `16 kHz` (`80,000` samples), which artificially upsampled native `4 kHz` KAUH recordings by `4×`, violated the `63.75 Hz` Rayleigh limit in `SincNet`, had frozen cutoffs (`< 0.01 Hz`), included `3` duplicate KAUH patients, and ran in `> 1,150 ms` on CPU. We rebuilt everything cleanly at **`4 kHz`** (`190` clean patients, `0` duplicates, `0` leakage) and test all frontends fairly at `4 kHz` below!

### Valid Clean `4 kHz` Head-to-Head (`Fold 1`, `37` Exact Same Unseen Patients)

| Clean `4 kHz` Frontend Tested (`Fold 1`, `37` Pts) | Training Mode | CPU Speed (5s) | Accuracy | **Macro-F1** | AUROC | Pneumonia (`3` pts) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Fixed `4 kHz` Raw `SincNet` + CNN + Mamba** | Scratch | `110.3 ms` | `78.38%` | `0.6518` | `0.8884` | `33.3%` | **REJECTED** *(3× slower, breaks ONNX)* |
| **Option 4 Dual-Window STFT (`16ms+128ms`) + Mamba** | Scratch | `52.1 ms` | `70.27%` | `0.5709` | `0.9082` | `33.3%` | **REJECTED** *(`16ms` clicks hurt Healthy)* |
| **Option 4 Dual-Window STFT (`16ms+128ms`) + Mamba** | Distilled | `90.4 ms` | `83.78%` | `0.8142` | `0.9232` | `100.0%` | **REJECTED** *(2.66× slower, below 5A)* |
| **Selected: `64 ms` Slaney Log-Mel + GroupNorm Stem** (`Stage 5A` FP32) | **Distilled FP32** | **`34.0 ms`** | **`86.49%`** | **`0.8322`** *(Cal `0.8598`)* | **`0.9443`** | **`100.0%`** | **SELECTED (FP32 Student)** |
| **Selected: `64 ms` Slaney Log-Mel + GroupNorm Stem** (`Stage 5B-2` 1.58-Bit) | **1.58-Bit QAT+KD** | **`47.7 ms`** | **`86.49%`** | **`0.8322`** | `0.9369` | **`100.0%`** | **SELECTED (FINAL `0.438 MB`!)** |

### Why We Selected `4 kHz` Slaney Log-Mel (`50–2,000 Hz`, `64` bins) + `2-Layer GroupNorm Conv1d Stem`
1. **Zero Wasted Bins & Zero Low-Hz Warping:** `99.95%+` of lung energy sits below `2,000 Hz`. Locking `50–2,000 Hz` wastes **`0 / 64` bins** (unlike default `0–8 kHz` speech Mel), and **`mel_scale="slaney"`** is **100% strictly linear below `1,000 Hz`** (`38` bins at `25 Hz/bin`)!
2. **Smart Denoising Over "Lossless" Noise:** Raw `SincNet` preserves stethoscope **phase** (which scrambles across hospitals/chest positions), and Option 4's `16 ms` MaxPool amplifies harmless skin-rub clicks in Healthy recordings. Our `64 ms` Hann window (`50%` overlap = `0` edge loss) denoises clicks while keeping real wheezes & crackles clear.
3. **Why We Rejected CWT Wavelets:** `10–30×` slower on CPU than FFT-based Log-Mel, breaking our lightweight rural-clinic speed goal.
4. **Why We Added the `2-Layer Conv1d` Stem (Instead of Pure Log-Mel → Mamba):** Extracts local crackle/wheeze building blocks across neighboring frames and cuts Mamba's sequence length in half (`157 → 79` steps = `2×` faster CPU).

---

## 2. Normalization Layer: `GroupNorm` vs. `BatchNorm`

- **What went wrong with `BatchNorm`:** Our dataset combines **3 different hospitals and stethoscopes** (`ICBHI`, `KAUH`, `BRACETS`). `BatchNorm` averages statistics across mixed batches and drifts badly on unseen hospital stethoscopes — causing pretrained `OPERA-CE` (`EfficientNet-B0` with `BatchNorm2d`) to collapse to **`53.16%` Accuracy / `0.4700` Macro-F1** on our 5-fold benchmark (Fold 2 crashed to `35.0%`!).
- **Why we selected `GroupNorm` (in the stem) + `LayerNorm` (in Mamba):** Both normalize **each single patient recording independently** — independent of batch size and of which hospitals share a batch (this removes one source of cross-hospital drift, not all of it; stethoscope shifts!

---

## 3. Sequence Backbone: `Mamba (SSM)` vs. `Transformer` vs. `2D CNN`

| Clean `4 kHz` Backbone Tested | Eval Split | CPU Speed (5s) | Accuracy | **Macro-F1** | AUROC | Honest Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **2D CNN (`OPERA-CE`, EfficientNet-B0)** | 5-Fold (`190` pts) | `~45 ms` | `53.16%` | `0.4700` | `0.6886` | **REJECTED** *(BatchNorm collapse)* |
| **`Transformer v2` (`1.21M` Matched, Scratch)** | 3-Fold (`112` pts) | **`18.1 ms`** | `72.32%` | `0.6467` | `0.8144` | **REJECTED** *(Fold 2 crashed to `60%`!)* |
| **`Transformer v3` (`1.64M` Raw `SincNet`, Scratch)** | Fold 1 (`37` pts) | `29.1 ms` | `72.97%` | `0.6601` | `0.9061` | **REJECTED** *(COPD crashed to `55%`!)* |
| **Selected: Alternating Bidirectional Mamba (`Stage 5B-2`, `0.438 MB`)** | **3-Fold (`112` pts) / 5-Fold (`190` pts)** | **`47.7 ms`** | **`80.36%` / `77.37%`** | **`0.7072` / `0.6784`** | **`0.8600` / `0.8625`** | **SELECTED (#1 Overall!)** |

- **Honest Admission:** On short `79`-step sequences in FP32, `Transformer v2` (`18.1 ms`) and `Transformer v3` (`29.1 ms`) ran faster on CPU than Mamba (`34–47.7 ms`).
- **Why Mamba Still Wins:** Mamba was **`+8.0%` more accurate** than `Transformer v2` on the exact same `112` patients (`80.36%` vs `72.32%`), had far stronger AUROC (`0.8600` vs `0.8144`), never collapsed COPD (`79.1%` vs `55.0%`), scales in **linear $O(T)$ time** (unlike quadratic $O(T^2)$ attention), and quantizes cleanly to **`0.438 MB`** in 1.58-bit ternary!

---

## 4. Training & Compression Strategy: `Scratch` vs. `Heavy Teacher` vs. `Distillation + 1.58-Bit QAT`

| Stage (Clean `4 kHz`, All `190` Unseen Patients) | Real Disk Size | CPU Speed (5s) | Accuracy | **Macro-F1** | AUROC | Pneumonia (`17` pts) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Audio DASS` Teacher (`29.5M` FP32)** | `112.71 MB` | `> 1,500 ms` | `77.37%` | `0.6716` | `0.8680` | `47.1%` | **Teacher Only** *(Too big/slow for edge!)* |
| **`Stage 5A` Distilled Student (FP32)** | `4.66 MB` | `34.0 ms` | `75.26%` | `0.6570` | `0.8492` | `52.9%` | **Strong FP32 Student** |
| **`Stage 5B-1` Dynamic INT8 (PTQ)** | `1.75 MB` | **`32.9 ms`** | `70.00%` | `0.6208` | `0.8411` | **`64.7%`** | **Rejected** *(Only `2.66×` smaller, `-5.3%` Acc)* |
| **`Stage 5B-2` 1.58-Bit Ternary (QAT + KD)** | **`0.438 MB`** | **`47.7 ms`** | **`77.37%`** | **`0.6784`** | **`0.8625`** | `52.9%` *(Cal `58.8%`)* | **FINAL SELECTED MODEL!** |

### Why Every Piece of Our Training Recipe Mattered
- **Why Distillation:** With only `17` Pneumonia patients (`~10` per fold in train), every clean `4 kHz` scratch model struggled to stabilize across folds. Adding our frozen `Audio DASS` Teacher (strictly inside each fold's training set, `0` leakage!) gave soft probabilities (`KL`) + `768`-dim features (`CosFeat`), jumping Option 4 Fold-1 Macro-F1 by `+24.3%` and taking our Slaney Log-Mel Student to `0.6570` 5-fold F1 (`0.8322` Fold 1) at `34.0 ms`!
- **Why `MaskedMeanTopKPooling` (`70%` Mean + `30%` Top-8):** Captures both long COPD wheezes (mean) AND brief Pneumonia crackles (Top-8) while strictly masking out zero-padded silence.
- **Why `Patient-Capped WeightedRandomSampler (max_ratio=8.0)` + `Logit Adjustment (tau=0.35)`:** Balances the 3 classes without letting tiny KAUH recordings dominate and overfit.
- **Why `1.58-Bit QAT + KD` Beat `8-Bit PTQ`:** Blind 8-bit PTQ dropped Macro-F1 `-3.62%` without retraining; gradual 1.58-bit QAT+KD let weights adapt to `{-1, 0, +1}`, creating `~31%` exact zeros that regularized our small dataset and **improved** Macro-F1 to **`0.6784`** (`+2.14%` above FP32) inside a real **`0.438 MB`** file (`10.63×` smaller than FP32, `257×` smaller than the Teacher)!
