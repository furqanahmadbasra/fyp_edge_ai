# Gairola et al. (2021, Microsoft Research) — RespireNet (`50–2,000 Hz` Log-Mel Standard for Limited-Data Lung Sounds)

## 1. Paper Info
- **Title:** *RespireNet: A Deep Neural Network for Accurately Detecting Abnormal Lung Sounds in Limited Data Setting*
- **Authors:** Siddhartha Gairola, Francis Tom, Nipun Kwatra, Mohit Jain (Microsoft Research India)
- **Venue & Year:** *IEEE EMBC 2021* / arXiv (Nov 2020)
- **Direct Links:** [arXiv:2011.00196](https://arxiv.org/abs/2011.00196) | [IEEE DOI](https://doi.org/10.1109/EMBC46164.2021.9630091) | [GitHub](https://github.com/microsoft/RespireNet)
- **Local PDF:** [Gairola_2021_RespireNet_LogMel_ICBHI.pdf](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/furqan_fyp_audio_research_papers/02_spectrogram_and_cnn_stem_choices/Gairola_2021_RespireNet_LogMel_ICBHI.pdf)

---

## 2. What This Paper Did (In Simple English)
This landmark Microsoft Research paper tackled the **exact same core challenge we faced**: classifying lung sounds on **small, noisy, multi-device datasets (ICBHI 2017)** without overfitting:
- Replaced default wide-band speech spectrograms with a **lung-focused `50–2,000 Hz` Log-Mel spectrogram** specifically tuned to where vesicular breathing, crackles, and wheezes actually live.
- Introduced smart small-data engineering (device-aware normalization, blank-region handling, augmentation) to prevent CNN models from memorizing individual stethoscopes.

---

## 3. Why We Read It & How We Used It in Our Final Pipeline
1. **Directly Justified Our `50–2,000 Hz` Log-Mel Frequency Range:** RespireNet established **`f_min = 50 Hz, f_max = 2,000 Hz`** as the clinical respiratory Log-Mel standard — proving we should **not** use default `0–8 kHz` speech Mel (which wastes ~50% of bins on empty high frequencies!).
2. **Inspired Our Small-Data Regularization & Padding Masking:** Just like RespireNet handles blank regions and limited data carefully, we use **uniform zero-padding + `MaskedMeanTopKPooling`**, clip-level standardization, and gentle SpecAugment.
3. **Where Our FYP Goes Beyond RespireNet:** RespireNet used a heavy `ResNet-34` (`~21M` params, `~85 MB` FP32 with `BatchNorm2d`). We upgraded to **`GroupNorm` + `4`-Layer Bidirectional Mamba + `1.58-Bit` Ternary QAT**, shrinking model size **`~194×` smaller (`0.438 MB`)** while avoiding cross-hospital `BatchNorm` drift!


---

## 5. Original Paper Benchmarks & Exact PDF Page Numbers

> **Source PDF:** `Gairola_2021_RespireNet_LogMel_ICBHI.pdf` (`7` pages)

### Table 1 — Performance Comparison on ICBHI 2017 (**PDF Page 4**)
*Note: `CBA` = Concatenation-Based Augmentation, `BRC` = Blank Region Clipping, `FT` = Device-Specific Fine-Tuning.*

| Split & Task | Method | Sp (%) | Se (%) | ICBHI Score (%) |
|---|---|---:|---:|---:|
| **60/40 Split (4-class)** | Jakovljevic et al. [8] | — | — | 39.5% |
| 60/40 Split (4-class) | Chambres et al. [4] | 78.1% | 20.8% | 49.4% |
| 60/40 Split (4-class) | Serbes et al. [24] | — | — | 49.9% |
| 60/40 Split (4-class) | Ma et al. [11] | 69.2% | 31.1% | 50.2% |
| 60/40 Split (4-class) | Ma et al. [12] | 63.2% | 41.3% | 52.3% |
| 60/40 Split (4-class) | CNN (ours) | 71.4% | 39.0% | 55.2% |
| 60/40 Split (4-class) | CNN+CBA+BRC (ours) | 71.8% | 39.6% | 55.7% |
| **60/40 Split (4-class)** | **CNN+CBA+BRC+FT (RespireNet, ResNet34)** | **72.3%** | **40.1%** | **56.2%** |
| **80/20 Split (4-class)** | Kochetov et al. [9] | 73.0% | 58.4% | 65.7% |
| 80/20 Split (4-class) | Acharya et al. [1] | 84.1% | 48.6% | 66.3% |
| 80/20 Split (4-class) | Ma et al. [12] | 64.7% | 63.7% | 64.2% |
| 80/20 Split (4-class) | CNN (ours) | 78.8% | 53.6% | 66.2% |
| 80/20 Split (4-class) | CNN+CBA+BRC (ours) | 79.7% | 54.4% | 67.1% |
| **80/20 Split (4-class)** | **CNN+CBA+BRC+FT (RespireNet)** | **83.3%** | **53.7%** | **68.5%** |
| **80/20 Split (2-class)** | CNN (ours) | 83.3% | 60.5% | 71.9% |
| 80/20 Split (2-class) | CNN+CBA+BRC (ours) | 76.4% | 71.0% | 73.7% |
| **80/20 Split (2-class)** | **CNN+CBA+BRC+FT (RespireNet)** | **80.9%** | **73.1%** | **77.0%** |

### Table 2 — Input Clip Length vs. Classification Score (**PDF Page 4**)

| Input Length | 1s | 2s | 3s | 4s | 5s | 6s | **7s** | 8s | 9s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Score (%)** | 56.6 | 59.0 | 60.3 | 61.1 | 62.3 | 64.4 | **66.2** | 65.1 | 65.5 |

### Table 3 — Device-Specific Fine-Tuning Gains (**PDF Page 4**)

| Stethoscope Device | % of ICBHI Samples | Score Improvement |
|---|---:|---:|
| AKGC417L | 63% | +1.7% |
| Meditron | 21% | +1.6% |
| Litt3200 | 9% | **+9.3%** |
| LittC2SE | 7% | **+8.6%** |
