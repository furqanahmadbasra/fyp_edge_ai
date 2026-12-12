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
