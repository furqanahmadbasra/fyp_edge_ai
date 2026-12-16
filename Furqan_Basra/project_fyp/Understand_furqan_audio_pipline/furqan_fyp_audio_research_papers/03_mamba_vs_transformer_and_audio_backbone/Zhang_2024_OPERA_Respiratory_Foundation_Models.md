# Paper Guide: OPERA — Open Respiratory Acoustic Foundation Models

## 1. Paper Info
- **Title:** Towards Open Respiratory Acoustic Foundation Models: Pretraining and Benchmarking
- **Authors:** Yuwei Zhang, Tong Xia, Jing Han, Yu Yvonne Wu, Georgios Rizos, Yang Liu, Mohammed Mosuily, Jagmohan Chauhan, Cecilia Mascolo (University of Cambridge & University of Southampton)
- **Venue / Year:** NeurIPS 2024 (Datasets & Benchmarks Track)
- **Official Link:** https://arxiv.org/abs/2406.16148
- **Local PDF Copy:** [Zhang_2024_OPERA_Respiratory_Foundation_Models.pdf](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/furqan_fyp_audio_research_papers/03_mamba_vs_transformer_and_audio_backbone/Zhang_2024_OPERA_Respiratory_Foundation_Models.pdf)
- **Role in Our FYP:** Official **Respiratory Foundation Model Baseline (Stage 4)** — we directly tested Cambridge's pretrained `OPERA-CE` (`4.02M` params) on our exact same 5-fold `190`-patient cohort AND adopted its clinical `64`-bin `50–2,000 Hz` Slaney Log-Mel standard.

---

## 2. What This Paper Did (In Simple English)
University of Cambridge researchers built **OPERA**, the first open-source suite of **self-supervised respiratory acoustic foundation models**, pretrained on **`136,000+` respiratory audio clips (~440 hours)** of coughs, breathing, and lung sounds across 5 datasets:
- Released three pretrained backbones:
  - **`OPERA-CT`** (HTS-AT Transformer)
  - **`OPERA-CE`** (`EfficientNet-B0` CNN, `~4.02M` params — designed to be lightweight!)
  - **`OPERA-GT`** (AudioMAE Transformer)
- Established a standardized clinical preprocessing benchmark using **`64`-bin Slaney Log-Mel spectrograms** tuned to respiratory acoustics.
- Demonstrated strong linear-probe / fine-tuning scores across 19 respiratory health tasks (COPD, COVID-19, asthma, lung sound anomalies).

---

## 3. Why We Read It & How We Used It in Our Final Pipeline
We did **not** just read OPERA — we **rigorously tested it head-to-head** in **Stage 4** on our exact same 5-fold `190`-patient clean `4 kHz` multi-hospital cohort (`ICBHI + KAUH + BRACETS`)!

1. **What we adopted from OPERA:** Its `64`-bin Slaney Log-Mel spectrogram design (`50–2,000 Hz`), which provides smooth, uniform energy across low lung frequencies.
2. **What we discovered when testing `OPERA-CE` (`4.02M` params, `15.32 MB` FP32) on our multi-hospital cohort:**
   - `OPERA-CE` scored only **`53.16%` Accuracy, `0.4700` Macro-F1, and `0.6886` AUROC** across our `190` unseen patients!
   - **Why did a famous NeurIPS 2024 respiratory foundation model lose so badly on our cohort?**
     1. **`BatchNorm` domain-shift collapse:** `OPERA-CE` uses `EfficientNet-B0`, which relies heavily on `BatchNorm` layers whose running mean/variance statistics were tuned on smartphone cough/breath recordings, causing severe distribution mismatch across 3 different hospital stethoscopes (`Littmann`, `Meditron`, `AKG`, `WelchAllyn`).
     2. **Narrow pretraining vs. broad AudioSet pretraining:** Pretraining only on `440h` of mostly smartphone coughs gave much weaker general acoustic representations than `Audio DASS`'s `5,800h` AudioSet pretraining (a discovery independently confirmed in 2025 by NTT Labs' `M2D+Resp` paper!).

---

## 4. Key Takeaway / Comparison Against Our FYP
| Model (Exact Same 5-Fold `190` Unseen Patients, Clean `4 kHz`) | Params | Disk Size | Accuracy | Macro-F1 | AUROC | Pneu Sens |
|---|---:|---:|---:|---:|---:|---:|
| **OPERA-CE (Cambridge NeurIPS 2024, Stage 4)** | `4.02M` | `15.32 MB` | `53.16%` | `0.4700` | `0.6886` | `41.2%` |
| **Audio DASS-Small Teacher (Stage 3)** | `29.5M` | `112.71 MB` | `77.37%` | `0.6716` | `0.8680` | `47.1%` |
| **Our Final 1.58-Bit Ternary Mamba (Stage 5B-2)** | **`1.21M`** | **`0.438 MB`** | **`77.37%`** | **`0.6784`** | **`0.8625`** | **`52.9%` (`58.8%` Cal)** |

**Defense Soundbite:** *"Even though `OPERA-CE` (NeurIPS 2024) was specifically pretrained on `136,000` respiratory clips, testing it on our 3-hospital stethoscope benchmark revealed a sharp `BatchNorm` domain-shift drop (`0.4700` Macro-F1). Our `0.438 MB` `1.58-bit` Ternary Mamba — using `GroupNorm`/`RMSNorm` and distilled from an AudioSet-pretrained `DASS` Teacher — beat `OPERA-CE` by **`+24.21%` Accuracy and `+0.2084` Macro-F1** while being **35× smaller**!"*


---

## 5. Original Paper Benchmarks & Exact PDF Page Numbers

> **Source PDF:** `Zhang_2024_OPERA_Respiratory_Foundation_Models.pdf` (`32` pages)  
> *Additional tables: **Page 8** (Table 5: Lung function MAE), **Page 10** (Table 6: T4 fine-tuning), **Page 31** (Tables 14–16: Average AUROC & hybrid models).*

### Table 9 — Model Parameter Counts & Feature Dimensions (**PDF Page 25**)

| Model | Opensmile | VGGish | AudioMAE | CLAP | OPERA-CT | **OPERA-CE** | OPERA-GT |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Parameters (M)** | — | 62M | 86M | 80M | 31M | **4M** | 21M |
| **Input Length (s)** | — | 1 | 10 | 5 | <32 | >1.5 | <8.18 |
| **Feature Dim.** | 988 | 128 | 768 | 1024 | 768 | 1280 | 384 |

### Table 3 — Mean Reciprocal Ranks Across All 19 Tasks (**PDF Page 7**)

| Task Group | # Tasks | Opensmile | VGGish | AudioMAE | CLAP | OPERA-CT | OPERA-CE | OPERA-GT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **All Tasks** | 19 | 0.2912 | 0.2289 | 0.2489 | 0.3435 | **0.5632** | 0.4412 | 0.5298 |
| Health Condition Inference | 12 | 0.2190 | 0.1714 | 0.2058 | 0.4319 | **0.6944** | 0.4153 | 0.4569 |
| Lung Function Estimation | 7 | 0.4150 | 0.3276 | 0.3228 | 0.1918 | 0.3381 | 0.4857 | **0.6548** |

### Table 4 — AUROC on Health Condition Inference Tasks (Linear Probe) (**PDF Page 7**)

| Task | Opensmile | VGGish | AudioMAE | CLAP | OPERA-CT | OPERA-CE | OPERA-GT |
|---|---:|---:|---:|---:|---:|---:|---:|
| T1 Covid (Exhale) | 0.550 | 0.580 | 0.549 | 0.565 | 0.586 | 0.551 | **0.605** |
| T2 Covid (Cough) | 0.649 | 0.557 | 0.616 | 0.648 | **0.701** | 0.629 | 0.677 |
| T3 Symptom (Breath) | 0.571 | 0.571 | 0.583 | 0.611 | 0.603 | 0.610 | **0.613** |
| T4 Symptom (Cough) | 0.633 | 0.605 | 0.659 | 0.669 | **0.680** | 0.665 | 0.673 |
| T5 Covid (Cough) | 0.537 | 0.538 | 0.554 | **0.599** | 0.578 | 0.566 | 0.552 |
| **T7 COPD (Lung)** | 0.579 | 0.605 | 0.886 | **0.933** | 0.855 | 0.872 | 0.741 |
| T8 Smoker (Cough) | 0.534 | 0.507 | 0.549 | 0.680 | **0.685** | 0.674 | 0.650 |
| T9 Gender (Cough) | 0.753 | 0.606 | 0.724 | 0.742 | **0.874** | 0.801 | 0.825 |
| **T10 Obstructive (Lung)** | 0.636 | 0.605 | 0.616 | 0.697 | 0.722 | **0.741** | 0.703 |
| **T11 COPD Severity (Lung)** | 0.494 | 0.590 | 0.510 | 0.636 | 0.625 | **0.683** | 0.606 |
| T12 Position (Snoring) | 0.772 | 0.657 | 0.649 | 0.702 | **0.781** | 0.769 | 0.742 |

### Table 11 — Linear Probing vs. Fine-Tuning AUROC on T7 (COPD Detection) (**PDF Page 30**)
*Note: Notice that even inside the authors' own paper, fine-tuning `OPERA-CE` (`4M`) dropped from `0.872` to `0.808` due to small-model overfitting/forgetting — matching our Stage 4 multi-hospital finding!*

| Method | # Train | AudioMAE | CLAP | OPERA-CT | **OPERA-CE** | OPERA-GT |
|---|---:|---:|---:|---:|---:|---:|
| Linear Probe | 828 | 0.886±0.017 | **0.933±0.005** | 0.855±0.012 | 0.872±0.011 | 0.741±0.011 |
| Fine-Tune | 828 | 0.984±0.012 | 0.980±0.007 | 0.957±0.024 | **0.808±0.032** | **0.986±0.006** |
