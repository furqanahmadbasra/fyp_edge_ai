# Paper Guide: Audio DASS — Distilled Audio State Space Models

## 1. Paper Info
- **Title:** DASS: Distilled Audio State Space Models Are Stronger and More Duration-Scalable Learners
- **Authors:** Saurabhchand Bhati, Yuan Gong, Leonid Karlinsky, Hilde Kuehne, Rogerio Feris, James Glass (MIT, IBM Research AI, MIT-IBM Watson AI Lab)
- **Venue / Year:** arXiv / NeurIPS Workshop / Audio SSM Benchmark (2024)
- **Official Link:** https://arxiv.org/abs/2407.04082
- **Pretrained Checkpoint Used:** `saurabhati/DASS_small_AudioSet_50.1` (HuggingFace)
- **Local PDF Copy:** [Bhati_2024_DASS_Distilled_Audio_State_Space.pdf](file:///D:/0_fyp/project_fyp/Understand_furqan_audio_pipline/furqan_fyp_audio_research_papers/03_mamba_vs_transformer_and_audio_backbone/Bhati_2024_DASS_Distilled_Audio_State_Space.pdf)
- **Role in Our FYP:** **Our EXACT Stage 3 Teacher Model (`29.5M` params, `112.71 MB` FP32)** that we fine-tuned across all 5 patient-disjoint folds and used to distill acoustic knowledge into our `0.438 MB` Student Mamba!

---

## 2. What This Paper Did (In Simple English)
For years, **Audio Spectrogram Transformers (AST)** were the top audio classification models, achieving strong accuracy on **AudioSet** (`2 million` diverse sound clips), but they had two big problems:
1. They are huge (`86M` parameters, `~340 MB`).
2. Because of $O(T^2)$ self-attention, their memory explodes and accuracy drops when tested on longer audio clips.

Bhati et al. created **DASS (Distilled Audio State Space Model)** by adapting State Space / Vision-Mamba (`VMamba`) blocks to audio spectrograms and distilling AudioSet knowledge into them:
- **Beats AST with 1/3 the size:** `DASS-Small` achieves **`50.1` mAP on AudioSet** using only **`~29.5M` parameters** — beating the `86M`-parameter AST Transformer while using ~3× fewer weights!
- **Duration-scalable:** Because state-space models scale linearly with audio length, DASS handles varying audio lengths cleanly without crashing GPU memory.
- **Pretrained on rich universal acoustics:** AudioSet includes breathing, coughing, wheezing, rattling, crackling, speech, and ambient noise — giving DASS an extraordinary ear for distinguishing real acoustic textures from background noise.

---

## 3. Why We Read It & How We Used It in Our Final Pipeline
Training a neural network from scratch on only `190` patients (`7,434` chunks) hits a severe small-data ceiling because the model has never heard the variety of real-world acoustics needed to separate disease patterns from hospital/stethoscope background noise.

We therefore chose **`DASS-Small` (`saurabhati/DASS_small_AudioSet_50.1`)** as our **Stage 3 Teacher**:
1. We fine-tuned `Audio DASS-Small` separately on all **5 leak-free folds** (`seed=0`, `190` unseen patients, `0` overlap) using Logit-Adjusted Cross-Entropy (`tau = 0.35`) to handle the rare `Pneumonia` class (`~9%` of patients).
2. Across all `190` unseen multi-hospital patients, our fine-tuned Teacher achieved **`77.37%` Accuracy, `0.6716` Macro-F1, `0.8680` AUROC, and `88.24%` ICBHI Score** — crushing the respiratory-only foundation model `OPERA-CE` (`0.4700` Macro-F1) by **`+20.16` Macro-F1 points!**
3. **Why we couldn't deploy DASS directly to rural clinics:** At `112.71 MB` FP32 and `>1,500 ms` CPU latency per clip, DASS is too heavy for offline rural edge devices.
4. **How it powers our final model:** In **Stage 5A** and **Stage 5B-2**, we cached DASS's fold-specific soft probabilities (`3`-class logits) and `768`-dim embeddings **strictly on training chunks** (verified `0` patient leakage) and distilled them into our `1.21M`-parameter `CompactStudentMamba`.

---

## 4. Key Takeaway / Comparison Against Our FYP
| Model (All `190` Unseen Patients, 5-Fold Clean `4 kHz`) | Params | Disk Size | CPU Latency | Accuracy | Macro-F1 | AUROC | Pneu Sens |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Audio DASS-Small Teacher (Stage 3, Cloud FP32)** | `29.5M` | `112.71 MB` | `>1,500 ms` | `77.37%` | `0.6716` | `0.8680` | `47.1%` |
| **Our Final 1.58-Bit Ternary Student Mamba (Stage 5B-2)** | **`1.21M`** | **`0.438 MB`** | **`47.7 ms`** | **`77.37%`** | **`0.6784`** | `0.8625` | **`52.9%` (`58.8%` Cal)** |

**Defense Soundbite:** *"Bhati et al. (2024) proved that Audio State Space Models (`DASS`) beat heavy Transformers (`AST`) on AudioSet with one-third the parameters. By using fine-tuned `DASS-Small` as a fold-locked Teacher, our `0.438 MB` `1.58-bit` Ternary Student actually matches the Teacher's accuracy (`77.37%`) and beats its Macro-F1 (`0.6784` vs `0.6716`) while being **257× smaller** and **>30× faster** on CPU!"*


---

## 5. Original Paper Benchmarks & Exact PDF Page Numbers

> **Source PDF:** `Bhati_2024_DASS_Distilled_Audio_State_Space.pdf` (`8` pages)

### Table 1 — DASS vs. AST on AudioSet-20K (mAP ↑) (**PDF Page 4**)

| Model | Params | ImageNet Pretrain | KD | mAP ↑ |
|---|---:|:---:|:---:|---:|
| AST-Small | 23M | False | False | 10.6 |
| AST-Base | 86M | False | False | 14.8 |
| DASS-Small | 30M | False | False | 12.0 |
| DASS-Small | 30M | False | True | 20.2 |
| AST-Small | 23M | True | False | 31.0 |
| AST-Base | 86M | True | False | 34.7 |
| DASS-Small | 30M | True | False | 34.6 |
| **DASS-Small (KD)** | **30M** | **True** | **True** | **38.4** |

### Table 2 — Teacher-Student Combinations on AudioSet-2M (5 Epochs, mAP ↑) (**PDF Page 4**)

| Student | Teacher | Teacher mAP | Student mAP |
|---|---|---:|---:|
| DASS-Small | AST-Base | 45.9 | **47.1** |
| DASS-Medium | AST-Base | 45.9 | **47.1** |
| DASS-Small | DASS-Small | 47.1 | 46.9 |
| DASS-Small | DASS-Medium | 47.1 | 46.7 |
| DASS-Medium | DASS-Small | 47.1 | 47.1 |
| DASS-Medium | DASS-Medium | 47.1 | 46.9 |

### Table 3 — Full AudioSet-2M Comparison: Transformers vs. Audio SSMs (**PDF Page 4**)

| Category | Model | Params | Pretrain | mAP ↑ |
|---|---|---:|---|---:|
| Transformer | AST [10] | 87M | IN SL | 45.9 |
| Transformer | HTS-AT [11] | 31M | IN SL | 47.1 |
| Transformer | PaSST [12] | — | IN SL | 47.1 |
| Transformer | Audio-MAE [13] | 86M | SSL | 47.3 |
| Transformer | BEATs (iter3) [24] | 90M | SSL | 48.6 |
| Transformer | EAT [25] | 88M | SSL | 48.6 |
| Concurrent SSM | AuM [16] | 26M | IN SL | 39.7 |
| Concurrent SSM | Audio Mamba [17] | 40M | IN SL | 44.0 |
| **SSM (Single Teacher)** | **DASS-Small** | **30M** | **IN SL** | **47.2** |
| **SSM (Single Teacher)** | **DASS-Medium** | **49M** | **IN SL** | **47.6** |
| **SSM (AST + HTS-AT Ensemble)** | **DASS-Small** | **30M** | **IN SL** | **48.6** |
| **SSM (AST + HTS-AT Ensemble)** | **DASS-Medium** | **49M** | **IN SL** | **48.9** |
